#include <iostream>
#include <vector>
#include <string>
#include <filesystem>
#include <random>
#include <opencv2/opencv.hpp>
#include "database.h"
#include "retinaface.h"
#include "ml_fallback.h"
#include "yoloface.h"
#include "arcface.h"
#include "facenet.h"
#include "face_preprocess.h"

namespace fs = std::filesystem;

std::string generateID()
{
    static std::random_device rd;
    static std::mt19937 gen(rd());
    static std::uniform_int_distribution<> dis(0, 15);
    static const char *v = "0123456789abcdef";
    std::string res;
    for (int i = 0; i < 16; i++)
        res += v[dis(gen)];
    return res;
}

// Helper: crop a face from an image with padding for context
cv::Mat cropFaceWithPadding(const cv::Mat &image, const cv::Rect &box, float padRatio = 0.1f)
{
    int padW = static_cast<int>(box.width * padRatio);
    int padH = static_cast<int>(box.height * padRatio);

    int x1 = std::max(0, box.x - padW);
    int y1 = std::max(0, box.y - padH);
    int x2 = std::min(image.cols, box.x + box.width + padW);
    int y2 = std::min(image.rows, box.y + box.height + padH);

    return image(cv::Rect(x1, y1, x2 - x1, y2 - y1)).clone();
}

// Holds detection results from Phase 2 so we don't re-run RetinaFace
struct DetectionResult
{
    std::string imagePath;
    std::string filename;
    FaceObject face;
    bool detected;
};

int main()
{
    std::string retinaDbPath = "retina_faces.db";
    if (fs::exists(retinaDbPath))
        fs::remove(retinaDbPath);

    std::string arcfaceDbPath = "arcface_faces.db";
    if (fs::exists(arcfaceDbPath))
        fs::remove(arcfaceDbPath);

    std::string facenetDbPath = "facenet_faces.db";
    if (fs::exists(facenetDbPath))
        fs::remove(facenetDbPath);

    std::cout << "========================================\n";
    std::cout << "[+] INITIALIZING PIPELINE (AI VISION ONLY)\n";
    std::cout << "========================================\n";

    // --- Open all databases ---
    Database retinaDb(retinaDbPath);
    if (!retinaDb.open())
        return 1;
    retinaDb.createTable();

    Database arcfaceDb(arcfaceDbPath);
    if (!arcfaceDb.open())
        return 1;
    arcfaceDb.createTable();

    Database facenetDb(facenetDbPath);
    if (!facenetDb.open())
        return 1;
    facenetDb.createTable();

    std::string imagesFolder = "images";
    int mlFixed = 0, jfifConverted = 0;
    int facesFound = 0, retinaDbInserted = 0;
    int arcfaceEmbedded = 0, arcfaceDbInserted = 0;
    int facenetEmbedded = 0, facenetDbInserted = 0;

    // --- Load all models ---
    RetinaFace faceDetector("models/retinaface.onnx");
    ArcFace arcfaceModel("models/arcface.onnx");
    FaceNet facenetModel("models/facenet.onnx");

    // YoloFace is kept but NOT used in this pipeline
    // YoloFace yoloDetector("models/yolov8n-face.onnx");

    // Preprocessing config (tuneable)
    PreprocessConfig ppConfig;
    ppConfig.claheClipLimit = 2.0;
    ppConfig.gamma = 1.2;
    ppConfig.denoiseH = 6.0f;
    ppConfig.blurThreshold = 50.0;

    // ========================================================================
    // PHASE 1: AI VISION ORIENTATION LOCK
    // The AI sees raw pixels — no metadata, no EXIF. We test all 4 rotations
    // by pushing them through RetinaFace. Because RetinaFace is highly sensitive
    // to face uprightness (due to structural landmark learning), the true
    // upright orientation will yield the highest confidence score by far.
    // ALWAYS converts .jfif -> .jpg (OpenCV can't write .jfif).
    // ========================================================================
    std::cout << "\n[+] PHASE 1: AI Vision Orientation Sweeping...\n";
    for (const auto &entry : fs::directory_iterator(imagesFolder))
    {
        if (!entry.is_regular_file())
            continue;

        std::string imagePath = entry.path().string();
        std::string ext = entry.path().extension().string();
        for (auto &c : ext)
            c = tolower(c);
        if (ext != ".jpg" && ext != ".jpeg" && ext != ".jfif" && ext != ".png")
            continue;

        cv::Mat currentImage = cv::imread(imagePath, cv::IMREAD_COLOR);
        if (currentImage.empty())
            continue;

        std::cout << "    [AI Check] " << entry.path().filename() << " -> ";
        
        bool wasRotated = correctWithML(currentImage, "models/deploy.prototxt", "models/res10_300x300_ssd_iter_140000.caffemodel");

        if (wasRotated)
        {
            mlFixed++;
            std::cout << "Fixed sideways/upside-down face \xE2\x9C\x85\n";
        }
        else
        {
            std::cout << "No rotation needed. \xE2\x8F\xAD\xEF\xB8\x8F\n";
        }

        // BAKE & SAVE: Always convert .jfif -> .jpg, and save if rotated
        bool needsSave = wasRotated || (ext == ".jfif");

        if (needsSave)
        {
            std::string savePath = (ext == ".jfif") ? imagePath.substr(0, imagePath.find_last_of('.')) + ".jpg" : imagePath;
            if (cv::imwrite(savePath, currentImage))
            {
                if (savePath != imagePath)
                {
                    fs::remove(imagePath);
                    jfifConverted++;
                }
            }
        }
    }

    // ========================================================================
    // PHASE 2: THE DETECTION LOCK
    // Every image on disk is now oriented. Run RetinaFace to get bounding boxes.
    // Store detection results for use by embedding phases.
    // ========================================================================
    std::cout << "\n[+] PHASE 2: RetinaFace Detection Sweeping...\n";

    std::vector<DetectionResult> detections;

    for (const auto &entry : fs::directory_iterator(imagesFolder))
    {
        if (!entry.is_regular_file())
            continue;

        std::string ext = entry.path().extension().string();
        for (auto &c : ext)
            c = tolower(c);
        if (ext != ".jpg" && ext != ".jpeg" && ext != ".png")
            continue; // .jfif were converted

        std::string imagePath = entry.path().string();
        cv::Mat img = cv::imread(imagePath, cv::IMREAD_COLOR);
        if (img.empty())
            continue;

        DetectionResult det;
        det.imagePath = imagePath;
        det.filename = entry.path().filename().string();
        det.detected = false;

        std::string bboxString = "NULL";
        double faceProbability = 0.0;

        if (faceDetector.detect(img, det.face))
        {
            det.detected = true;
            bboxString = "[" + std::to_string(det.face.box.x) + ", " + std::to_string(det.face.box.y) + ", " +
                         std::to_string(det.face.box.width) + ", " + std::to_string(det.face.box.height) + "]";
            faceProbability = det.face.confidence;
            facesFound++;
            std::cout << "    [DETECTED] " << det.filename << " | Conf: " << faceProbability << "\n";
        }
        else
        {
            std::cout << "    [MISSED]   " << det.filename << " | No face found.\n";
        }

        // DB INSERT (RetinaFace detection DB — no embeddings)
        ImageRecord record;
        record.id = generateID();
        record.image_path = imagePath;
        record.bounding_box = bboxString;
        record.probability = faceProbability;
        if (retinaDb.insertImage(record))
            retinaDbInserted++;

        detections.push_back(det);
    }

    // ========================================================================
    // PHASE 3: ARCFACE EMBEDDING
    // For each detected face, crop it, preprocess, and extract ArcFace embedding.
    // Results stored in arcface_faces.db with full record.
    // ========================================================================
    std::cout << "\n[+] PHASE 3: ArcFace Embedding Extraction...\n";

    for (const auto &det : detections)
    {
        if (!det.detected)
        {
            std::cout << "    [SKIP]     " << det.filename << " | No detection to embed.\n";
            continue;
        }

        // Confidence threshold gate — skip unreliable detections
        if (det.face.confidence < 0.6f)
        {
            std::cout << "    [SKIP]     " << det.filename << " | Confidence too low (" << det.face.confidence << " < 0.6).\n";
            continue;
        }

        cv::Mat img = cv::imread(det.imagePath, cv::IMREAD_COLOR);
        if (img.empty())
            continue;

        // Crop the face with 10% padding for context
        cv::Mat faceCrop = cropFaceWithPadding(img, det.face.box, 0.1f);
        if (faceCrop.empty())
            continue;

        // Apply full preprocessing pipeline
        std::cout << "    [PREPROC]  " << det.filename << " | CLAHE+Gamma+Denoise...\n";
        cv::Mat preprocessed = preprocessFace(faceCrop, ppConfig);

        // Extract ArcFace embedding
        std::vector<float> embedding;
        if (arcfaceModel.getEmbedding(preprocessed, embedding))
        {
            arcfaceEmbedded++;
            std::cout << "    [ARCFACE]  " << det.filename << " | " << embedding.size() << "-D embedding extracted.\n";

            // Build the full database record
            ImageRecord record;
            record.id = generateID();
            record.image_path = det.imagePath;
            record.bounding_box = "[" + std::to_string(det.face.box.x) + ", " + std::to_string(det.face.box.y) + ", " +
                                  std::to_string(det.face.box.width) + ", " + std::to_string(det.face.box.height) + "]";
            record.probability = det.face.confidence;
            record.embeddings = embedding;

            if (arcfaceDb.insertImageWithEmbedding(record))
                arcfaceDbInserted++;
        }
        else
        {
            std::cout << "    [FAIL]     " << det.filename << " | ArcFace embedding failed.\n";
        }
    }

    // ========================================================================
    // PHASE 4: FACENET EMBEDDING
    // Same flow as Phase 3 but with FaceNet model.
    // Results stored in facenet_faces.db with full record.
    // ========================================================================
    std::cout << "\n[+] PHASE 4: FaceNet Embedding Extraction...\n";

    for (const auto &det : detections)
    {
        if (!det.detected)
        {
            std::cout << "    [SKIP]     " << det.filename << " | No detection to embed.\n";
            continue;
        }

        // Confidence threshold gate
        if (det.face.confidence < 0.6f)
        {
            std::cout << "    [SKIP]     " << det.filename << " | Confidence too low (" << det.face.confidence << " < 0.6).\n";
            continue;
        }

        cv::Mat img = cv::imread(det.imagePath, cv::IMREAD_COLOR);
        if (img.empty())
            continue;

        // Crop the face with 10% padding for context
        cv::Mat faceCrop = cropFaceWithPadding(img, det.face.box, 0.1f);
        if (faceCrop.empty())
            continue;

        // Apply full preprocessing pipeline
        std::cout << "    [PREPROC]  " << det.filename << " | CLAHE+Gamma+Denoise...\n";
        cv::Mat preprocessed = preprocessFace(faceCrop, ppConfig);

        // Extract FaceNet embedding
        std::vector<float> embedding;
        if (facenetModel.getEmbedding(preprocessed, embedding))
        {
            facenetEmbedded++;
            std::cout << "    [FACENET]  " << det.filename << " | " << embedding.size() << "-D embedding extracted.\n";

            // Build the full database record
            ImageRecord record;
            record.id = generateID();
            record.image_path = det.imagePath;
            record.bounding_box = "[" + std::to_string(det.face.box.x) + ", " + std::to_string(det.face.box.y) + ", " +
                                  std::to_string(det.face.box.width) + ", " + std::to_string(det.face.box.height) + "]";
            record.probability = det.face.confidence;
            record.embeddings = embedding;

            if (facenetDb.insertImageWithEmbedding(record))
                facenetDbInserted++;
        }
        else
        {
            std::cout << "    [FAIL]     " << det.filename << " | FaceNet embedding failed.\n";
        }
    }

    // ========================================================================
    // PHASE 3 (DISABLED): YOLO FACE DETECTION
    // YOLOFace is kept in the codebase but not executed in this pipeline.
    // To re-enable, uncomment the block below and the yoloDetector above.
    // ========================================================================
    /*
    std::cout << "\n[+] PHASE (DISABLED): YOLO Face Detection Sweeping...\n";
    std::string yoloDbPath = "yolo_faces.db";
    if (fs::exists(yoloDbPath))
        fs::remove(yoloDbPath);
    Database yoloDb(yoloDbPath);
    if (!yoloDb.open())
        return 1;
    yoloDb.createTable();
    int yoloFacesFound = 0, yoloDbInserted = 0;
    YoloFace yoloDetector("models/yolov8n-face.onnx");

    for (const auto &entry : fs::directory_iterator(imagesFolder))
    {
        if (!entry.is_regular_file())
            continue;

        std::string ext = entry.path().extension().string();
        for (auto &c : ext)
            c = tolower(c);
        if (ext != ".jpg" && ext != ".jpeg" && ext != ".png")
            continue;

        std::string imagePath = entry.path().string();
        cv::Mat img = cv::imread(imagePath, cv::IMREAD_COLOR);
        if (img.empty())
            continue;

        FaceObject detectedFace;
        std::string bboxString = "NULL";
        double faceProbability = 0.0;

        if (yoloDetector.detect(img, detectedFace))
        {
            bboxString = "[" + std::to_string(detectedFace.box.x) + ", " + std::to_string(detectedFace.box.y) + ", " +
                         std::to_string(detectedFace.box.width) + ", " + std::to_string(detectedFace.box.height) + "]";
            faceProbability = detectedFace.confidence;
            yoloFacesFound++;
            std::cout << "    [YOLO DETECTED] " << entry.path().filename() << " | Conf: " << faceProbability << "\n";
        }
        else
        {
            std::cout << "    [YOLO MISSED]   " << entry.path().filename() << " | No face found.\n";
        }

        ImageRecord record;
        record.id = generateID();
        record.image_path = imagePath;
        record.bounding_box = bboxString;
        record.probability = faceProbability;
        if (yoloDb.insertImage(record))
            yoloDbInserted++;
    }
    */

    std::cout << "\n========================================\n"
              << "[+] PIPELINE COMPLETE!\n"
              << "[+] AI Fixed           : " << mlFixed << "\n"
              << "[+] JFIF -> JPG        : " << jfifConverted << "\n"
              << "[+] Retina Faces Found : " << facesFound << " / " << retinaDbInserted << " DB records\n"
              << "[+] ArcFace Embedded   : " << arcfaceEmbedded << " / " << arcfaceDbInserted << " DB records\n"
              << "[+] FaceNet Embedded   : " << facenetEmbedded << " / " << facenetDbInserted << " DB records\n"
              << "========================================\n";
    return 0;
}