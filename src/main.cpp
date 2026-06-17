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

int main()
{
    std::string dbPath = "retina_faces.db";
    if (fs::exists(dbPath))
        fs::remove(dbPath);
        
    std::string yoloDbPath = "yolo_faces.db";
    if (fs::exists(yoloDbPath))
        fs::remove(yoloDbPath);

    std::cout << "========================================\n";
    std::cout << "[+] INITIALIZING PIPELINE (AI VISION ONLY)\n";
    std::cout << "========================================\n";

    Database db(dbPath);
    if (!db.open())
        return 1;
    db.createTable();
    
    Database yoloDb(yoloDbPath);
    if (!yoloDb.open())
        return 1;
    yoloDb.createTable();

    std::string imagesFolder = "images";
    int mlFixed = 0, jfifConverted = 0, facesFound = 0, dbInserted = 0;
    int yoloFacesFound = 0, yoloDbInserted = 0;

    // Load RetinaFace ONCE for both orientation and detection
    RetinaFace faceDetector("models/retinaface.onnx");
    YoloFace yoloDetector("models/yolov8n-face.onnx");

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
    // Every image on disk is now oriented. Run RetinaFace to get the bounding box.
    // ========================================================================
    std::cout << "\n[+] PHASE 2: RetinaFace Detection Sweeping...\n";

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

        FaceObject detectedFace;
        std::string bboxString = "NULL";
        double faceProbability = 0.0;

        if (faceDetector.detect(img, detectedFace))
        {
            bboxString = "[" + std::to_string(detectedFace.box.x) + ", " + std::to_string(detectedFace.box.y) + ", " +
                         std::to_string(detectedFace.box.width) + ", " + std::to_string(detectedFace.box.height) + "]";
            faceProbability = detectedFace.confidence;
            facesFound++;
            std::cout << "    [DETECTED] " << entry.path().filename() << " | Conf: " << faceProbability << "\n";
        }
        else
        {
            std::cout << "    [MISSED]   " << entry.path().filename() << " | No face found.\n";
        }

        // DB INSERT
        ImageRecord record;
        record.id = generateID();
        record.image_path = imagePath;
        record.bounding_box = bboxString;
        record.probability = faceProbability;
        if (db.insertImage(record))
            dbInserted++;
    }

    // ========================================================================
    // PHASE 3: THE YOLO DETECTION LOCK
    // Now run YOLO face detector on all oriented images.
    // ========================================================================
    std::cout << "\n[+] PHASE 3: YOLO Face Detection Sweeping...\n";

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

        // DB INSERT
        ImageRecord record;
        record.id = generateID();
        record.image_path = imagePath;
        record.bounding_box = bboxString;
        record.probability = faceProbability;
        if (yoloDb.insertImage(record))
            yoloDbInserted++;
    }

    std::cout << "\n========================================\n"
              << "[+] PIPELINE COMPLETE!\n"
              << "[+] AI Fixed    : " << mlFixed << "\n"
              << "[+] JFIF -> JPG : " << jfifConverted << "\n"
              << "[+] Retina Faces Found : " << facesFound << " / " << dbInserted << "\n"
              << "[+] YOLO Faces Found   : " << yoloFacesFound << " / " << yoloDbInserted << "\n"
              << "========================================\n";
    return 0;
}