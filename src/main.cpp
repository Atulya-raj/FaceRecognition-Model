#include <iostream>
#include <vector>
#include <string>
#include <filesystem>
#include <random>
#include <unordered_map>
#include <algorithm>
#include <thread>
#include <queue>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <opencv2/opencv.hpp>
#include "database.h"
#include "retinaface.h"
#include "ml_fallback.h"
#include "facenet.h"
#include "face_preprocess.h"
#include "clustering.h"

using namespace std;

namespace fs = filesystem;

template <typename T> //generic
class ThreadSafeQueue {
private:
    queue<T> queue_;
    mutex mutex_;
    condition_variable cond_;
    bool finished_ = false;

public:
    void push(T item) {
        unique_lock<mutex> lock(mutex_);
        queue_.push(move(item));
        cond_.notify_one();
    }

    bool pop(T& item) {
        unique_lock<mutex> lock(mutex_);
        cond_.wait(lock, [this]() { return !queue_.empty() || finished_; });
        if (queue_.empty()) return false;
        item = move(queue_.front());
        queue_.pop();
        return true;
    }

    void finish() {
        unique_lock<mutex> lock(mutex_);
        finished_ = true;
        cond_.notify_all();
    }
};

string generateID()
{
    static random_device rd;
    static mt19937 gen(rd());
    static uniform_int_distribution<> dis(0, 15);
    static const char *v = "0123456789abcdef";
    string res;
    for (int i = 0; i < 16; i++)
        res += v[dis(gen)];
    return res;
}

cv::Mat cropFaceWithPadding(const cv::Mat &image, const cv::Rect &box, float padRatio = 0.1f)
{
    int padW = static_cast<int>(box.width * padRatio);
    int padH = static_cast<int>(box.height * padRatio);

    int x1 = max(0, box.x - padW);
    int y1 = max(0, box.y - padH);
    int x2 = min(image.cols, box.x + box.width + padW);
    int y2 = min(image.rows, box.y + box.height + padH);

    return image(cv::Rect(x1, y1, x2 - x1, y2 - y1)).clone();
}

struct InputTask {
    string filepath;
    string filename;
    cv::Mat image;
    bool isJfif;
};

struct ProcessedFace {
    string faceCropFilename;
    string faceCropPath;
    cv::Mat faceCropImage;
    FaceObject faceData;
    int faceIndex;
    vector<float> embedding;
    bool hasEmbedding;
};

struct WriteTask {
    string originalFilename;
    string orientedFilename;
    string orientedPath;
    cv::Mat orientedImage;
    bool wasRotated;
    vector<ProcessedFace> faces;
};

atomic<int> mlFixed{0};
atomic<int> jfifConverted{0};
atomic<int> totalFacesFound{0};
atomic<int> retinaDbInserted{0};
atomic<int> facenetEmbedded{0};
atomic<int> facenetDbInserted{0};

int main()
{
    // cleanup old DBs
    string retinaDbPath = "retina_faces.db";
    if (fs::exists(retinaDbPath)) fs::remove(retinaDbPath);

    string facenetDbPath = "facenet_faces.db";
    if (fs::exists(facenetDbPath)) fs::remove(facenetDbPath);

    string facesDbPath = "faces.db";
    if (fs::exists(facesDbPath)) fs::remove(facesDbPath);

    cout << "INITIALIZING PIPELINE\n";

    string imagesFolder = "images";
    string orientedFolder = "orientedimages";
    string facesFolder = "faces";
    string clustersFolder = "Clusters";

    if (fs::exists(orientedFolder)) fs::remove_all(orientedFolder);
    fs::create_directories(orientedFolder);

    if (fs::exists(facesFolder)) fs::remove_all(facesFolder);
    fs::create_directories(facesFolder);

    if (fs::exists(clustersFolder)) fs::remove_all(clustersFolder);
    fs::create_directories(clustersFolder);

    ThreadSafeQueue<InputTask> computeQueue;
    ThreadSafeQueue<WriteTask> writeQueue;

    // Reader thread ~ load krne ka kaam
    thread readerThread([&]() {
        cout << "READER Thread Started\n";
        for (const auto &entry : fs::directory_iterator(imagesFolder))
        {
            if (!entry.is_regular_file()) continue;

            string ext = entry.path().extension().string();
            for (auto &c : ext) c = tolower(c);
            if (ext != ".jpg" && ext != ".jpeg" && ext != ".jfif" && ext != ".png") continue;

            string srcPath = entry.path().string();
            string filename = entry.path().filename().string();
            bool isJfif = (ext == ".jfif");

            cv::Mat currentImage = cv::imread(srcPath, cv::IMREAD_COLOR); //loading image in memory using opencv
            if (currentImage.empty()) continue;

            InputTask task;
            task.filepath = srcPath;
            task.filename = filename;
            task.image = currentImage;
            task.isJfif = isJfif;
            
            computeQueue.push(task);
        }
        computeQueue.finish();
        cout << "Finished reading all images\n";
    });

    // Compute thread ~ does all the comptations
    thread computeThread([&]() {
        cout << "COMPUTE Thread Started\n";
        
        RetinaFace faceDetector("models/retinaface.onnx");
        FaceNet facenetModel("models/facenet.onnx");

        PreprocessConfig ppConfig;
        ppConfig.claheClipLimit = 2.0;
        ppConfig.blurThreshold = 50.0;

        InputTask task;
        while (computeQueue.pop(task))
        {
            WriteTask result;
            result.originalFilename = task.filename;
            
            string dstFilename = task.filename;
            if (task.isJfif)
            {
                dstFilename = fs::path(task.filepath).stem().string() + ".jpg";
                jfifConverted++;
            }
            result.orientedFilename = dstFilename;
            result.orientedPath = orientedFolder + "/" + dstFilename;

            // orientation fix
            bool wasRotated = correctWithML(task.image, "models/deploy.prototxt", "models/res10_300x300_ssd_iter_140000.caffemodel");
            result.wasRotated = wasRotated;
            if (wasRotated) mlFixed++;
            result.orientedImage = task.image;

            // detect faces
            vector<FaceObject> faces;
            if (faceDetector.detectAll(task.image, faces))
            {
                string stem = fs::path(dstFilename).stem().string();
                totalFacesFound += faces.size();

                for (int fi = 0; fi < static_cast<int>(faces.size()); ++fi)
                {
                    const FaceObject &face = faces[fi];
                    
                    ProcessedFace pFace;
                    pFace.faceData = face;
                    pFace.faceIndex = fi;
                    pFace.faceCropFilename = stem + "_face" + to_string(fi) + ".jpg";
                    pFace.faceCropPath = facesFolder + "/" + pFace.faceCropFilename;
                    
                    pFace.faceCropImage = cropFaceWithPadding(task.image, face.box, 0.1f);

                    // get embedding
                    pFace.hasEmbedding = false;
                    if (!pFace.faceCropImage.empty() && face.confidence >= 0.6f)
                    {
                        cv::Mat preprocessed = preprocessFace(pFace.faceCropImage, ppConfig);
                        if (facenetModel.getEmbedding(preprocessed, pFace.embedding))
                        {
                            pFace.hasEmbedding = true;
                            facenetEmbedded++;
                        }
                    }
                    result.faces.push_back(pFace);
                }
            }
            writeQueue.push(result);
        }
        writeQueue.finish();
        cout << "COMPUTE Finished processing all images\n";
    });

    // Writer thread - saves images + DB inserts
    thread writerThread([&]() {
        cout << "Writer Thread Started\n";
        
        Database retinaDb(retinaDbPath);
        if (!retinaDb.open()) return;
        retinaDb.createTable();

        Database facenetDb(facenetDbPath);
        if (!facenetDb.open()) return;
        facenetDb.createTable();

        WriteTask task;
        while (writeQueue.pop(task))
        {
            cout << " Writing " << task.orientedFilename << "\n";
            cv::imwrite(task.orientedPath, task.orientedImage);

            for (const auto& pFace : task.faces)
            {
                if (!pFace.faceCropImage.empty()) {
                    cv::imwrite(pFace.faceCropPath, pFace.faceCropImage);
                }

                string bboxString = "[" + to_string(pFace.faceData.box.x) + ", " + 
                                         to_string(pFace.faceData.box.y) + ", " +
                                         to_string(pFace.faceData.box.width) + ", " + 
                                         to_string(pFace.faceData.box.height) + "]";

                ImageRecord record;
                record.id = generateID();
                record.image_path = pFace.faceCropPath;
                record.source_image = task.orientedFilename;
                record.face_index = pFace.faceIndex;
                record.bounding_box = bboxString;
                record.probability = pFace.faceData.confidence;
                
                if (retinaDb.insertImage(record)) retinaDbInserted++;

                if (pFace.hasEmbedding)
                {
                    record.embeddings = pFace.embedding;
                    if (facenetDb.insertImageWithEmbedding(record)) facenetDbInserted++;
                }
            }
        }
        cout << "Finished writing all data\n";
    });

    // wait for all threads
    readerThread.join();
    computeThread.join();
    writerThread.join();

    // Clustering
    cout << "\nClustering...\n";

    Database facenetDbFinal(facenetDbPath);
    if (!facenetDbFinal.open()) return 1;

    vector<ImageRecord> embeddedRecords;
    if (facenetDbFinal.getAllRecordsWithEmbeddings(embeddedRecords) && !embeddedRecords.empty())
    {
        vector<vector<float>> embeddings;
        for (const auto &rec : embeddedRecords) embeddings.push_back(rec.embeddings);

        ClusterResult clusterResult = chineseWhisperClustering(embeddings, 0.6f, 100);

        unordered_map<int, int> clusterSizes;
        for (int label : clusterResult.labels) clusterSizes[label]++;

        unordered_map<int, int> clusterRemap;
        int realClusterCount = 0;

        vector<int> uniqueLabels;
        for (const auto &[label, count] : clusterSizes) uniqueLabels.push_back(label);
        sort(uniqueLabels.begin(), uniqueLabels.end());

        for (int label : uniqueLabels)
        {
            if (clusterSizes[label] > 1) clusterRemap[label] = ++realClusterCount;
        }

        string noiseFolder = clustersFolder + "/Noise";
        fs::create_directories(noiseFolder);

        unordered_map<int, double> bestConfidence;
        unordered_map<int, string> bestFacePath;
        unordered_map<int, vector<string>> clusterFacePaths;
        unordered_map<int, vector<string>> clusterSourcePaths;

        for (int i = 0; i < static_cast<int>(embeddedRecords.size()); ++i)
        {
            int label = clusterResult.labels[i];
            const ImageRecord &rec = embeddedRecords[i];

            if (clusterRemap.find(label) != clusterRemap.end())
            {
                int clusterIdx = clusterRemap[label];
                string clusterDir = clustersFolder + "/C" + to_string(clusterIdx);
                fs::create_directories(clusterDir);

                string faceFilename = fs::path(rec.image_path).filename().string();
                string destPath = clusterDir + "/" + faceFilename;
                if (fs::exists(rec.image_path))
                    fs::copy_file(rec.image_path, destPath, fs::copy_options::overwrite_existing);

                clusterFacePaths[clusterIdx].push_back(destPath);
                clusterSourcePaths[clusterIdx].push_back(rec.source_image);

                if (bestConfidence.find(clusterIdx) == bestConfidence.end() ||
                    rec.probability > bestConfidence[clusterIdx])
                {
                    bestConfidence[clusterIdx] = rec.probability;
                    bestFacePath[clusterIdx] = destPath;
                }

                facenetDbFinal.updateClusterId(rec.id, clusterIdx);
            }
            else
            {
                string faceFilename = fs::path(rec.image_path).filename().string();
                string destPath = noiseFolder + "/" + faceFilename;
                if (fs::exists(rec.image_path))
                    fs::copy_file(rec.image_path, destPath, fs::copy_options::overwrite_existing);

                facenetDbFinal.updateClusterId(rec.id, -1);
            }
        }

        FacesDatabase facesDb(facesDbPath);
        bool dbOpen = facesDb.open();
        if (dbOpen) facesDb.createTable();

        for (const auto &[clusterIdx, srcPath] : bestFacePath)
        {
            string clusterDir = clustersFolder + "/C" + to_string(clusterIdx);
            string bestPath = clusterDir + "/best.jpg";
            if (fs::exists(srcPath))
                fs::copy_file(srcPath, bestPath, fs::copy_options::overwrite_existing);

            if (dbOpen) {
                string facesStr, sourcesStr;
                const auto& faceList = clusterFacePaths[clusterIdx];
                const auto& sourceList = clusterSourcePaths[clusterIdx];
                
                for (size_t i = 0; i < faceList.size(); ++i) {
                    facesStr += faceList[i];
                    if (i < faceList.size() - 1) facesStr += ",";
                }
                for (size_t i = 0; i < sourceList.size(); ++i) {
                    sourcesStr += sourceList[i];
                    if (i < sourceList.size() - 1) sourcesStr += ",";
                }

                ClusterRecord rec;
                rec.cluster_id = clusterIdx;
                rec.face_paths = facesStr;
                rec.best_face_path = bestPath;
                rec.source_paths = sourcesStr;
                facesDb.insertCluster(rec);
            }
        }

        cout << realClusterCount << " identity clusters + Noise folder created.\n";
    }
    else
    {
        cout << "No embedded faces found for clustering.\n";
    }

    cout
              << "\nPipeline completed!\n"
              << "Rotations Fixed   : " << mlFixed << "\n"
              << "Total Faces Found  : " << totalFacesFound << " / " << retinaDbInserted << " DB records\n"
              << "FaceNet Embedded   : " << facenetEmbedded << " / " << facenetDbInserted << " DB records\n";
    return 0;
}

/*
cd build
cmake --build . --config Release
cd ..
.\build\Release\face_pipeline.exe
*/