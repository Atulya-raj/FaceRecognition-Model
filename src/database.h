#pragma once
#include <string>
#include <vector>
#include "sqlite3.h"

struct ImageRecord
{
    std::string id;
    std::string image_path;      // path to the face crop in the faces/ folder
    std::string source_image;    // original image filename
    int face_index = 0;          // which face in that image (0-based)
    std::string bounding_box;
    double probability = 0.0;
    std::vector<float> embeddings; // Face embedding vector (stored as BLOB)
    int cluster_id = -1;         // cluster assignment (-1 = unclustered)
};

class Database
{
public:
    Database(const std::string &db_path);
    ~Database();

    bool open();
    bool createTable();
    bool insertImage(const ImageRecord &record);
    bool insertImageWithEmbedding(const ImageRecord &record);

    bool getAllRecordsWithEmbeddings(std::vector<ImageRecord> &records);

    bool updateClusterId(const std::string &id, int clusterId);

    void close();

private:
    std::string db_path_;
    sqlite3 *db_ = nullptr;
    bool execSQL(const std::string &sql);
};

struct ClusterRecord
{
    int cluster_id;
    std::string face_paths;      // comma-separated
    std::string best_face_path;
    std::string source_paths;    // comma-separated
};

class FacesDatabase
{
public:
    FacesDatabase(const std::string &db_path);
    ~FacesDatabase();

    bool open();
    bool createTable();
    bool insertCluster(const ClusterRecord &record);
    void close();

private:
    std::string db_path_;
    sqlite3 *db_ = nullptr;
    bool execSQL(const std::string &sql);
};