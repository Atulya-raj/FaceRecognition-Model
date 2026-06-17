#pragma once
#include <string>
#include <vector>
#include "sqlite3.h"

struct ImageRecord
{
    std::string id;
    std::string image_path;
    // New fields added
    std::string bounding_box;
    double probability = 0.0;
};

class Database
{
public:
    Database(const std::string &db_path);
    ~Database();

    bool open();
    bool createTable();
    bool insertImage(const ImageRecord &record);
    void close();

private:
    std::string db_path_;
    sqlite3 *db_ = nullptr;
    bool execSQL(const std::string &sql);
};