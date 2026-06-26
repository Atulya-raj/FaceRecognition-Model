#include "database.h"
#include <iostream>

using namespace std;

Database::Database(const string &db_path) : db_path_(db_path) {}

Database::~Database()
{
    close();
}

bool Database::open()
{
    if (sqlite3_open(db_path_.c_str(), &db_) != SQLITE_OK)
    {
        cerr << " SQLite Error: Cannot open database: " << sqlite3_errmsg(db_) << endl;
        return false;
    }
    cout << "Database connection opened successfully." << endl;
    return true;
}

void Database::close()
{
    if (db_) //checks
    {
        sqlite3_close(db_);
        db_ = nullptr;
        cout << "Database connection closed." << endl;
    }
}

bool Database::execSQL(const string &sql)
{
    char *zErrMsg = nullptr;
    if (sqlite3_exec(db_, sql.c_str(), nullptr, nullptr, &zErrMsg) != SQLITE_OK)
    {
        cerr << "SQLite Error: " << zErrMsg << endl;
        sqlite3_free(zErrMsg);
        return false;
    }
    return true;
}

bool Database::createTable()
{
    string sql = "CREATE TABLE IF NOT EXISTS images ("
                      "id TEXT PRIMARY KEY, "
                      "path TEXT NOT NULL, "
                      "source_image TEXT, "
                      "face_index INTEGER DEFAULT 0, "
                      "embeddings BLOB, "
                      "bounding_box TEXT, "
                      "probability REAL, "
                      "cluster_id INTEGER DEFAULT -1"
                      ");";
    return execSQL(sql);
}

bool Database::insertImage(const ImageRecord &record)
{
    sqlite3_stmt *stmt;
    string sql = "INSERT OR REPLACE INTO images (id, path, source_image, face_index, bounding_box, probability, cluster_id) "
                      "VALUES (?, ?, ?, ?, ?, ?, ?);";

    if (sqlite3_prepare_v2(db_, sql.c_str(), -1, &stmt, nullptr) != SQLITE_OK)
    {
        cerr << "SQLite Error: Failed to prepare statement: " << sqlite3_errmsg(db_) << endl;
        return false;
    }

    sqlite3_bind_text(stmt, 1, record.id.c_str(), -1, SQLITE_STATIC);
    sqlite3_bind_text(stmt, 2, record.image_path.c_str(), -1, SQLITE_STATIC);

    if (record.source_image.empty())
        sqlite3_bind_null(stmt, 3);
    else
        sqlite3_bind_text(stmt, 3, record.source_image.c_str(), -1, SQLITE_STATIC);

    sqlite3_bind_int(stmt, 4, record.face_index);

    if (record.bounding_box.empty())
        sqlite3_bind_null(stmt, 5);
    else
        sqlite3_bind_text(stmt, 5, record.bounding_box.c_str(), -1, SQLITE_STATIC);

    sqlite3_bind_double(stmt, 6, record.probability);
    sqlite3_bind_int(stmt, 7, record.cluster_id);

    if (sqlite3_step(stmt) != SQLITE_DONE)
    {
        cerr << "SQLite Error: Failed to insert data: " << sqlite3_errmsg(db_) << endl;
        sqlite3_finalize(stmt);
        return false;
    }

    sqlite3_finalize(stmt);
    return true;
}

bool Database::insertImageWithEmbedding(const ImageRecord &record)
{
    sqlite3_stmt *stmt;
    string sql = "INSERT OR REPLACE INTO images (id, path, source_image, face_index, embeddings, bounding_box, probability, cluster_id) "
                      "VALUES (?, ?, ?, ?, ?, ?, ?, ?);";

    if (sqlite3_prepare_v2(db_, sql.c_str(), -1, &stmt, nullptr) != SQLITE_OK)
    {
        cerr << "SQLite Error: Failed to prepare statement: " << sqlite3_errmsg(db_) << endl;
        return false;
    }

    sqlite3_bind_text(stmt, 1, record.id.c_str(), -1, SQLITE_STATIC);
    sqlite3_bind_text(stmt, 2, record.image_path.c_str(), -1, SQLITE_STATIC);

    if (record.source_image.empty())
        sqlite3_bind_null(stmt, 3);
    else
        sqlite3_bind_text(stmt, 3, record.source_image.c_str(), -1, SQLITE_STATIC);

    sqlite3_bind_int(stmt, 4, record.face_index);

    if (record.embeddings.empty())
        sqlite3_bind_null(stmt, 5);
    else
        sqlite3_bind_blob(stmt, 5, record.embeddings.data(),
                          static_cast<int>(record.embeddings.size() * sizeof(float)),
                          SQLITE_STATIC);

    if (record.bounding_box.empty())
        sqlite3_bind_null(stmt, 6);
    else
        sqlite3_bind_text(stmt, 6, record.bounding_box.c_str(), -1, SQLITE_STATIC);

    sqlite3_bind_double(stmt, 7, record.probability);
    sqlite3_bind_int(stmt, 8, record.cluster_id);

    if (sqlite3_step(stmt) != SQLITE_DONE)
    {
        cerr << "SQLite Error: Failed to insert data: " << sqlite3_errmsg(db_) << endl;
        sqlite3_finalize(stmt);
        return false;
    }

    sqlite3_finalize(stmt);
    return true;
}

bool Database::getAllRecordsWithEmbeddings(vector<ImageRecord> &records)
{
    records.clear();
    string sql = "SELECT id, path, source_image, face_index, embeddings, bounding_box, probability, cluster_id "
                      "FROM images WHERE embeddings IS NOT NULL;";

    sqlite3_stmt *stmt;
    if (sqlite3_prepare_v2(db_, sql.c_str(), -1, &stmt, nullptr) != SQLITE_OK)
    {
        cerr << "SQLite Error: Failed to prepare select: " << sqlite3_errmsg(db_) << endl;
        return false;
    }

    while (sqlite3_step(stmt) == SQLITE_ROW)
    {
        ImageRecord rec;
        rec.id = reinterpret_cast<const char *>(sqlite3_column_text(stmt, 0));

        const char *pathText = reinterpret_cast<const char *>(sqlite3_column_text(stmt, 1));
        rec.image_path = pathText ? pathText : "";

        const char *srcText = reinterpret_cast<const char *>(sqlite3_column_text(stmt, 2));
        rec.source_image = srcText ? srcText : "";

        rec.face_index = sqlite3_column_int(stmt, 3);


        const void *blobData = sqlite3_column_blob(stmt, 4);
        int blobSize = sqlite3_column_bytes(stmt, 4);
        if (blobData && blobSize > 0)
        {
            int numFloats = blobSize / static_cast<int>(sizeof(float));
            rec.embeddings.resize(numFloats);
            memcpy(rec.embeddings.data(), blobData, blobSize);
        }

        const char *bboxText = reinterpret_cast<const char *>(sqlite3_column_text(stmt, 5));
        rec.bounding_box = bboxText ? bboxText : "";

        rec.probability = sqlite3_column_double(stmt, 6);
        rec.cluster_id = sqlite3_column_int(stmt, 7);

        records.push_back(rec);
    }

    sqlite3_finalize(stmt);
    return true;
}

bool Database::updateClusterId(const string &id, int clusterId)
{
    sqlite3_stmt *stmt;
    string sql = "UPDATE images SET cluster_id = ? WHERE id = ?;";

    if (sqlite3_prepare_v2(db_, sql.c_str(), -1, &stmt, nullptr) != SQLITE_OK)
    {
        cerr << "SQLite Error: Failed to prepare update: " << sqlite3_errmsg(db_) << endl;
        return false;
    }

    sqlite3_bind_int(stmt, 1, clusterId); //replaces ?
    sqlite3_bind_text(stmt, 2, id.c_str(), -1, SQLITE_STATIC);

    if (sqlite3_step(stmt) != SQLITE_DONE)
    {
        cerr << "SQLite Error: Failed to update cluster_id: " << sqlite3_errmsg(db_) << endl;
        sqlite3_finalize(stmt);
        return false;
    }

    sqlite3_finalize(stmt);
    return true;
}

FacesDatabase::FacesDatabase(const string &db_path) : db_path_(db_path) {}

FacesDatabase::~FacesDatabase()
{
    close();
}

bool FacesDatabase::open()
{
    if (sqlite3_open(db_path_.c_str(), &db_) != SQLITE_OK)
    {
        cerr << "SQLite Error: Cannot open database: " << sqlite3_errmsg(db_) << endl;
        return false;
    }
    cout << "Faces Database connection opened successfully." << endl;
    return true;
}

void FacesDatabase::close()
{
    if (db_)
    {
        sqlite3_close(db_);
        db_ = nullptr;
        cout << "Faces Database connection closed." << endl;
    }
}

bool FacesDatabase::execSQL(const string &sql)
{
    char *zErrMsg = nullptr;
    if (sqlite3_exec(db_, sql.c_str(), nullptr, nullptr, &zErrMsg) != SQLITE_OK)
    {
        cerr << "SQLite Error: " << zErrMsg << endl;
        sqlite3_free(zErrMsg);
        return false;
    }
    return true;
}
//face.db
bool FacesDatabase::createTable()
{
    string sql = "CREATE TABLE IF NOT EXISTS clusters ("
                      "cluster_id INTEGER PRIMARY KEY, "
                      "face_paths TEXT, "
                      "best_face_path TEXT, "
                      "source_paths TEXT"
                      ");";
    return execSQL(sql);
}

bool FacesDatabase::insertCluster(const ClusterRecord &record)
{
    sqlite3_stmt *stmt;
    string sql = "INSERT OR REPLACE INTO clusters (cluster_id, face_paths, best_face_path, source_paths) "
                      "VALUES (?, ?, ?, ?);";

    if (sqlite3_prepare_v2(db_, sql.c_str(), -1, &stmt, nullptr) != SQLITE_OK)
    {
        cerr << "SQLite Error: Failed to prepare statement: " << sqlite3_errmsg(db_) << endl;
        return false;
    }

    sqlite3_bind_int(stmt, 1, record.cluster_id);
    sqlite3_bind_text(stmt, 2, record.face_paths.c_str(), -1, SQLITE_STATIC);
    sqlite3_bind_text(stmt, 3, record.best_face_path.c_str(), -1, SQLITE_STATIC);
    sqlite3_bind_text(stmt, 4, record.source_paths.c_str(), -1, SQLITE_STATIC);

    if (sqlite3_step(stmt) != SQLITE_DONE)
    {
        cerr << "SQLite Error: Failed to insert data: " << sqlite3_errmsg(db_) << endl;
        sqlite3_finalize(stmt);
        return false;
    }

    sqlite3_finalize(stmt);
    return true;
}