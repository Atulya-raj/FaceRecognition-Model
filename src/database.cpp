#include "database.h"
#include <iostream>

// Constructor
Database::Database(const std::string &db_path) : db_path_(db_path) {}

// Destructor
Database::~Database()
{
    close();
}

// Opens the database connection
bool Database::open()
{
    if (sqlite3_open(db_path_.c_str(), &db_) != SQLITE_OK)
    {
        std::cerr << "[-] SQLite Error: Cannot open database: " << sqlite3_errmsg(db_) << std::endl;
        return false;
    }
    std::cout << "[+] Database connection opened successfully." << std::endl;
    return true;
}

// Closes the database connection
void Database::close()
{
    if (db_)
    {
        sqlite3_close(db_);
        db_ = nullptr;
        std::cout << "[+] Database connection closed." << std::endl;
    }
}

// Private helper to execute raw SQL statements
bool Database::execSQL(const std::string &sql)
{
    char *zErrMsg = nullptr;
    if (sqlite3_exec(db_, sql.c_str(), nullptr, nullptr, &zErrMsg) != SQLITE_OK)
    {
        std::cerr << "[-] SQLite Error: " << zErrMsg << std::endl;
        sqlite3_free(zErrMsg);
        return false;
    }
    return true;
}

// Creates the required images table
bool Database::createTable()
{
    // Keeping your original structure
    std::string sql = "CREATE TABLE IF NOT EXISTS images ("
                      "id TEXT PRIMARY KEY, "
                      "path TEXT NOT NULL, "
                      "embeddings BLOB, "
                      "bounding_box TEXT, "
                      "probability REAL"
                      ");";
    return execSQL(sql);
}

// Inserts or Updates an image record
bool Database::insertImage(const ImageRecord &record)
{
    sqlite3_stmt *stmt;
    // We use INSERT OR REPLACE so we can update AI data later without errors
    std::string sql = "INSERT OR REPLACE INTO images (id, path, bounding_box, probability) VALUES (?, ?, ?, ?);";

    if (sqlite3_prepare_v2(db_, sql.c_str(), -1, &stmt, nullptr) != SQLITE_OK)
    {
        std::cerr << "[-] SQLite Error: Failed to prepare statement: " << sqlite3_errmsg(db_) << std::endl;
        return false;
    }

    // Bind data to placeholders (?)
    sqlite3_bind_text(stmt, 1, record.id.c_str(), -1, SQLITE_STATIC);
    sqlite3_bind_text(stmt, 2, record.image_path.c_str(), -1, SQLITE_STATIC);

    // If bounding_box is empty, we save it as NULL
    if (record.bounding_box.empty())
    {
        sqlite3_bind_null(stmt, 3);
    }
    else
    {
        sqlite3_bind_text(stmt, 3, record.bounding_box.c_str(), -1, SQLITE_STATIC);
    }

    sqlite3_bind_double(stmt, 4, record.probability);

    // Execute
    if (sqlite3_step(stmt) != SQLITE_DONE)
    {
        std::cerr << "[-] SQLite Error: Failed to insert data: " << sqlite3_errmsg(db_) << std::endl;
        sqlite3_finalize(stmt);
        return false;
    }

    sqlite3_finalize(stmt);
    return true;
}

// Inserts an image record WITH embedding data as a BLOB
bool Database::insertImageWithEmbedding(const ImageRecord &record)
{
    sqlite3_stmt *stmt;
    std::string sql = "INSERT OR REPLACE INTO images (id, path, embeddings, bounding_box, probability) VALUES (?, ?, ?, ?, ?);";

    if (sqlite3_prepare_v2(db_, sql.c_str(), -1, &stmt, nullptr) != SQLITE_OK)
    {
        std::cerr << "[-] SQLite Error: Failed to prepare statement: " << sqlite3_errmsg(db_) << std::endl;
        return false;
    }

    // Bind id
    sqlite3_bind_text(stmt, 1, record.id.c_str(), -1, SQLITE_STATIC);
    // Bind path
    sqlite3_bind_text(stmt, 2, record.image_path.c_str(), -1, SQLITE_STATIC);

    // Bind embeddings as BLOB (raw float array)
    if (record.embeddings.empty())
    {
        sqlite3_bind_null(stmt, 3);
    }
    else
    {
        sqlite3_bind_blob(stmt, 3, record.embeddings.data(),
                          static_cast<int>(record.embeddings.size() * sizeof(float)),
                          SQLITE_STATIC);
    }

    // Bind bounding_box
    if (record.bounding_box.empty())
    {
        sqlite3_bind_null(stmt, 4);
    }
    else
    {
        sqlite3_bind_text(stmt, 4, record.bounding_box.c_str(), -1, SQLITE_STATIC);
    }

    // Bind probability
    sqlite3_bind_double(stmt, 5, record.probability);

    // Execute
    if (sqlite3_step(stmt) != SQLITE_DONE)
    {
        std::cerr << "[-] SQLite Error: Failed to insert data: " << sqlite3_errmsg(db_) << std::endl;
        sqlite3_finalize(stmt);
        return false;
    }

    sqlite3_finalize(stmt);
    return true;
}