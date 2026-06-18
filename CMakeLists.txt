cmake_minimum_required(VERSION 3.20)
project(FaceRecognition)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# SQLite (compiled directly from source)
add_library(sqlite3 STATIC
    sqlite/sqlite3.c
)
target_include_directories(sqlite3 PUBLIC sqlite)

# Find OpenCV installed via vcpkg
find_package(OpenCV REQUIRED)

# Main executable
add_executable(face_pipeline
    src/main.cpp
    src/database.cpp
    src/retinaface.cpp
    src/ml_fallback.cpp
    src/yoloface.cpp
    src/arcface.cpp
    src/facenet.cpp
    src/face_preprocess.cpp
)

# Include directories
target_include_directories(face_pipeline PRIVATE sqlite src)
target_include_directories(face_pipeline PRIVATE ${OpenCV_INCLUDE_DIRS})

# Link libraries (SQLite + OpenCV)
target_link_libraries(face_pipeline PRIVATE sqlite3 ${OpenCV_LIBS})