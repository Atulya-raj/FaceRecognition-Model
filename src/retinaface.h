#ifndef RETINAFACE_H
#define RETINAFACE_H

#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <string>
#include <vector>

// Structure to hold our final detected face
struct FaceObject
{
    cv::Rect box;
    float confidence;
};

class RetinaFace
{
private:
    cv::dnn::Net net;
    float confThreshold;
    float nmsThreshold;
    int inputWidth;
    int inputHeight;

public:
    RetinaFace(const std::string &modelPath, float confThresh = 0.5f, float nmsThresh = 0.4f);

    // Returns the best face found in the image
    bool detect(const cv::Mat &image, FaceObject &bestFace);
};

#endif