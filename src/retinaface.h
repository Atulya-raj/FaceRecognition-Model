#ifndef RETINAFACE_H
#define RETINAFACE_H

#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <string>
#include <vector>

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
    RetinaFace(const std::string &modelPath, float confThresh = 0.7f, float nmsThresh = 0.4f);

    bool detect(const cv::Mat &image, FaceObject &bestFace);

    bool detectAll(const cv::Mat &image, std::vector<FaceObject> &faces);
};

#endif