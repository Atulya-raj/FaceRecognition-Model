#ifndef YOLO_FACE_H
#define YOLO_FACE_H

#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <string>
#include <vector>

#include "retinaface.h" // Reuse the FaceObject structure

class YoloFace {
private:
    cv::dnn::Net net;
    float confThreshold;
    float nmsThreshold;
    int inputWidth;
    int inputHeight;
    std::vector<int> strides;

    void decodeOutputs(const std::vector<cv::Mat>& outs, std::vector<cv::Rect>& boxes, std::vector<float>& confidences);

public:
    YoloFace(const std::string& modelPath, float confThresh = 0.5f, float nmsThresh = 0.4f);
    
    // Returns true if a face is found, populating bestFace with the highest confidence detection
    bool detect(const cv::Mat& image, FaceObject& bestFace);
};

#endif // YOLO_FACE_H
