#ifndef FACENET_H
#define FACENET_H

#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <string>
#include <vector>

class FaceNet
{
private:
    cv::dnn::Net net;
    int inputWidth;
    int inputHeight;
    int embeddingDim;

public:
    FaceNet(const std::string &modelPath);

    bool getEmbedding(const cv::Mat &faceCrop, std::vector<float> &embedding);

    int getEmbeddingDim() const { return embeddingDim; }
};

#endif // FACENET_H
