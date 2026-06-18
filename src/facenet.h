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

    // Extracts an L2-normalized embedding from a face crop.
    // Dimension is auto-detected from model output (typically 512-D).
    // The face crop should be a BGR image (any size — will be resized internally).
    // Returns true on success, false if model is not loaded or input is empty.
    bool getEmbedding(const cv::Mat &faceCrop, std::vector<float> &embedding);

    // Returns the embedding dimension (auto-detected on first inference)
    int getEmbeddingDim() const { return embeddingDim; }
};

#endif // FACENET_H
