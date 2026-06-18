#ifndef ARCFACE_H
#define ARCFACE_H

#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <string>
#include <vector>

class ArcFace
{
private:
    cv::dnn::Net net;
    int inputWidth;
    int inputHeight;
    int embeddingDim;

public:
    ArcFace(const std::string &modelPath);

    // Extracts a 512-D L2-normalized embedding from a face crop.
    // The face crop should be a BGR image (any size — will be resized internally).
    // Returns true on success, false if model is not loaded or input is empty.
    bool getEmbedding(const cv::Mat &faceCrop, std::vector<float> &embedding);

    // Returns the embedding dimension (512 for standard ArcFace)
    int getEmbeddingDim() const { return embeddingDim; }
};

#endif // ARCFACE_H
