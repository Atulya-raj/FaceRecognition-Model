#include "facenet.h"
#include <iostream>
#include <cmath>

FaceNet::FaceNet(const std::string &modelPath)
    : inputWidth(160), inputHeight(160), embeddingDim(512)
{
    try
    {
        net = cv::dnn::readNetFromONNX(modelPath);
        net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
        net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
        std::cout << "[+] FaceNet model loaded successfully.\n";
    }
    catch (const cv::Exception &e)
    {
        std::cerr << "[-] Failed to load FaceNet ONNX: " << e.what() << std::endl;
    }
}

bool FaceNet::getEmbedding(const cv::Mat &faceCrop, std::vector<float> &embedding)
{
    if (net.empty() || faceCrop.empty())
        return false;

    // FaceNet preprocessing:
    //   Resize to 160x160
    //   Normalize: pixel / 255.0  →  range [0, 1]
    //   Channel swap BGR→RGB (swapRB = true)
    cv::Mat blob = cv::dnn::blobFromImage(
        faceCrop,
        1.0 / 128.0,                        // scale factor
        cv::Size(inputWidth, inputHeight),   // target size
        cv::Scalar(127.5, 127.5, 127.5),     // mean subtraction
        true,                                // swapRB (BGR→RGB)
        false                                // no crop
    );

    net.setInput(blob);
    cv::Mat output = net.forward();

    // Auto-detect embedding dimension from model output
    // FaceNet output shape: [1, 512] or [1, 128]
    embeddingDim = output.cols;
    embedding.resize(embeddingDim);

    const float *data = output.ptr<float>(0);

    // L2 normalization
    float norm = 0.0f;
    for (int i = 0; i < embeddingDim; ++i)
        norm += data[i] * data[i];
    norm = std::sqrt(norm);

    if (norm < 1e-10f)
        norm = 1e-10f; // avoid division by zero

    for (int i = 0; i < embeddingDim; ++i)
        embedding[i] = data[i] / norm;

    return true;
}
