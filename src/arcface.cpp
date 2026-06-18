#include "arcface.h"
#include <iostream>
#include <cmath>
#include <numeric>

ArcFace::ArcFace(const std::string &modelPath)
    : inputWidth(112), inputHeight(112), embeddingDim(512)
{
    try
    {
        net = cv::dnn::readNetFromONNX(modelPath);
        net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
        net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
        std::cout << "[+] ArcFace model loaded successfully.\n";
    }
    catch (const cv::Exception &e)
    {
        std::cerr << "[-] Failed to load ArcFace ONNX: " << e.what() << std::endl;
    }
}

bool ArcFace::getEmbedding(const cv::Mat &faceCrop, std::vector<float> &embedding)
{
    if (net.empty() || faceCrop.empty())
        return false;

    // ArcFace preprocessing:
    //   Resize to 112x112
    //   Normalize: (pixel - 127.5) / 127.5  →  range [-1, 1]
    //   Channel swap BGR→RGB (swapRB = true)
    cv::Mat blob = cv::dnn::blobFromImage(
        faceCrop,
        1.0 / 127.5,                        // scale factor
        cv::Size(inputWidth, inputHeight),   // target size
        cv::Scalar(127.5, 127.5, 127.5),     // mean subtraction
        true,                                // swapRB (BGR→RGB)
        false                                // no crop
    );

    net.setInput(blob);
    cv::Mat output = net.forward();

    // Output shape: [1, 512]
    embeddingDim = output.cols;
    embedding.resize(embeddingDim);

    const float *data = output.ptr<float>(0);

    // L2 normalization: divide each element by the vector's L2 norm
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
