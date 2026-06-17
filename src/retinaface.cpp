#include "retinaface.h"
#include <iostream>
#include <cmath>
#include <algorithm>

RetinaFace::RetinaFace(const std::string &modelPath, float confThresh, float nmsThresh)
    : confThreshold(confThresh), nmsThreshold(nmsThresh), inputWidth(640), inputHeight(640)
{
    try
    {
        net = cv::dnn::readNetFromONNX(modelPath);
        net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
        net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
    }
    catch (const cv::Exception &e)
    {
        std::cerr << "[-] Failed to load RetinaFace ONNX: " << e.what() << std::endl;
    }
}

bool RetinaFace::detect(const cv::Mat &image, FaceObject &bestFace)
{
    if (net.empty() || image.empty())
        return false;

    cv::Mat blob = cv::dnn::blobFromImage(image, 1.0, cv::Size(inputWidth, inputHeight),
                                          cv::Scalar(104.0, 117.0, 123.0), true, false);
    net.setInput(blob);

    std::vector<cv::Mat> outputs;
    net.forward(outputs, net.getUnconnectedOutLayersNames());

    std::vector<int> classIds;
    std::vector<float> confidences;
    std::vector<cv::Rect> boxes;

    float x_factor = static_cast<float>(image.cols) / inputWidth;
    float y_factor = static_cast<float>(image.rows) / inputHeight;

    for (const auto &output : outputs)
    {
        float *data = (float *)output.data;
        int dimensions = output.size[output.dims - 1];
        int rows = output.size[output.dims - 2];

        for (int i = 0; i < rows; ++i)
        {
            float rawLogit = data[4];
            float confidence = 1.0f / (1.0f + std::exp(-rawLogit)); // Sigmoid

            if (confidence >= confThreshold)
            {
                float cx = data[0];
                float cy = data[1];
                float w = data[2];
                float h = data[3];

                int left = static_cast<int>((cx - 0.5 * w) * x_factor);
                int top = static_cast<int>((cy - 0.5 * h) * y_factor);
                int right = static_cast<int>((cx + 0.5 * w) * x_factor);
                int bottom = static_cast<int>((cy + 0.5 * h) * y_factor);

                // --- CRITICAL FIX: Clamp all edges to image boundaries ---
                // RetinaFace can predict coordinates that bleed outside the canvas
                // (negative values or beyond image dimensions). Clamp strictly.
                left = std::max(0, std::min(left, image.cols - 1));
                top = std::max(0, std::min(top, image.rows - 1));
                right = std::max(0, std::min(right, image.cols));
                bottom = std::max(0, std::min(bottom, image.rows));

                int width = right - left;
                int height = bottom - top;

                // Only push valid (non-degenerate) boxes
                if (width > 0 && height > 0)
                {
                    boxes.push_back(cv::Rect(left, top, width, height));
                    confidences.push_back(confidence);
                    classIds.push_back(0);
                }
            }
            data += dimensions;
        }
    }

    std::vector<int> indices;
    cv::dnn::NMSBoxes(boxes, confidences, confThreshold, nmsThreshold, indices);

    if (indices.empty())
        return false;

    int bestIdx = indices[0];
    for (int idx : indices)
    {
        if (confidences[idx] > confidences[bestIdx])
        {
            bestIdx = idx;
        }
    }

    bestFace.box = boxes[bestIdx];
    bestFace.confidence = confidences[bestIdx];

    return true;
}