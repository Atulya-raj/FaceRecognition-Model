#include "yoloface.h"
#include <iostream>
#include <cmath>
#include <algorithm>

YoloFace::YoloFace(const std::string& modelPath, float confThresh, float nmsThresh)
    : confThreshold(confThresh), nmsThreshold(nmsThresh), inputWidth(640), inputHeight(640)
{
    strides = {8, 16, 32};
    try {
        net = cv::dnn::readNetFromONNX(modelPath);
        net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
        net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
    } catch (const cv::Exception& e) {
        std::cerr << "[-] Failed to load YoloFace ONNX: " << e.what() << std::endl;
    }
}

void YoloFace::decodeOutputs(const std::vector<cv::Mat>& outs, std::vector<cv::Rect>& boxes, std::vector<float>& confidences) {
    for (size_t i = 0; i < outs.size(); ++i) {
        int stride = strides[i];
        int gridH = inputHeight / stride;
        int gridW = inputWidth / stride;
        
        const cv::Mat& out = outs[i];
        if (out.dims != 4) continue;
        
        const float* ptr = (float*)out.data;
        
        for (int y = 0; y < gridH; ++y) {
            for (int x = 0; x < gridW; ++x) {
                int offset = y * gridW + x;
                
                // Extract confidence logit at channel 64
                float rawLogit = ptr[64 * gridH * gridW + offset];
                float conf = 1.0f / (1.0f + std::exp(-rawLogit)); // Apply Sigmoid
                
                if (conf >= confThreshold) {
                    // Decode Distribution Focal Loss (DFL) bounding box
                    float l = 0, t = 0, r = 0, b = 0;
                    float softmax_buf[16];
                    for (int k = 0; k < 4; ++k) {
                        float max_val = -1e9f;
                        for (int j = 0; j < 16; ++j) {
                            max_val = std::max(max_val, ptr[(k * 16 + j) * gridH * gridW + offset]);
                        }
                        float sum = 0.0f;
                        for (int j = 0; j < 16; ++j) {
                            softmax_buf[j] = std::exp(ptr[(k * 16 + j) * gridH * gridW + offset] - max_val);
                            sum += softmax_buf[j];
                        }
                        float decoded_val = 0.0f;
                        for (int j = 0; j < 16; ++j) {
                            decoded_val += (softmax_buf[j] / sum) * j;
                        }
                        if (k == 0) l = decoded_val;
                        else if (k == 1) t = decoded_val;
                        else if (k == 2) r = decoded_val;
                        else b = decoded_val;
                    }
                    
                    int x_min = static_cast<int>((x + 0.5f - l) * stride);
                    int y_min = static_cast<int>((y + 0.5f - t) * stride);
                    int width = static_cast<int>((l + r) * stride);
                    int height = static_cast<int>((t + b) * stride);
                    
                    if (width > 0 && height > 0) {
                        boxes.push_back(cv::Rect(x_min, y_min, width, height));
                        confidences.push_back(conf);
                    }
                }
            }
        }
    }
}

bool YoloFace::detect(const cv::Mat& image, FaceObject& bestFace) {
    if (net.empty() || image.empty()) return false;

    cv::Mat blob = cv::dnn::blobFromImage(image, 1.0 / 255.0, cv::Size(inputWidth, inputHeight), cv::Scalar(0, 0, 0), true, false);
    net.setInput(blob);

    std::vector<cv::String> outNames = net.getUnconnectedOutLayersNames();
    // Sort outNames by stride length to map correctly to {8, 16, 32}
    // Note: The ONNX output names might not be perfectly ordered, but typical YOLOv8 heads are sorted by scale.
    // To be safe, we decode in the order they come, but strides must match the spatial size!
    std::vector<cv::Mat> outputs;
    net.forward(outputs, outNames);

    // Ensure outputs are sorted by spatial size (80x80, 40x40, 20x20)
    std::sort(outputs.begin(), outputs.end(), [](const cv::Mat& a, const cv::Mat& b) {
        return a.size[2] > b.size[2];
    });

    std::vector<cv::Rect> boxes;
    std::vector<float> confidences;

    decodeOutputs(outputs, boxes, confidences);
    
    if (boxes.empty()) return false;
    
    // Scale boxes back to original image size
    float x_factor = static_cast<float>(image.cols) / inputWidth;
    float y_factor = static_cast<float>(image.rows) / inputHeight;
    
    for (auto& box : boxes) {
        box.x = static_cast<int>(box.x * x_factor);
        box.y = static_cast<int>(box.y * y_factor);
        box.width = static_cast<int>(box.width * x_factor);
        box.height = static_cast<int>(box.height * y_factor);
        
        // Strict clamp to image boundaries
        int right = std::max(0, std::min(box.x + box.width, image.cols));
        int bottom = std::max(0, std::min(box.y + box.height, image.rows));
        box.x = std::max(0, std::min(box.x, image.cols - 1));
        box.y = std::max(0, std::min(box.y, image.rows - 1));
        box.width = right - box.x;
        box.height = bottom - box.y;
    }

    std::vector<int> indices;
    cv::dnn::NMSBoxes(boxes, confidences, confThreshold, nmsThreshold, indices);

    if (indices.empty()) return false;

    int bestIdx = indices[0];
    for (int idx : indices) {
        if (confidences[idx] > confidences[bestIdx]) {
            bestIdx = idx;
        }
    }

    bestFace.box = boxes[bestIdx];
    bestFace.confidence = confidences[bestIdx];

    return true;
}
