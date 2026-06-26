#include "retinaface.h"
#include <iostream>
#include <cmath>
#include <algorithm>

using namespace std;

RetinaFace::RetinaFace(const string &modelPath, float confThresh, float nmsThresh)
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
        cerr << "[-] Failed to load RetinaFace ONNX: " << e.what() << endl;
    }
}

void generatePriors(vector<cv::Rect2f>& priors) {
    priors.clear();
    int min_sizes[3][2] = {{16, 32}, {64, 128}, {256, 512}};
    int steps[3] = {8, 16, 32};
    cv::Size2f image_size(640.0f, 640.0f);

    for (int k = 0; k < 3; ++k) {
        int f_w = ceil(image_size.width / steps[k]);
        int f_h = ceil(image_size.height / steps[k]);
        for (int i = 0; i < f_h; ++i) {
            for (int j = 0; j < f_w; ++j) {
                for (int s = 0; s < 2; ++s) {
                    float min_size = min_sizes[k][s];
                    float cx = (j + 0.5f) * steps[k] / image_size.width;
                    float cy = (i + 0.5f) * steps[k] / image_size.height;
                    float w = min_size / image_size.width;
                    float h = min_size / image_size.height;
                    priors.push_back(cv::Rect2f(cx, cy, w, h));
                }
            }
        }
    }
}

bool RetinaFace::detectAll(const cv::Mat &image, vector<FaceObject> &faces)
{
    faces.clear();

    if (net.empty() || image.empty())
        return false;

    cv::Mat blob = cv::dnn::blobFromImage(image, 1.0, cv::Size(inputWidth, inputHeight),
                                          cv::Scalar(104.0, 117.0, 123.0), true, false);
    net.setInput(blob);

    vector<cv::String> outNames = net.getUnconnectedOutLayersNames();
    vector<cv::Mat> outputs;
    net.forward(outputs, outNames);

    int bboxIdx = -1, confIdx = -1;
    for (size_t i = 0; i < outputs.size(); i++) {
        if (outputs[i].dims == 3 && outputs[i].size[2] == 4) bboxIdx = i;
        if (outputs[i].dims == 3 && outputs[i].size[2] == 2) confIdx = i;
    }

    if (bboxIdx == -1 || confIdx == -1) return false;

    float* bboxData = (float*)outputs[bboxIdx].data;
    float* confData = (float*)outputs[confIdx].data;

    vector<cv::Rect2f> priors;
    generatePriors(priors);

    float variance[2] = {0.1f, 0.2f};
    vector<int> classIds;
    vector<float> confidences;
    vector<cv::Rect> boxes;

    for (size_t i = 0; i < priors.size(); ++i) {
        float score = confData[i * 2 + 1]; // Index 1 is face confidence
        if (score >= confThreshold) {
            float b_cx = bboxData[i * 4 + 0];
            float b_cy = bboxData[i * 4 + 1];
            float b_w  = bboxData[i * 4 + 2];
            float b_h  = bboxData[i * 4 + 3];

            float p_cx = priors[i].x;
            float p_cy = priors[i].y;
            float p_w  = priors[i].width;
            float p_h  = priors[i].height;

            float cx = p_cx + b_cx * variance[0] * p_w;
            float cy = p_cy + b_cy * variance[0] * p_h;
            float w  = p_w * exp(b_w * variance[1]);
            float h  = p_h * exp(b_h * variance[1]);

            int left = max(0, static_cast<int>((cx - w / 2.0f) * image.cols));
            int top  = max(0, static_cast<int>((cy - h / 2.0f) * image.rows));
            int right = min(image.cols - 1, static_cast<int>((cx + w / 2.0f) * image.cols));
            int bottom = min(image.rows - 1, static_cast<int>((cy + h / 2.0f) * image.rows));

            int width = right - left;
            int height = bottom - top;

            if (width > 0 && height > 0) {
                boxes.push_back(cv::Rect(left, top, width, height));
                confidences.push_back(score);
                classIds.push_back(0);
            }
        }
    }

    vector<int> indices;
    cv::dnn::NMSBoxes(boxes, confidences, confThreshold, nmsThreshold, indices);

    if (indices.empty())
        return false;

    for (int idx : indices) {
        FaceObject face;
        face.box = boxes[idx];
        face.confidence = confidences[idx];
        faces.push_back(face);
    }

    return true;
}

bool RetinaFace::detect(const cv::Mat &image, FaceObject &bestFace)
{
    vector<FaceObject> faces;
    if (!detectAll(image, faces))
        return false;
    
    int bestIdx = 0;
    for (size_t i = 1; i < faces.size(); ++i) {
        if (faces[i].confidence > faces[bestIdx].confidence) {
            bestIdx = i;
        }
    }
    
    bestFace = faces[bestIdx];
    return true;
}