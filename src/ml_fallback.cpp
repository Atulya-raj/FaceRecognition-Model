#include "ml_fallback.h"
#include <opencv2/dnn.hpp>
#include <iostream>

bool correctWithML(cv::Mat &image, const std::string &prototxt, const std::string &model) {
    if (image.empty()) return false;

    cv::dnn::Net net;
    try {
        net = cv::dnn::readNetFromCaffe(prototxt, model);
        net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
        net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
    } catch (const cv::Exception& e) {
        std::cerr << "[-] Error loading Caffe model: " << e.what() << std::endl;
        return false;
    }

    int rotations[] = {-1, cv::ROTATE_90_CLOCKWISE, cv::ROTATE_180, cv::ROTATE_90_COUNTERCLOCKWISE};
    
    float bestTallness = -1.0f;
    int bestIdx = 0;

    // Pad to square for detection to avoid aspect ratio squishing
    int maxDim = std::max(image.cols, image.rows);
    cv::Mat squareImg = cv::Mat::zeros(maxDim, maxDim, image.type());
    int dx = (maxDim - image.cols) / 2;
    int dy = (maxDim - image.rows) / 2;
    image.copyTo(squareImg(cv::Rect(dx, dy, image.cols, image.rows)));

    for (int i = 0; i < 4; ++i) {
        cv::Mat rotated;
        if (i == 0) {
            rotated = squareImg;
        } else {
            cv::rotate(squareImg, rotated, rotations[i]);
        }

        // Prepare the 300x300 blob for the SSD Caffe Model
        cv::Mat blob = cv::dnn::blobFromImage(rotated, 1.0, cv::Size(300, 300),
                                              cv::Scalar(104.0, 177.0, 123.0), false, false);
        net.setInput(blob);
        cv::Mat detection = net.forward();

        // The detection matrix is a 4D blob: [1, 1, N, 7]
        cv::Mat detectionMat(detection.size[2], detection.size[3], CV_32F, detection.ptr<float>());

        for (int j = 0; j < detectionMat.rows; ++j) {
            float confidence = detectionMat.at<float>(j, 2);

            // Only consider reasonably confident detections
            if (confidence > 0.5f) {
                // Extract bounding box coordinates mapped to the rotated image's dimensions
                int xLeftBottom = static_cast<int>(detectionMat.at<float>(j, 3) * rotated.cols);
                int yLeftBottom = static_cast<int>(detectionMat.at<float>(j, 4) * rotated.rows);
                int xRightTop = static_cast<int>(detectionMat.at<float>(j, 5) * rotated.cols);
                int yRightTop = static_cast<int>(detectionMat.at<float>(j, 6) * rotated.rows);

                int width = xRightTop - xLeftBottom;
                int height = yRightTop - yLeftBottom;
                if (width < 0) width = -width;
                if (height < 0) height = -height;

                // Ensure valid geometry
                if (width > 0 && height > 0) {
                    float tallness = static_cast<float>(height) / static_cast<float>(width);
                    
                    // Box must be taller than wide. 
                    // Among those, pick the one with the highest confidence.
                    if (tallness > 1.0f) {
                        if (confidence > bestTallness) {
                            bestTallness = confidence; // Store confidence in this variable
                            bestIdx = i;
                        }
                    }
                }
            }
        }
    }

    // Apply the rotation that yielded the highest confidence upright face
    if (bestIdx != 0 && bestTallness > 0.0f) {
        cv::rotate(image, image, rotations[bestIdx]);
        return true;
    }

    return false;
}
