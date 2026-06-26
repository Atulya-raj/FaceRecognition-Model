#ifndef FACE_PREPROCESS_H
#define FACE_PREPROCESS_H

#include <opencv2/opencv.hpp>


struct PreprocessConfig
{
    // CLAHE parameters
    double claheClipLimit = 2.0;
    int claheTileSize = 8;
    // Blur detection (Laplacian variance)
    double blurThreshold = 50.0;
};

cv::Mat preprocessFace(const cv::Mat &faceCrop, const PreprocessConfig &config = PreprocessConfig());

bool isBlurry(const cv::Mat &image, double threshold = 50.0);

#endif // FACE_PREPROCESS_H
