#ifndef FACE_PREPROCESS_H
#define FACE_PREPROCESS_H

#include <opencv2/opencv.hpp>

// Tunable preprocessing parameters
struct PreprocessConfig
{
    // CLAHE parameters
    double claheClipLimit = 2.0;
    int claheTileSize = 8;

    // Gamma correction
    double gamma = 1.2;

    // Denoising parameters (fastNlMeansDenoisingColored)
    float denoiseH = 6.0f;
    float denoiseHColor = 6.0f;
    int denoiseTemplateWindow = 7;
    int denoiseSearchWindow = 21;

    // Blur detection (Laplacian variance)
    double blurThreshold = 50.0;
};

// Applies the full preprocessing pipeline to a face crop:
//   1) CLAHE on L-channel (LAB space) for contrast
//   2) Gamma correction via LUT
//   3) Denoising via fastNlMeansDenoisingColored
//   4) Blur quality check (logs warning if blurry)
// Returns the preprocessed face (always returns a valid Mat).
cv::Mat preprocessFace(const cv::Mat &faceCrop, const PreprocessConfig &config = PreprocessConfig());

// Returns true if the image is considered blurry (Laplacian variance < threshold).
bool isBlurry(const cv::Mat &image, double threshold = 50.0);

#endif // FACE_PREPROCESS_H
