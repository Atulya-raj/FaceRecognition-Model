#include "face_preprocess.h"
#include <iostream>
#include <cmath>

using namespace std;

bool isBlurry(const cv::Mat &image, double threshold)
{
    if (image.empty())
        return true;

    cv::Mat gray;
    if (image.channels() == 3)
        cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    else
        gray = image;

    cv::Mat laplacian;
    cv::Laplacian(gray, laplacian, CV_64F);

    cv::Scalar mean, stddev;
    cv::meanStdDev(laplacian, mean, stddev);

    double variance = stddev.val[0] * stddev.val[0];
    return variance < threshold;
}

cv::Mat preprocessFace(const cv::Mat &faceCrop, const PreprocessConfig &config)
{
    if (faceCrop.empty())
        return faceCrop;

    cv::Mat result = faceCrop.clone();

    // CLAHE on L-channel for contrast
    {
        cv::Mat lab;
        cv::cvtColor(result, lab, cv::COLOR_BGR2Lab);

        vector<cv::Mat> labChannels;
        cv::split(lab, labChannels);

        cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(
            config.claheClipLimit,
            cv::Size(config.claheTileSize, config.claheTileSize));
        clahe->apply(labChannels[0], labChannels[0]);

        cv::merge(labChannels, lab);
        cv::cvtColor(lab, result, cv::COLOR_Lab2BGR);
    }

    // Blur check
    {
        if (isBlurry(result, config.blurThreshold))
        {
            cout << "        [WARN] Face crop is blurry (Laplacian var < "
                      << config.blurThreshold << "). Embedding may be less reliable.\n";
        }
    }

    return result;
}
