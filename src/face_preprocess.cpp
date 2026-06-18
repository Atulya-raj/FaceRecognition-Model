#include "face_preprocess.h"
#include <iostream>
#include <cmath>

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

    // ====================================================================
    // STEP 1: CLAHE on L-channel of LAB color space
    // Enhances local contrast without over-amplifying noise.
    // ====================================================================
    {
        cv::Mat lab;
        cv::cvtColor(result, lab, cv::COLOR_BGR2Lab);

        std::vector<cv::Mat> labChannels;
        cv::split(lab, labChannels);

        cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(
            config.claheClipLimit,
            cv::Size(config.claheTileSize, config.claheTileSize));
        clahe->apply(labChannels[0], labChannels[0]);

        cv::merge(labChannels, lab);
        cv::cvtColor(lab, result, cv::COLOR_Lab2BGR);
    }

    // ====================================================================
    // STEP 2: Gamma correction via LUT
    // Brightens underexposed faces (gamma > 1 brightens, < 1 darkens).
    // ====================================================================
    {
        double invGamma = 1.0 / config.gamma;
        cv::Mat lookUpTable(1, 256, CV_8U);
        uchar *p = lookUpTable.ptr();
        for (int i = 0; i < 256; ++i)
        {
            p[i] = cv::saturate_cast<uchar>(std::pow(i / 255.0, invGamma) * 255.0);
        }
        cv::LUT(result, lookUpTable, result);
    }

    // ====================================================================
    // STEP 3: Denoising via fastNlMeansDenoisingColored
    // Removes sensor noise while preserving edges.
    // ====================================================================
    {
        cv::Mat denoised;
        cv::fastNlMeansDenoisingColored(
            result, denoised,
            config.denoiseH,
            config.denoiseHColor,
            config.denoiseTemplateWindow,
            config.denoiseSearchWindow);
        result = denoised;
    }

    // ====================================================================
    // STEP 4: Blur quality check (advisory — does NOT discard the face)
    // Logs a warning if the face crop is too blurry for reliable embeddings.
    // ====================================================================
    {
        if (isBlurry(result, config.blurThreshold))
        {
            std::cout << "        [WARN] Face crop is blurry (Laplacian var < "
                      << config.blurThreshold << "). Embedding may be less reliable.\n";
        }
    }

    return result;
}
