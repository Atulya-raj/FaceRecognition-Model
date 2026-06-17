#ifndef ML_FALLBACK_H
#define ML_FALLBACK_H

#include <opencv2/opencv.hpp>
#include <string>

bool correctWithML(cv::Mat &image, const std::string &prototxt, const std::string &model);

#endif // ML_FALLBACK_H
