// Image-side helpers, ports of the OpenCV parts of tdt/tracker.py: appearance patches and camera shift.
#pragma once

#include <utility>
#include <vector>

#include <opencv2/core.hpp>

#include "tdt/tracker.hpp"

namespace tdt {

// 16x16 zero-mean unit-norm patch of a 3x-box-sized square around (cx, cy); all zeros if none fits.
Patch cut_patch(const cv::Mat& gray, double cx, double cy, double w, double h);

// One patch per detection, cut from the grayscale frame.
std::vector<Patch> det_patches(const cv::Mat& gray, const std::vector<Detection>& dets);

Patch init_patch(const cv::Mat& gray, const Box& b);

// Global (dx, dy) shift from prev to cur in full-resolution pixels (phase correlation at half size);
// (0, 0) when prev is empty, sizes differ, or the correlation peak is weak.
std::pair<double, double> camera_shift(const cv::Mat& prev, const cv::Mat& cur, double scale = 0.5);

}  // namespace tdt
