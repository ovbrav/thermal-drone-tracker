#include "tdt/vision.hpp"

#include <algorithm>
#include <cmath>

#include <opencv2/imgproc.hpp>

namespace tdt {

namespace {
// Python's round() rounds half to even; std::nearbyint does the same in the default rounding mode.
int pyround(double v) { return static_cast<int>(std::nearbyint(v)); }
}  // namespace

Patch cut_patch(const cv::Mat& gray, double cx, double cy, double w, double h) {
  Patch out{};
  const double side = std::max(9.0, 3.0 * std::max(w, h));
  const int x0 = pyround(cx - side / 2), y0 = pyround(cy - side / 2);
  const int x1 = pyround(cx + side / 2), y1 = pyround(cy + side / 2);
  const int H = gray.rows, W = gray.cols;
  if (x1 <= 0 || y1 <= 0 || x0 >= W || y0 >= H) return out;
  const cv::Rect roi(std::max(0, x0), std::max(0, y0), std::min(W, x1) - std::max(0, x0),
                     std::min(H, y1) - std::max(0, y0));
  if (roi.width <= 0 || roi.height <= 0) return out;
  cv::Mat crop, p;
  gray(roi).convertTo(crop, CV_32F);
  cv::resize(crop, p, cv::Size(kPatch, kPatch), 0, 0, cv::INTER_AREA);
  // float32 arithmetic, as numpy does on the float32 patch
  float mean = static_cast<float>(cv::mean(p)[0]);
  p -= mean;
  const float n = static_cast<float>(cv::norm(p, cv::NORM_L2));
  if (!(n > 1e-6f)) return out;
  for (int r = 0; r < kPatch; ++r)
    for (int c = 0; c < kPatch; ++c) out[r * kPatch + c] = p.at<float>(r, c) / n;
  return out;
}

std::vector<Patch> det_patches(const cv::Mat& gray, const std::vector<Detection>& dets) {
  std::vector<Patch> out;
  out.reserve(dets.size());
  for (const Detection& d : dets)
    out.push_back(cut_patch(gray, (static_cast<double>(d.x0) + d.x1) / 2, (static_cast<double>(d.y0) + d.y1) / 2,
                            std::max(static_cast<double>(d.x1) - d.x0, 1.0),
                            std::max(static_cast<double>(d.y1) - d.y0, 1.0)));
  return out;
}

Patch init_patch(const cv::Mat& gray, const Box& b) {
  return cut_patch(gray, b.x + b.w / 2, b.y + b.h / 2, std::max(b.w, 1.0), std::max(b.h, 1.0));
}

std::pair<double, double> camera_shift(const cv::Mat& prev, const cv::Mat& cur, double scale) {
  if (prev.empty() || prev.size() != cur.size()) return {0.0, 0.0};
  cv::Mat a, b;
  cv::resize(prev, a, cv::Size(), scale, scale);
  cv::resize(cur, b, cv::Size(), scale, scale);
  a.convertTo(a, CV_32F);
  b.convertTo(b, CV_32F);
  double response = 0;
  const cv::Point2d s = cv::phaseCorrelate(a, b, cv::noArray(), &response);
  if (response > 0.05) return {s.x / scale, s.y / scale};
  return {0.0, 0.0};
}

}  // namespace tdt
