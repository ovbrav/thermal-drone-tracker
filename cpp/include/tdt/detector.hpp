// RF-DETR detector exported to ONNX, run with ONNX Runtime on the CPU.
//
// Reproduces rfdetr 1.13's predict(): RGB scaled to [0, 1], bilinear stretch to the model's square input,
// ImageNet mean/std; then sigmoid over the class logits, top-k over (query, class) pairs, boxes from
// normalised cx, cy, w, h to pixel x0, y0, x1, y1 clamped to the image, and a score floor.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "tdt/tracker.hpp"

namespace tdt {

struct DetectorOptions {
  std::string model_path;
  int threads = 0;           // ONNX Runtime intra-op threads; 0 = runtime default
  float floor = 0.05f;       // keep detections scoring above this (tdt.detect default)
  int top_k = 20;            // and at most this many per frame, best first (tdt.detect default)
  int num_select = 300;      // rfdetr PostProcess top-k over (query, class) pairs
  int num_classes = 1;       // real classes; any extra logit columns (no-object slot) are ignored
};

struct DetectorTiming {
  double preprocess_ms = 0, inference_ms = 0, postprocess_ms = 0;
};

class Detector {
 public:
  explicit Detector(const DetectorOptions& opt);
  ~Detector();
  Detector(const Detector&) = delete;
  Detector& operator=(const Detector&) = delete;

  // bgr: 8-bit 3-channel frame as cv::imread returns it. Returns detections sorted best first.
  std::vector<Detection> operator()(const cv::Mat& bgr, DetectorTiming* timing = nullptr);

  int input_width() const;
  int input_height() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace tdt
