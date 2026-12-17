#include "tdt/detector.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>
#include <stdexcept>

#include <onnxruntime_cxx_api.h>
#include <opencv2/imgproc.hpp>

namespace tdt {

namespace {
using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}
constexpr float kMean[3] = {0.485f, 0.456f, 0.406f};
constexpr float kStd[3] = {0.229f, 0.224f, 0.225f};
}  // namespace

struct Detector::Impl {
  DetectorOptions opt;
  Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "tdt"};
  Ort::SessionOptions so;
  std::unique_ptr<Ort::Session> session;
  std::string in_name, boxes_name, logits_name;
  int in_w = 0, in_h = 0;
  std::vector<float> input;
};

Detector::Detector(const DetectorOptions& opt) : impl_(std::make_unique<Impl>()) {
  Impl& m = *impl_;
  m.opt = opt;
  if (opt.threads > 0) m.so.SetIntraOpNumThreads(opt.threads);
  m.so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
  m.session = std::make_unique<Ort::Session>(m.env, opt.model_path.c_str(), m.so);
  Ort::AllocatorWithDefaultOptions alloc;
  if (m.session->GetInputCount() != 1) throw std::runtime_error("expected one model input");
  m.in_name = m.session->GetInputNameAllocated(0, alloc).get();
  auto shape = m.session->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
  if (shape.size() != 4 || shape[1] != 3 || shape[2] <= 0 || shape[3] <= 0)
    throw std::runtime_error("expected a static [1, 3, H, W] input");
  m.in_h = static_cast<int>(shape[2]);
  m.in_w = static_cast<int>(shape[3]);
  // rfdetr names its outputs "dets" (boxes, [1, Q, 4]) and "labels" (logits, [1, Q, C]); fall back to
  // telling them apart by the last dimension.
  for (size_t i = 0; i < m.session->GetOutputCount(); ++i) {
    std::string name = m.session->GetOutputNameAllocated(i, alloc).get();
    auto s = m.session->GetOutputTypeInfo(i).GetTensorTypeAndShapeInfo().GetShape();
    if (name == "dets" || (m.boxes_name.empty() && name != "labels" && !s.empty() && s.back() == 4))
      m.boxes_name = name;
    else if (name == "labels" || m.logits_name.empty())
      m.logits_name = name;
  }
  if (m.boxes_name.empty() || m.logits_name.empty()) throw std::runtime_error("cannot find box/logit outputs");
  m.input.resize(static_cast<size_t>(3) * m.in_h * m.in_w);
}

Detector::~Detector() = default;
int Detector::input_width() const { return impl_->in_w; }
int Detector::input_height() const { return impl_->in_h; }

std::vector<Detection> Detector::operator()(const cv::Mat& bgr, DetectorTiming* timing) {
  Impl& m = *impl_;
  auto t0 = Clock::now();
  // rfdetr 1.13: RGB float in [0, 1] first, then a bilinear stretch to the square input (no letterbox,
  // no antialias), then ImageNet mean/std. Resizing the float image, not the uint8 one, matches torch
  // to ~1e-4 per value.
  cv::Mat rgb, rgbf, resized;
  cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
  rgb.convertTo(rgbf, CV_32FC3, 1.0 / 255.0);
  cv::resize(rgbf, resized, cv::Size(m.in_w, m.in_h), 0, 0, cv::INTER_LINEAR);
  const size_t plane = static_cast<size_t>(m.in_w) * m.in_h;
  for (int y = 0; y < m.in_h; ++y) {
    const float* row = resized.ptr<float>(y);
    for (int x = 0; x < m.in_w; ++x)
      for (int c = 0; c < 3; ++c)
        m.input[c * plane + static_cast<size_t>(y) * m.in_w + x] = (row[3 * x + c] - kMean[c]) / kStd[c];
  }
  if (timing) timing->preprocess_ms = ms_since(t0);

  t0 = Clock::now();
  const int64_t in_shape[4] = {1, 3, m.in_h, m.in_w};
  Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  Ort::Value in = Ort::Value::CreateTensor<float>(mem, m.input.data(), m.input.size(), in_shape, 4);
  const char* in_names[] = {m.in_name.c_str()};
  const char* out_names[] = {m.boxes_name.c_str(), m.logits_name.c_str()};
  auto outs = m.session->Run(Ort::RunOptions{nullptr}, in_names, &in, 1, out_names, 2);
  if (timing) timing->inference_ms = ms_since(t0);

  t0 = Clock::now();
  const float* boxes = outs[0].GetTensorData<float>();
  const float* logits = outs[1].GetTensorData<float>();
  auto ls = outs[1].GetTensorTypeAndShapeInfo().GetShape();
  const int Q = static_cast<int>(ls[1]), C = static_cast<int>(ls[2]);
  const int real = std::min(C, m.opt.num_classes);
  // top-k over (query, class) pairs of sigmoid(logit), as rfdetr's PostProcess
  std::vector<int> idx(static_cast<size_t>(Q) * C);
  std::iota(idx.begin(), idx.end(), 0);
  const int k = std::min<int>(m.opt.num_select, static_cast<int>(idx.size()));
  std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                    [&](int a, int b) { return logits[a] > logits[b] || (logits[a] == logits[b] && a < b); });  // stable, like torch
  const float W = static_cast<float>(bgr.cols), H = static_cast<float>(bgr.rows);
  std::vector<Detection> out;
  for (int j = 0; j < k && static_cast<int>(out.size()) < m.opt.top_k; ++j) {
    const int q = idx[j] / C, cls = idx[j] % C;
    const float score = 1.0f / (1.0f + std::exp(-logits[idx[j]]));
    if (!(score > m.opt.floor)) break;  // sorted: nothing later clears the floor either
    if (cls >= real) continue;          // no-object / background slot
    const float* b = boxes + 4 * q;
    const float cx = b[0] * W, cy = b[1] * H, bw = b[2] * W, bh = b[3] * H;
    auto clampf = [](float v, float hi) { return std::min(std::max(v, 0.0f), hi); };
    out.push_back({clampf(cx - bw / 2, W), clampf(cy - bh / 2, H), clampf(cx + bw / 2, W), clampf(cy + bh / 2, H), score});
  }
  if (timing) timing->postprocess_ms = ms_since(t0);
  return out;
}

}  // namespace tdt
