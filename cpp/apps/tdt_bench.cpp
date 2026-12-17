// Detector latency at several thread counts, on real frames, after warm-up. Prints a table and JSON.
//
//   tdt_bench --model rfdetr.onnx --frames-dir path/to/a/sequence [--threads 1,2,4,8] [--runs 50]
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/imgcodecs.hpp>

#include "tdt/detector.hpp"
#include "tdt/stats.hpp"

namespace fs = std::filesystem;
using namespace tdt;

int main(int argc, char** argv) {
  std::string model, frames_dir, threads_arg = "1,2,4,8", out;
  int runs = 50, warmup = 5;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
    if (a == "--model") model = next();
    else if (a == "--frames-dir") frames_dir = next();
    else if (a == "--threads") threads_arg = next();
    else if (a == "--runs") runs = std::stoi(next());
    else if (a == "--warmup") warmup = std::stoi(next());
    else {
      std::cerr << "usage: tdt_bench --model ONNX --frames-dir DIR [--threads 1,2,4] [--runs 50]\n";
      return 2;
    }
  }
  if (model.empty() || frames_dir.empty()) {
    std::cerr << "usage: tdt_bench --model ONNX --frames-dir DIR [--threads 1,2,4] [--runs 50]\n";
    return 2;
  }
  std::vector<fs::path> files;
  for (const auto& e : fs::directory_iterator(frames_dir))
    if (e.path().extension() == ".jpg") files.push_back(e.path());
  std::sort(files.begin(), files.end());
  if (files.empty()) {
    std::cerr << "no .jpg frames in " << frames_dir << "\n";
    return 1;
  }
  std::vector<cv::Mat> frames;
  for (int i = 0; i < runs + warmup; ++i) frames.push_back(cv::imread(files[i % files.size()].string()));

  std::vector<int> threads;
  std::stringstream ss(threads_arg);
  for (std::string t; std::getline(ss, t, ',');) threads.push_back(std::stoi(t));

  std::printf("%-8s %10s %10s %10s %10s %8s\n", "threads", "infer p50", "infer p90", "total p50", "total p90", "fps");
  std::string json = "[";
  for (size_t k = 0; k < threads.size(); ++k) {
    DetectorOptions o;
    o.model_path = model;
    o.threads = threads[k];
    Detector det(o);
    std::vector<double> inf, tot;
    for (int i = 0; i < runs + warmup; ++i) {
      DetectorTiming t;
      det(frames[i], &t);
      if (i < warmup) continue;
      inf.push_back(t.inference_ms);
      tot.push_back(t.preprocess_ms + t.inference_ms + t.postprocess_ms);
    }
    const double fps = 1000.0 / mean(tot);
    std::printf("%-8d %10.1f %10.1f %10.1f %10.1f %8.2f\n", threads[k], percentile(inf, 50), percentile(inf, 90),
                percentile(tot, 50), percentile(tot, 90), fps);
    char buf[256];
    std::snprintf(buf, sizeof buf,
                  "%s{\"threads\": %d, \"inference_ms_p50\": %.2f, \"inference_ms_p90\": %.2f, "
                  "\"detector_ms_p50\": %.2f, \"detector_ms_p90\": %.2f, \"fps\": %.3f}",
                  k ? ", " : "", threads[k], percentile(inf, 50), percentile(inf, 90), percentile(tot, 50),
                  percentile(tot, 90), fps);
    json += buf;
  }
  json += "]";
  std::printf("%s\n", json.c_str());
  std::printf("hardware threads: %u, input %dx%d, runs %d (+%d warm-up)\n", std::thread::hardware_concurrency(),
              frames[0].cols, frames[0].rows, runs, warmup);
  return 0;
}
