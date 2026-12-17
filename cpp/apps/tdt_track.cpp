// End-to-end tracker: JPEG frames -> ONNX detector -> appearance patches + camera shift -> tracker.
// Writes one toolkit-format result file per sequence and a timing report.
//
//   tdt_track --model rfdetr.onnx --split-dir ~/datasets/.../AntiUAV410/val --out results/cpp/val \
//             [--config ../configs/tracker_tuned.json] [--threads 4] [--limit 10] [--max-frames 300]
//   tdt_track --model rfdetr.onnx --seq-dir path/to/one/sequence --out DIR
//
// --stride N tracks every Nth sequence of the split (a spread-out subset); --save-tdc DIR also writes
// what the tracker saw (detections, patches, camera shifts) in the .tdc cache format, so
// scripts/compare_e2e.py can check the C++ detector against the Python caches frame by frame.
//
// Frame 1 reports the given box (one-pass evaluation), so the detector does not run on it.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "tdt/detector.hpp"
#include "tdt/io.hpp"
#include "tdt/stats.hpp"
#include "tdt/tracker.hpp"
#include "tdt/vision.hpp"

namespace fs = std::filesystem;
using namespace tdt;
using Clock = std::chrono::steady_clock;

static double ms(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

static const char* kUsage =
    "usage: tdt_track --model ONNX (--split-dir DIR | --seq-dir DIR) --out DIR\n"
    "                 [--config JSON] [--threads N] [--stride N] [--limit N] [--max-frames N]\n"
    "                 [--floor F] [--top-k K] [--save-tdc DIR]\n";

int main(int argc, char** argv) {
  DetectorOptions dopt;
  std::string split_dir, seq_dir, out_dir, config, save_tdc_dir;
  int limit = 0, max_frames = 0, stride = 1;
  try {
    for (int i = 1; i < argc; ++i) {
      std::string a = argv[i];
      auto next = [&]() -> std::string {
        if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
        return argv[++i];
      };
      if (a == "--model") dopt.model_path = next();
      else if (a == "--split-dir") split_dir = next();
      else if (a == "--seq-dir") seq_dir = next();
      else if (a == "--out") out_dir = next();
      else if (a == "--config") config = next();
      else if (a == "--threads") dopt.threads = std::stoi(next());
      else if (a == "--limit") limit = std::stoi(next());
      else if (a == "--stride") stride = std::max(1, std::stoi(next()));
      else if (a == "--save-tdc") save_tdc_dir = next();
      else if (a == "--max-frames") max_frames = std::stoi(next());
      else if (a == "--floor") dopt.floor = std::stof(next());
      else if (a == "--top-k") dopt.top_k = std::stoi(next());
      else throw std::runtime_error("unknown argument " + a);
    }
    if (dopt.model_path.empty() || out_dir.empty() || (split_dir.empty() == seq_dir.empty()))
      throw std::runtime_error("need --model, --out and one of --split-dir / --seq-dir");
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n" << kUsage;
    return 2;
  }

  const TrackerConfig cfg = config.empty() ? TrackerConfig{} : TrackerConfig::from_json_file(config);
  std::vector<fs::path> seqs = seq_dir.empty() ? list_sequences(split_dir) : std::vector<fs::path>{seq_dir};
  if (stride > 1) {
    std::vector<fs::path> picked;
    for (size_t i = 0; i < seqs.size(); i += stride) picked.push_back(seqs[i]);
    seqs = picked;
  }
  if (limit > 0 && static_cast<int>(seqs.size()) > limit) seqs.resize(limit);

  Detector det(dopt);
  std::vector<double> t_read, t_pre, t_inf, t_post, t_track, t_total;
  const auto wall0 = Clock::now();
  for (size_t s = 0; s < seqs.size(); ++s) {
    const Sequence seq = load_sequence(seqs[s]);
    const size_t n = max_frames > 0 ? std::min<size_t>(max_frames, seq.frames.size()) : seq.frames.size();
    if (!seq.boxes[0]) {
      std::cerr << seq.name << ": no box on frame 1, skipped\n";
      continue;
    }
    SingleDroneTracker trk(cfg);
    std::vector<std::optional<Box>> out;
    cv::Mat prev;
    DetectionCache seen;  // what the tracker saw, for --save-tdc
    seen.n_frames = static_cast<int>(n);
    seen.offsets.push_back(0);
    seen.init_box = *seq.boxes[0];
    const auto seq0 = Clock::now();
    for (size_t i = 0; i < n; ++i) {
      auto t0 = Clock::now();
      const cv::Mat bgr = cv::imread(seq.frames[i].string(), cv::IMREAD_COLOR);
      if (bgr.empty()) throw std::runtime_error("cannot read " + seq.frames[i].string());
      cv::Mat gray;
      cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
      const double read_ms = ms(t0);
      if (i == 0) {
        const Patch tpl = init_patch(gray, *seq.boxes[0]);
        out.push_back(trk.init(*seq.boxes[0], &tpl));
        prev = gray;
        seen.template_patch = tpl;
        seen.offsets.push_back(0);  // no detection on frame 1
        seen.shifts.push_back({0.f, 0.f});
        continue;
      }
      DetectorTiming dt;
      const std::vector<Detection> dets = det(bgr, &dt);
      t0 = Clock::now();
      const std::vector<Patch> patches = det_patches(gray, dets);
      const auto [sx, sy] = camera_shift(prev, gray);
      out.push_back(trk.update(dets, patches.empty() ? nullptr : patches.data(), sx, sy).box);
      prev = gray;
      const double track_ms = ms(t0);
      if (!save_tdc_dir.empty()) {
        seen.dets.insert(seen.dets.end(), dets.begin(), dets.end());
        seen.patches.insert(seen.patches.end(), patches.begin(), patches.end());
        seen.offsets.push_back(static_cast<long long>(seen.dets.size()));
        seen.shifts.push_back({static_cast<float>(sx), static_cast<float>(sy)});
      }
      t_read.push_back(read_ms);
      t_pre.push_back(dt.preprocess_ms);
      t_inf.push_back(dt.inference_ms);
      t_post.push_back(dt.postprocess_ms);
      t_track.push_back(track_ms);
      t_total.push_back(read_ms + dt.preprocess_ms + dt.inference_ms + dt.postprocess_ms + track_ms);
    }
    write_results(fs::path(out_dir) / (seq.name + ".txt"), out);
    if (!save_tdc_dir.empty()) save_tdc(fs::path(save_tdc_dir) / (seq.name + ".tdc"), seen);
    std::printf("[%zu/%zu] %s: %zu frames, %.1f fps\n", s + 1, seqs.size(), seq.name.c_str(), n,
                n / std::max(1e-9, ms(seq0) / 1000.0));
    std::fflush(stdout);
  }

  auto stage = [](const std::vector<double>& v) {
    char buf[160];
    std::snprintf(buf, sizeof buf, "{\"mean\": %.3f, \"p50\": %.3f, \"p90\": %.3f, \"p99\": %.3f}", mean(v),
                  percentile(v, 50), percentile(v, 90), percentile(v, 99));
    return std::string(buf);
  };
  fs::create_directories(out_dir);
  std::ofstream rep(fs::path(out_dir) / "timing.json");
  rep << "{\n \"model\": \"" << fs::path(dopt.model_path).filename().string() << "\",\n"
      << " \"input\": [" << det.input_height() << ", " << det.input_width() << "],\n"
      << " \"threads\": " << dopt.threads << ",\n \"frames_timed\": " << t_total.size() << ",\n"
      << " \"wall_seconds\": " << std::chrono::duration<double>(Clock::now() - wall0).count() << ",\n"
      << " \"ms_per_frame\": {\n  \"decode\": " << stage(t_read) << ",\n  \"preprocess\": " << stage(t_pre)
      << ",\n  \"inference\": " << stage(t_inf) << ",\n  \"postprocess\": " << stage(t_post)
      << ",\n  \"patches_shift_tracker\": " << stage(t_track) << ",\n  \"total\": " << stage(t_total)
      << "\n },\n \"fps_from_mean_total\": " << (t_total.empty() ? 0.0 : 1000.0 / mean(t_total)) << "\n}\n";
  std::printf("total %.1f ms/frame mean (inference %.1f), %.2f fps; timing.json in %s\n", mean(t_total),
              mean(t_inf), t_total.empty() ? 0.0 : 1000.0 / mean(t_total), out_dir.c_str());
  return 0;
}
