// Track sequences from detections cached by the Python pipeline (tdt.detect), converted to .tdc by
// scripts/npz_to_tdc.py. Isolates the tracker: with identical detections, the C++ and Python trackers
// should report the same boxes, which scripts/cpp_parity.py checks frame by frame.
//
//   tdt_track_cached --cache-dir DIR_OF_TDC --out RESULTS_DIR [--config configs/tracker_tuned.json]
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include "tdt/io.hpp"
#include "tdt/tracker.hpp"

namespace fs = std::filesystem;
using namespace tdt;

int main(int argc, char** argv) {
  std::string cache_dir, out_dir, config;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
      return argv[++i];
    };
    if (a == "--cache-dir") cache_dir = next();
    else if (a == "--out") out_dir = next();
    else if (a == "--config") config = next();
    else {
      std::cerr << "usage: tdt_track_cached --cache-dir DIR --out DIR [--config JSON]\n";
      return 2;
    }
  }
  if (cache_dir.empty() || out_dir.empty()) {
    std::cerr << "usage: tdt_track_cached --cache-dir DIR --out DIR [--config JSON]\n";
    return 2;
  }
  const TrackerConfig cfg = config.empty() ? TrackerConfig{} : TrackerConfig::from_json_file(config);
  std::vector<fs::path> files;
  for (const auto& e : fs::directory_iterator(cache_dir))
    if (e.path().extension() == ".tdc") files.push_back(e.path());
  std::sort(files.begin(), files.end());
  long long frames = 0;
  double secs = 0;
  for (const auto& f : files) {
    const DetectionCache c = load_tdc(f);
    auto t0 = std::chrono::steady_clock::now();
    SingleDroneTracker trk(cfg);
    std::vector<std::optional<Box>> boxes;
    boxes.push_back(trk.init(c.init_box, &c.template_patch));
    for (int i = 1; i < c.n_frames; ++i) {
      const long long a = c.offsets[i], b = c.offsets[i + 1];
      std::vector<Detection> d(c.dets.begin() + a, c.dets.begin() + b);
      const Patch* p = b > a ? &c.patches[a] : nullptr;
      boxes.push_back(trk.update(d, p, c.shifts[i].first, c.shifts[i].second).box);
    }
    secs += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    frames += c.n_frames;
    write_results(fs::path(out_dir) / (f.stem().string() + ".txt"), boxes);
  }
  std::printf("tracked %zu sequences, %lld frames; tracker alone %.2f us/frame\n", files.size(), frames,
              frames ? 1e6 * secs / frames : 0.0);
  return 0;
}
