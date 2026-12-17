// Dataset, cache and result-file I/O. Same folder layout and file formats as the Python package:
//   <split>/<sequence>/000001.jpg ... + IR_label.json   ({"exist", "gt_rect"} or {"exist", "gt"})
//   results: {"res": [[x, y, w, h], [], ...]}, the JSON form both official toolkits read.
#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "tdt/tracker.hpp"

namespace tdt {

struct Sequence {
  std::string name;
  std::vector<std::filesystem::path> frames;
  std::vector<std::optional<Box>> boxes;  // empty where the label has no box
  std::vector<int> exist;
};

Sequence load_sequence(const std::filesystem::path& dir);
std::vector<std::filesystem::path> list_sequences(const std::filesystem::path& split_dir);

// Box values rounded to 3 decimals, like tdt.metrics.write_results.
void write_results(const std::filesystem::path& path, const std::vector<std::optional<Box>>& boxes);

// Detections cached by tdt.detect, converted from .npz by scripts/npz_to_tdc.py (".tdc", little endian):
//   "TDC1", int32 n_frames, int32 n_dets, int64 offsets[n_frames+1], float32 boxes[n_dets*4] (xyxy),
//   float32 scores[n_dets], float32 patches[n_dets*256], float32 shifts[n_frames*2],
//   float32 template[256], float64 init_box[4] (xywh, from the label)
struct DetectionCache {
  int n_frames = 0;
  std::vector<long long> offsets;
  std::vector<Detection> dets;
  std::vector<Patch> patches;
  std::vector<std::pair<float, float>> shifts;
  Patch template_patch{};
  Box init_box;
};

DetectionCache load_tdc(const std::filesystem::path& path);
void save_tdc(const std::filesystem::path& path, const DetectionCache& c);

}  // namespace tdt
