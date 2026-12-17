// Single-drone tracking by detection with a presence score: a line-for-line port of tdt/tracker.py.
//
// The tracker itself needs no OpenCV and no model. It takes, per frame, the detections (xyxy + score),
// a 16x16 appearance patch per detection, and the camera shift since the last frame, and returns either
// a box or "absent". Every threshold is in TrackerConfig, with the same names and defaults as Python,
// so configs/tracker_tuned.json loads unchanged.
#pragma once

#include <array>
#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace tdt {

constexpr int kPatch = 16;
constexpr int kPatchLen = kPatch * kPatch;
using Patch = std::array<float, kPatchLen>;  // zero-mean, unit-norm; all zeros = "no patch"

struct TrackerConfig {
  double accept = 0.25;
  double present = 0.30;
  double presence_decay = 0.6;
  int coast = 3;
  int reacquire_after = 10;
  double radius = 4.0;
  double radius_floor = 20.0;
  double radius_growth = 0.3;
  double w_motion = 0.5;
  double w_app = 0.35;
  double w_size = 0.15;
  double score_power = 1.0;
  double velocity_gain = 0.5;
  double template_lr = 0.1;
  double template_min = 0.6;
  bool camera_motion = true;

  // Reads {"tracker": {...}} or a bare {...}; unknown keys are an error, as in tdt.run.load_config.
  static TrackerConfig from_json_file(const std::string& path);
};

struct Box {  // x, y, w, h (left, top, width, height) in pixels
  double x = 0, y = 0, w = 0, h = 0;
};

struct Detection {
  float x0, y0, x1, y1, score;
};

struct FrameResult {
  std::optional<Box> box;  // empty = "absent"
  double presence = 0.0;
};

class SingleDroneTracker {
 public:
  explicit SingleDroneTracker(TrackerConfig cfg = {}) : cfg_(cfg) {}

  // template_patch: appearance patch cut around the init box on frame 1, or nullptr to track
  // without appearance. Returns the init box (frame 1 is reported as given).
  Box init(const Box& b, const Patch* template_patch);

  // patches: one per detection (same order) or nullptr; shift = camera (dx, dy) since last frame.
  FrameResult update(const std::vector<Detection>& dets, const Patch* patches, double shift_dx,
                     double shift_dy);

  int missed() const { return missed_; }
  const TrackerConfig& config() const { return cfg_; }

 private:
  Box box() const { return {cx_ - w_ / 2, cy_ - h_ / 2, w_, h_}; }

  TrackerConfig cfg_;
  double cx_ = 0, cy_ = 0, w_ = 1, h_ = 1, vx_ = 0, vy_ = 0;
  int missed_ = 0;
  double presence_ = 1.0, last_candidate_ = 1.0;
  bool has_template_ = false;
  Patch template_{};
};

bool patch_valid(const Patch& p);
double ncc(const Patch& a, bool a_valid, const Patch& b, bool b_valid);

}  // namespace tdt
