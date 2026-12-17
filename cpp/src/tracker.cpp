#include "tdt/tracker.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <set>
#include <stdexcept>

#include <nlohmann/json.hpp>

namespace tdt {

TrackerConfig TrackerConfig::from_json_file(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot open tracker config " + path);
  nlohmann::json j = nlohmann::json::parse(f);
  if (j.contains("tracker")) j = j["tracker"];
  TrackerConfig c;
  static const std::set<std::string> known = {
      "accept", "present", "presence_decay", "coast", "reacquire_after", "radius", "radius_floor",
      "radius_growth", "w_motion", "w_app", "w_size", "score_power", "velocity_gain", "template_lr",
      "template_min", "camera_motion"};
  for (auto it = j.begin(); it != j.end(); ++it)
    if (!known.count(it.key())) throw std::runtime_error("unknown tracker setting: " + it.key());
#define TDT_GET(k) \
  if (j.contains(#k)) j.at(#k).get_to(c.k);
  TDT_GET(accept) TDT_GET(present) TDT_GET(presence_decay) TDT_GET(coast) TDT_GET(reacquire_after)
  TDT_GET(radius) TDT_GET(radius_floor) TDT_GET(radius_growth) TDT_GET(w_motion) TDT_GET(w_app)
  TDT_GET(w_size) TDT_GET(score_power) TDT_GET(velocity_gain) TDT_GET(template_lr)
  TDT_GET(template_min) TDT_GET(camera_motion)
#undef TDT_GET
  return c;
}

bool patch_valid(const Patch& p) {
  return std::any_of(p.begin(), p.end(), [](float v) { return v != 0.0f; });
}

double ncc(const Patch& a, bool a_valid, const Patch& b, bool b_valid) {
  if (!a_valid || !b_valid) return 0.5;  // unknown appearance: neutral
  double s = 0;
  for (int i = 0; i < kPatchLen; ++i) s += static_cast<double>(a[i]) * b[i];
  return std::clamp((s + 1) / 2, 0.0, 1.0);
}

Box SingleDroneTracker::init(const Box& b, const Patch* template_patch) {
  cx_ = b.x + b.w / 2;
  cy_ = b.y + b.h / 2;
  w_ = std::max(b.w, 1.0);
  h_ = std::max(b.h, 1.0);
  vx_ = vy_ = 0;
  missed_ = 0;
  presence_ = 1.0;
  last_candidate_ = 1.0;
  has_template_ = template_patch && patch_valid(*template_patch);
  if (has_template_) template_ = *template_patch;
  return b;
}

FrameResult SingleDroneTracker::update(const std::vector<Detection>& dets, const Patch* patches,
                                       double shift_dx, double shift_dy) {
  const TrackerConfig& c = cfg_;
  const double dx = c.camera_motion ? shift_dx : 0.0, dy = c.camera_motion ? shift_dy : 0.0;
  const double px = cx_ + vx_ + dx, py = cy_ + vy_ + dy;

  // Candidate score per detection (Python: candidate_scores).
  const size_t n = dets.size();
  int best = -1;
  double best_score = 0;
  const double size = std::sqrt(w_ * h_);
  const double r = std::max(c.radius * size, c.radius_floor) * (1 + c.radius_growth * missed_);
  for (size_t k = 0; k < n; ++k) {
    const Detection& d = dets[k];
    const double dcx = (static_cast<double>(d.x0) + d.x1) / 2, dcy = (static_cast<double>(d.y0) + d.y1) / 2;
    const double dw = std::max(static_cast<double>(d.x1) - d.x0, 1.0);
    const double dh = std::max(static_cast<double>(d.y1) - d.y0, 1.0);
    const double motion = missed_ >= c.reacquire_after
                              ? 1.0
                              : std::exp(-((dcx - px) * (dcx - px) + (dcy - py) * (dcy - py)) / (2 * r * r));
    const double size_term = std::exp(-std::abs(std::log((dw * dh) / (w_ * h_))));
    double app = 0.5;
    if (patches && has_template_) app = ncc(template_, true, patches[k], patch_valid(patches[k]));
    const double mix = c.w_motion * motion + c.w_app * app + c.w_size * size_term;
    const double s = std::pow(std::clamp(static_cast<double>(d.score), 0.0, 1.0), c.score_power) * mix;
    if (best < 0 || s > best_score) {  // first maximum wins, like np.argmax
      best = static_cast<int>(k);
      best_score = s;
    }
  }
  const bool hit = best >= 0 && best_score >= c.accept;
  if (hit) {
    const Detection& d = dets[best];
    const double ncx = (static_cast<double>(d.x0) + d.x1) / 2, ncy = (static_cast<double>(d.y0) + d.y1) / 2;
    if (missed_ == 0) {
      const double g = c.velocity_gain;
      vx_ = (1 - g) * vx_ + g * (ncx - cx_ - dx);
      vy_ = (1 - g) * vy_ + g * (ncy - cy_ - dy);
    } else {
      vx_ = vy_ = 0;  // re-acquired after a gap: old velocity is stale
    }
    cx_ = ncx;
    cy_ = ncy;
    w_ = std::max(static_cast<double>(d.x1) - d.x0, 1.0);
    h_ = std::max(static_cast<double>(d.y1) - d.y0, 1.0);
    missed_ = 0;
    if (patches && has_template_ && best_score >= c.template_min && patch_valid(patches[best])) {
      const Patch& p = patches[best];
      Patch t;
      double norm = 0;
      for (int i = 0; i < kPatchLen; ++i) {
        t[i] = static_cast<float>((1 - c.template_lr) * template_[i] + c.template_lr * p[i]);
        norm += static_cast<double>(t[i]) * t[i];
      }
      norm = std::max(std::sqrt(norm), 1e-6);
      for (int i = 0; i < kPatchLen; ++i) template_[i] = static_cast<float>(t[i] / norm);
    }
  } else {
    cx_ = px;
    cy_ = py;
    ++missed_;
  }
  last_candidate_ = hit ? best_score : 0.0;
  presence_ = c.presence_decay * presence_ + (1 - c.presence_decay) * last_candidate_;
  const bool report = presence_ >= c.present && (hit || missed_ <= c.coast);
  FrameResult out;
  out.presence = presence_;
  if (report) out.box = box();
  return out;
}

}  // namespace tdt
