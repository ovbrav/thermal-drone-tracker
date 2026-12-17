// The Python tracker tests (tests/test_tracker.py), ported. Exact-parity checks against the Python
// tracker on real cached detections live in scripts/cpp_parity.py.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include "tdt/tracker.hpp"
#include "tdt/vision.hpp"

using namespace tdt;

static int failures = 0;
#define CHECK(cond)                                                \
  do {                                                             \
    if (!(cond)) {                                                 \
      std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond); \
      ++failures;                                                  \
    }                                                              \
  } while (0)

static Detection det(float x0, float y0, float x1, float y1, float s) { return {x0, y0, x1, y1, s}; }

static void follows_and_coasts_then_declares_absent() {
  TrackerConfig c;
  c.coast = 2;
  c.present = 0.2;
  c.camera_motion = false;
  SingleDroneTracker trk(c);
  trk.init({10, 10, 4, 4}, nullptr);
  for (int k = 1; k <= 5; ++k) {  // drone moves 2 px right per frame
    auto r = trk.update({det(10 + 2 * k, 10, 14 + 2 * k, 14, 0.9f)}, nullptr, 0, 0);
    CHECK(r.box && std::abs(r.box->x - (10 + 2 * k)) < 1e-6);
  }
  std::vector<bool> has;
  for (int k = 0; k < 8; ++k) has.push_back(trk.update({}, nullptr, 0, 0).box.has_value());
  CHECK(has[0] && has[1]);  // short dropout: coast on the predicted box
  CHECK(!has.back());       // long dropout: report absent
}

static void prefers_the_drone_over_a_far_distractor() {
  TrackerConfig c;
  c.camera_motion = false;
  SingleDroneTracker trk(c);
  trk.init({100, 100, 5, 5}, nullptr);
  auto r = trk.update({det(101, 100, 106, 105, 0.5f), det(300, 50, 305, 55, 0.7f)}, nullptr, 0, 0);
  CHECK(r.box && r.box->x == 101);
}

static void reacquires_far_away_after_a_long_gap() {
  TrackerConfig c;
  c.reacquire_after = 3;
  c.camera_motion = false;
  SingleDroneTracker trk(c);
  trk.init({100, 100, 5, 5}, nullptr);
  for (int k = 0; k < 5; ++k) trk.update({}, nullptr, 0, 0);
  FrameResult r;
  for (int k = 0; k < 4; ++k) r = trk.update({det(400, 300, 405, 305, 0.95f)}, nullptr, 0, 0);
  CHECK(r.box && r.box->x == 400);
}

static void patches_and_camera_shift() {
  cv::Mat img(128, 160, CV_8U, cv::Scalar(90));
  cv::randn(img, 90, 4);
  img(cv::Rect(50, 60, 6, 4)) += 70;
  Patch p = init_patch(img, {50, 60, 6, 4});
  double s = 0, n = 0;
  for (float v : p) s += v, n += double(v) * v;
  CHECK(std::abs(s) < 1e-3 && std::abs(n - 1) < 1e-4);  // zero-mean, unit-norm
  CHECK(!patch_valid(init_patch(img, {500, 500, 5, 5})));  // off-image: no patch
  cv::Mat shifted;
  const double m[6] = {1, 0, 6, 0, 1, -4};  // OpenCV 5 has no Mat_ comma initializer
  const cv::Mat M = cv::Mat(2, 3, CV_64F, const_cast<double*>(m)).clone();
  cv::warpAffine(img, shifted, M, img.size(), cv::INTER_NEAREST, cv::BORDER_REFLECT);
  auto [dx, dy] = camera_shift(img, shifted);
  CHECK(std::abs(dx - 6) < 1.0 && std::abs(dy + 4) < 1.0);
}

int main() {
  follows_and_coasts_then_declares_absent();
  prefers_the_drone_over_a_far_distractor();
  reacquires_far_away_after_a_long_gap();
  patches_and_camera_shift();
  std::printf(failures ? "%d check(s) failed\n" : "all tracker tests passed\n", failures);
  return failures ? 1 : 0;
}
