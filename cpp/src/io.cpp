#include "tdt/io.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <stdexcept>

#include <nlohmann/json.hpp>

namespace fs = std::filesystem;

namespace tdt {

Sequence load_sequence(const fs::path& dir) {
  std::ifstream f(dir / "IR_label.json");
  if (!f) throw std::runtime_error("no IR_label.json in " + dir.string());
  const nlohmann::json label = nlohmann::json::parse(f);
  const char* key = label.contains("gt_rect") ? "gt_rect" : label.contains("gt") ? "gt" : nullptr;
  if (!key) throw std::runtime_error("unknown label keys in " + dir.string());
  Sequence s;
  s.name = dir.filename().string();
  for (const auto& e : fs::directory_iterator(dir))
    if (e.path().extension() == ".jpg") s.frames.push_back(e.path());
  std::sort(s.frames.begin(), s.frames.end());
  const auto& boxes = label.at(key);
  if (boxes.size() != s.frames.size())
    throw std::runtime_error(s.name + ": frame and box counts differ");
  for (const auto& b : boxes) {
    if (b.size() == 4)
      s.boxes.push_back(Box{b[0].get<double>(), b[1].get<double>(), b[2].get<double>(), b[3].get<double>()});
    else
      s.boxes.push_back(std::nullopt);
  }
  if (label.contains("exist"))
    for (const auto& e : label.at("exist")) s.exist.push_back(static_cast<int>(e.get<double>()));
  else
    for (const auto& b : s.boxes) s.exist.push_back(b ? 1 : 0);
  return s;
}

std::vector<fs::path> list_sequences(const fs::path& split_dir) {
  std::vector<fs::path> out;
  for (const auto& e : fs::directory_iterator(split_dir))
    if (e.is_directory() && fs::exists(e.path() / "IR_label.json")) out.push_back(e.path());
  std::sort(out.begin(), out.end());
  return out;
}

void write_results(const fs::path& path, const std::vector<std::optional<Box>>& boxes) {
  if (path.has_parent_path()) fs::create_directories(path.parent_path());
  std::ofstream f(path);
  auto num = [](double v) {
    char buf[64];
    double r = std::round(v * 1000.0) / 1000.0;
    if (r == 0) r = 0;  // no "-0"
    std::snprintf(buf, sizeof buf, "%.3f", r);
    std::string s(buf);
    while (s.back() == '0') s.pop_back();  // 12.500 -> 12.5, 3.000 -> 3.
    if (s.back() == '.') s.push_back('0');
    return s;
  };
  f << "{\"res\": [";
  for (size_t i = 0; i < boxes.size(); ++i) {
    if (i) f << ", ";
    if (!boxes[i]) {
      f << "[]";
      continue;
    }
    const Box& b = *boxes[i];
    f << '[' << num(b.x) << ", " << num(b.y) << ", " << num(b.w) << ", " << num(b.h) << ']';
  }
  f << "]}";
}

namespace {
template <class T>
void read_into(std::ifstream& f, T* dst, size_t n, const fs::path& p) {
  f.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(n * sizeof(T)));
  if (!f) throw std::runtime_error("truncated cache " + p.string());
}
}  // namespace

DetectionCache load_tdc(const fs::path& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path.string());
  char magic[4];
  read_into(f, magic, 4, path);
  if (std::string(magic, 4) != "TDC1") throw std::runtime_error("not a TDC1 cache: " + path.string());
  int32_t nf = 0, nd = 0;
  read_into(f, &nf, 1, path);
  read_into(f, &nd, 1, path);
  DetectionCache c;
  c.n_frames = nf;
  std::vector<int64_t> off(nf + 1);
  read_into(f, off.data(), off.size(), path);
  c.offsets.assign(off.begin(), off.end());
  std::vector<float> boxes(static_cast<size_t>(nd) * 4), scores(nd), shifts(static_cast<size_t>(nf) * 2);
  std::vector<double> ib(4);
  read_into(f, boxes.data(), boxes.size(), path);
  read_into(f, scores.data(), scores.size(), path);
  c.patches.resize(nd);
  for (auto& p : c.patches) read_into(f, p.data(), p.size(), path);
  read_into(f, shifts.data(), shifts.size(), path);
  read_into(f, c.template_patch.data(), c.template_patch.size(), path);
  read_into(f, ib.data(), 4, path);
  c.dets.resize(nd);
  for (int k = 0; k < nd; ++k)
    c.dets[k] = {boxes[4 * k], boxes[4 * k + 1], boxes[4 * k + 2], boxes[4 * k + 3], scores[k]};
  c.shifts.resize(nf);
  for (int i = 0; i < nf; ++i) c.shifts[i] = {shifts[2 * i], shifts[2 * i + 1]};
  c.init_box = {ib[0], ib[1], ib[2], ib[3]};
  return c;
}

void save_tdc(const fs::path& path, const DetectionCache& c) {
  if (path.has_parent_path()) fs::create_directories(path.parent_path());
  std::ofstream f(path, std::ios::binary);
  auto put = [&](const void* p, size_t bytes) { f.write(static_cast<const char*>(p), static_cast<std::streamsize>(bytes)); };
  const int32_t nf = c.n_frames, nd = static_cast<int32_t>(c.dets.size());
  put("TDC1", 4);
  put(&nf, 4);
  put(&nd, 4);
  std::vector<int64_t> off(c.offsets.begin(), c.offsets.end());
  put(off.data(), off.size() * 8);
  std::vector<float> boxes, scores, shifts;
  for (const Detection& d : c.dets) {
    boxes.insert(boxes.end(), {d.x0, d.y0, d.x1, d.y1});
    scores.push_back(d.score);
  }
  for (const auto& s : c.shifts) shifts.insert(shifts.end(), {s.first, s.second});
  put(boxes.data(), boxes.size() * 4);
  put(scores.data(), scores.size() * 4);
  for (const Patch& p : c.patches) put(p.data(), sizeof(float) * kPatchLen);
  put(shifts.data(), shifts.size() * 4);
  put(c.template_patch.data(), sizeof(float) * kPatchLen);
  const double ib[4] = {c.init_box.x, c.init_box.y, c.init_box.w, c.init_box.h};
  put(ib, sizeof ib);
}

}  // namespace tdt
