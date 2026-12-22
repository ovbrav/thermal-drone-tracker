# C++ edge tracker

This is a C++17 version of the whole tracker, from JPEG frames to a box or "absent" for each frame. It runs
the RF-DETR detector through **ONNX Runtime on the CPU** and needs no Python or PyTorch at run time.
The goal is the same answers as the Python pipeline on hardware without a GPU.

| | |
|---|---|
| Tracker, C++ vs Python, all 90 val sequences, same detections | **73.65 vs 73.65 mSA**, 0 of 94,711 frames differ |
| Full pipeline in C++ vs Python, 10 val sequences (11,296 frames) | **72.19 vs 72.19 mSA**, same present/absent call on every frame |
| Speed, full model (896 px, fp32), 6 CPU threads, M5 Max | **3.8 fps** end to end (264 ms per frame, of which 260 ms is the network) |
| Speed, 672 px model, 6 threads | **8.0 fps** detector, for −0.68 mSA |
| The tracker itself | 0.55 µs per frame; the camera-pan estimate and appearance patches add about 0.7 ms |

Numbers are in `results/summary/cpp_edge.json`. All of them are on the val split. The test set was not re-run.

## What's in it

```
cpp/
  include/tdt/  src/
    tracker      SingleDroneTracker + TrackerConfig, a line-for-line port of tdt/tracker.py
    vision       16x16 appearance patches and the phase-correlation camera shift (OpenCV)
    detector     RF-DETR in ONNX Runtime; reproduces rfdetr's predict() pre- and post-processing
    io           dataset folders, toolkit JSON result files, cached-detection files (.tdc)
  apps/
    tdt_track         frames -> detector -> tracker -> result files + timing.json
    tdt_track_cached  the tracker on detections cached by the Python pipeline (parity check)
    tdt_bench         detector latency at several thread counts
  tests/        the Python tracker tests, ported
  scripts/      npz_to_tdc.py, cpp_parity.py, compare_e2e.py, make_synth_caches.py
```

The tracker core (`tdt_core`) needs only OpenCV and nlohmann-json. CI builds it on every push, runs the
tests, and checks that the C++ and Python trackers give identical results frame for frame on
synthetic sequences (`.github/workflows/tests.yml`, job `cpp`).

## Build

```bash
# macOS
brew install cmake opencv nlohmann-json
# Ubuntu
sudo apt-get install cmake libopencv-dev nlohmann-json3-dev

# ONNX Runtime: use Microsoft's release build (see "Which ONNX Runtime" below)
ORT=onnxruntime-osx-arm64-1.32.0        # Linux x86-64: ORT=onnxruntime-linux-x64-1.32.0
curl -LO https://github.com/microsoft/onnxruntime/releases/download/v1.32.0/$ORT.tgz
tar xzf $ORT.tgz

# from the repository root
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release -DONNXRUNTIME_ROOT=$PWD/$ORT
cmake --build cpp/build -j 6
ctest --test-dir cpp/build
```

Without ONNX Runtime the build still produces the tracker core, the tests and `tdt_track_cached`.

## Export the detector

Needs Python 3.12+ with the main `requirements.txt` plus the ONNX packages, and the public weights:

```bash
pip install -r requirements.txt "rfdetr[onnx]==1.13.1" onnxruntime
curl -L --create-dirs -o models/thermal-drone-tracker-rfdetr-large.pth \
  https://huggingface.co/ovbrav/thermal-drone-tracker/resolve/main/thermal-drone-tracker-rfdetr-large.pth
```

```python
import rfdetr
m = rfdetr.RFDETRLarge(pretrain_weights="models/thermal-drone-tracker-rfdetr-large.pth", resolution=896,
                       num_classes=1, device="cpu")
m.export(output_dir="onnx", opset_version=17)                      # 896 x 896, 126 MB
m.export(output_dir="onnx672", opset_version=17, shape=(672, 672))  # faster, slightly less accurate
```

On three val frames the exported model matched PyTorch's `predict()` to 4e-7 in score and 6e-5 px in box.
The C++ preprocessing follows rfdetr 1.13 exactly. It converts RGB to float in [0, 1] **before** the bilinear stretch to
the square input, with no letterbox, then applies ImageNet mean/std. Postprocessing is a sigmoid, then the top 300
(query, class) pairs, then boxes scaled to the frame and clamped. The C++ detector reads the input size from the
model, so the 672 model needs no code change.

INT8 (dynamic quantization, 44 MB):
`python -c "from onnxruntime.quantization import quantize_dynamic as q, QuantType as T; q('onnx/rfdetr-large.onnx', 'onnx/rfdetr-large-int8.onnx', weight_type=T.QInt8)"`

## Run

```bash
# whole split, or a spread-out subset (--stride 9 = every 9th sequence)
cpp/build/tdt_track --model onnx/rfdetr-large.onnx --split-dir ~/datasets/AntiUAV410/val --stride 9 \
    --config configs/tracker_tuned.json --threads 6 --out results/cpp/val --save-tdc results/cpp/val_tdc

# the Python pipeline's detections on the same split (slow without a GPU); CACHE_DIR below is
# caches/py/AntiUAV410/val
python -m tdt.detect --root ~/datasets/AntiUAV410 --split val --name py --out caches \
    --weights models/thermal-drone-tracker-rfdetr-large.pth

# score it against the Python pipeline on the same sequences
python cpp/scripts/compare_e2e.py --root ~/datasets/AntiUAV410 --split val --cpp-results results/cpp/val \
    --cpp-tdc results/cpp/val_tdc --cache CACHE_DIR --config configs/tracker_tuned.json --out compare.json

# tracker-only parity on every val sequence, from the Python detection caches
python cpp/scripts/cpp_parity.py --root ~/datasets/AntiUAV410 --split val --cache CACHE_DIR \
    --config configs/tracker_tuned.json --bin cpp/build/tdt_track_cached --work /tmp/parity

# detector latency
cpp/build/tdt_bench --model onnx/rfdetr-large.onnx --frames-dir ~/datasets/AntiUAV410/val/<seq> --threads 1,2,4,6
```

The result files use the same JSON format as the Python pipeline, so `scripts/verify_official.sh` and the
official toolkits read them unchanged.

## Results

**Parity.** The tracker was checked in two steps.

1. Both trackers got the same cached detections on all 90 val sequences. Every frame matched, and both scored 73.65 mSA.
2. The C++ program ran on its own from JPEG frames on 10 val sequences (every 9th, 11,296 frames). It scored 72.19 mSA,
   the same as the Python pipeline on those sequences. Its present/absent call was the same on every frame. The top
   detection differed from PyTorch's by a median of 3e-5 px, at most 0.026 px.

**Edge versions** (same 10 sequences):

| Model | mSA | vs Python | Same present/absent call | Detector, 6 threads |
|---|---|---|---|---|
| fp32, 896 px | 72.19 | 0.00 | 100% | 272 ms (3.7 fps) |
| INT8 dynamic, 896 px | 71.92 | −0.27 | 98.3% | 235 ms (4.3 fps) |
| fp32, 672 px | 71.51 | −0.68 | 97.1% | 123 ms (8.1 fps) |

On this CPU INT8 is barely faster than fp32 and costs accuracy, so fp32 at 896 is the default. 672 px roughly doubles the speed for
under a point of accuracy, which is the better trade on slower hardware.

**Latency by thread count**, detector only, p50 ms (Apple M5 Max CPU, 640x512 frames, 30 runs after 5 warm-ups):

| Model | 1 thread | 2 | 4 | 6 |
|---|---|---|---|---|
| fp32, 896 | 607 | 517 | 319 | 272 |
| INT8, 896 | 647 | 482 | 292 | 235 |
| fp32, 672 | 280 | 236 | 144 | 123 |

The rest of the pipeline is small: decoding takes 2.6 ms per frame, preprocessing 0.7 ms, and patches, camera shift and the tracker
0.7 ms together. Almost all of the time is the network, so a smaller detector or an accelerator (Core ML, TensorRT on a Jetson)
is the next speed-up. The tracker code would not change.

## Which ONNX Runtime

Same model, same frames, same session settings:

| ONNX Runtime 1.32.0 | 1 thread | 6 threads |
|---|---|---|
| Official build (the library in the pip wheel) | 607 ms | 272 ms |
| Homebrew bottle | 2,714 ms | 561 ms |

The Homebrew build gives the same outputs, but it runs about 4.5x slower on one thread and 2x slower on six. A profile of the official build
shows its matrix multiplies in Arm's KleidiAI kernels, which the Homebrew build most likely lacks. CMake warns when it falls back to Homebrew.
On macOS, `DYLD_LIBRARY_PATH` is dropped for programs started through `caffeinate`, so a run wrapped that way can quietly load a
different library. Keep the Mac awake with `caffeinate -i -w <pid>` instead.

## Limits

* Checked on val only: all 90 sequences for the tracker, and 10 for the full pipeline. The Anti-UAV410 test number (71.02) comes from the
  Python pipeline. The C++ pipeline is expected to reproduce it but was not run on test.
* The INT8 and 672 rows were scored with the Homebrew library. Their accuracy does not depend on which build runs them (only the
  speed does), and their speeds above were measured with the official build.
* Only one machine was measured. A Raspberry Pi or Jetson CPU will be several times slower. The 672 px model, or the detector on
  that device's accelerator, is the realistic edge setup.
