cmake_minimum_required(VERSION 3.16)
project(tdt_cpp CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)
find_package(nlohmann_json 3 REQUIRED)

# The tracker core: no model runtime needed, so it builds (and is tested) everywhere.
add_library(tdt_core src/tracker.cpp src/vision.cpp src/io.cpp)
target_include_directories(tdt_core PUBLIC include)
target_link_libraries(tdt_core PUBLIC ${OpenCV_LIBS} nlohmann_json::nlohmann_json)
target_compile_options(tdt_core PRIVATE -Wall -Wextra)

add_executable(tdt_track_cached apps/tdt_track_cached.cpp)
target_link_libraries(tdt_track_cached tdt_core)

enable_testing()
add_executable(tdt_tests tests/test_tracker.cpp)
target_link_libraries(tdt_tests tdt_core)
add_test(NAME tracker COMMAND tdt_tests)

# ONNX Runtime: prefer Microsoft's release tarball via -DONNXRUNTIME_ROOT=<unpacked folder>.
# Homebrew's build works but ran the detector about 2x slower (4x on one thread) on an M5 Max,
# most likely because it lacks the KleidiAI Arm kernels the official builds use; see cpp/README.md.
if(ONNXRUNTIME_ROOT)
  find_path(ORT_INCLUDE onnxruntime_cxx_api.h PATHS ${ONNXRUNTIME_ROOT}/include
            PATH_SUFFIXES onnxruntime onnxruntime/core/session NO_DEFAULT_PATH)
  find_library(ORT_LIB onnxruntime PATHS ${ONNXRUNTIME_ROOT}/lib NO_DEFAULT_PATH)
else()
  find_path(ORT_INCLUDE onnxruntime_cxx_api.h HINTS /opt/homebrew/include /usr/local/include
            PATH_SUFFIXES onnxruntime onnxruntime/core/session)
  find_library(ORT_LIB onnxruntime HINTS /opt/homebrew/lib /usr/local/lib)
endif()
if(ORT_INCLUDE AND ORT_LIB)
  message(STATUS "ONNX Runtime: ${ORT_LIB}")
  if(ORT_LIB MATCHES "homebrew|Cellar")
    message(WARNING "Using Homebrew's ONNX Runtime, which measured ~2x slower than the official build. "
                    "For speed numbers, pass -DONNXRUNTIME_ROOT=<onnxruntime-osx-arm64-x.y.z folder>.")
  endif()
  add_library(tdt_detector src/detector.cpp)
  target_include_directories(tdt_detector PUBLIC include ${ORT_INCLUDE})
  target_link_libraries(tdt_detector PUBLIC tdt_core ${ORT_LIB})
  add_executable(tdt_track apps/tdt_track.cpp)
  target_link_libraries(tdt_track tdt_detector)
  add_executable(tdt_bench apps/tdt_bench.cpp)
  target_link_libraries(tdt_bench tdt_detector)
  get_filename_component(ORT_LIB_DIR ${ORT_LIB} DIRECTORY)
  set_target_properties(tdt_track tdt_bench PROPERTIES BUILD_RPATH ${ORT_LIB_DIR})
else()
  message(STATUS "ONNX Runtime not found: building the tracker core and tdt_track_cached only")
endif()
