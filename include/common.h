/**
 * @file common.h
 * @brief Common data structures, configuration, and timing utilities for
 *        HPAI Smart City Traffic Video Analytics Benchmark.
 */

#ifndef COMMON_H
#define COMMON_H

#include <iostream>
#include <vector>
#include <string>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <algorithm>

namespace hpai {

// Standard Video Dimensions for Smart City Traffic Feeds (1080p)
constexpr int FRAME_WIDTH        = 1920;
constexpr int FRAME_HEIGHT       = 1080;
constexpr int FRAME_CHANNELS     = 3; // RGB
constexpr int FRAME_PIXELS       = FRAME_WIDTH * FRAME_HEIGHT;
constexpr int FRAME_RAW_BYTES    = FRAME_PIXELS * FRAME_CHANNELS;

// Preprocessed Model Input Dimensions (Standard CNN Tensor size)
constexpr int MODEL_WIDTH        = 224;
constexpr int MODEL_HEIGHT       = 224;
constexpr int MODEL_CHANNELS     = 3;
constexpr int MODEL_TENSOR_SIZE  = MODEL_CHANNELS * MODEL_HEIGHT * MODEL_WIDTH;

// Default Convolution & GEMM Specifications
constexpr int CONV_KERNEL_SIZE   = 3;
constexpr int CONV_PADDING       = 1;
constexpr int CONV_STRIDE        = 1;
constexpr int CONV_OUT_CHANNELS  = 32;
constexpr int TILE_DIM           = 16; // CUDA Shared Memory Tile (16x16)

// Correctness Verification Tolerance
constexpr float VERIFICATION_TOLERANCE = 1e-4f;

/**
 * @brief Raw RGB Frame container (8-bit per channel)
 */
struct RawFrame {
    int width;
    int height;
    int channels;
    int frame_id;
    int camera_id;
    std::vector<uint8_t> data;

    RawFrame() : width(FRAME_WIDTH), height(FRAME_HEIGHT), channels(FRAME_CHANNELS), frame_id(0), camera_id(0) {
        data.resize(FRAME_RAW_BYTES, 0);
    }

    RawFrame(int w, int h, int c, int fid, int cid) 
        : width(w), height(h), channels(c), frame_id(fid), camera_id(cid) {
        data.resize(w * h * c, 0);
    }
};

/**
 * @brief High-precision NCHW Tensor (Float32 normalized [0.0, 1.0])
 */
struct TensorNCHW {
    int batch_size;
    int channels;
    int height;
    int width;
    std::vector<float> data;

    TensorNCHW() : batch_size(0), channels(0), height(0), width(0) {}

    TensorNCHW(int b, int c, int h, int w) 
        : batch_size(b), channels(c), height(h), width(w) {
        data.resize(b * c * h * w, 0.0f);
    }

    size_t total_elements() const {
        return static_cast<size_t>(batch_size) * channels * height * width;
    }

    size_t byte_size() const {
        return total_elements() * sizeof(float);
    }
};

/**
 * @brief Detected Object / Vehicle Bounding Box
 */
struct BoundingBox {
    float x_min;
    float y_min;
    float x_max;
    float y_max;
    float confidence;
    int class_id; // 0: Car, 1: Bus, 2: Truck, 3: Motorcycle
};

/**
 * @brief Aggregated Frame Detection Result
 */
struct FrameDetectionResult {
    int frame_id;
    int camera_id;
    int num_vehicles;
    float congestion_index; // Normalized [0.0, 1.0] traffic density
    std::vector<BoundingBox> boxes;
};

/**
 * @brief Benchmark Metric Recorder
 */
struct BenchmarkMetrics {
    std::string mode_name;
    int total_frames;
    int num_cameras;
    int batch_size;
    double total_time_sec;
    double preprocess_time_sec;
    double inference_time_sec;
    double aggregation_time_sec;
    double frames_per_second;
    double gflops;
    double max_numerical_error;
    bool verification_passed;
};

/**
 * @brief High-resolution wall-clock timer
 */
class ScopedTimer {
public:
    ScopedTimer(double* output_seconds) : out_(output_seconds) {
        start_ = std::chrono::high_resolution_clock::now();
    }
    ~ScopedTimer() {
        auto end = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double> diff = end - start_;
        if (out_) *out_ = diff.count();
    }
private:
    double* out_;
    std::chrono::time_point<std::chrono::high_resolution_clock> start_;
};

inline double get_timestamp_ms() {
    auto now = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<double, std::milli>(now.time_since_epoch()).count();
}

} // namespace hpai

#endif // COMMON_H
