/**
 * @file cpu_baseline.cpp
 * @brief Implementation of Sequential CPU Reference Baseline (Without HPC).
 */

#include "cpu_baseline.h"
#include <cmath>
#include <algorithm>
#include <cstring>

namespace hpai {

CPUBaselinePipeline::CPUBaselinePipeline() {
    init_deterministic_weights();
}

void CPUBaselinePipeline::init_deterministic_weights() {
    // 32 output channels, 3 input channels, 3x3 kernel
    int conv_elements = CONV_OUT_CHANNELS * MODEL_CHANNELS * CONV_KERNEL_SIZE * CONV_KERNEL_SIZE;
    conv_weights_.resize(conv_elements);
    conv_bias_.resize(CONV_OUT_CHANNELS);

    // Initialize with standard Xavier/Kaiming deterministic pseudo-random values
    for (int i = 0; i < conv_elements; ++i) {
        conv_weights_[i] = 0.1f * std::sin(static_cast<float>(i + 1) * 0.37f);
    }
    for (int i = 0; i < CONV_OUT_CHANNELS; ++i) {
        conv_bias_[i] = 0.05f * std::cos(static_cast<float>(i + 1) * 0.81f);
    }

    // Dense weights for high-level classification/congestion regression
    int dense_elements = 64 * 16;
    dense_weights_.resize(dense_elements);
    for (int i = 0; i < dense_elements; ++i) {
        dense_weights_[i] = 0.05f * std::sin(static_cast<float>(i + 1) * 0.19f);
    }
}

void CPUBaselinePipeline::preprocess_frame(const RawFrame& input, TensorNCHW& output, int batch_index) {
    const float scale_x = static_cast<float>(input.width) / static_cast<float>(MODEL_WIDTH);
    const float scale_y = static_cast<float>(input.height) / static_cast<float>(MODEL_HEIGHT);
    const uint8_t* in_data = input.data.data();

    // Loop through each channel and pixel sequentially
    for (int c = 0; c < MODEL_CHANNELS; ++c) {
        for (int y = 0; y < MODEL_HEIGHT; ++y) {
            float src_y = (y + 0.5f) * scale_y - 0.5f;
            src_y = std::max(0.0f, std::min(src_y, static_cast<float>(input.height - 1)));
            int y0 = static_cast<int>(src_y);
            int y1 = std::min(y0 + 1, input.height - 1);
            float dy = src_y - y0;

            for (int x = 0; x < MODEL_WIDTH; ++x) {
                float src_x = (x + 0.5f) * scale_x - 0.5f;
                src_x = std::max(0.0f, std::min(src_x, static_cast<float>(input.width - 1)));
                int x0 = static_cast<int>(src_x);
                int x1 = std::min(x0 + 1, input.width - 1);
                float dx = src_x - x0;

                // 4 neighboring pixels
                int idx00 = (y0 * input.width + x0) * FRAME_CHANNELS + c;
                int idx01 = (y0 * input.width + x1) * FRAME_CHANNELS + c;
                int idx10 = (y1 * input.width + x0) * FRAME_CHANNELS + c;
                int idx11 = (y1 * input.width + x1) * FRAME_CHANNELS + c;

                float p00 = static_cast<float>(in_data[idx00]);
                float p01 = static_cast<float>(in_data[idx01]);
                float p10 = static_cast<float>(in_data[idx10]);
                float p11 = static_cast<float>(in_data[idx11]);

                // Bilinear interpolation
                float val = (1.0f - dx) * (1.0f - dy) * p00 +
                            dx * (1.0f - dy) * p01 +
                            (1.0f - dx) * dy * p10 +
                            dx * dy * p11;

                // Normalize [0.0, 1.0] and store into NCHW layout
                int out_idx = ((batch_index * MODEL_CHANNELS + c) * MODEL_HEIGHT + y) * MODEL_WIDTH + x;
                output.data[out_idx] = val / 255.0f;
            }
        }
    }
}

void CPUBaselinePipeline::conv2d(
    const TensorNCHW& input, 
    const std::vector<float>& weights, 
    const std::vector<float>& bias,
    TensorNCHW& output
) {
    const int B = input.batch_size;
    const int C_in = input.channels;
    const int H = input.height;
    const int W = input.width;
    const int C_out = CONV_OUT_CHANNELS;
    const int K = CONV_KERNEL_SIZE;
    const int pad = CONV_PADDING;

    output = TensorNCHW(B, C_out, H, W);

    // Standard 6-nested loops for 2D convolution (No OpenMP, strictly single-threaded)
    for (int b = 0; b < B; ++b) {
        for (int co = 0; co < C_out; ++co) {
            float b_val = bias[co];
            for (int y = 0; y < H; ++y) {
                for (int x = 0; x < W; ++x) {
                    float sum = b_val;

                    for (int ci = 0; ci < C_in; ++ci) {
                        for (int ky = 0; ky < K; ++ky) {
                            int in_y = y - pad + ky;
                            if (in_y < 0 || in_y >= H) continue;

                            for (int kx = 0; kx < K; ++kx) {
                                int in_x = x - pad + kx;
                                if (in_x < 0 || in_x >= W) continue;

                                int in_idx = ((b * C_in + ci) * H + in_y) * W + in_x;
                                int w_idx = ((co * C_in + ci) * K + ky) * K + kx;
                                sum += input.data[in_idx] * weights[w_idx];
                            }
                        }
                    }

                    int out_idx = ((b * C_out + co) * H + y) * W + x;
                    output.data[out_idx] = sum;
                }
            }
        }
    }
}

void CPUBaselinePipeline::relu_and_maxpool2x2(const TensorNCHW& input, TensorNCHW& output) {
    const int B = input.batch_size;
    const int C = input.channels;
    const int H_in = input.height;
    const int W_in = input.width;
    const int H_out = H_in / 2;
    const int W_out = W_in / 2;

    output = TensorNCHW(B, C, H_out, W_out);

    for (int b = 0; b < B; ++b) {
        for (int c = 0; c < C; ++c) {
            for (int y = 0; y < H_out; ++y) {
                for (int x = 0; x < W_out; ++x) {
                    int in_y0 = y * 2;
                    int in_y1 = in_y0 + 1;
                    int in_x0 = x * 2;
                    int in_x1 = in_x0 + 1;

                    int idx00 = ((b * C + c) * H_in + in_y0) * W_in + in_x0;
                    int idx01 = ((b * C + c) * H_in + in_y0) * W_in + in_x1;
                    int idx10 = ((b * C + c) * H_in + in_y1) * W_in + in_x0;
                    int idx11 = ((b * C + c) * H_in + in_y1) * W_in + in_x1;

                    // ReLU on all 4 inputs
                    float v00 = std::max(0.0f, input.data[idx00]);
                    float v01 = std::max(0.0f, input.data[idx01]);
                    float v10 = std::max(0.0f, input.data[idx10]);
                    float v11 = std::max(0.0f, input.data[idx11]);

                    // Max pooling
                    float max_val = std::max({v00, v01, v10, v11});

                    int out_idx = ((b * C + c) * H_out + y) * W_out + x;
                    output.data[out_idx] = max_val;
                }
            }
        }
    }
}

void CPUBaselinePipeline::gemm_sequential(
    int M, int N, int K,
    float alpha,
    const float* A, int lda,
    const float* B, int ldb,
    float beta,
    float* C, int ldc
) {
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < K; ++k) {
                sum += A[i * lda + k] * B[k * ldb + j];
            }
            if (beta == 0.0f) {
                C[i * ldc + j] = alpha * sum;
            } else {
                C[i * ldc + j] = alpha * sum + beta * C[i * ldc + j];
            }
        }
    }
}

FrameDetectionResult CPUBaselinePipeline::run_batch(
    const std::vector<RawFrame>& batch,
    TensorNCHW& final_activations
) {
    int B = static_cast<int>(batch.size());
    TensorNCHW preprocessed(B, MODEL_CHANNELS, MODEL_HEIGHT, MODEL_WIDTH);

    // 1. Sequential preprocessing
    for (int i = 0; i < B; ++i) {
        preprocess_frame(batch[i], preprocessed, i);
    }

    // 2. Sequential 2D convolution
    TensorNCHW conv_out;
    conv2d(preprocessed, conv_weights_, conv_bias_, conv_out);

    // 3. Sequential ReLU + MaxPool
    relu_and_maxpool2x2(conv_out, final_activations);

    // 4. Compute simple traffic congestion metric based on activation energy
    FrameDetectionResult result;
    result.frame_id = batch.empty() ? 0 : batch[0].frame_id;
    result.camera_id = batch.empty() ? 0 : batch[0].camera_id;

    double energy_sum = 0.0;
    size_t count = final_activations.total_elements();
    for (size_t i = 0; i < count; ++i) {
        energy_sum += final_activations.data[i];
    }

    result.congestion_index = static_cast<float>(std::min(1.0, energy_sum / (count * 0.5)));
    result.num_vehicles = static_cast<int>(result.congestion_index * 20.0f);

    return result;
}

} // namespace hpai
