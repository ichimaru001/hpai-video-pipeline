/**
 * @file cpu_baseline.h
 * @brief Plain Sequential CPU Reference Implementation (Without HPC).
 *        Processes frames one-by-one using single-threaded nested loops.
 */

#ifndef CPU_BASELINE_H
#define CPU_BASELINE_H

#include "common.h"

namespace hpai {

class CPUBaselinePipeline {
public:
    CPUBaselinePipeline();
    ~CPUBaselinePipeline() = default;

    /**
     * @brief Preprocesses a single raw frame: Bilinear interpolation from
     *        1920x1080 -> 224x224 and normalization to [0.0, 1.0].
     *        Single-threaded sequential CPU implementation.
     */
    void preprocess_frame(const RawFrame& input, TensorNCHW& output, int batch_index);

    /**
     * @brief 2D Convolution Layer (Single-threaded nested loops)
     *        Input: [B, C_in, H, W]
     *        Filter: [C_out, C_in, K, K]
     *        Output: [B, C_out, H, W]
     */
    void conv2d(
        const TensorNCHW& input, 
        const std::vector<float>& weights, 
        const std::vector<float>& bias,
        TensorNCHW& output
    );

    /**
     * @brief ReLU Activation + 2x2 Max Pooling (Single-threaded)
     */
    void relu_and_maxpool2x2(const TensorNCHW& input, TensorNCHW& output);

    /**
     * @brief General Matrix Multiply (GEMM) in standard O(M*N*K) triple loop.
     *        C = alpha * A * B + beta * C
     */
    void gemm_sequential(
        int M, int N, int K,
        float alpha,
        const float* A, int lda,
        const float* B, int ldb,
        float beta,
        float* C, int ldc
    );

    /**
     * @brief Run complete end-to-end sequential baseline on a batch of frames.
     */
    FrameDetectionResult run_batch(
        const std::vector<RawFrame>& batch,
        TensorNCHW& final_activations
    );

    // Filter weights and biases
    const std::vector<float>& get_conv_weights() const { return conv_weights_; }
    const std::vector<float>& get_conv_bias() const { return conv_bias_; }
    const std::vector<float>& get_dense_weights() const { return dense_weights_; }

private:
    std::vector<float> conv_weights_; // [32, 3, 3, 3] = 864 floats
    std::vector<float> conv_bias_;    // [32]
    std::vector<float> dense_weights_; // [112*112*32, 16]

    void init_deterministic_weights();
};

} // namespace hpai

#endif // CPU_BASELINE_H
