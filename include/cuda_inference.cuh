/**
 * @file cuda_inference.cuh
 * @brief CUDA Accelerated Inference Engine Header.
 *        Implements Stage 2: Shared-Memory Tiled 2D Convolution and GEMM.
 */

#ifndef CUDA_INFERENCE_CUH
#define CUDA_INFERENCE_CUH

#include "common.h"
#include <vector>

namespace hpai {

class CUDAInferenceEngine {
public:
    CUDAInferenceEngine();
    ~CUDAInferenceEngine();

    /**
     * @brief Initialize GPU device memory, CUDA streams, and load model weights.
     */
    bool initialize(
        const std::vector<float>& conv_weights,
        const std::vector<float>& conv_bias,
        int max_batch_size = 32
    );

    /**
     * @brief Execute accelerated forward inference on input batch tensor.
     *        Preprocessed host memory -> Pinned transfer -> Shared-memory Tiled Conv2D
     *        -> Tiled ReLU + MaxPool -> Device-to-Host transfer.
     * 
     * @param h_input Preprocessed NCHW input tensor from OpenMP stage.
     * @param h_output Resulting activation tensor copied back to Host.
     * @param kernel_time_ms Output pointer to measure exact CUDA kernel time via cudaEvents.
     */
    bool forward_batch(
        const TensorNCHW& h_input,
        TensorNCHW& h_output,
        float* kernel_time_ms = nullptr
    );

    /**
     * @brief Direct Tiled GEMM Matrix Multiplication kernel benchmark.
     *        C = A * B using 16x16 shared memory tiles and __syncthreads().
     */
    bool benchmark_tiled_gemm(
        int M, int N, int K,
        const std::vector<float>& h_A,
        const std::vector<float>& h_B,
        std::vector<float>& h_C,
        float* kernel_time_ms = nullptr
    );

    void synchronize();
    void cleanup();

    bool is_gpu_available() const { return gpu_available_; }
    std::string get_device_name() const { return device_name_; }

private:
    bool gpu_available_;
    std::string device_name_;
    int max_batch_size_;

    // Device pointers
    float* d_input_;
    float* d_conv_weights_;
    float* d_conv_bias_;
    float* d_conv_output_;
    float* d_pool_output_;

    // CUDA Stream and Events
    void* cuda_stream_;
    void* start_event_;
    void* stop_event_;
};

} // namespace hpai

#endif // CUDA_INFERENCE_CUH
