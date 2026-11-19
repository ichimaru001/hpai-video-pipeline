/**
 * @file openmp_preprocessor.h
 * @brief Multi-Core Accelerated Ingestion and Preprocessing via OpenMP.
 *        Stage 1 of the HPAI Supercomputing Pipeline.
 */

#ifndef OPENMP_PREPROCESSOR_H
#define OPENMP_PREPROCESSOR_H

#include "common.h"
#include <vector>

namespace hpai {

class OpenMPPreprocessor {
public:
    OpenMPPreprocessor(int num_threads = 0);
    ~OpenMPPreprocessor() = default;

    /**
     * @brief Parallel batch preprocessing using OpenMP multi-threading.
     *        Executes bilinear resizing (1080p -> 224x224) and Float32 normalization
     *        simultaneously across all available CPU cores.
     * 
     * @param batch Vector of input raw 1080p frames.
     * @param output Output float32 NCHW tensor buffer.
     */
    void preprocess_batch(const std::vector<RawFrame>& batch, TensorNCHW& output);

    int get_num_threads() const { return num_threads_; }

private:
    int num_threads_;

    void preprocess_single_frame_parallel(
        const RawFrame& input, 
        TensorNCHW& output, 
        int batch_index
    );
};

} // namespace hpai

#endif // OPENMP_PREPROCESSOR_H
