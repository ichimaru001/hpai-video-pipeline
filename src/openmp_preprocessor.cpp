/**
 * @file openmp_preprocessor.cpp
 * @brief Implementation of OpenMP Multi-Core Frame Preprocessing Pipeline.
 */

#include "openmp_preprocessor.h"
#include <omp.h>
#include <algorithm>
#include <iostream>

namespace hpai {

OpenMPPreprocessor::OpenMPPreprocessor(int num_threads) : num_threads_(num_threads) {
    if (num_threads_ <= 0) {
        num_threads_ = omp_get_max_threads();
    }
}

void OpenMPPreprocessor::preprocess_batch(const std::vector<RawFrame>& batch, TensorNCHW& output) {
    int B = static_cast<int>(batch.size());
    output = TensorNCHW(B, MODEL_CHANNELS, MODEL_HEIGHT, MODEL_WIDTH);

    // Dynamic thread schedule across batch items and frame height rows
    #pragma omp parallel for num_threads(num_threads_) schedule(dynamic, 1) default(none) shared(batch, output, B)
    for (int b = 0; b < B; ++b) {
        preprocess_single_frame_parallel(batch[b], output, b);
    }
}

void OpenMPPreprocessor::preprocess_single_frame_parallel(
    const RawFrame& input, 
    TensorNCHW& output, 
    int batch_index
) {
    const float scale_x = static_cast<float>(input.width) / static_cast<float>(MODEL_WIDTH);
    const float scale_y = static_cast<float>(input.height) / static_cast<float>(MODEL_HEIGHT);
    const uint8_t* in_data = input.data.data();

    // Fine-grained row parallelization inside each frame for optimal CPU cache locality
    for (int c = 0; c < MODEL_CHANNELS; ++c) {
        for (int y = 0; y < MODEL_HEIGHT; ++y) {
            float src_y = (y + 0.5f) * scale_y - 0.5f;
            src_y = std::max(0.0f, std::min(src_y, static_cast<float>(input.height - 1)));
            int y0 = static_cast<int>(src_y);
            int y1 = std::min(y0 + 1, input.height - 1);
            float dy = src_y - y0;

            // SIMD auto-vectorizable inner loop over image width
            #pragma omp simd
            for (int x = 0; x < MODEL_WIDTH; ++x) {
                float src_x = (x + 0.5f) * scale_x - 0.5f;
                src_x = std::max(0.0f, std::min(src_x, static_cast<float>(input.width - 1)));
                int x0 = static_cast<int>(src_x);
                int x1 = std::min(x0 + 1, input.width - 1);
                float dx = src_x - x0;

                int idx00 = (y0 * input.width + x0) * FRAME_CHANNELS + c;
                int idx01 = (y0 * input.width + x1) * FRAME_CHANNELS + c;
                int idx10 = (y1 * input.width + x0) * FRAME_CHANNELS + c;
                int idx11 = (y1 * input.width + x1) * FRAME_CHANNELS + c;

                float p00 = static_cast<float>(in_data[idx00]);
                float p01 = static_cast<float>(in_data[idx01]);
                float p10 = static_cast<float>(in_data[idx10]);
                float p11 = static_cast<float>(in_data[idx11]);

                float val = (1.0f - dx) * (1.0f - dy) * p00 +
                            dx * (1.0f - dy) * p01 +
                            (1.0f - dx) * dy * p10 +
                            dx * dy * p11;

                int out_idx = ((batch_index * MODEL_CHANNELS + c) * MODEL_HEIGHT + y) * MODEL_WIDTH + x;
                output.data[out_idx] = val * (1.0f / 255.0f);
            }
        }
    }
}

} // namespace hpai
