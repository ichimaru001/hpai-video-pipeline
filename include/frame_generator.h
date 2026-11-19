/**
 * @file frame_generator.h
 * @brief Procedural 1080p Smart City Traffic Frame Generator and Video Loader.
 */

#ifndef FRAME_GENERATOR_H
#define FRAME_GENERATOR_H

#include "common.h"
#include <memory>
#include <string>

namespace hpai {

class VideoStreamSource {
public:
    virtual ~VideoStreamSource() = default;
    virtual bool get_next_frame(RawFrame& frame) = 0;
    virtual void reset() = 0;
    virtual int get_total_frames() const = 0;
    virtual int get_camera_id() const = 0;
};

/**
 * @brief Zero-dependency Procedural Traffic Stream Generator.
 *        Simulates a continuous 1080p surveillance feed with moving vehicles,
 *        road markings, and realistic pixel variance.
 */
class SyntheticTrafficGenerator : public VideoStreamSource {
public:
    SyntheticTrafficGenerator(int camera_id, int num_frames = 300, uint32_t seed = 42);
    ~SyntheticTrafficGenerator() override = default;

    bool get_next_frame(RawFrame& frame) override;
    void reset() override;
    int get_total_frames() const override { return total_frames_; }
    int get_camera_id() const override { return camera_id_; }

    // Generates ground-truth bounding boxes for verification
    std::vector<BoundingBox> get_ground_truth_for_frame(int frame_id) const;

private:
    int camera_id_;
    int total_frames_;
    int current_frame_;
    uint32_t seed_;

    struct VehicleSim {
        float x;
        float y;
        float speed_x;
        float speed_y;
        int width;
        int height;
        uint8_t color_r;
        uint8_t color_g;
        uint8_t color_b;
        int class_id;
    };

    std::vector<VehicleSim> vehicles_;
    void init_simulation();
    void render_frame_procedural(RawFrame& frame, int fid);
};

#ifdef USE_OPENCV
/**
 * @brief Optional OpenCV Video Reader for real .mp4 video files
 */
class OpenCVVideoSource : public VideoStreamSource {
public:
    OpenCVVideoSource(int camera_id, const std::string& video_path);
    ~OpenCVVideoSource() override;

    bool get_next_frame(RawFrame& frame) override;
    void reset() override;
    int get_total_frames() const override;
    int get_camera_id() const override { return camera_id_; }

private:
    int camera_id_;
    std::string video_path_;
    void* cv_capture_ptr_; // Void pointer to cv::VideoCapture
    int total_frames_;
    int current_frame_;
};
#endif

// Factory function
std::unique_ptr<VideoStreamSource> create_video_source(
    int camera_id, 
    int num_frames, 
    const std::string& video_path = ""
);

} // namespace hpai

#endif // FRAME_GENERATOR_H
