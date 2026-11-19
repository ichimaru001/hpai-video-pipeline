/**
 * @file frame_generator.cpp
 * @brief Implementation of deterministic 1080p synthetic traffic generator
 *        and optional OpenCV MP4 video reader.
 */

#include "frame_generator.h"
#include <random>
#include <cmath>
#include <cstring>
#include <iostream>

#ifdef USE_OPENCV
#include <opencv2/opencv.hpp>
#endif

namespace hpai {

SyntheticTrafficGenerator::SyntheticTrafficGenerator(int camera_id, int num_frames, uint32_t seed)
    : camera_id_(camera_id), total_frames_(num_frames), current_frame_(0), seed_(seed + camera_id * 1000) {
    init_simulation();
}

void SyntheticTrafficGenerator::init_simulation() {
    std::mt19937 rng(seed_);
    std::uniform_real_distribution<float> dist_x(100.0f, FRAME_WIDTH - 200.0f);
    std::uniform_real_distribution<float> dist_y(200.0f, FRAME_HEIGHT - 300.0f);
    std::uniform_real_distribution<float> dist_speed(2.0f, 8.0f);
    std::uniform_int_distribution<int> dist_type(0, 3);
    std::uniform_int_distribution<int> dist_color(50, 240);

    vehicles_.clear();
    int num_sim_vehicles = 8 + (camera_id_ % 5) * 2; // 8-16 vehicles per camera

    for (int i = 0; i < num_sim_vehicles; ++i) {
        VehicleSim v;
        v.x = dist_x(rng);
        v.y = dist_y(rng);
        v.speed_x = (i % 2 == 0) ? dist_speed(rng) : -dist_speed(rng);
        v.speed_y = 0.5f * (dist_speed(rng) - 5.0f);
        v.class_id = dist_type(rng);

        if (v.class_id == 0) { // Car
            v.width = 120;
            v.height = 70;
        } else if (v.class_id == 1) { // Bus
            v.width = 240;
            v.height = 90;
        } else if (v.class_id == 2) { // Truck
            v.width = 200;
            v.height = 85;
        } else { // Motorcycle
            v.width = 60;
            v.height = 40;
        }

        v.color_r = static_cast<uint8_t>(dist_color(rng));
        v.color_g = static_cast<uint8_t>(dist_color(rng));
        v.color_b = static_cast<uint8_t>(dist_color(rng));

        vehicles_.push_back(v);
    }
}

void SyntheticTrafficGenerator::reset() {
    current_frame_ = 0;
    init_simulation();
}

void SyntheticTrafficGenerator::render_frame_procedural(RawFrame& frame, int fid) {
    frame.width = FRAME_WIDTH;
    frame.height = FRAME_HEIGHT;
    frame.channels = FRAME_CHANNELS;
    frame.frame_id = fid;
    frame.camera_id = camera_id_;

    uint8_t* ptr = frame.data.data();

    // 1. Base Road Surface: Dark grey asphalt (RGB: ~45, 45, 50) with subtle gradient
    for (int y = 0; y < FRAME_HEIGHT; ++y) {
        uint8_t base_val = static_cast<uint8_t>(40 + (y * 15) / FRAME_HEIGHT);
        for (int x = 0; x < FRAME_WIDTH; ++x) {
            int idx = (y * FRAME_WIDTH + x) * FRAME_CHANNELS;
            ptr[idx + 0] = base_val;
            ptr[idx + 1] = base_val;
            ptr[idx + 2] = base_val + 5;
        }
    }

    // 2. Yellow and White Lane Markings
    int lane_ys[] = {FRAME_HEIGHT / 4, FRAME_HEIGHT / 2, 3 * FRAME_HEIGHT / 4};
    for (int ly : lane_ys) {
        for (int x = 0; x < FRAME_WIDTH; ++x) {
            // Dashed lanes
            if ((x / 60) % 2 == 0) {
                for (int dy = -3; dy <= 3; ++dy) {
                    int y = ly + dy;
                    if (y >= 0 && y < FRAME_HEIGHT) {
                        int idx = (y * FRAME_WIDTH + x) * FRAME_CHANNELS;
                        ptr[idx + 0] = 220; // R
                        ptr[idx + 1] = 200; // G
                        ptr[idx + 2] = 40;  // B (Yellow lane)
                    }
                }
            }
        }
    }

    // 3. Move and Render Simulated Vehicles
    for (auto& v : vehicles_) {
        // Update positions based on frame id
        float current_x = v.x + v.speed_x * fid;
        // Wrap around screen boundaries
        while (current_x < -v.width) current_x += (FRAME_WIDTH + 2 * v.width);
        while (current_x > FRAME_WIDTH + v.width) current_x -= (FRAME_WIDTH + 2 * v.width);

        int vx = static_cast<int>(current_x);
        int vy = static_cast<int>(v.y);

        // Draw vehicle rectangle with windshield
        for (int dy = 0; dy < v.height; ++dy) {
            int py = vy + dy;
            if (py < 0 || py >= FRAME_HEIGHT) continue;
            for (int dx = 0; dx < v.width; ++dx) {
                int px = vx + dx;
                if (px < 0 || px >= FRAME_WIDTH) continue;

                int idx = (py * FRAME_WIDTH + px) * FRAME_CHANNELS;
                // Windshield region
                if (dx > v.width / 4 && dx < 3 * v.width / 4 && dy > v.height / 4 && dy < 3 * v.height / 4) {
                    ptr[idx + 0] = 30;
                    ptr[idx + 1] = 50;
                    ptr[idx + 2] = 70; // Blue-tinted glass
                } else {
                    ptr[idx + 0] = v.color_r;
                    ptr[idx + 1] = v.color_g;
                    ptr[idx + 2] = v.color_b;
                }
            }
        }
    }
}

bool SyntheticTrafficGenerator::get_next_frame(RawFrame& frame) {
    if (current_frame_ >= total_frames_) {
        return false;
    }
    render_frame_procedural(frame, current_frame_);
    current_frame_++;
    return true;
}

std::vector<BoundingBox> SyntheticTrafficGenerator::get_ground_truth_for_frame(int frame_id) const {
    std::vector<BoundingBox> boxes;
    for (const auto& v : vehicles_) {
        float current_x = v.x + v.speed_x * frame_id;
        while (current_x < -v.width) current_x += (FRAME_WIDTH + 2 * v.width);
        while (current_x > FRAME_WIDTH + v.width) current_x -= (FRAME_WIDTH + 2 * v.width);

        if (current_x + v.width > 0 && current_x < FRAME_WIDTH) {
            BoundingBox b;
            b.x_min = std::max(0.0f, current_x);
            b.y_min = std::max(0.0f, v.y);
            b.x_max = std::min(static_cast<float>(FRAME_WIDTH), current_x + v.width);
            b.y_max = std::min(static_cast<float>(FRAME_HEIGHT), v.y + v.height);
            b.confidence = 0.95f;
            b.class_id = v.class_id;
            boxes.push_back(b);
        }
    }
    return boxes;
}

#ifdef USE_OPENCV
OpenCVVideoSource::OpenCVVideoSource(int camera_id, const std::string& video_path)
    : camera_id_(camera_id), video_path_(video_path), cv_capture_ptr_(nullptr), current_frame_(0) {
    auto cap = new cv::VideoCapture(video_path);
    if (!cap->isOpened()) {
        std::cerr << "[OpenCVVideoSource] Warning: Failed to open " << video_path 
                  << ", falling back to synthetic generator.\n";
        delete cap;
        cv_capture_ptr_ = nullptr;
        total_frames_ = 0;
    } else {
        cv_capture_ptr_ = cap;
        total_frames_ = static_cast<int>(cap->get(cv::CAP_PROP_FRAME_COUNT));
    }
}

OpenCVVideoSource::~OpenCVVideoSource() {
    if (cv_capture_ptr_) {
        delete static_cast<cv::VideoCapture*>(cv_capture_ptr_);
        cv_capture_ptr_ = nullptr;
    }
}

bool OpenCVVideoSource::get_next_frame(RawFrame& frame) {
    if (!cv_capture_ptr_) return false;
    auto cap = static_cast<cv::VideoCapture*>(cv_capture_ptr_);
    cv::Mat mat;
    if (!cap->read(mat)) {
        return false;
    }

    // Resize or format to standard 1080p RGB
    if (mat.cols != FRAME_WIDTH || mat.rows != FRAME_HEIGHT) {
        cv::resize(mat, mat, cv::Size(FRAME_WIDTH, FRAME_HEIGHT));
    }
    cv::cvtColor(mat, mat, cv::COLOR_BGR2RGB);

    frame.width = FRAME_WIDTH;
    frame.height = FRAME_HEIGHT;
    frame.channels = FRAME_CHANNELS;
    frame.frame_id = current_frame_++;
    frame.camera_id = camera_id_;
    std::memcpy(frame.data.data(), mat.data, FRAME_RAW_BYTES);
    return true;
}

void OpenCVVideoSource::reset() {
    if (cv_capture_ptr_) {
        auto cap = static_cast<cv::VideoCapture*>(cv_capture_ptr_);
        cap->set(cv::CAP_PROP_POS_FRAMES, 0);
        current_frame_ = 0;
    }
}

int OpenCVVideoSource::get_total_frames() const {
    return total_frames_;
}
#endif

std::unique_ptr<VideoStreamSource> create_video_source(
    int camera_id, 
    int num_frames, 
    const std::string& video_path
) {
#ifdef USE_OPENCV
    if (!video_path.empty()) {
        return std::make_unique<OpenCVVideoSource>(camera_id, video_path);
    }
#else
    (void)video_path;
#endif
    return std::make_unique<SyntheticTrafficGenerator>(camera_id, num_frames);
}

} // namespace hpai
