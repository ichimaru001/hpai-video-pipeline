/**
 * @file mpi_pipeline.cpp
 * @brief Implementation of Open MPI Distributed Coordination & Aggregation.
 */

#include "mpi_pipeline.h"
#include <iostream>
#include <algorithm>

#ifdef USE_MPI
#include <mpi.h>
#endif

namespace hpai {

MPIClusterCoordinator::MPIClusterCoordinator(int* argc, char*** argv)
    : rank_(0), size_(1), mpi_initialized_(false), owns_mpi_lifecycle_(false) {
#ifdef USE_MPI
    int init_flag = 0;
    MPI_Initialized(&init_flag);
    if (!init_flag) {
        MPI_Init(argc, argv);
        owns_mpi_lifecycle_ = true;
    }
    MPI_Comm_rank(MPI_COMM_WORLD, &rank_);
    MPI_Comm_size(MPI_COMM_WORLD, &size_);
    mpi_initialized_ = true;
#else
    (void)argc;
    (void)argv;
    // Standalone fallback: Single local process acting as root
    rank_ = 0;
    size_ = 1;
    mpi_initialized_ = false;
#endif
}

MPIClusterCoordinator::~MPIClusterCoordinator() {
#ifdef USE_MPI
    if (owns_mpi_lifecycle_ && mpi_initialized_) {
        int finalized_flag = 0;
        MPI_Finalized(&finalized_flag);
        if (!finalized_flag) {
            MPI_Finalize();
        }
    }
#endif
}

std::vector<int> MPIClusterCoordinator::get_assigned_camera_ids(int total_cameras) const {
    std::vector<int> cameras;
    for (int c = 0; c < total_cameras; ++c) {
        if (c % size_ == rank_) {
            cameras.push_back(c);
        }
    }
    return cameras;
}

void MPIClusterCoordinator::reduce_cluster_metrics(
    int local_vehicles,
    float local_congestion,
    int& global_total_vehicles,
    float& global_max_congestion
) {
#ifdef USE_MPI
    if (mpi_initialized_) {
        // MPI_Reduce with MPI_SUM: Aggregate city-wide vehicles
        MPI_Reduce(&local_vehicles, &global_total_vehicles, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);

        // MPI_Reduce with MPI_MAX: Identify peak congestion bottleneck
        MPI_Reduce(&local_congestion, &global_max_congestion, 1, MPI_FLOAT, MPI_MAX, 0, MPI_COMM_WORLD);
        return;
    }
#endif
    // Standalone single-rank fallback
    global_total_vehicles = local_vehicles;
    global_max_congestion = local_congestion;
}

std::vector<BenchmarkMetrics> MPIClusterCoordinator::gather_cluster_telemetry(
    const BenchmarkMetrics& local_metrics
) {
    std::vector<BenchmarkMetrics> all_metrics;

#ifdef USE_MPI
    if (mpi_initialized_ && size_ > 1) {
        // Structure packing for MPI_Gather: [time_sec, fps, gflops, error]
        double local_buf[4] = {
            local_metrics.total_time_sec,
            local_metrics.frames_per_second,
            local_metrics.gflops,
            local_metrics.max_numerical_error
        };

        std::vector<double> global_buf;
        if (rank_ == 0) {
            global_buf.resize(4 * size_);
        }

        MPI_Gather(local_buf, 4, MPI_DOUBLE, global_buf.data(), 4, MPI_DOUBLE, 0, MPI_COMM_WORLD);

        if (rank_ == 0) {
            for (int r = 0; r < size_; ++r) {
                BenchmarkMetrics m = local_metrics;
                m.mode_name = local_metrics.mode_name + " (Rank " + std::to_string(r) + ")";
                m.total_time_sec = global_buf[r * 4 + 0];
                m.frames_per_second = global_buf[r * 4 + 1];
                m.gflops = global_buf[r * 4 + 2];
                m.max_numerical_error = global_buf[r * 4 + 3];
                all_metrics.push_back(m);
            }
        }
        return all_metrics;
    }
#endif

    all_metrics.push_back(local_metrics);
    return all_metrics;
}

void MPIClusterCoordinator::barrier() {
#ifdef USE_MPI
    if (mpi_initialized_) {
        MPI_Barrier(MPI_COMM_WORLD);
    }
#endif
}

} // namespace hpai
