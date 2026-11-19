/**
 * @file mpi_pipeline.h
 * @brief Open MPI Distributed Multi-Camera Coordination and Global Aggregation.
 *        Stage 3 of the HPAI Supercomputing Pipeline.
 */

#ifndef MPI_PIPELINE_H
#define MPI_PIPELINE_H

#include "common.h"
#include <vector>

namespace hpai {

class MPIClusterCoordinator {
public:
    MPIClusterCoordinator(int* argc, char*** argv);
    ~MPIClusterCoordinator();

    int get_rank() const { return rank_; }
    int get_size() const { return size_; }
    bool is_root() const { return rank_ == 0; }
    bool is_mpi_active() const { return mpi_initialized_; }

    /**
     * @brief Assigns a camera stream ID to this MPI rank.
     *        If total cameras > MPI size, ranks can process multiple cameras.
     */
    std::vector<int> get_assigned_camera_ids(int total_cameras) const;

    /**
     * @brief Global Cluster Reduction (MPI_Reduce):
     *        - Sums total detected vehicles across all cluster nodes (MPI_SUM).
     *        - Computes peak congestion index across all cameras (MPI_MAX).
     */
    void reduce_cluster_metrics(
        int local_vehicles,
        float local_congestion,
        int& global_total_vehicles,
        float& global_max_congestion
    );

    /**
     * @brief Gathers per-rank performance telemetry records to Rank 0 (MPI_Gather).
     */
    std::vector<BenchmarkMetrics> gather_cluster_telemetry(const BenchmarkMetrics& local_metrics);

    void barrier();

private:
    int rank_;
    int size_;
    bool mpi_initialized_;
    bool owns_mpi_lifecycle_;
};

} // namespace hpai

#endif // MPI_PIPELINE_H
