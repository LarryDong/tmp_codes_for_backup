
#ifndef __MY_TOOL_H
#define __MY_TOOL_H

#include <Eigen/Core>
#include <fstream>
#include <iomanip>
#include <pcl/impl/point_types.hpp>
#include <pcl/point_types.h>
#include <pcl/point_cloud.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl_conversions/pcl_conversions.h>
#include <iostream>
#include <vector>

#include <algorithm>
#include <random>
#include <limits>
#include <random>

#include "common_lib.h"
#include "ros/time.h"
#include "sensor_msgs/PointCloud2.h"

#include <omp.h>


#define DEBUG_MODE




class MyLogger {
public:
    MyLogger() { ; }
    
    int current_id = 0;
    int iteration_cnt = 0;
    int res_tot_cnt = 0, res_valid_cnt = 0;
    double time = 0.0;
    int voxel_tot_cnt = 0, voxel_hasfeature_cnt = 0;
    double memory_usage_byte = 0;
    
    string filename;

    // 设置输出文件名
    void setOutputFile(const string& name) {
        filename = name;
        std::cout <<"[Logger] save logger into: " << filename << std::endl;
    }

    // 保存数据到文件
    void save() {
        // 打开文件以写入数据
        ofstream file(filename, ios::out | ios::app);
        if (!file) {
            return;
        }

        // 如果文件为空（第一次写入），写入表头
        if (file.tellp() == 0) {
            file << "id,iteration_cnt,res_tot_cnt,res_valid_cnt,time,voxel_tot_cnt,map_usage_kb\n";
        }

        // 写入一行数据
        file << current_id++ << ","
             << iteration_cnt << ","
             << res_tot_cnt << ","
             << res_valid_cnt << ","
             << fixed << setprecision(6) << time << ","
             << voxel_tot_cnt << ","
             << memory_usage_byte/(1024*1024) << "\n";

        // 关闭文件
        file.close();
    }
};


inline static size_t read_kb(const char* key) {
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind(key, 0) == 0) {
            // e.g. "VmRSS: 123456 kB"
            std::string kb = line.substr(std::strlen(key));
            return std::stoull(kb);
        }
    }
    return 0;
}

inline void print_mem_os() {
    auto rss = read_kb("VmRSS:");
    auto vms = read_kb("VmSize:");
    auto hwm = read_kb("VmHWM:");
    std::cout << "[proc] RSS=" << rss/1024.0 << "MB"
              << " VmSize=" << vms/1024.0 << "MB"
              << " HWM=" << hwm/1024.0 << "MB\n";
}


namespace my_tools{

// 将 PointCloudXYZI::Ptr 转换为 std::vector<Eigen::Vector3d>
inline std::vector<Eigen::Vector3d> pcl2vec(const PointCloudXYZI::Ptr cloud) {
    std::vector<Eigen::Vector3d> points;
    points.reserve(cloud->size());  // 预分配内存提高效率
    
    for (const auto& point : cloud->points) {
        points.emplace_back(point.x, point.y, point.z);
    }
    return points;
}

inline V3D point2V3D(const pcl::PointXYZINormal &p) { return V3D(p.x, p.y, p.z); }
inline pcl::PointXYZINormal V3D2point(const V3D &v) { return pcl::PointXYZINormal(v[0], v[1], v[2]); }
inline geometry_msgs::Point V3D2GeomsgPoint(const Eigen::Vector3d &v3d){
    geometry_msgs::Point mp;
    mp.x = v3d[0];
    mp.y = v3d[1];
    mp.z = v3d[2];
    return mp;
}


inline void dsPointCloud(PointCloudXYZI &cloud, double leaf_size=0.02) {
    PointCloudXYZI::Ptr cloud_in(new PointCloudXYZI), cloud_out(new PointCloudXYZI);
    *cloud_in = cloud;
    pcl::VoxelGrid<pcl::PointXYZINormal> voxel_grid;
    voxel_grid.setInputCloud(cloud_in);
    voxel_grid.setLeafSize(leaf_size, leaf_size, leaf_size);
    voxel_grid.filter(*cloud_out);
    cloud = *cloud_out;
}



inline sensor_msgs::PointCloud2 pcl2msg(const PointCloudXYZI& cloud){
    sensor_msgs::PointCloud2 msg;
    pcl::toROSMsg(cloud, msg);
    msg.header.stamp = ros::Time::now();
    msg.header.frame_id = "camera_init";
    return msg;
}


inline void removeInvalidPoint(PointCloudXYZI& cloud, double dis_near=0.01, double dis_far=200) {
    PointCloudXYZI filtered_cloud;
    for (const auto& point : cloud) {
        float distance_sq = point.x * point.x + point.y * point.y + point.z * point.z;
        if (distance_sq >= dis_near*dis_near && distance_sq <= dis_far*dis_far) {             // TODO: filter far points.
            filtered_cloud.push_back(point);
        }
    }
    cloud = filtered_cloud;
}

inline pcl::PointXYZINormal vec2point(const V3D& v){
    pcl::PointXYZINormal p;
    p.x = v[0];
    p.y = v[1];
    p.z = v[2];
    return p;
}



static inline std::vector<int> fps_indices(const std::vector<Eigen::Vector3d>& pts,int K) {
    const int N = static_cast<int>(pts.size());
    std::vector<int> out;
    if (N == 0 || K <= 0) return out;
    K = std::min(K, N);
    out.reserve(K);
    // --- deterministic init: farthest from centroid ---
    Eigen::Vector3d centroid = Eigen::Vector3d::Zero();
    for (const auto& p : pts) centroid += p;
    centroid /= static_cast<double>(N);
    int first_idx = 0;
    double best = -1.0;
    for (int i = 0; i < N; ++i) {
        double d = (pts[i] - centroid).squaredNorm();
        if (d > best) {
            best = d;
            first_idx = i;
        }
    }
    std::vector<double> min_dist(N, std::numeric_limits<double>::max());
    std::vector<uint8_t> selected(N, 0);
    out.push_back(first_idx);
    selected[first_idx] = 1;
    for (int i = 0; i < N; ++i) {
        min_dist[i] = (pts[i] - pts[first_idx]).squaredNorm();
    }
    for (int it = 1; it < K; ++it) {
        int best_idx = -1;
        double best_d = -1.0;
        for (int i = 0; i < N; ++i) {
            if (!selected[i] && min_dist[i] > best_d) {
                best_d = min_dist[i];
                best_idx = i;
            }
        }
        if (best_idx < 0) break;
        selected[best_idx] = 1;
        out.push_back(best_idx);
        for (int i = 0; i < N; ++i) {
            if (!selected[i]) {
                double d = (pts[i] - pts[best_idx]).squaredNorm();
                if (d < min_dist[i]) min_dist[i] = d;
            }
        }
    }
    return out;
}


enum class SampleMode : uint8_t { FIRST_K = 0, RANDOM = 1, FPS = 2 };

static inline std::vector<int> select_k_indices(
    const std::vector<Eigen::Vector3d>& pts,
    int K,
    SampleMode mode,
    uint32_t seed = 42) 
{
    const int N = static_cast<int>(pts.size());
    std::vector<int> idx;
    if (N == 0 || K <= 0) return idx;
    const int copyN = std::min(K, N);
    idx.reserve(copyN);
    if (mode == SampleMode::FIRST_K) {
        for (int i = 0; i < copyN; ++i) idx.push_back(i);
        return idx;
    }
    if (mode == SampleMode::RANDOM) {
        std::vector<int> all(N);
        std::iota(all.begin(), all.end(), 0);
        std::mt19937 g(seed);
        std::shuffle(all.begin(), all.end(), g);
        all.resize(copyN);
        return all;
    }
    // mode == FPS
    return fps_indices(pts, copyN);
}


class MyTimer{
public:
    MyTimer() { ; }

    inline double gettime() { return omp_get_wtime(); }

    double full_scan;
    double imu_forward_state_predict;

    // state_update timer = observation_model timer + remaing_update.  `update_iterated_dyn_share_diagonal`=`h_dyn_share/observation_model_share_all` + remaining.
    double state_update;
    
    // observation_model timer = `build_residual_total` + remaining.
    double build_residual_t0, build_residual_total;        // build_residual, only p2v matches. No calculation code
    int iteration_cnt;
    double point_push_tomap;
    int num_of_observation;

    inline void print(void){
        cout <<"[Timer] Scan id: " << idx_  << setprecision(4)
        <<", full: " << full_scan 
        <<". foward: " << imu_forward_state_predict 
        <<", state_update: " << state_update 
        <<" (include residual: " << build_residual_total 
        <<" ), iteration_cnt: " << iteration_cnt 
        << ", point_insert: " << point_push_tomap << endl;
    }

    int idx_ = 0; // scan index

    string save_filename = "/home/larry/Desktop/timer.txt";

    void save(void){
        ofstream outfile;
        outfile.open(save_filename, ios::app);
        if (outfile.is_open()) {
            outfile << idx_ << "," 
                    << full_scan << ","
                    << imu_forward_state_predict << ","
                    << state_update << ","
                    << build_residual_total << ","
                    << iteration_cnt << ","
                    << point_push_tomap << endl;
            outfile.close();
        } else {
        }
    }

};


}

#endif
