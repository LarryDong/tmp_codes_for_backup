#include <malloc.h>

#include <chrono>
#include <iomanip>
#include <omp.h>
#include <mutex>
#include <math.h>
#include <pcl/impl/point_types.hpp>
#include <thread>
#include <fstream>
#include <csignal>
#include <unistd.h>
#include <so3_math.h>
#include <ros/ros.h>
#include <Eigen/Core>
#include <nav_msgs/Odometry.h>
#include <nav_msgs/Path.h>
#include <pcl_conversions/pcl_conversions.h>
#include <pcl/point_cloud.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/io/ply_io.h>
#include <sensor_msgs/PointCloud2.h>
#include <tf/transform_datatypes.h>
#include <tf/transform_broadcaster.h>
#include <geometry_msgs/Vector3.h>
#include <livox_ros_driver/CustomMsg.h>

#include <string>
#include  <torch/script.h>

// #include "voxelMapping.hpp"
#include "IMU_Processing.hpp"
#include "common_lib.h"
#include "my_tools.hpp"
#include "preprocess.hpp"
#include "ros/init.h"
#include "ros/publisher.h"
#include "ros/time.h"
#include "torch/csrc/autograd/variable.h"
#include "voxel_map_util.hpp"
#include "implicit_voxel_map.hpp"
#include "viewer.hpp"
#include <algorithm>
#include <random>
#include <std_msgs/Int32.h>  // 或 std_msgs/Int64.h
#include <std_msgs/Int32MultiArray.h>
#include <numeric>
#include <limits>


#define INIT_TIME       (0.1)
#define LASER_POINT_COV     (0.001)
#define MAXN        (720000)
#define PUBFRAME_PERIOD     (20)



/*** Time Log Variables ***/
double kdtree_incremental_time = 0.0, kdtree_search_time = 0.0, kdtree_delete_time = 0.0;
double T1[MAXN], s_plot[MAXN], s_plot2[MAXN], s_plot3[MAXN], s_plot4[MAXN], s_plot5[MAXN], s_plot6[MAXN], s_plot7[MAXN], s_plot8[MAXN], s_plot9[MAXN], s_plot10[MAXN], s_plot11[MAXN];
double match_time = 0, solve_time = 0, solve_const_H_time = 0;
int    kdtree_size_st = 0, kdtree_size_end = 0, add_point_size = 0, kdtree_delete_counter = 0;
bool   time_sync_en = false, extrinsic_est_en = true, path_en = true;
double lidar_time_offset = 0.0;
/**************************/

float res_last[100000] = {0.0};
float DET_RANGE = 300.0f;
const float MOV_THRESHOLD = 1.5f;

mutex mtx_buffer;
condition_variable sig_buffer;

string root_dir = ROOT_DIR;
string  lid_topic, imu_topic;

double res_mean_last = 0.05, total_residual = 0.0;
double last_timestamp_lidar = 0, last_timestamp_imu = -1.0;
double gyr_cov = 0.1, acc_cov = 0.1, b_gyr_cov = 0.0001, b_acc_cov = 0.0001;
double filter_size_surf_min = 0;
double total_distance = 0, lidar_end_time = 0, first_lidar_time = 0.0;
int    effct_feat_num = 0, time_log_counter = 0, scan_count = 0, publish_count = 0;
int    iterCount = 0, feats_down_size = 0, NUM_MAX_ITERATIONS = 0, laserCloudValidNum = 0, pcd_index = 0;
bool   point_selected_surf[100000] = {0};
bool   lidar_pushed, flg_first_scan = true, flg_exit = false, flg_EKF_inited;
bool   scan_pub_en = false, dense_pub_en = false, scan_body_pub_en = false;


vector<vector<int>>  pointSearchInd_surf;
vector<PointVector>  Nearest_Points;
vector<double>       extrinT(3, 0.0);
vector<double>       extrinR(9, 0.0);
deque<double>             time_buffer;
deque<PointCloudXYZI::Ptr>    lidar_buffer;
deque<sensor_msgs::Imu::ConstPtr> imu_buffer;

PointCloudXYZI::Ptr featsFromMap(new PointCloudXYZI());
PointCloudXYZI::Ptr feats_undistort(new PointCloudXYZI());
PointCloudXYZI::Ptr feats_down_body(new PointCloudXYZI());
PointCloudXYZI::Ptr feats_down_world(new PointCloudXYZI());
PointCloudXYZI::Ptr normvec(new PointCloudXYZI(100000, 1));

std::vector<M3D> var_down_body;

pcl::VoxelGrid<PointType> downSizeFilterSurf;

std::vector<float> nn_dist_in_feats;
std::vector<float> nn_plane_std;
// PointCloudXYZI::Ptr feats_with_correspondence(new PointCloudXYZI());

V3F XAxisPoint_body(LIDAR_SP_LEN, 0.0, 0.0);
V3F XAxisPoint_world(LIDAR_SP_LEN, 0.0, 0.0);
V3D euler_cur;
V3D position_last(Zero3d);
V3D Lidar_T_wrt_IMU(Zero3d);
M3D Lidar_R_wrt_IMU(Eye3d);

// params for voxel mapping algorithm
double min_eigen_value = 0.003;
int max_layer = 0;

int max_cov_points_size = 50;
int max_points_size = 50;
double sigma_num = 2.0;
double max_voxel_size = 1.0;
std::vector<int> layer_size;

double ranging_cov = 0.0;
double angle_cov = 0.0;
std::vector<double> layer_point_size;

bool publish_voxel_map = false;
int publish_max_voxel_layer = 0;


/*** EKF inputs and output ***/
MeasureGroup Measures;
esekfom::esekf<state_ikfom, 12, input_ikfom> kf;
state_ikfom state_point;
// vect3 pos_lid;           //~ not used

nav_msgs::Path path;
nav_msgs::Odometry odomAftMapped;
geometry_msgs::Quaternion geoQuat;
geometry_msgs::PoseStamped msg_body_pose;

shared_ptr<Preprocess> p_pre(new Preprocess());
shared_ptr<ImuProcess> p_imu(new ImuProcess());

//~ Global maps. Voxel map + Implicit map
std::unordered_map<VOXEL_LOC, OctoTree *> voxel_map;
std::shared_ptr<ImplicitVoxelMap> g_implicit_map_ptr;
bool flg_implicitMap_inited = false;
double implicitMap_init_time = 2.0;           // after 2s to init the map.
std::shared_ptr<MyViewer> g_viewer;
ros::Publisher  debug_pubMatchNum, debug_pubNoP2p;

int g_scan_id = 0;

ObserveMode g_obs_mode;

std::ofstream debug_cov_file;

my_tools::MyTimer g_timer;

MyLogger g_logger;

void SigHandle(int sig){
    flg_exit = true;
    ROS_WARN("catch sig %d", sig);
    sig_buffer.notify_all();
}

const bool var_contrast(pointWithCov &x, pointWithCov &y) { return (x.cov.diagonal().norm() < y.cov.diagonal().norm()); };

void pointBodyToWorld_ikfom(PointType const * const pi, PointType * const po, state_ikfom &s){
    V3D p_body(pi->x, pi->y, pi->z);
    V3D p_global(s.rot * (s.offset_R_L_I*p_body + s.offset_T_L_I) + s.pos);

    po->x = p_global(0);
    po->y = p_global(1);
    po->z = p_global(2);
    po->intensity = pi->intensity;
}


void pointBodyToWorld(PointType const * const pi, PointType * const po) {
    V3D p_body(pi->x, pi->y, pi->z);
    V3D p_global(state_point.rot * (state_point.offset_R_L_I*p_body + state_point.offset_T_L_I) + state_point.pos);

    po->x = p_global(0);
    po->y = p_global(1);
    po->z = p_global(2);
}

template<typename T>
void pointBodyToWorld(const Matrix<T, 3, 1> &pi, Matrix<T, 3, 1> &po) {
    V3D p_body(pi[0], pi[1], pi[2]);
    V3D p_global(state_point.rot * (state_point.offset_R_L_I*p_body + state_point.offset_T_L_I) + state_point.pos);

    po[0] = p_global(0);
    po[1] = p_global(1);
    po[2] = p_global(2);
}

void RGBpointBodyToWorld(PointType const * const pi, PointType * const po) {
    V3D p_body(pi->x, pi->y, pi->z);
    V3D p_global(state_point.rot * (state_point.offset_R_L_I*p_body + state_point.offset_T_L_I) + state_point.pos);

    po->x = p_global(0);
    po->y = p_global(1);
    po->z = p_global(2);
    po->intensity = pi->intensity;
}

void RGBpointBodyLidarToIMU(PointType const * const pi, PointType * const po) {
    V3D p_body_lidar(pi->x, pi->y, pi->z);
    V3D p_body_imu(state_point.offset_R_L_I*p_body_lidar + state_point.offset_T_L_I);

    po->x = p_body_imu(0);
    po->y = p_body_imu(1);
    po->z = p_body_imu(2);
    po->intensity = pi->intensity;

    po->curvature = pi->curvature;
    po->normal_x = pi->normal_x;
}


void standard_pcl_cbk(const sensor_msgs::PointCloud2::ConstPtr &msg){
    auto time_offset = lidar_time_offset;
//    std::printf("lidar offset:%f\n", lidar_time_offset);
    mtx_buffer.lock();
    scan_count ++;
    double preprocess_start_time = omp_get_wtime();
    if (msg->header.stamp.toSec() + time_offset < last_timestamp_lidar){
        ROS_ERROR("lidar loop back, clear buffer");
        lidar_buffer.clear();
    }

    PointCloudXYZI::Ptr  ptr(new PointCloudXYZI());
    p_pre->process(msg, ptr);
    lidar_buffer.push_back(ptr);
    time_buffer.push_back(msg->header.stamp.toSec() + time_offset);
    last_timestamp_lidar = msg->header.stamp.toSec() + time_offset;
    s_plot11[scan_count] = omp_get_wtime() - preprocess_start_time;
    mtx_buffer.unlock();
    sig_buffer.notify_all();
}


double timediff_lidar_wrt_imu = 0.0;
bool   timediff_set_flg = false;
void livox_pcl_cbk(const livox_ros_driver::CustomMsg::ConstPtr &msg){
    g_scan_id++;
    cout << "------------------- Get lidar scan number: " << g_scan_id << " ------------------- " << endl;
    mtx_buffer.lock();
    double preprocess_start_time = omp_get_wtime();
    scan_count ++;
    if (msg->header.stamp.toSec() < last_timestamp_lidar){
        ROS_ERROR("lidar loop back, clear buffer");
        lidar_buffer.clear();
    }
    last_timestamp_lidar = msg->header.stamp.toSec();

    if (!time_sync_en && abs(last_timestamp_imu - last_timestamp_lidar) > 10.0 && !imu_buffer.empty() && !lidar_buffer.empty() ){
        printf("IMU and LiDAR not Synced, IMU time: %lf, lidar header time: %lf \n",last_timestamp_imu, last_timestamp_lidar);
    }

    if (time_sync_en && !timediff_set_flg && abs(last_timestamp_lidar - last_timestamp_imu) > 1 && !imu_buffer.empty()){
        timediff_set_flg = true;
        timediff_lidar_wrt_imu = last_timestamp_lidar + 0.1 - last_timestamp_imu;
        printf("Self sync IMU and LiDAR, time diff is %.10lf \n", timediff_lidar_wrt_imu);
    }

    PointCloudXYZI::Ptr  ptr(new PointCloudXYZI());
    p_pre->process(msg, ptr);
    lidar_buffer.push_back(ptr);
    time_buffer.push_back(last_timestamp_lidar);

    s_plot11[scan_count] = omp_get_wtime() - preprocess_start_time;
    mtx_buffer.unlock();
    sig_buffer.notify_all();
}


void imu_cbk(const sensor_msgs::Imu::ConstPtr &msg_in){
    publish_count ++;
    // cout<<"IMU got at: "<<msg_in->header.stamp.toSec()<<endl;
    sensor_msgs::Imu::Ptr msg(new sensor_msgs::Imu(*msg_in));

    if (abs(timediff_lidar_wrt_imu) > 0.1 && time_sync_en){
        msg->header.stamp = \
        ros::Time().fromSec(timediff_lidar_wrt_imu + msg_in->header.stamp.toSec());
    }

    double timestamp = msg->header.stamp.toSec();

    if (timestamp < last_timestamp_imu){
//    ROS_WARN("imu loop back, clear buffer");
//    imu_buffer.clear();
        ROS_WARN("imu loop back, ignoring!!!");
        ROS_WARN("current T: %f, last T: %f", timestamp, last_timestamp_imu);
        return;
    }
    // 剔除异常数据
    if (std::abs(msg->angular_velocity.x) > 10  || std::abs(msg->angular_velocity.y) > 10 || std::abs(msg->angular_velocity.z) > 10) {
        ROS_WARN("Large IMU measurement!!! Drop Data!!! %.3f  %.3f  %.3f", msg->angular_velocity.x, msg->angular_velocity.y, msg->angular_velocity.z);
        return;
    }

    last_timestamp_imu = timestamp;
    mtx_buffer.lock();
    imu_buffer.push_back(msg);
    mtx_buffer.unlock();
    sig_buffer.notify_all();
}


double lidar_mean_scantime = 0.0;
int scan_num = 0;

bool sync_packages(MeasureGroup &meas) {

    if (lidar_buffer.empty() || imu_buffer.empty()) {
        return false;
    }

    /*** push a lidar scan ***/
    if(!lidar_pushed){
        meas.lidar = lidar_buffer.front();
        meas.lidar_beg_time = time_buffer.front();
        if (meas.lidar->points.size() <= 1) // time too little
        {
            lidar_end_time = meas.lidar_beg_time + lidar_mean_scantime;
            ROS_WARN("Too few input point cloud!\n");
        }
        else if (meas.lidar->points.back().curvature / double(1000) < 0.5 * lidar_mean_scantime){
            lidar_end_time = meas.lidar_beg_time + lidar_mean_scantime;
        }
        else{
            scan_num ++;
            lidar_end_time = meas.lidar_beg_time + meas.lidar->points.back().curvature / double(1000);
            lidar_mean_scantime += (meas.lidar->points.back().curvature / double(1000) - lidar_mean_scantime) / scan_num;
        }

        meas.lidar_end_time = lidar_end_time;

        lidar_pushed = true;
    }

    if (last_timestamp_imu < lidar_end_time)    {
        return false;
    }

    /*** push imu data, and pop from imu buffer ***/
    double imu_time = imu_buffer.front()->header.stamp.toSec();
    meas.imu.clear();
    while ((!imu_buffer.empty()) && (imu_time < lidar_end_time))
    {
        imu_time = imu_buffer.front()->header.stamp.toSec();
        if(imu_time > lidar_end_time) break;
        meas.imu.push_back(imu_buffer.front());
        imu_buffer.pop_front();
    }

    lidar_buffer.pop_front();
    time_buffer.pop_front();
    lidar_pushed = false;
    return true;
}



void publish_frame_world(const ros::Publisher & pubLaserCloudFull){
    if(scan_pub_en){
        PointCloudXYZI::Ptr laserCloudFullRes(dense_pub_en ? feats_undistort : feats_down_body);
        int size = laserCloudFullRes->points.size();
        PointCloudXYZI laserCloudWorld;
        for (int i = 0; i < size; i++){
            PointType const * const p = &laserCloudFullRes->points[i];
            if(p->intensity < 5){
                continue;
            }
            PointType p_world;
            RGBpointBodyToWorld(p, &p_world);
            laserCloudWorld.push_back(p_world);
        }
        sensor_msgs::PointCloud2 laserCloudmsg;
        pcl::toROSMsg(laserCloudWorld, laserCloudmsg);
        laserCloudmsg.header.stamp = ros::Time().fromSec(lidar_end_time);
        laserCloudmsg.header.frame_id = "camera_init";
        pubLaserCloudFull.publish(laserCloudmsg);
        publish_count -= PUBFRAME_PERIOD;
    }

}

void publish_frame_body(const ros::Publisher & pubLaserCloudFull_body){
    PointCloudXYZI::Ptr laserCloudFullRes(dense_pub_en ? feats_undistort : feats_down_body);
    int size = laserCloudFullRes->points.size();
    PointCloudXYZI::Ptr laserCloudIMUBody(new PointCloudXYZI(size, 1));
    for (int i = 0; i < size; i++){
        RGBpointBodyLidarToIMU(&laserCloudFullRes->points[i], &laserCloudIMUBody->points[i]);
    }

    sensor_msgs::PointCloud2 laserCloudmsg;
    pcl::toROSMsg(*laserCloudIMUBody, laserCloudmsg);
    laserCloudmsg.header.stamp = ros::Time().fromSec(lidar_end_time);
    laserCloudmsg.header.frame_id = "body";
    pubLaserCloudFull_body.publish(laserCloudmsg);
    publish_count -= PUBFRAME_PERIOD;
}


void publish_map(const ros::Publisher & pubLaserCloudMap){
    sensor_msgs::PointCloud2 laserCloudMap;
    pcl::toROSMsg(*featsFromMap, laserCloudMap);
    laserCloudMap.header.stamp = ros::Time().fromSec(lidar_end_time);
    laserCloudMap.header.frame_id = "camera_init";
    pubLaserCloudMap.publish(laserCloudMap);
}

template<typename T>
void set_posestamp(T & out){
    out.pose.position.x = state_point.pos(0);
    out.pose.position.y = state_point.pos(1);
    out.pose.position.z = state_point.pos(2);
    out.pose.orientation.x = geoQuat.x;
    out.pose.orientation.y = geoQuat.y;
    out.pose.orientation.z = geoQuat.z;
    out.pose.orientation.w = geoQuat.w;

}

void publish_odometry(const ros::Publisher & pubOdomAftMapped){
    odomAftMapped.header.frame_id = "camera_init";
    odomAftMapped.child_frame_id = "body";
    odomAftMapped.header.stamp = ros::Time().fromSec(lidar_end_time);// ros::Time().fromSec(lidar_end_time);
    set_posestamp(odomAftMapped.pose);
    pubOdomAftMapped.publish(odomAftMapped);
    auto P = kf.get_P();
    for (int i = 0; i < 6; i ++){
        int k = i < 3 ? i + 3 : i - 3;
        odomAftMapped.pose.covariance[i*6 + 0] = P(k, 3);
        odomAftMapped.pose.covariance[i*6 + 1] = P(k, 4);
        odomAftMapped.pose.covariance[i*6 + 2] = P(k, 5);
        odomAftMapped.pose.covariance[i*6 + 3] = P(k, 0);
        odomAftMapped.pose.covariance[i*6 + 4] = P(k, 1);
        odomAftMapped.pose.covariance[i*6 + 5] = P(k, 2);
    }

    static tf::TransformBroadcaster br;
    tf::Transform           transform;
    tf::Quaternion          q;
    transform.setOrigin(tf::Vector3(odomAftMapped.pose.pose.position.x, odomAftMapped.pose.pose.position.y, odomAftMapped.pose.pose.position.z));
    q.setW(odomAftMapped.pose.pose.orientation.w);
    q.setX(odomAftMapped.pose.pose.orientation.x);
    q.setY(odomAftMapped.pose.pose.orientation.y);
    q.setZ(odomAftMapped.pose.pose.orientation.z);
    transform.setRotation( q );
    br.sendTransform( tf::StampedTransform( transform, odomAftMapped.header.stamp, "camera_init", "body" ) );

    static tf::TransformBroadcaster br_world;
    transform.setOrigin(tf::Vector3(0, 0, 0));
    q.setValue(p_imu->Initial_R_wrt_G.x(), p_imu->Initial_R_wrt_G.y(), p_imu->Initial_R_wrt_G.z(), p_imu->Initial_R_wrt_G.w());
    transform.setRotation(q);
    br_world.sendTransform(tf::StampedTransform(transform, odomAftMapped.header.stamp, "world", "camera_init"));
}


void publish_path(const ros::Publisher pubPath){
    set_posestamp(msg_body_pose);
    msg_body_pose.header.stamp = ros::Time().fromSec(lidar_end_time);
    msg_body_pose.header.frame_id = "camera_init";

    /*** if path is too large, the rvis will crash ***/
    static int jjj = 0;
    jjj++;
    if (jjj % 5 == 0){
        path.header.stamp = msg_body_pose.header.stamp;
        path.poses.push_back(msg_body_pose);
        pubPath.publish(path);
    }
}


void transformLidar(const state_ikfom &state_point, const PointCloudXYZI::Ptr &input_cloud, PointCloudXYZI::Ptr &trans_cloud){
    trans_cloud->clear();
    for (size_t i = 0; i < input_cloud->size(); i++) {
        pcl::PointXYZINormal p_c = input_cloud->points[i];
        Eigen::Vector3d p_lidar(p_c.x, p_c.y, p_c.z);
        // HACK we need to specify p_body as a V3D type!!!
        V3D p_body = state_point.rot * (state_point.offset_R_L_I * p_lidar + state_point.offset_T_L_I) + state_point.pos;
        PointType pi;
        pi.x = p_body(0);
        pi.y = p_body(1);
        pi.z = p_body(2);
        pi.intensity = p_c.intensity;
        trans_cloud->points.push_back(pi);
    }
}


M3D transformLiDARCovToWorld(Eigen::Vector3d &p_lidar, const esekfom::esekf<state_ikfom, 12, input_ikfom>& kf, const Eigen::Matrix3d& COV_lidar)
{
    M3D point_crossmat;
    point_crossmat << SKEW_SYM_MATRX(p_lidar);
    auto state = kf.get_x();

    // lidar到body的方差传播
    // 注意外参的var是先rot 后pos
    M3D il_rot_var = kf.get_P().block<3, 3>(6, 6);
    M3D il_t_var = kf.get_P().block<3, 3>(9, 9);

    M3D COV_body =
            state.offset_R_L_I * COV_lidar * state.offset_R_L_I.conjugate()
            + state.offset_R_L_I * (-point_crossmat) * il_rot_var * (-point_crossmat).transpose() * state.offset_R_L_I.conjugate()
            + il_t_var;

    // body的坐标
    V3D p_body = state.offset_R_L_I * p_lidar + state.offset_T_L_I;

    // body到world的方差传播
    // 注意pose的var是先pos 后rot
    point_crossmat << SKEW_SYM_MATRX(p_body);
    M3D rot_var = kf.get_P().block<3, 3>(3, 3);
    M3D t_var = kf.get_P().block<3, 3>(0, 0);

    // Eq. (3)
    M3D COV_world =
        state.rot * COV_body * state.rot.conjugate()
        + state.rot * (-point_crossmat) * rot_var * (-point_crossmat).transpose()  * state.rot.conjugate()
        + t_var;

    return COV_world;
}



////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////       P2V Measurement  Model
////////////////////////////////////////////////////////////////////////////////////////////////////
void build_p2v_measurement(state_ikfom &s, const PointCloudXYZI::Ptr &feats_down_body, vector<UnifiedMeasurement>& meas, int iteration){

    // cout << "---------- build_p2v_measurement" << endl;
    vector<p2v> p2v_list;
    p2v_list.resize(feats_down_body->size());

    PointCloudXYZI::Ptr world_lidar(new PointCloudXYZI);
    transformLidar(s, feats_down_body, world_lidar);
    
    for (size_t i = 0; i < feats_down_body->size(); i++) {
        const auto& point_body = feats_down_body->points[i];
        const auto& point_world = world_lidar->points[i];
        
        p2v_list[i].query_world = V3D(point_world.x, point_world.y, point_world.z);
        p2v_list[i].body = V3D(point_body.x, point_body.y, point_body.z);
    }

    assert(g_implicit_map_ptr->is_map_inited);

    
    if(iteration == -1)         // the first iteration is -1.
        g_timer.build_residual_total = 0;
    g_timer.build_residual_t0 = omp_get_wtime();
    
    int res_valid_cnt = g_implicit_map_ptr->buildResidual(p2v_list);

    g_timer.build_residual_total += omp_get_wtime() - g_timer.build_residual_t0;
    g_timer.iteration_cnt = iteration + 2; 
    
    g_logger.iteration_cnt = iteration + 2;
    g_logger.res_tot_cnt = p2v_list.size();
    g_logger.res_valid_cnt = res_valid_cnt;

    
    int cnt_p2v_good = 0, cnt_p2v_bad = 0;
    for (const auto &p : p2v_list) {
        if (p.is_valid)
            cnt_p2v_good++;
        else
            cnt_p2v_bad++;
    }
    g_timer.num_of_observation = feats_down_body->size();

    // back to unified measurement 
    meas.reserve(p2v_list.size());
    for (const p2v& p : p2v_list){
        if(p.is_valid){
            UnifiedMeasurement m;
            m.point = p.body;
            m.world = p.query_world;
            m.norm = p.vec.normalized();
            m.dist = p.vec.norm();
            m.R_inv = 1 / p.sigma_d * 50;
            m.is_p2p = false;
            m.is_p2v = true;
            meas.push_back(m);
        }
    }
    if(meas.size() < 1){
        cout << "Warning. Not enough p2v measurement." << endl;
    }

    // Test average cov.
    double r = 0;
    for(auto m : meas){
        r+=m.R_inv;
    }

}


inline double calc_pp_cov(const ptpl& p, const state_ikfom &s){
    V3D norm_vec(p.normal);
    V3D w(p.point_world);

    // cov
    V3D point_world = p.point_world;
    Eigen::Matrix<double, 1, 6> J_nq;       // eq(11), J_wi 1 and 2 part.
    J_nq.block<1, 3>(0, 0) = point_world - p.center; 
    J_nq.block<1, 3>(0, 3) = -p.normal;
    double sigma_l = J_nq * p.plane_cov * J_nq.transpose();

    M3D cov_lidar = p.cov_lidar;
    M3D R_cov_Rt = s.rot * s.offset_R_L_I * cov_lidar * s.offset_R_L_I.conjugate() * s.rot.conjugate();
    double R_inv = 1.0 / (sigma_l + norm_vec.transpose() * R_cov_Rt * norm_vec);

    return R_inv;
}




/////////////////////////////////////////////////////////////////////////////////////////////
///                                             H model
/////////////////////////////////////////////////////////////////////////////////////////////
void observation_model_share_all(state_ikfom &s, esekfom::dyn_share_datastruct<double> &ekfom_data, int iteration) {
    PointCloudXYZI::Ptr world_lidar(new PointCloudXYZI);
    vector<UnifiedMeasurement> measurements;
    switch(g_obs_mode){
        case ObserveMode::P2P_ONLY:
            // build_p2p_measurement(s, feats_down_body, measurements, iteration);
            break;
        case ObserveMode::P2V_ONLY:
            if(!g_implicit_map_ptr->is_map_inited)          // use p2p measurement to init
                // build_p2p_measurement(s, feats_down_body, measurements, iteration);
                break;
            else
                build_p2v_measurement(s, feats_down_body, measurements, iteration);
            break;
        case ObserveMode::HYBRID:
            // build_hybrid_measurement(s, feats_down_body, measurements, iteration);
            break;
        default:
            cout << "ERROR! Unexpected observation mode." << endl;
            break;
    }

    if(measurements.empty()){
        ekfom_data.valid = false;
        cout << "Warning. No Effective points!" << endl;
        ROS_WARN("No Effective points!");
        return ;
    }

    effct_feat_num = measurements.size();
    // calculate based on unified observation model.
    ekfom_data.h_x = MatrixXd::Zero(effct_feat_num, 12);
    ekfom_data.h.resize(effct_feat_num);
    ekfom_data.R.resize(effct_feat_num, 1);

    for (int i = 0; i < effct_feat_num; i++){
        const UnifiedMeasurement& m = measurements[i];
        V3D point_this_be(m.point);          // point, not "body", need extrinsics.
        V3D point_this = s.offset_R_L_I * point_this_be + s.offset_T_L_I;
        M3D point_crossmat;
        point_crossmat<<SKEW_SYM_MATRX(point_this);
        V3D norm_vec(m.norm);
        V3D C(s.rot.conjugate() *norm_vec);
        V3D A(point_crossmat * C); 
        if (extrinsic_est_en){
            M3D point_be_crossmat;
            point_be_crossmat << SKEW_SYM_MATRX(point_this_be);
            V3D B(point_be_crossmat * s.offset_R_L_I.conjugate() * C);
            ekfom_data.h_x.block<1, 12>(i,0) << norm_vec.x(), norm_vec.y(), norm_vec.z(), VEC_FROM_ARRAY(A), VEC_FROM_ARRAY(B), VEC_FROM_ARRAY(C);
        }
        else{
            ekfom_data.h_x.block<1, 12>(i,0) << norm_vec.x(), norm_vec.y(), norm_vec.z(), VEC_FROM_ARRAY(A), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0;
        }
        ekfom_data.h(i) = m.dist;
        ekfom_data.R(i) = m.R_inv;
    }

}



// Feature extraction loop
int g_cnt_update_acc = 0;
ros::Time g_last_print_time;
void voxelFeatureExtraction(void){

    // cout <<"voxelFeatureExtraction loop. " << endl;
    const int Nn = 27;
    const int K = 40;
    const int C = 3;    
    torch::Device cpu = torch::kCPU;
    torch::Device device = g_implicit_map_ptr->device;
    auto opt_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(cpu);
    auto opt_u8 = torch::TensorOptions().dtype(torch::kUInt8).device(cpu);

    int cnt_update = 0;
    implicitUnorderMap& ivmap = g_implicit_map_ptr->implicit_map;
    // 1. Copy temp points to voxels
    static int dbg_cnt_needupdate = 0;
    for(auto& item : ivmap){
        std::shared_ptr<ImplicitVoxelGrid> vg = item.second;
        if(!vg)
            ROS_ERROR("Null voxel grid. Should not happen.");
        
        if(vg->is_full && vg->has_feature)      // has feature and up-to 50 points, skip.
            continue;

        bool flag_need_update = false;
        vg->m_pointadd.lock();
        // 检查是否需要添加点
        if(vg->tmp_points.size() > vg->update_thresh) {     // need update points.
            int num_to_add = vg->tmp_points.size();

            // move tmp points to formal.
            for(const V3D& p : vg->tmp_points){
                // vg->points.push_back(p);
                vg->norm_points.push_back((p - vg->center) / vg->voxel_size);
            }
            vg->tmp_points.resize(0);
            if(vg->norm_points.size() > vg->predictable_thresh){
                flag_need_update = true;
                dbg_cnt_needupdate++;
            }
        }
        vg->m_pointadd.unlock();

        // extract features.
        if(flag_need_update){
            torch::Tensor pts_v = torch::zeros({1, K, C}, opt_f32);     // [1, K, 3]
            torch::Tensor mask_v = torch::zeros({1, K}, opt_u8);        // [1, K] point mask
            float *pts_ptr = pts_v.data_ptr<float>();                   // this process  should be on CPU. So convert to GPU later.
            uint8_t *mask_ptr = mask_v.data_ptr<uint8_t>();
    
            const auto& pts = vg->norm_points;
            const int copyN = std::min<int>(pts.size(), K);     // number to sampe in each voxel
            my_tools::SampleMode sample_mode = my_tools::SampleMode::RANDOM;
            int seed = 42;
            std::vector<int> indices = my_tools::select_k_indices(pts, K, sample_mode, seed);
            for (int j = 0; j < indices.size(); ++j) {
                int idx = indices[j]; // 获取随机索引
                int base = j * C;
                pts_ptr[base + 0] = pts[idx].x();
                pts_ptr[base + 1] = pts[idx].y();
                pts_ptr[base + 2] = pts[idx].z();
                mask_ptr[j] = 1; // 设置掩码
            }

            // New onnx inference
            std::vector<float> feat_vec = g_implicit_map_ptr->p2v_encoder_onnx->infer(pts_ptr,mask_ptr,K);

            // 转回 torch Tensor，方便后续流程不变
            torch::Tensor feat_onnx = torch::from_blob(feat_vec.data(),{64},torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU)).clone();

            vg->m_feat.lock();              // conflict for p2v decoder.
            vg->feature = feat_onnx;
            vg->has_feature = true;         // always true if the first feature is get.
            vg->m_feat.unlock();
            cnt_update++;
        }
    }

    int dbg_cnt_hasfeat = 0;
    for(auto& item : ivmap){
        if(item.second->has_feature)
            dbg_cnt_hasfeat++;
    }

    g_cnt_update_acc += cnt_update;
    auto now = ros::Time::now();
    if ((now - g_last_print_time).toSec() >= 1.0) {
        g_cnt_update_acc = 0;
        g_last_print_time = now; 
        cout << "Feature update thread: update / has_feat / total: " << dbg_cnt_needupdate << " / " << dbg_cnt_hasfeat << " / " << ivmap.size() << endl;
        dbg_cnt_needupdate = 0;
    }
    return ;
}


void voxelFeatureExtractionLoop(void){
    cout << "voxelFeatureExtractionLoop start to get features 10Hz." << endl;
    g_last_print_time = ros::Time::now();
    while(ros::ok()){
        if(g_implicit_map_ptr->is_map_inited){
            voxelFeatureExtraction();       // extract feature every 100ms

            {   // map memory control
                // if(g_scan_id % 100 == 0){                      // erase voxels every 10s.
                //     // erase rules: > xx second, < yy points, and total voxel > limit.
                //     const int erase_before_old_idx = 100*10;   // 100s no new points.
                //     const int erase_points_less_than = 40;     //
                //     const int keep_at_least_voxel = 10000;     // how many voxels to keep at least?
                //     const int max_erase_per_round = 100;        // how many voxel to erase to keep real-time?
                //     int erased_cnt = g_implicit_map_ptr->prune_stale_sparse(erase_before_old_idx, erase_points_less_than, max_erase_per_round, keep_at_least_voxel);
                //     static size_t total_erased_cnt = 0;
                //     total_erased_cnt +=  erased_cnt;
                //     if(erased_cnt > 0)
                //         cout << "Erased voxels: " << erased_cnt << ". Total erased: " << total_erased_cnt << endl;
                // }
                if(g_scan_id %100 == 0)            // every 10s, clean the RSS memory.
                    malloc_trim(0);
            }
        }
        else
            // cout << "Waiting for implicitMap init." << endl;
        std::this_thread::sleep_for(std::chrono::milliseconds(100));        // 10Hz loop
    }
}


void printTranslation(const string title, const state_ikfom& state){
    // Output odometry
    double pos_x = state.pos(0);
    double pos_y = state.pos(1);
    double pos_z = state.pos(2);
    cout << title << endl;
    cout << "Scan Idx: " << g_scan_id << ", pos: [ " << std::setprecision(4) << pos_x << ", " << pos_y << ", " << pos_z << "]" << endl;
}



/////////////////////////////////////////////////////////////////////////////////////////////
///                                             MAIN
/////////////////////////////////////////////////////////////////////////////////////////////

int main(int argc, char** argv)
{
    ros::init(argc, argv, "laserMapping");
    ros::NodeHandle nh;

    nh.param<double>("time_offset", lidar_time_offset, 0.0);

    nh.param<bool>("publish/path_en",path_en, true);
    nh.param<bool>("publish/scan_publish_en",scan_pub_en, true);
    nh.param<bool>("publish/dense_publish_en",dense_pub_en, true);
    nh.param<bool>("publish/scan_bodyframe_pub_en",scan_body_pub_en, true);
    nh.param<string>("common/lid_topic",lid_topic,"/livox/lidar");
    nh.param<string>("common/imu_topic", imu_topic,"/livox/imu");
    nh.param<bool>("common/time_sync_en", time_sync_en, false);

    // mapping algorithm params
    nh.param<float>("mapping/det_range",DET_RANGE,300.f);
    nh.param<int>("mapping/max_iteration", NUM_MAX_ITERATIONS, 4);
    nh.param<int>("mapping/max_points_size", max_points_size, 100);
    nh.param<int>("mapping/max_cov_points_size", max_cov_points_size, 100);
    nh.param<vector<double>>("mapping/layer_point_size", layer_point_size,vector<double>());
    nh.param<int>("mapping/max_layer", max_layer, 2);
    nh.param<double>("mapping/voxel_size", max_voxel_size, 1.0);
    nh.param<double>("mapping/down_sample_size", filter_size_surf_min, 0.5);
    std::cout << "filter_size_surf_min:" << filter_size_surf_min << std::endl;
    nh.param<double>("mapping/plannar_threshold", min_eigen_value, 0.01);
    nh.param<bool>("mapping/extrinsic_est_en", extrinsic_est_en, false);
    nh.param<vector<double>>("mapping/extrinsic_T", extrinT, vector<double>());
    nh.param<vector<double>>("mapping/extrinsic_R", extrinR, vector<double>());

    // noise model params
    nh.param<double>("noise_model/ranging_cov", ranging_cov, 0.02);
    nh.param<double>("noise_model/angle_cov", angle_cov, 0.05);
    nh.param<double>("noise_model/gyr_cov",gyr_cov,0.1);
    nh.param<double>("noise_model/acc_cov",acc_cov,0.1);
    nh.param<double>("noise_model/b_gyr_cov",b_gyr_cov,0.0001);
    nh.param<double>("noise_model/b_acc_cov",b_acc_cov,0.0001);

    // visualization params
    nh.param<bool>("publish/pub_voxel_map", publish_voxel_map, false);
    nh.param<int>("publish/publish_max_voxel_layer", publish_max_voxel_layer, 0);

    nh.param<double>("preprocess/blind", p_pre->blind, 0.01);
    nh.param<int>("preprocess/lidar_type", p_pre->lidar_type, AVIA);
    nh.param<int>("preprocess/scan_line", p_pre->N_SCANS, 16);
    nh.param<int>("preprocess/scan_rate", p_pre->SCAN_RATE, 10);
    nh.param<int>("preprocess/point_filter_num", p_pre->point_filter_num, 1);
    nh.param<bool>("preprocess/feature_extract_enable", p_pre->feature_enabled, false);

    // save
    string ply_filename;
    string traj_filename;
    string logger_filename;
    nh.param<string>("save/traj_file",  traj_filename, "/default.txt");
    nh.param<string>("save/ply_file",  ply_filename, "/default.ply");
    nh.param<string>("save/logger_file",  logger_filename, "/default.txt");
    g_logger.setOutputFile(logger_filename);

    // model
    int batch_size_yaml, min_point_to_predict;
    double voxel_size_yaml = 0.0;
    string encoder_yaml, decoder_yaml;
    string observe_type;            // p2p, p2v, hybrid
    nh.param<int>("p2v/model/batch_size", batch_size_yaml, 1);
    nh.param<string>("p2v/model/encoder",  encoder_yaml, "default.encoder.pt");
    nh.param<string>("p2v/model/decoder",  decoder_yaml, "default.decoder.pt");
    nh.param<double>("p2v/voxel_size", voxel_size_yaml, 0.5);
    nh.param<int>("p2v/min_point_to_predict", min_point_to_predict, 10);
    nh.param<string>("p2v/observe_type", observe_type, "p2p");

    if (observe_type == "p2p")
        g_obs_mode = ObserveMode::P2P_ONLY;
    else if (observe_type == "p2v")
        g_obs_mode = ObserveMode::P2V_ONLY;
    else if (observe_type == "hybrid")
        g_obs_mode = ObserveMode::HYBRID;
    else{
        cout <<"Not implemented observe_type: " << observe_type << endl;
        return -1;
    }




    cout << "---------------------------------------------" << endl;
    cout << "configs from yaml: " << endl;
    cout << "LiDAR type: " << p_pre->lidar_type << endl;
    cout << "Traj  save: " << traj_filename << endl;
    cout << "Batch size: " << batch_size_yaml << endl;
    cout << "Enco model: " << encoder_yaml << endl;
    cout << "Deco model: " << decoder_yaml << endl;
    cout << "Voxel size: " << voxel_size_yaml << endl;
    cout << "Min predct: " << min_point_to_predict << endl;
    cout << "obsrv type: " << observe_type << endl;
    cout << "---------------------------------------------" << endl;


    for (int i = 0; i < layer_point_size.size(); i++) {
        layer_size.push_back(layer_point_size[i]);
    }

    path.header.stamp    = ros::Time::now();
    path.header.frame_id ="camera_init";

    /*** variables definition ***/
    int effect_feat_num = 0, frame_num = 0;
    bool flg_EKF_converged, EKF_stop_flg = 0;

    // for Plane Map
    bool init_map = false;


    memset(point_selected_surf, true, sizeof(point_selected_surf));
    memset(res_last, -1000.0f, sizeof(res_last));
    downSizeFilterSurf.setLeafSize(filter_size_surf_min, filter_size_surf_min, filter_size_surf_min);
    memset(point_selected_surf, true, sizeof(point_selected_surf));
    memset(res_last, -1000.0f, sizeof(res_last));

    // XXX 暂时现在lidar callback中固定转换到IMU系下
    Lidar_T_wrt_IMU<<VEC_FROM_ARRAY(extrinT);
    Lidar_R_wrt_IMU<<MAT_FROM_ARRAY(extrinR);
    p_imu->set_extrinsic(Lidar_T_wrt_IMU, Lidar_R_wrt_IMU);
    p_imu->set_gyr_cov(V3D(gyr_cov, gyr_cov, gyr_cov));
    p_imu->set_acc_cov(V3D(acc_cov, acc_cov, acc_cov));
    p_imu->set_gyr_bias_cov(V3D(b_gyr_cov, b_gyr_cov, b_gyr_cov));
    p_imu->set_acc_bias_cov(V3D(b_acc_cov, b_acc_cov, b_acc_cov));

    double epsi[23] = {0.001};
    fill(epsi, epsi+23, 0.001);


    kf.init_dyn_share(get_f, df_dx, df_dw, observation_model_share_all, NUM_MAX_ITERATIONS, epsi);


    /*** ROS subscribe initialization ***/
    ros::Subscriber sub_pcl = p_pre->lidar_type == AVIA ? nh.subscribe(lid_topic, 200000, livox_pcl_cbk) : nh.subscribe(lid_topic, 200000, standard_pcl_cbk);
    ros::Subscriber sub_imu = nh.subscribe(imu_topic, 200000, imu_cbk);
    ros::Publisher pubLaserCloudFull = nh.advertise<sensor_msgs::PointCloud2>("/cloud_registered", 100000);
    ros::Publisher pubLaserCloudFull_body = nh.advertise<sensor_msgs::PointCloud2>("/cloud_registered_body", 100000);
    ros::Publisher pubLaserCloudEffect = nh.advertise<sensor_msgs::PointCloud2>("/cloud_effected", 100000);
    ros::Publisher pubLaserCloudMap = nh.advertise<sensor_msgs::PointCloud2>("/Laser_map", 100000);
    ros::Publisher pubOdomAftMapped = nh.advertise<nav_msgs::Odometry>("/Odometry", 100000);
    ros::Publisher pubExtrinsic = nh.advertise<nav_msgs::Odometry>("/Extrinsic", 100000);
    ros::Publisher pubPath = nh.advertise<nav_msgs::Path>("/path", 100000);
    ros::Publisher voxel_map_pub = nh.advertise<visualization_msgs::MarkerArray>("/planes", 10000);

    // Debug pub.
    ros::Publisher pub_init_pc = nh.advertise<sensor_msgs::PointCloud2>("/imap_init_pc", 100000);
    debug_pubMatchNum = nh.advertise<std_msgs::Int32MultiArray>("/match_num", 100);
    debug_pubNoP2p = nh.advertise<sensor_msgs::PointCloud2>("/no_p2p", 100000);


    /////////////////////////////////////// My new codes ///////////////////////////////////////
    g_viewer = std::make_shared<MyViewer>(nh);
    g_viewer->init();


    // create my voxel map
    const int max_point_thresh = 100;        // TODO: 50
    const int predictable_thresh = min_point_to_predict;
    const int update_thresh = 4;
    torch::Device dev(torch::kCPU);
    g_implicit_map_ptr = std::make_shared<ImplicitVoxelMap>(&nh, max_point_thresh, predictable_thresh, update_thresh, voxel_size_yaml, encoder_yaml, decoder_yaml, dev, batch_size_yaml);

    PointCloudXYZI wait_to_init_pc;

    std::thread t(voxelFeatureExtractionLoop);      // start a thread to extract features at 10Hz. ATTEN: after ptr inited.


    /////////////////////////////////////// My new codes ///////////////////////////////////////

    signal(SIGINT, SigHandle);
    ros::Rate rate(5000);
    // Main loop
    while (ros::ok()){
        if (flg_exit) break;
        ros::spinOnce();

        if(sync_packages(Measures)){
            if (flg_first_scan){
                first_lidar_time = Measures.lidar_beg_time;
                p_imu->first_lidar_time = first_lidar_time;
                flg_first_scan = false;
                continue;
            }

            double logger_t0 = omp_get_wtime();

            g_timer.idx_++;         // cannot use g_scan_id, because not sync.
            g_timer.full_scan = omp_get_wtime();

            g_timer.imu_forward_state_predict = omp_get_wtime();
            p_imu->Process(Measures, kf, feats_undistort);              // undistort pointcloud
            g_timer.imu_forward_state_predict = omp_get_wtime() - g_timer.imu_forward_state_predict;

            my_tools::removeInvalidPoint(*feats_undistort, p_pre->blind, DET_RANGE);


            state_point = kf.get_x();
#ifdef DEBUG_MODE
            // printTranslation("IMU predict state.", state_point);
#endif

            if (feats_undistort->empty() || (feats_undistort == NULL)){
                ROS_WARN("No point, skip this scan!\n");
                continue;
            }

            flg_EKF_inited = (Measures.lidar_beg_time - first_lidar_time) < INIT_TIME ? false : true;
            flg_implicitMap_inited = (Measures.lidar_beg_time - first_lidar_time) < implicitMap_init_time ? false : true;
            // ===============================================================================================================
            if (flg_EKF_inited && !init_map) {
                static int voxel_map_accumulate_cnt = 0;
                PointCloudXYZI::Ptr world_lidar(new PointCloudXYZI);
                transformLidar(state_point, feats_undistort, world_lidar);      // for init, the point-cloud is not ds.
                static std::vector<pointWithCov> pv_list;

                for (size_t i = 0; i < world_lidar->size(); i++) {
                    pointWithCov pv;
                    pv.point << world_lidar->points[i].x, world_lidar->points[i].y, world_lidar->points[i].z;
                    V3D point_this(feats_undistort->points[i].x,feats_undistort->points[i].y,feats_undistort->points[i].z);
                    M3D cov_lidar = calcBodyCov(point_this, ranging_cov, angle_cov);
                    M3D cov_world = transformLiDARCovToWorld(point_this, kf, cov_lidar);
                    pv.cov = cov_world;
                    pv_list.push_back(pv);
                    // Eigen::Vector3d sigma_pv = pv.cov.diagonal();
                }

                voxel_map_accumulate_cnt++;
                if(voxel_map_accumulate_cnt <= 5){
                    cout << "Accumulate scan " << voxel_map_accumulate_cnt << " / 5 to init map. Now points: " << pv_list.size() << endl;
                    continue;
                }

                cout << "Now build voxel map. Point to init: " << pv_list.size() << endl;
                buildVoxelMap(pv_list, max_voxel_size, max_layer, layer_size, max_points_size, max_points_size, min_eigen_value, voxel_map);
                std::cout << "<-- build voxel map done." << std::endl;

                init_map = true;
                pv_list.resize(0);      // clear the static region.
                continue;
            }
            // ===============================================================================================================
            // If enough init time, init the implicit_map
            if(flg_implicitMap_inited && !g_implicit_map_ptr->is_map_inited){
                cout << "--> Begin to build implicit_map. Points used for build: " << wait_to_init_pc.points.size() << endl;
                vector<V3D> pts = my_tools::pcl2vec(wait_to_init_pc.makeShared());  // using accumulated points as input
                g_implicit_map_ptr->build(pts);
                
                voxelFeatureExtraction();   // extract all features first and then set to ture. (thread conflict.)
                g_implicit_map_ptr->printMapInfo();

                g_implicit_map_ptr->is_map_inited = true;
                g_implicit_map_ptr->publishFullMap();
                // continue;        // no continue, continue to build residual
            }

            // ===============================================================================================================

            /*** downsample the feature points in a scan ***/
            downSizeFilterSurf.setInputCloud(feats_undistort);
            downSizeFilterSurf.filter(*feats_down_body);
            sort(feats_down_body->points.begin(), feats_down_body->points.end(), time_list);
            feats_down_size = feats_down_body->points.size();
            /*** ICP and iterated Kalman filter update ***/
            if (feats_down_size < 5){
                ROS_WARN("No point, skip this scan!\n");
                continue;
            }
            
            // 开始迭代滤波
            /*** iterated state estimation ***/
            double t_update_start = omp_get_wtime();

            ////////////////////////////////////////////////////////////////////////////////////////////////////// 
            g_timer.state_update = omp_get_wtime();
            kf.update_iterated_dyn_share_diagonal();            // TODO: STATE Update Core
            g_timer.state_update = omp_get_wtime() - g_timer.state_update;
            ////////////////////////////////////////////////////////////////////////////////////////////////////// 
            
            state_point = kf.get_x();

            
            PointCloudXYZI::Ptr world_lidar(new PointCloudXYZI);
            transformLidar(state_point, feats_down_body, world_lidar);


            if(!g_implicit_map_ptr->is_map_inited){
                // 由于点云的body var是一直不变的 因此提前计算 在迭代时可以复用
                var_down_body.clear();
                for (auto &pt : feats_down_body->points) {
                    V3D point_this(pt.x, pt.y, pt.z);
                    var_down_body.push_back(calcBodyCov(point_this, ranging_cov, angle_cov));
                }

                std::vector<pointWithCov> pv_list;  
                pv_list.reserve(feats_down_size);
                for (size_t i = 0; i < feats_down_body->size(); i++) {
                    pointWithCov pv;
                    pv.point << feats_down_body->points[i].x, feats_down_body->points[i].y, feats_down_body->points[i].z;
                    M3D cov_lidar = var_down_body[i];
                    M3D cov_world = transformLiDARCovToWorld(pv.point, kf, cov_lidar);
                    pv.cov = cov_world;
                    pv.point << world_lidar->points[i].x, world_lidar->points[i].y, world_lidar->points[i].z;
                    pv_list.push_back(pv);
                }
                t_update_start = omp_get_wtime();
                std::sort(pv_list.begin(), pv_list.end(), var_contrast);
                updateVoxelMapOMP(pv_list, max_voxel_size, max_layer, layer_size, max_points_size, max_points_size, min_eigen_value, voxel_map);
            }
            // Update points to init.
            if(!g_implicit_map_ptr->is_map_inited){          // if not inited, save points and wait to init.
                wait_to_init_pc += *world_lidar;
                cout << "... wait_to_init_pc size: " << wait_to_init_pc.points.size() << endl;
                my_tools::dsPointCloud(wait_to_init_pc, 0.05);
                sensor_msgs::PointCloud2 msg = my_tools::pcl2msg(wait_to_init_pc);
                pub_init_pc.publish(msg);
            }
            vector<V3D> p_list;
            p_list.reserve(feats_down_size);
            for (size_t i = 0; i < feats_down_body->size(); i++) {
                V3D point_world(world_lidar->points[i].x, world_lidar->points[i].y, world_lidar->points[i].z);
                p_list.push_back(point_world);
            }

            g_timer.point_push_tomap = omp_get_wtime();
            g_implicit_map_ptr->update(p_list);
            g_timer.point_push_tomap = omp_get_wtime() - g_timer.point_push_tomap;

            ////////////////////////////////////////////////////////////////////////////////////////////////////// 

            geoQuat.x = state_point.rot.coeffs()[0];
            geoQuat.y = state_point.rot.coeffs()[1];
            geoQuat.z = state_point.rot.coeffs()[2];
            geoQuat.w = state_point.rot.coeffs()[3];

            publish_odometry(pubOdomAftMapped);         // necessary for trajectory saver.
            if (path_en)        publish_path(pubPath);
            if (scan_pub_en)    publish_frame_world(pubLaserCloudFull);
            if (scan_pub_en && scan_body_pub_en) publish_frame_body(pubLaserCloudFull_body);


            g_timer.full_scan = omp_get_wtime() - g_timer.full_scan;
            g_timer.print();
        }
        rate.sleep();
    }


    // save map
    PointCloudXYZI::Ptr implicit_map_ptr(new PointCloudXYZI);
    // g_implicit_map_ptr->getFullPointCloud(*implicit_map_ptr);
    PointCloudXYZI::Ptr cloud_ds(new PointCloudXYZI);
    pcl::VoxelGrid<pcl::PointXYZINormal> voxel_grid;
    my_tools::dsPointCloud(*implicit_map_ptr);
    if (pcl::io::savePLYFileASCII(ply_filename, *implicit_map_ptr) == -1) {
        ROS_ERROR("Failed to save PLY file: %s", ply_filename.c_str());
    }
    ROS_INFO("--> Successfully saved %lu points to %s", cloud_ds->size(), ply_filename.c_str());

#endif

    return 0;
}
