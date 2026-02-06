#pragma once
#include <pcl/impl/point_types.hpp>
#include <pcl/point_cloud.h>
#include <vector>
#include <Eigen/Eigen>
#include <ros/ros.h>

#include "ros/publisher.h"
#include "voxel_map_util.hpp"

using namespace std;

class MyViewer{
    
public:
    MyViewer(const ros::NodeHandle& node) : node_(node){}
    void setMatches(const vector<ptpl> &p2p, const vector<p2v>& p2v, const vector<V3D> &no_match);
    void publishPointAndMatch(void);
    void init(void);
    void reset(void);

public:

    pcl::PointCloud<pcl::PointXYZINormal> p2p_pc_, p2v_pc_, nomatch_pc_;

    vector<V3D> p2p_, p2v_;
    vector<double> p2v_sigma_d_;

    ros::Publisher pub_p2p_pc, pub_p2v_pc, pub_nomatch_pc;
    ros::Publisher pub_p2p_marker, pub_p2v_marker;
    
    ros::NodeHandle node_;

};

extern std::shared_ptr<MyViewer> g_viewer;


