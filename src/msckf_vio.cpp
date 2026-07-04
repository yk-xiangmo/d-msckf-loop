// MSCKF_VIO extend with sfm initialization, add interface codes
// Modifier: Guisong Chen   guisongchen@163.com

/*
 * COPYRIGHT AND PERMISSION NOTICE
 * Penn Software MSCKF_VIO
 * Copyright (C) 2017 The Trustees of the University of Pennsylvania
 * All rights reserved.
 */

#include <iostream>
#include <iomanip>
#include <cmath>
#include <iterator>
#include <algorithm>
#include <set>

#include <Eigen/SVD>
#include <Eigen/QR>
#include <Eigen/SparseCore>
#include <Eigen/SPQRSupport>
#include <boost/math/distributions/chi_squared.hpp>

#include <eigen_conversions/eigen_msg.h>
#include <tf_conversions/tf_eigen.h>
#include <sensor_msgs/PointCloud2.h>
#include <pcl_ros/point_cloud.h>
#include <pcl/point_types.h>

#include <msckf_vio/msckf_vio.h>
#include <msckf_vio/math_utils.hpp>
#include <msckf_vio/utils.h>

//----codes for SFM---------
#include <nav_msgs/Path.h>
#include <fstream>
#define SFM 1
//-------------------------

//----codes for loop---------
#include <ros/package.h> 
#if LOOP_CLOSURE
#include "loop_closure/loop_closure.h"
#endif
//-------------------------

using namespace std;
using namespace Eigen;

namespace msckf_vio{
// Static member variables in IMUState class.
StateIDType IMUState::next_id = 0;
double IMUState::gyro_noise = 0.001;
double IMUState::acc_noise = 0.01;
double IMUState::gyro_bias_noise = 0.001;
double IMUState::acc_bias_noise = 0.01;
Vector3d IMUState::gravity = Vector3d(0, 0, -GRAVITY_ACCELERATION);
Isometry3d IMUState::T_imu_body = Isometry3d::Identity();

// Static member variables in CAMState class.
Isometry3d CAMState::T_cam0_cam1 = Isometry3d::Identity();

// Static member variables in Feature class.
FeatureIDType Feature::next_id = 0;
double Feature::observation_noise = 0.01;
Feature::OptimizationConfig Feature::optimization_config;

map<int, double> MsckfVio::chi_squared_test_table;

//----codes for tarjectory---------
nav_msgs::Path vio_path;
nav_msgs::Path vio_path_loop;

MsckfVio::MsckfVio(ros::NodeHandle& pnh):
  is_gravity_set(false),
  is_first_img(true),
  nh(pnh) {
  return;
}

bool MsckfVio::loadParameters() {
  // Frame id
  nh.param<string>("fixed_frame_id", fixed_frame_id, "world");
  nh.param<string>("child_frame_id", child_frame_id, "robot");
  nh.param<bool>("publish_tf", publish_tf, true);
  nh.param<double>("frame_rate", frame_rate, 40.0);
  nh.param<double>("position_std_threshold", position_std_threshold, 8.0);

  nh.param<double>("rotation_threshold", rotation_threshold, 0.2618);
  nh.param<double>("translation_threshold", translation_threshold, 0.4);
  nh.param<double>("tracking_rate_threshold", tracking_rate_threshold, 0.5);

  // Feature optimization parameters
  nh.param<double>("feature/config/translation_threshold",
      Feature::optimization_config.translation_threshold, 0.2);

  // Noise related parameters
  nh.param<double>("noise/gyro", IMUState::gyro_noise, 0.001);
  nh.param<double>("noise/acc", IMUState::acc_noise, 0.01);
  nh.param<double>("noise/gyro_bias", IMUState::gyro_bias_noise, 0.001);
  nh.param<double>("noise/acc_bias", IMUState::acc_bias_noise, 0.01);
  nh.param<double>("noise/feature", Feature::observation_noise, 0.01);

  // Use variance instead of standard deviation. --squared value
  IMUState::gyro_noise *= IMUState::gyro_noise;
  IMUState::acc_noise *= IMUState::acc_noise;
  IMUState::gyro_bias_noise *= IMUState::gyro_bias_noise;
  IMUState::acc_bias_noise *= IMUState::acc_bias_noise;
  Feature::observation_noise *= Feature::observation_noise;

  // Set the initial IMU state.
  // The intial orientation and position will be set to the origin
  // implicitly. But the initial velocity and bias can be
  // set by parameters.
  // TODO: is it reasonable to set the initial bias to 0?
  nh.param<double>("initial_state/velocity/x",
      state_server.imu_state.velocity(0), 0.0);
  nh.param<double>("initial_state/velocity/y",
      state_server.imu_state.velocity(1), 0.0);
  nh.param<double>("initial_state/velocity/z",
      state_server.imu_state.velocity(2), 0.0);

  // The initial covariance of orientation and position can be
  // set to 0. But for velocity, bias and extrinsic parameters,
  // there should be nontrivial uncertainty.
  double gyro_bias_cov, acc_bias_cov, velocity_cov;
  nh.param<double>("initial_covariance/velocity",
      velocity_cov, 0.25);
  nh.param<double>("initial_covariance/gyro_bias",
      gyro_bias_cov, 1e-4);
  nh.param<double>("initial_covariance/acc_bias",
      acc_bias_cov, 1e-2);

  double extrinsic_rotation_cov, extrinsic_translation_cov;
  nh.param<double>("initial_covariance/extrinsic_rotation_cov",
      extrinsic_rotation_cov, 3.0462e-4);
  nh.param<double>("initial_covariance/extrinsic_translation_cov",
      extrinsic_translation_cov, 1e-4);


  state_server.state_cov = MatrixXd::Zero(21, 21);
  for (int i = 3; i < 6; ++i)
    state_server.state_cov(i, i) = gyro_bias_cov;
  for (int i = 6; i < 9; ++i)
    state_server.state_cov(i, i) = velocity_cov;
  for (int i = 9; i < 12; ++i)
    state_server.state_cov(i, i) = acc_bias_cov;
  for (int i = 15; i < 18; ++i)
    state_server.state_cov(i, i) = extrinsic_rotation_cov;
  for (int i = 18; i < 21; ++i)
    state_server.state_cov(i, i) = extrinsic_translation_cov;

  // Transformation offsets between the frames involved.
  Isometry3d T_imu_cam0 = utils::getTransformEigen(nh, "cam0/T_cam_imu");
  Isometry3d T_imu_cam1 = utils::getTransformEigen(nh, "cam1/T_cam_imu");
  Isometry3d T_cam0_imu = T_imu_cam0.inverse();
  Isometry3d T_cam1_imu = T_imu_cam1.inverse();

#if SFM  
  ric[0] = T_cam0_imu.linear();
  tic[0] = T_cam0_imu.translation();
  ric[1] = T_cam1_imu.linear();
  tic[1] = T_cam1_imu.translation();
  
  cout << "pose cam0 -> imu" << endl;
  cout << ric[0] << endl;
  cout << tic[0].transpose() << endl;
  cout << "pose cam1 -> imu" << endl;
  cout << ric[1] << endl;
  cout << tic[1].transpose() << endl;
#endif
  

  state_server.imu_state.R_imu_cam0 = T_cam0_imu.linear().transpose();
  state_server.imu_state.t_cam0_imu = T_cam0_imu.translation();
  CAMState::T_cam0_cam1 =
    utils::getTransformEigen(nh, "cam1/T_cn_cnm1");
    
  // this should be Identity normally, since imu frame is consider as body frame
  IMUState::T_imu_body =
    utils::getTransformEigen(nh, "T_imu_body").inverse();

  // Maximum number of camera states to be stored
  nh.param<int>("max_cam_state_size", max_cam_state_size, 30);

  // SLAM feature parameters
  nh.param<int>("max_slam_features", max_slam_features, 0);
  nh.param<int>("slam_track_threshold", slam_track_threshold, 15);
  nh.param<double>("init_inv_depth_var", init_inv_depth_var, 0.01);

  // Pseudo-keyframe parameters
  nh.param<double>("pseudo_keyframe_translation_threshold",
                   pseudo_kf_translation_threshold, 0.1);
  nh.param<int>("min_triangulated_features_for_batch_removal",
                min_triangulated_features_for_batch_removal, 30);

  // [Log] trajectory output path and static init flag
  nh.param<std::string>("pose_output_path", pose_output_path_, "./output/msckf_pose.txt");
  nh.param<bool>("force_static_init", force_static_init_, false);

  // Read cam0 intrinsics for loop closure coordinate conversion
  {
    vector<double> cam0_intrinsics_temp(4);
    nh.getParam("cam0/intrinsics", cam0_intrinsics_temp);
    cam0_fx_ = cam0_intrinsics_temp[0];
    cam0_fy_ = cam0_intrinsics_temp[1];
    cam0_cx_ = cam0_intrinsics_temp[2];
    cam0_cy_ = cam0_intrinsics_temp[3];

    // Read cam0 distortion for loop closure keypoint undistortion
    vector<double> cam0_dist_temp(4, 0.0);
    nh.getParam("cam0/distortion_coeffs", cam0_dist_temp);
    cam0_k1_ = cam0_dist_temp[0];
    cam0_k2_ = cam0_dist_temp[1];
    cam0_p1_ = cam0_dist_temp[2];
    cam0_p2_ = cam0_dist_temp[3];
  }

  // [B2-1] PGO and drift compensation parameters
  nh.param<double>("smooth_distance", loop_smooth_distance_, 5.0);
  nh.param<bool>("enable_pgo", enable_pgo_, true);
  nh.param<bool>("enable_smooth_correction", enable_smooth_correction_, true);

  // [B3] Drift guard parameters
  nh.param<bool>("enable_drift_guard", enable_drift_guard_, true);
  nh.param<double>("drift_guard_max_yaw_deg", drift_guard_max_yaw_deg_, 5.0);
  nh.param<double>("drift_guard_max_xy_m", drift_guard_max_xy_m_, 0.60);
  nh.param<double>("drift_guard_max_z_m", drift_guard_max_z_m_, 0.25);
  nh.param<double>("drift_guard_consistency_yaw_deg", drift_guard_consistency_yaw_deg_, 3.0);
  nh.param<double>("drift_guard_consistency_pos_m", drift_guard_consistency_pos_m_, 0.25);
  nh.param<int>("drift_guard_required_hits", drift_guard_required_hits_, 1);

  ROS_INFO("===========================================");
  ROS_INFO("fixed frame id: %s", fixed_frame_id.c_str());
  ROS_INFO("child frame id: %s", child_frame_id.c_str());
  ROS_INFO("publish tf: %d", publish_tf);
  ROS_INFO("frame rate: %f", frame_rate);
  ROS_INFO("position std threshold: %f", position_std_threshold);
  ROS_INFO("Keyframe rotation threshold: %f", rotation_threshold);
  ROS_INFO("Keyframe translation threshold: %f", translation_threshold);
  ROS_INFO("Keyframe tracking rate threshold: %f", tracking_rate_threshold);
  ROS_INFO("gyro noise: %.10f", IMUState::gyro_noise);
  ROS_INFO("gyro bias noise: %.10f", IMUState::gyro_bias_noise);
  ROS_INFO("acc noise: %.10f", IMUState::acc_noise);
  ROS_INFO("acc bias noise: %.10f", IMUState::acc_bias_noise);
  ROS_INFO("observation noise: %.10f", Feature::observation_noise);
  ROS_INFO("initial velocity: %f, %f, %f",
      state_server.imu_state.velocity(0),
      state_server.imu_state.velocity(1),
      state_server.imu_state.velocity(2));
  ROS_INFO("initial gyro bias cov: %f", gyro_bias_cov);
  ROS_INFO("initial acc bias cov: %f", acc_bias_cov);
  ROS_INFO("initial velocity cov: %f", velocity_cov);
  ROS_INFO("initial extrinsic rotation cov: %f",
      extrinsic_rotation_cov);
  ROS_INFO("initial extrinsic translation cov: %f",
      extrinsic_translation_cov);

  ROS_INFO("max camera state #: %d", max_cam_state_size);
  ROS_INFO("===========================================");
  
  return true;
}

bool MsckfVio::createRosIO() {
  odom_pub = nh.advertise<nav_msgs::Odometry>("odom", 10);
  feature_pub = nh.advertise<sensor_msgs::PointCloud2>(
      "feature_point_cloud", 10);

  reset_srv = nh.advertiseService("reset", 
      &MsckfVio::resetCallback, this);

  imu_sub = nh.subscribe("imu", 100, 
      &MsckfVio::imuCallback, this);
  feature_sub = nh.subscribe("features", 40, 
      &MsckfVio::featureCallback, this);

  mocap_odom_sub = nh.subscribe("mocap_odom", 10, 
      &MsckfVio::mocapOdomCallback, this);
  mocap_odom_pub = nh.advertise<nav_msgs::Odometry>("gt_odom", 1);
  
  //-------code for tarjectory--------
  pub_vio_path = nh.advertise<nav_msgs::Path>("vio_path", 1000);
  pub_vio_path_loop = nh.advertise<nav_msgs::Path>("vio_path_loop", 1000);

  //-------loop-------
  raw_image_sub = nh.subscribe("/cam0/image_raw", 100, &MsckfVio::rawImageCallback, this);

  return true;
}

bool MsckfVio::initialize() {
  if (!loadParameters()) return false;
  ROS_INFO("Finish loading ROS parameters...");
  
 
  state_server.continuous_noise_cov = Matrix<double, 12, 12>::Zero();
    
  // diagonal matrix, directly multiply
  state_server.continuous_noise_cov.block<3, 3>(0, 0) =
    Matrix3d::Identity()*IMUState::gyro_noise;
  state_server.continuous_noise_cov.block<3, 3>(3, 3) =
    Matrix3d::Identity()*IMUState::gyro_bias_noise;
  state_server.continuous_noise_cov.block<3, 3>(6, 6) =
    Matrix3d::Identity()*IMUState::acc_noise;
  state_server.continuous_noise_cov.block<3, 3>(9, 9) =
    Matrix3d::Identity()*IMUState::acc_bias_noise;


  for (int i = 1; i < 100; ++i) {
    boost::math::chi_squared chi_squared_dist(i);
    chi_squared_test_table[i] = 
      boost::math::quantile(chi_squared_dist, 0.05);
  }
  
  // ================= LOOP CLOSURE STEP 1 START =================
  #if LOOP_CLOSURE
    ROS_INFO("Initializing Loop Closure Module...");
    
    // 1. 获取包路径 (假设 brief_k10L6.bin 放在 support_files 文件夹下)
    // 你需要手动把这个文件放到你的 msckf_vio/support_files/ 目录下
    std::string pkg_path = ros::package::getPath("msckf_vio");
    std::string voc_path = pkg_path + "/support_files/brief_k10L6.bin";
    std::string pattern_path = pkg_path + "/support_files/brief_pattern.yml";
    
    // 2. 实例化对象并加载词典
    loop_closure_ = new LoopClosure(voc_path, pattern_path);
    loop_closure_->enable_pgo = enable_pgo_;
    loop_closure_->setCamIntrinsics(cam0_fx_, cam0_fy_, cam0_cx_, cam0_cy_);
    loop_closure_->setCamDistortion(cam0_k1_, cam0_k2_, cam0_p1_, cam0_p2_);
  #endif
  // ================= LOOP CLOSURE STEP 1 END =================

#if SFM

  initSFM_ = new initial_sfm::InitSFM(ric, tic);

#endif
  
  if (!createRosIO()) return false;
  ROS_INFO("Finish creating ROS IO...");

  return true;
}

void MsckfVio::imuCallback(const sensor_msgs::ImuConstPtr& msg) {
  std::lock_guard<std::mutex> lock(filter_state_mutex_);
    
  // IMU msgs are pushed backed into a buffer instead of
  // being processed immediately. The IMU msgs are processed
  // when the next image is available, in which way, we can
  // easily handle the transfer delay.
  imu_msg_buffer.push_back(*msg);

#if SFM    
  if (!is_gravity_set)
  {
    initial_sfm::ImuPtr  imu_data(new initial_sfm::IMU_MSG());

    imu_data->header_ = msg->header.stamp.toSec();
    tf::vectorMsgToEigen(msg->angular_velocity, imu_data->angularVel_);
    tf::vectorMsgToEigen(msg->linear_acceleration, imu_data->linearAcc_);
    initSFM_->pubImuData(imu_data);
    
    if (initSFM_->initResult())
    {
        initializeGravityAndBias();
        is_gravity_set = true;
        
        delete initSFM_;
    }
    
    return;
  }

#else

  if (!is_gravity_set) {
    if (imu_msg_buffer.size() < 200) return;
    //if (imu_msg_buffer.size() < 10) return;
    initializeGravityAndBias();
    is_gravity_set = true;
  }
    return;

#endif

}

void MsckfVio::initializeGravityAndBias() {

#if SFM
  //---- sfm code---------
    state_server.imu_state.gyro_bias = initSFM_->gyrscopeBias();
    Vector3d gravity_imu = initSFM_->gravity();

    cout << "g_imu norm: " << gravity_imu.norm()
         << "\ng_imu: " << gravity_imu.transpose() << endl;

    Matrix3d R_world_imu;
    double g_imu_norm = gravity_imu.norm();
    Vector3d g_world{0, 0, g_imu_norm};
    R_world_imu = Eigen::Quaterniond::FromTwoVectors(g_world, gravity_imu).toRotationMatrix();
    state_server.imu_state.orientation = rotationToQuaternion(R_world_imu);

    cout << "world to imu rotation: " << state_server.imu_state.orientation.transpose() << endl;

    // Set velocity from SFM initialization
    Vector3d v_sfm = initSFM_->initialVelocity();
    // R_world_imu is actually R_imu_world (maps world->imu), so transpose to get world velocity
    Vector3d v_world = R_world_imu.transpose() * v_sfm;

    if (force_static_init_) {
        state_server.imu_state.velocity = Vector3d::Zero();
        cout << "force_static_init: velocity set to zero" << endl;
    } else {
        state_server.imu_state.velocity = v_world;
        cout << "dynamic init velocity (world): " << v_world.transpose() << endl;
    }

#ifdef THESIS_LOG
    // [Log] Write init_result.csv
    // gravity() returns g in c0 frame; velocity is the solved v of last frame in c0 frame,
    // then rotated to world frame. We always log the original solved velocity (before static override).
    {
        if (system("mkdir -p ./output") != 0) {
          ROS_WARN("Failed to create ./output directory");
        }
        double init_timestamp = imu_msg_buffer.back().header.stamp.toSec();
        Vector3d bg = initSFM_->gyrscopeBias();
        Vector3d g_log = initSFM_->gravity();  // c0 frame
        double s = initSFM_->scale();
        double init_ms = initSFM_->initElapsedMs();

        static bool header_written = false;
        ofstream init_log("./output/init_result.csv", ios::app);
        init_log.setf(ios::fixed, ios::floatfield);
        if (!header_written) {
            init_log << "timestamp_s,bg_x,bg_y,bg_z,g_x,g_y,g_z,v_x,v_y,v_z,scale,init_time_ms,static_mode" << endl;
            header_written = true;
        }
        init_log.precision(9);
        init_log << init_timestamp << ","
                 << bg.x() << "," << bg.y() << "," << bg.z() << ","
                 << g_log.x() << "," << g_log.y() << "," << g_log.z() << ","
                 << v_world.x() << "," << v_world.y() << "," << v_world.z() << ","
                 << s << "," << init_ms << ","
                 << (force_static_init_ ? 1 : 0) << endl;
        init_log.close();
        cout << "[Log] init_result.csv written at t=" << init_timestamp << endl;
    }
#endif

#else
  
  // Initialize gravity and gyro bias.
  Vector3d sum_angular_vel = Vector3d::Zero();
  Vector3d sum_linear_acc = Vector3d::Zero();

  for (const auto& imu_msg : imu_msg_buffer) {
    Vector3d angular_vel = Vector3d::Zero();
    Vector3d linear_acc = Vector3d::Zero();

    tf::vectorMsgToEigen(imu_msg.angular_velocity, angular_vel);
    tf::vectorMsgToEigen(imu_msg.linear_acceleration, linear_acc);

    sum_angular_vel += angular_vel;
    sum_linear_acc += linear_acc;
  }

  state_server.imu_state.gyro_bias = 
    sum_angular_vel / imu_msg_buffer.size();
  cout << "gyro_bias: " << 
    state_server.imu_state.gyro_bias.transpose() << endl;
  
  //IMUState::gravity =
  //  -sum_linear_acc / imu_msg_buffer.size();


  Vector3d gravity_imu = 
    sum_linear_acc / imu_msg_buffer.size();
  cout << "g_imu: " << gravity_imu.transpose() << endl;
  
  // Initialize the initial orientation, so that the estimation
  // is consistent with the inertial frame.
  double gravity_norm = gravity_imu.norm();
  IMUState::gravity = Vector3d(0.0, 0.0, -gravity_norm);
  Quaterniond q0_i_w = Quaterniond::FromTwoVectors(
    gravity_imu, -IMUState::gravity);
  
  // from world to imu
  state_server.imu_state.orientation = 
    rotationToQuaternion(q0_i_w.toRotationMatrix().transpose());
  cout << "world to imu rotation: " << 
    state_server.imu_state.orientation.transpose() << endl;
  
#endif

  return;
}

void MsckfVio::resetStateOnly() {
  // Reset the IMU state.
  IMUState& imu_state = state_server.imu_state;
  imu_state.time = 0.0;
  imu_state.orientation = Vector4d(0.0, 0.0, 0.0, 1.0);
  imu_state.position = Vector3d::Zero();
  imu_state.velocity = Vector3d::Zero();
  imu_state.gyro_bias = Vector3d::Zero();
  imu_state.acc_bias = Vector3d::Zero();
  imu_state.orientation_null = Vector4d(0.0, 0.0, 0.0, 1.0);
  imu_state.position_null = Vector3d::Zero();
  imu_state.velocity_null = Vector3d::Zero();

  // Remove all existing camera states.
  state_server.cam_states.clear();

  // Reset the state covariance.
  double gyro_bias_cov, acc_bias_cov, velocity_cov;
  nh.param<double>("initial_covariance/velocity", velocity_cov, 0.25);
  nh.param<double>("initial_covariance/gyro_bias", gyro_bias_cov, 1e-4);
  nh.param<double>("initial_covariance/acc_bias", acc_bias_cov, 1e-2);

  double extrinsic_rotation_cov, extrinsic_translation_cov;
  nh.param<double>("initial_covariance/extrinsic_rotation_cov", extrinsic_rotation_cov, 3.0462e-4);
  nh.param<double>("initial_covariance/extrinsic_translation_cov", extrinsic_translation_cov, 1e-4);

  state_server.state_cov = MatrixXd::Zero(21, 21);
  for (int i = 3; i < 6; ++i)
    state_server.state_cov(i, i) = gyro_bias_cov;
  for (int i = 6; i < 9; ++i)
    state_server.state_cov(i, i) = velocity_cov;
  for (int i = 9; i < 12; ++i)
    state_server.state_cov(i, i) = acc_bias_cov;
  for (int i = 15; i < 18; ++i)
    state_server.state_cov(i, i) = extrinsic_rotation_cov;
  for (int i = 18; i < 21; ++i)
    state_server.state_cov(i, i) = extrinsic_translation_cov;

  // Clear all existing features in the map.
  map_server.clear();
  slam_features.clear();

  // Clear caches and buffers.
  imu_msg_buffer.clear();
  lost_feature_cache_.clear();
  {
    std::lock_guard<std::mutex> lock(image_buf_mutex);
    image_buffer.clear();
  }

  // Reset startup flags.
  is_gravity_set = false;
  is_first_img = true;
}

void MsckfVio::reset() {
  std_srvs::Trigger::Request req;
  std_srvs::Trigger::Response res;
  (void)resetCallback(req, res);
}

bool MsckfVio::resetCallback(
    std_srvs::Trigger::Request& req,
    std_srvs::Trigger::Response& res) {
  std::lock_guard<std::mutex> lock(filter_state_mutex_);

  ROS_WARN("Start resetting msckf vio...");
  // Temporarily shutdown the subscribers to prevent the
  // state from updating.
  feature_sub.shutdown();
  imu_sub.shutdown();

  resetStateOnly();

  // Restart the subscribers.
  imu_sub = nh.subscribe("imu", 100,
      &MsckfVio::imuCallback, this);
  feature_sub = nh.subscribe("features", 40,
      &MsckfVio::featureCallback, this);

  // TODO: When can the reset fail?
  res.success = true;
  ROS_WARN("Resetting msckf vio completed...");
  return true;
}

void MsckfVio::featureCallback(
    const CameraMeasurementConstPtr& msg) {
  std::lock_guard<std::mutex> lock(filter_state_mutex_);

  struct FeatureCallbackTimingScope {
    FeatureCallbackTimingScope() : entry_time_(ros::Time::now()) {}

    ~FeatureCallbackTimingScope() {
      static int frame_index = 0;
      static int measured_count = 0;
      static double sum_ms = 0.0;
      static bool written = false;
      static const int kSkipFrames = 200;
      static const int kMeasuredFrames = 1000;

      ++frame_index;
      const ros::Time exit_time = ros::Time::now();
      const double elapsed_ms = (exit_time - entry_time_).toSec() * 1000.0;

      if (frame_index <= kSkipFrames || measured_count >= kMeasuredFrames) {
        return;
      }

      sum_ms += elapsed_ms;
      ++measured_count;

      if (!written && measured_count == kMeasuredFrames) {
        if (system("mkdir -p ./output") != 0) {
          ROS_WARN("Failed to create ./output directory");
        }

        std::ofstream timing_log("./output/feature_callback_timing.txt");
        if (!timing_log.is_open()) {
          ROS_WARN("Failed to open ./output/feature_callback_timing.txt");
          return;
        }

        const double avg_ms = sum_ms / static_cast<double>(kMeasuredFrames);
        timing_log << "skip_frames=" << kSkipFrames << std::endl;
        timing_log << "measured_frames=" << kMeasuredFrames << std::endl;
        timing_log << std::fixed << std::setprecision(3)
                   << "avg_feature_callback_ms=" << avg_ms << std::endl;
        timing_log.flush();

        written = true;
        ROS_INFO("Feature callback timing written to ./output/feature_callback_timing.txt");
      }
    }

    ros::Time entry_time_;
  };

  FeatureCallbackTimingScope feature_callback_timing_scope;
    
#if SFM

  //-------------sfm------------------------
    if (!is_gravity_set)
    {

        initial_sfm::ImgPtr image(new initial_sfm::IMG_MSG());
        image->header_ = msg->header.stamp.toSec();
        
        for (const auto& feature : msg->features) 
        {
            Vector4d pixel(feature.u0, feature.v0, feature.u1, feature.v1);
            image->features_[static_cast<int>(feature.id)] = pixel;
        }
        
        initSFM_->pubImageData(image);
        
        return;
    }  
  //-------------sfm------------------------
  
#else
  
  // Return if the gravity vector has not been set.
  if (!is_gravity_set) return;

#endif

  // Start the system if the first image is received.
  // The frame where the first image is received will be
  // the origin.
  if (is_first_img) {
    is_first_img = false;
    state_server.imu_state.time = msg->header.stamp.toSec();
  }

  static double max_processing_time = 0.0;
  static int critical_time_cntr = 0;
  double processing_start_time = ros::Time::now().toSec();

  // Propogate the IMU state.
  // that are received before the image msg.
  ros::Time start_time = ros::Time::now();
  batchImuProcessing(msg->header.stamp.toSec());
  double imu_processing_time = (
      ros::Time::now()-start_time).toSec();

  // Augment the state vector.
  start_time = ros::Time::now();
  stateAugmentation(msg->header.stamp.toSec());
  double state_augmentation_time = (
      ros::Time::now()-start_time).toSec();

  if (!sanitizeSlamStateLayout("featureCallback after stateAugmentation")) {
    ROS_WARN("SLAM state corrected after stateAugmentation, skipping frame");
    return;
  }

  // Add new observations for existing features or new
  // features in the map server.
  start_time = ros::Time::now();
  addFeatureObservations(msg);
  double add_observations_time = (
      ros::Time::now()-start_time).toSec();

  // --- SLAM stats snapshots ---
  int slam_count_before_augment = (int)slam_features.size();
  int cov_size_before_augment = (int)state_server.state_cov.rows();

  // SLAM: augment long-tracked features into state vector
  start_time = ros::Time::now();
  augmentSlamFeatures();
  double slam_augment_time = (
      ros::Time::now()-start_time).toSec();

  int slam_count_after_augment = (int)slam_features.size();
  int cov_size_after_augment = (int)state_server.state_cov.rows();

  // SLAM: per-frame EKF update for SLAM features
  start_time = ros::Time::now();
  updateSlamFeatures();
  double slam_update_time = (
      ros::Time::now()-start_time).toSec();

  int cov_size_after_update = (int)state_server.state_cov.rows();

  if (!sanitizeSlamStateLayout("featureCallback after updateSlamFeatures")) {
    ROS_WARN("SLAM state corrected after updateSlamFeatures, skipping frame");
    return;
  }

  // Perform measurement update if necessary (MSCKF features only).
  start_time = ros::Time::now();
  removeLostFeatures();
  double remove_lost_features_time = (
      ros::Time::now()-start_time).toSec();

  if (!sanitizeSlamStateLayout("featureCallback after removeLostFeatures")) {
    ROS_WARN("SLAM state corrected after removeLostFeatures, skipping frame");
    return;
  }

  int slam_count_before_prune = (int)slam_features.size();

  // SLAM: prune dead SLAM features before cam state pruning
  start_time = ros::Time::now();
  pruneSlamFeatures();
  double slam_prune_time = (
      ros::Time::now()-start_time).toSec();

  int slam_count_after_prune = (int)slam_features.size();
  int cov_size_after_prune = (int)state_server.state_cov.rows();

  start_time = ros::Time::now();
  pruneCamStateBuffer();
  double prune_cam_states_time = (
      ros::Time::now()-start_time).toSec();

  int slam_count_final = (int)slam_features.size();
  int cov_size_final = (int)state_server.state_cov.rows();
  int cam_count_final = (int)state_server.cam_states.size();

  if (!sanitizeSlamStateLayout("featureCallback after pruneCamStateBuffer")) {
    ROS_WARN("SLAM state corrected after pruneCamStateBuffer, skipping frame");
    return;
  }

  // --- Write SLAM stage stats CSV ---
  {
    static std::ofstream slam_log("./output/slam_stage_stats.csv");
    static bool slam_header = false;
    if (!slam_header) {
      if (system("mkdir -p ./output") != 0) {
        ROS_WARN("Failed to create ./output directory");
      }
      slam_log << "timestamp_s,cam_state_id,cam_count,"
               << "slam_before_augment,cov_before_augment,"
               << "slam_after_augment,cov_after_augment,slam_augmented,"
               << "cov_after_update,"
               << "slam_before_prune,slam_after_prune,slam_pruned,cov_after_prune,"
               << "slam_final,cov_final,"
               << "slam_augment_ms,slam_update_ms,slam_prune_ms"
               << std::endl;
      slam_header = true;
    }
    int slam_augmented = slam_count_after_augment - slam_count_before_augment;
    int slam_pruned = slam_count_before_prune - slam_count_after_prune;
    slam_log << std::fixed << std::setprecision(9)
             << msg->header.stamp.toSec() << ","
             << state_server.imu_state.id << ","
             << cam_count_final << ","
             << slam_count_before_augment << ","
             << cov_size_before_augment << ","
             << slam_count_after_augment << ","
             << cov_size_after_augment << ","
             << slam_augmented << ","
             << cov_size_after_update << ","
             << slam_count_before_prune << ","
             << slam_count_after_prune << ","
             << slam_pruned << ","
             << cov_size_after_prune << ","
             << slam_count_final << ","
             << cov_size_final << ","
             << std::setprecision(3)
             << slam_augment_time * 1000.0 << ","
             << slam_update_time * 1000.0 << ","
             << slam_prune_time * 1000.0
             << std::endl;
    slam_log.flush();
  }

  // Publish the odometry.
  start_time = ros::Time::now();
  publish(msg->header.stamp);
  double publish_time = (
      ros::Time::now()-start_time).toSec();

  // Reset the system if necessary.
  onlineReset();

  double processing_end_time = ros::Time::now().toSec();
  double processing_time =
    processing_end_time - processing_start_time;
  if (processing_time > 1.0/frame_rate) {
    ++critical_time_cntr;
    ROS_INFO("\033[1;31mTotal processing time %f/%d...\033[0m",
        processing_time, critical_time_cntr);
    //printf("IMU processing time: %f/%f\n",
    //    imu_processing_time, imu_processing_time/processing_time);
    //printf("State augmentation time: %f/%f\n",
    //    state_augmentation_time, state_augmentation_time/processing_time);
    //printf("Add observations time: %f/%f\n",
    //    add_observations_time, add_observations_time/processing_time);
    printf("Remove lost features time: %f/%f\n",
        remove_lost_features_time, remove_lost_features_time/processing_time);
    printf("Remove camera states time: %f/%f\n",
        prune_cam_states_time, prune_cam_states_time/processing_time);
    //printf("Publish time: %f/%f\n",
    //    publish_time, publish_time/processing_time);
  }

  return;
}

void MsckfVio::mocapOdomCallback(
    const nav_msgs::OdometryConstPtr& msg) {
  static bool first_mocap_odom_msg = true;

  // If this is the first mocap odometry messsage, set
  // the initial frame.
  if (first_mocap_odom_msg) {
    Quaterniond orientation;
    Vector3d translation;
    tf::pointMsgToEigen(
        msg->pose.pose.position, translation);
    tf::quaternionMsgToEigen(
        msg->pose.pose.orientation, orientation);
    //tf::vectorMsgToEigen(
    //    msg->transform.translation, translation);
    //tf::quaternionMsgToEigen(
    //    msg->transform.rotation, orientation);
    mocap_initial_frame.linear() = orientation.toRotationMatrix();
    mocap_initial_frame.translation() = translation;
    first_mocap_odom_msg = false;
  }

  // Transform the ground truth.
  Quaterniond orientation;
  Vector3d translation;
  //tf::vectorMsgToEigen(
  //    msg->transform.translation, translation);
  //tf::quaternionMsgToEigen(
  //    msg->transform.rotation, orientation);
  tf::pointMsgToEigen(
      msg->pose.pose.position, translation);
  tf::quaternionMsgToEigen(
      msg->pose.pose.orientation, orientation);

  Eigen::Isometry3d T_b_v_gt;
  T_b_v_gt.linear() = orientation.toRotationMatrix();
  T_b_v_gt.translation() = translation;
  Eigen::Isometry3d T_b_w_gt = mocap_initial_frame.inverse() * T_b_v_gt;

  //Eigen::Vector3d body_velocity_gt;
  //tf::vectorMsgToEigen(msg->twist.twist.linear, body_velocity_gt);
  //body_velocity_gt = mocap_initial_frame.linear().transpose() *
  //  body_velocity_gt;

  // Ground truth tf.
  if (publish_tf) {
    tf::Transform T_b_w_gt_tf;
    tf::transformEigenToTF(T_b_w_gt, T_b_w_gt_tf);
    tf_pub.sendTransform(tf::StampedTransform(
          T_b_w_gt_tf, msg->header.stamp, fixed_frame_id, child_frame_id+"_mocap"));
  }

  // Ground truth odometry.
  nav_msgs::Odometry mocap_odom_msg;
  mocap_odom_msg.header.stamp = msg->header.stamp;
  mocap_odom_msg.header.frame_id = fixed_frame_id;
  mocap_odom_msg.child_frame_id = child_frame_id+"_mocap";

  tf::poseEigenToMsg(T_b_w_gt, mocap_odom_msg.pose.pose);
  //tf::vectorEigenToMsg(body_velocity_gt,
  //    mocap_odom_msg.twist.twist.linear);

  mocap_odom_pub.publish(mocap_odom_msg);
  return;
}

void MsckfVio::batchImuProcessing(const double& time_bound) {
  // Counter how many IMU msgs in the buffer are used.
  int used_imu_msg_cntr = 0;

  // imu data interval:  state_server.header.stamp =< msgs.stamp <= time_bound 
  for (const auto& imu_msg : imu_msg_buffer) {
    double imu_time = imu_msg.header.stamp.toSec();
    if (imu_time < state_server.imu_state.time) {
      ++used_imu_msg_cntr;
      continue;
    }
    if (imu_time > time_bound) break;

    // Convert the msgs.
    Vector3d m_gyro, m_acc;
    tf::vectorMsgToEigen(imu_msg.angular_velocity, m_gyro);
    tf::vectorMsgToEigen(imu_msg.linear_acceleration, m_acc);

    // Execute process model.
    // update X_imu, covariance matrix P
    processModel(imu_time, m_gyro, m_acc);
    ++used_imu_msg_cntr;
  }

  // Set the state ID for the new IMU state.
  state_server.imu_state.id = IMUState::next_id++;

  // Remove all used IMU msgs.
  imu_msg_buffer.erase(imu_msg_buffer.begin(),
      imu_msg_buffer.begin()+used_imu_msg_cntr);

  return;
}

void MsckfVio::processModel(const double& time,
    const Vector3d& m_gyro,
    const Vector3d& m_acc) {

  // Remove the bias from the measured gyro and acceleration
  IMUState& imu_state = state_server.imu_state;
  

  Vector3d gyro = m_gyro - imu_state.gyro_bias;
  Vector3d acc = m_acc - imu_state.acc_bias;
  double dtime = time - imu_state.time;

  // Compute discrete transition and noise covariance matrix
  
  Matrix<double, 21, 21> F = Matrix<double, 21, 21>::Zero();
  Matrix<double, 21, 12> G = Matrix<double, 21, 12>::Zero();

  F.block<3, 3>(0, 0) = -skewSymmetric(gyro);
  F.block<3, 3>(0, 3) = -Matrix3d::Identity();
  F.block<3, 3>(6, 0) = -quaternionToRotation(
      imu_state.orientation).transpose()*skewSymmetric(acc);
  F.block<3, 3>(6, 9) = -quaternionToRotation(
      imu_state.orientation).transpose();
  F.block<3, 3>(12, 6) = Matrix3d::Identity();

  G.block<3, 3>(0, 0) = -Matrix3d::Identity();
  G.block<3, 3>(3, 3) = Matrix3d::Identity();
  G.block<3, 3>(6, 6) = -quaternionToRotation(
      imu_state.orientation).transpose();
  G.block<3, 3>(9, 9) = Matrix3d::Identity();
  
  Matrix<double, 21, 21> Fdt = F * dtime;
  Matrix<double, 21, 21> Fdt_square = Fdt * Fdt;
  Matrix<double, 21, 21> Fdt_cube = Fdt_square * Fdt;
  Matrix<double, 21, 21> Phi = Matrix<double, 21, 21>::Identity() +
    Fdt + 0.5*Fdt_square + (1.0/6.0)*Fdt_cube;

  // Propogate the state using 4th order Runge-Kutta
  predictNewState(dtime, gyro, acc);

  // Modify the transition matrix
  Matrix3d R_kk_1 = quaternionToRotation(imu_state.orientation_null);
  Phi.block<3, 3>(0, 0) = quaternionToRotation(imu_state.orientation) * R_kk_1.transpose();

  Vector3d u = R_kk_1 * IMUState::gravity;
  RowVector3d s = (u.transpose()*u).inverse() * u.transpose();

  Matrix3d A1 = Phi.block<3, 3>(6, 0);
  Vector3d w1 = skewSymmetric(imu_state.velocity_null-imu_state.velocity) * IMUState::gravity;
  Phi.block<3, 3>(6, 0) = A1 - (A1*u-w1)*s;

  Matrix3d A2 = Phi.block<3, 3>(12, 0);
  Vector3d w2 = skewSymmetric(dtime*imu_state.velocity_null+imu_state.position_null-imu_state.position) *
                IMUState::gravity;
  Phi.block<3, 3>(12, 0) = A2 - (A2*u-w2)*s;

  Matrix<double, 21, 21> Q = Phi*G*state_server.continuous_noise_cov*G.transpose()*Phi.transpose()*dtime;
  state_server.state_cov.block<21, 21>(0, 0) = Phi*state_server.state_cov.block<21, 21>(0, 0)*Phi.transpose() + Q;

  if (state_server.cam_states.size() > 0) {
    
    state_server.state_cov.block(0, 21, 21, state_server.state_cov.cols()-21) =
      Phi * state_server.state_cov.block(0, 21, 21, state_server.state_cov.cols()-21);
    
    state_server.state_cov.block(21, 0, state_server.state_cov.rows()-21, 21) =
      state_server.state_cov.block(21, 0, state_server.state_cov.rows()-21, 21) * Phi.transpose();
  }

  // make sure P is symmetric matrix
  MatrixXd state_cov_fixed = (state_server.state_cov + state_server.state_cov.transpose()) / 2.0;
  state_server.state_cov = state_cov_fixed;

  // Update the state correspondes to null space.
  imu_state.orientation_null = imu_state.orientation;
  imu_state.position_null = imu_state.position;
  imu_state.velocity_null = imu_state.velocity;

  // Update the state info
  // current imu is processed, set this as start time for next process
  state_server.imu_state.time = time;
  
  return;
}

void MsckfVio::predictNewState(const double& dt,
    const Vector3d& gyro,
    const Vector3d& acc) {
    
  double gyro_norm = gyro.norm();
  Matrix4d Omega = Matrix4d::Zero();
  Omega.block<3, 3>(0, 0) = -skewSymmetric(gyro);
  Omega.block<3, 1>(0, 3) = gyro;
  Omega.block<1, 3>(3, 0) = -gyro;

  Vector4d& q = state_server.imu_state.orientation;
  Vector3d& v = state_server.imu_state.velocity;
  Vector3d& p = state_server.imu_state.position;

  // Some pre-calculation
  
  Vector4d dq_dt, dq_dt2;
  if (gyro_norm > 1e-5)
  {
      
    dq_dt = (cos(gyro_norm*dt*0.5)*Matrix4d::Identity() +
             1/gyro_norm*sin(gyro_norm*dt*0.5)*Omega) * q;
    
    dq_dt2 = (cos(gyro_norm*dt*0.25)*Matrix4d::Identity() +
             1/gyro_norm*sin(gyro_norm*dt*0.25)*Omega) * q;
  }
  else 
  {
    
    dq_dt = (Matrix4d::Identity()+0.5*dt*Omega) * cos(gyro_norm*dt*0.5) * q;
      
    dq_dt2 = (Matrix4d::Identity()+0.25*dt*Omega) *cos(gyro_norm*dt*0.25) * q;
  }
  
  // R(t+dt), transpose: from imu to world frame 
  Matrix3d dR_dt_transpose = quaternionToRotation(dq_dt).transpose();
  // R(d+dt/2)
  Matrix3d dR_dt2_transpose = quaternionToRotation(dq_dt2).transpose();

  // k1 = f(tn, yn) -- slope of yn, aka dyn_dt
  Vector3d k1_v_dot = quaternionToRotation(q).transpose()*acc + IMUState::gravity;
  Vector3d k1_p_dot = v;

  // k2 = f(tn+dt/2, yn+k1*dt/2)
  Vector3d k1_v = v + k1_v_dot*dt/2;
  Vector3d k2_v_dot = dR_dt2_transpose*acc + IMUState::gravity;
  Vector3d k2_p_dot = k1_v;

  // k3 = f(tn+dt/2, yn+k2*dt/2)
  Vector3d k2_v = v + k2_v_dot*dt/2;
  Vector3d k3_v_dot = dR_dt2_transpose*acc + IMUState::gravity;
  Vector3d k3_p_dot = k2_v;

  // k4 = f(tn+dt, yn+k3*dt)
  Vector3d k3_v = v + k3_v_dot*dt;
  Vector3d k4_v_dot = dR_dt_transpose*acc + IMUState::gravity;
  Vector3d k4_p_dot = k3_v;

  // yn+1 = yn + dt/6*(k1+2*k2+2*k3+k4)
  q = dq_dt;
  quaternionNormalize(q);
  v = v + dt/6*(k1_v_dot+2*k2_v_dot+2*k3_v_dot+k4_v_dot);
  p = p + dt/6*(k1_p_dot+2*k2_p_dot+2*k3_p_dot+k4_p_dot);

  return;
}

void MsckfVio::stateAugmentation(const double& time) {

  // read from param, rotation from imu to camera, extrinsic
  const Matrix3d& R_i_c = state_server.imu_state.R_imu_cam0;
  
  // translation from camera to imu, extrinsic
  const Vector3d& t_c_i = state_server.imu_state.t_cam0_imu;

  // Add a new camera state to the state server.
  
  // from world to imu
  Matrix3d R_w_i = quaternionToRotation(state_server.imu_state.orientation);
  
  // from world to camera
  Matrix3d R_w_c = R_i_c * R_w_i;
  
  // from camera to world
  Vector3d t_c_w = state_server.imu_state.position + R_w_i.transpose()*t_c_i;

  // update StateVector
  // cam_states: map<imu_state.id, CAMState>
  state_server.cam_states[state_server.imu_state.id] = CAMState(state_server.imu_state.id);
  CAMState& cam_state = state_server.cam_states[state_server.imu_state.id];

  cam_state.time = time;
  
  // from world to camera
  cam_state.orientation = rotationToQuaternion(R_w_c);
  
  // camera position in world frame
  cam_state.position = t_c_w;

  cam_state.orientation_null = cam_state.orientation;
  cam_state.position_null = cam_state.position;

  // Pseudo-keyframe decision
  if (state_server.cam_states.size() <= 1) {
    // First frame is always a keyframe
    cam_state.is_keyframe = true;
  } else {
    // Find the previous cam state and the last keyframe
    auto cur_iter = state_server.cam_states.end();
    --cur_iter; // points to the newly added state
    auto prev_iter = cur_iter;
    --prev_iter; // points to the previous state

    // Condition 1: translation > threshold
    double trans = (cam_state.position - prev_iter->second.position).norm();
    bool cond_translation = (trans > pseudo_kf_translation_threshold);

    // Condition 2: more than 2 consecutive non-keyframes since last keyframe
    int non_kf_count = 0;
    for (auto it = prev_iter; ; ) {
      if (it->second.is_keyframe) break;
      ++non_kf_count;
      if (it == state_server.cam_states.begin()) break;
      --it;
    }
    bool cond_gap = (non_kf_count >= 2);

    cam_state.is_keyframe = (cond_translation || cond_gap);
  }

  // Update the covariance matrix of the state.
  // To simplify computation, the matrix J below is the nontrivial block
  // in Equation (16) in "A Multi-State Constraint Kalman Filter for Vision-aided Inertial Navigation".
  Matrix<double, 6, 21> J = Matrix<double, 6, 21>::Zero();
  J.block<3, 3>(0, 0) = R_i_c;
  J.block<3, 3>(0, 15) = Matrix3d::Identity();
  J.block<3, 3>(3, 0) = skewSymmetric(R_w_i.transpose()*t_c_i);
  //J.block<3, 3>(3, 0) = -R_w_i.transpose()*skewSymmetric(t_c_i);
  J.block<3, 3>(3, 12) = Matrix3d::Identity();
  J.block<3, 3>(3, 18) = R_w_i.transpose();

  // Resize the state covariance matrix.
  // The new camera state must be inserted before SLAM feature dimensions.
  // State layout: [IMU(21) | cam_states(6*N) | slam_features(Ns)]
  size_t old_size = state_server.state_cov.rows();
  int n_slam = (int)slam_features.size();
  // Insert position: right after the last existing camera state block
  // (note: cam_states map already has the new state added above,
  //  so the number of OLD camera states = cam_states.size() - 1)
  int insert_pos = 21 + 6 * ((int)state_server.cam_states.size() - 1);

  if (n_slam == 0) {
    // No SLAM features — simple append (original logic)
    state_server.state_cov.conservativeResize(old_size+6, old_size+6);

    const Matrix<double, 21, 21>& P11 = state_server.state_cov.block<21, 21>(0, 0);
    const MatrixXd& P12 = state_server.state_cov.block(0, 21, 21, old_size-21);

    state_server.state_cov.block(old_size, 0, 6, old_size) << J*P11, J*P12;
    state_server.state_cov.block(0, old_size, old_size, 6) =
      state_server.state_cov.block(old_size, 0, 6, old_size).transpose();
    state_server.state_cov.block<6, 6>(old_size, old_size) = J * P11 * J.transpose();
  } else {
    // SLAM features exist at the tail — insert new cam state rows/cols
    // at position insert_pos, shifting SLAM blocks right/down.
    int new_size = old_size + 6;
    MatrixXd new_cov = MatrixXd::Zero(new_size, new_size);

    // Copy top-left block [0:insert_pos, 0:insert_pos]
    new_cov.topLeftCorner(insert_pos, insert_pos) =
      state_server.state_cov.topLeftCorner(insert_pos, insert_pos);

    // Copy top-right block [0:insert_pos, insert_pos:old_size] -> shifted to col insert_pos+6
    new_cov.block(0, insert_pos+6, insert_pos, old_size-insert_pos) =
      state_server.state_cov.block(0, insert_pos, insert_pos, old_size-insert_pos);

    // Copy bottom-left block [insert_pos:old_size, 0:insert_pos] -> shifted to row insert_pos+6
    new_cov.block(insert_pos+6, 0, old_size-insert_pos, insert_pos) =
      state_server.state_cov.block(insert_pos, 0, old_size-insert_pos, insert_pos);

    // Copy bottom-right block [insert_pos:old_size, insert_pos:old_size] -> shifted
    new_cov.block(insert_pos+6, insert_pos+6, old_size-insert_pos, old_size-insert_pos) =
      state_server.state_cov.block(insert_pos, insert_pos, old_size-insert_pos, old_size-insert_pos);

    // Now fill in the new camera state's rows and columns
    // P11 = IMU-IMU block, P1_rest = IMU cross-corr with everything after IMU
    const Matrix<double, 21, 21>& P11 = state_server.state_cov.block<21, 21>(0, 0);

    // New cam row: J * [P11 | P12_all]  where P12_all is cols 21..old_size-1
    // But we need to place it at row insert_pos, with the SLAM columns shifted
    // Compute the full new cam row against the OLD state
    MatrixXd JP_row = MatrixXd::Zero(6, old_size);
    JP_row.block(0, 0, 6, 21) = J * P11;
    JP_row.block(0, 21, 6, old_size-21) = J * state_server.state_cov.block(0, 21, 21, old_size-21);

    // Place into new_cov: cols [0:insert_pos] stay, cols [insert_pos:old_size] shift to [insert_pos+6:]
    new_cov.block(insert_pos, 0, 6, insert_pos) = JP_row.block(0, 0, 6, insert_pos);
    new_cov.block(insert_pos, insert_pos+6, 6, old_size-insert_pos) =
      JP_row.block(0, insert_pos, 6, old_size-insert_pos);

    // New cam column: transpose of row
    new_cov.block(0, insert_pos, insert_pos, 6) =
      new_cov.block(insert_pos, 0, 6, insert_pos).transpose();
    new_cov.block(insert_pos+6, insert_pos, old_size-insert_pos, 6) =
      new_cov.block(insert_pos, insert_pos+6, 6, old_size-insert_pos).transpose();

    // New cam diagonal block
    new_cov.block<6, 6>(insert_pos, insert_pos) = J * P11 * J.transpose();

    state_server.state_cov = new_cov;

    // Update SLAM feature state indices (shifted by 6)
    for (auto& kv : slam_features)
      kv.second.state_index += 6;
  }

  // Fix the covariance to be symmetric
  MatrixXd state_cov_fixed = (state_server.state_cov + state_server.state_cov.transpose()) / 2.0;
  state_server.state_cov = state_cov_fixed;

  return;
}

void MsckfVio::addFeatureObservations(const CameraMeasurementConstPtr& msg) {

  StateIDType state_id = state_server.imu_state.id;
  int curr_feature_num = map_server.size();
  int tracked_feature_num = 0;

  // Add new observations for existing features or new
  // features in the map server.
  for (const auto& feature : msg->features) {
    if (map_server.find(feature.id) == map_server.end()) {
      // This is a new feature.
      map_server[feature.id] = Feature(feature.id);
      map_server[feature.id].observations[state_id] =
        Vector4d(feature.u0, feature.v0,
            feature.u1, feature.v1);
    } else {
      // This is an old feature.
      map_server[feature.id].observations[state_id] =
        Vector4d(feature.u0, feature.v0,
            feature.u1, feature.v1);
      ++tracked_feature_num;
    }
  }

  tracking_rate = static_cast<double>(tracked_feature_num) / static_cast<double>(curr_feature_num);

  return;
}

void MsckfVio::measurementJacobian(const StateIDType& cam_state_id,
                                   const FeatureIDType& feature_id,
                                   Matrix<double, 4, 6>& H_x, Matrix<double, 4, 3>& H_f, Vector4d& r) {

  // Prepare all the required data.
  // Fix B: use find() instead of operator[] to avoid inserting ghost cam states
  auto cam_it = state_server.cam_states.find(cam_state_id);
  if (cam_it == state_server.cam_states.end()) {
    H_x.setZero(); H_f.setZero(); r.setZero();
    return;
  }
  const CAMState& cam_state = cam_it->second;
  const Feature& feature = map_server[feature_id];

  // Cam0 pose.
  Matrix3d R_w_c0 = quaternionToRotation(cam_state.orientation);
  const Vector3d& t_c0_w = cam_state.position;

  // Cam1 pose.
  Matrix3d R_c0_c1 = CAMState::T_cam0_cam1.linear();
  Matrix3d R_w_c1 = CAMState::T_cam0_cam1.linear() * R_w_c0;
  Vector3d t_c1_w = t_c0_w - R_w_c1.transpose()*CAMState::T_cam0_cam1.translation();

  // 3d feature position in the world frame.
  // And its observation with the stereo cameras.
  const Vector3d& p_w = feature.position;
  const Vector4d& z = feature.observations.find(cam_state_id)->second;

  // Convert the feature position from the world frame to
  // the cam0 and cam1 frame.
  Vector3d p_c0 = R_w_c0 * (p_w - t_c0_w);
  Vector3d p_c1 = R_w_c1 * (p_w - t_c1_w);
  
  Matrix<double, 4, 3> dz_dpc0 = Matrix<double, 4, 3>::Zero();
  dz_dpc0(0, 0) = 1 / p_c0(2);
  dz_dpc0(1, 1) = 1 / p_c0(2);
  dz_dpc0(0, 2) = -p_c0(0) / (p_c0(2)*p_c0(2));
  dz_dpc0(1, 2) = -p_c0(1) / (p_c0(2)*p_c0(2));

  Matrix<double, 4, 3> dz_dpc1 = Matrix<double, 4, 3>::Zero();
  dz_dpc1(2, 0) = 1 / p_c1(2);
  dz_dpc1(3, 1) = 1 / p_c1(2);
  dz_dpc1(2, 2) = -p_c1(0) / (p_c1(2)*p_c1(2));
  dz_dpc1(3, 2) = -p_c1(1) / (p_c1(2)*p_c1(2));

  Matrix<double, 3, 6> dpc0_dxc = Matrix<double, 3, 6>::Zero();
  dpc0_dxc.leftCols(3) = skewSymmetric(p_c0);
  dpc0_dxc.rightCols(3) = -R_w_c0;

  Matrix<double, 3, 6> dpc1_dxc = Matrix<double, 3, 6>::Zero();
  dpc1_dxc.leftCols(3) = R_c0_c1 * skewSymmetric(p_c0);
  dpc1_dxc.rightCols(3) = -R_w_c1;

  Matrix3d dpc0_dpg = R_w_c0;
  Matrix3d dpc1_dpg = R_w_c1;

  H_x = dz_dpc0*dpc0_dxc + dz_dpc1*dpc1_dxc;
  H_f = dz_dpc0*dpc0_dpg + dz_dpc1*dpc1_dpg;

  // Modifty the measurement Jacobian to ensure
  // observability constrain.
  Matrix<double, 4, 6> A = H_x;
  Matrix<double, 6, 1> u = Matrix<double, 6, 1>::Zero();
  
  u.block<3, 1>(0, 0) = quaternionToRotation(cam_state.orientation_null) * IMUState::gravity;
  u.block<3, 1>(3, 0) = skewSymmetric(p_w-cam_state.position_null) * IMUState::gravity;
  
  H_x = A - A*u*(u.transpose()*u).inverse()*u.transpose();
  H_f = -H_x.block<4, 3>(0, 3);

  // Compute the residual.
  r = z - Vector4d(p_c0(0)/p_c0(2), p_c0(1)/p_c0(2), p_c1(0)/p_c1(2), p_c1(1)/p_c1(2));

  return;
}


void MsckfVio::featureJacobian(const FeatureIDType& feature_id,
                               const std::vector<StateIDType>& cam_state_ids,
                               MatrixXd& H_x, VectorXd& r) {

  const auto& feature = map_server[feature_id];

  // Check how many camera states in the provided camera
  // id camera has actually seen this feature.
  vector<StateIDType> valid_cam_state_ids(0);
  for (const auto& cam_id : cam_state_ids) {

    if (feature.observations.find(cam_id) == feature.observations.end())
        continue;

    // Fix A: skip observations whose cam state has already been pruned
    if (state_server.cam_states.find(cam_id) == state_server.cam_states.end())
        continue;

    valid_cam_state_ids.push_back(cam_id);
  }

  int jacobian_row_size = 0;
  jacobian_row_size = 4 * valid_cam_state_ids.size();

  int state_dim = state_server.state_cov.cols();
  MatrixXd H_xj = MatrixXd::Zero(jacobian_row_size, state_dim);
  MatrixXd H_fj = MatrixXd::Zero(jacobian_row_size, 3);
  VectorXd r_j = VectorXd::Zero(jacobian_row_size);

  int stack_cntr = 0;

  for (const auto& cam_id : valid_cam_state_ids) {

    Matrix<double, 4, 6> H_xi = Matrix<double, 4, 6>::Zero();
    Matrix<double, 4, 3> H_fi = Matrix<double, 4, 3>::Zero();
    Vector4d r_i = Vector4d::Zero();

    measurementJacobian(cam_id, feature.id, H_xi, H_fi, r_i);

    auto cam_state_iter = state_server.cam_states.find(cam_id);
    int cam_state_cntr = std::distance(state_server.cam_states.begin(), cam_state_iter);

    // Stack the Jacobians.

    H_xj.block<4, 6>(stack_cntr, 21+6*cam_state_cntr) = H_xi;
    H_fj.block<4, 3>(stack_cntr, 0) = H_fi;
    r_j.segment<4>(stack_cntr) = r_i;
    stack_cntr += 4;
  }

  JacobiSVD<MatrixXd> svd_helper(H_fj, ComputeFullU | ComputeThinV);
  MatrixXd A = svd_helper.matrixU().rightCols(jacobian_row_size - 3);

  // Ho = V^T * Hc,  ro = V^T * r

  H_x = A.transpose() * H_xj;
  r = A.transpose() * r_j;

  return;
}

void MsckfVio::measurementUpdate(
    const MatrixXd& H, const VectorXd& r) {

  if (H.rows() == 0 || r.rows() == 0) return;

  // Decompose the final Jacobian matrix to reduce computational
  // complexity as in Equation (28), (29).
  MatrixXd H_thin;
  VectorXd r_thin;

  if (H.rows() > H.cols()) {
    // Convert H to a sparse matrix.
    SparseMatrix<double> H_sparse = H.sparseView();

    // Perform QR decompostion on H_sparse.
    SPQR<SparseMatrix<double> > spqr_helper;
    spqr_helper.setSPQROrdering(SPQR_ORDERING_NATURAL);
    spqr_helper.compute(H_sparse);
    
    MatrixXd H_temp;
    VectorXd r_temp;
    (spqr_helper.matrixQ().transpose() * H).evalTo(H_temp);
    (spqr_helper.matrixQ().transpose() * r).evalTo(r_temp);

    int state_dim = state_server.state_cov.cols();
    H_thin = H_temp.topRows(state_dim);
    r_thin = r_temp.head(state_dim);

    //HouseholderQR<MatrixXd> qr_helper(H);
    //MatrixXd Q = qr_helper.householderQ();
    //MatrixXd Q1 = Q.leftCols(21+state_server.cam_states.size()*6);

    //H_thin = Q1.transpose() * H;
    //r_thin = Q1.transpose() * r;
  } else {
    H_thin = H;
    r_thin = r;
  }
  
  const MatrixXd& P = state_server.state_cov;
  MatrixXd S = H_thin*P*H_thin.transpose() +
               Feature::observation_noise*MatrixXd::Identity(H_thin.rows(), H_thin.rows());
  
  //MatrixXd K_transpose = S.fullPivHouseholderQr().solve(H_thin*P);
  MatrixXd K_transpose = S.ldlt().solve(H_thin*P);
  MatrixXd K = K_transpose.transpose();

  // Compute the error of the state. delta_X = K * r
  VectorXd delta_x = K * r_thin;

  // Update the IMU state.
  const VectorXd& delta_x_imu = delta_x.head<21>();

  if (//delta_x_imu.segment<3>(0).norm() > 0.15 ||
      //delta_x_imu.segment<3>(3).norm() > 0.15 ||
      delta_x_imu.segment<3>(6).norm() > 0.5 ||
      //delta_x_imu.segment<3>(9).norm() > 0.5 ||
      delta_x_imu.segment<3>(12).norm() > 1.0) {
    printf("delta velocity: %f\n", delta_x_imu.segment<3>(6).norm());
    printf("delta position: %f\n", delta_x_imu.segment<3>(12).norm());
    ROS_WARN("Update change is too large.");
    //return;
  }

  // from d_theta to dq, can't use simple plus
  const Vector4d dq_imu = smallAngleQuaternion(delta_x_imu.head<3>());
  state_server.imu_state.orientation = quaternionMultiplication(dq_imu, state_server.imu_state.orientation);
  
  state_server.imu_state.gyro_bias += delta_x_imu.segment<3>(3);
  state_server.imu_state.velocity += delta_x_imu.segment<3>(6);
  state_server.imu_state.acc_bias += delta_x_imu.segment<3>(9);
  state_server.imu_state.position += delta_x_imu.segment<3>(12);

  // from d_theta to dq, can't use simple plus
  const Vector4d dq_extrinsic = smallAngleQuaternion(delta_x_imu.segment<3>(15));
  state_server.imu_state.R_imu_cam0 = quaternionToRotation(dq_extrinsic) * state_server.imu_state.R_imu_cam0;
  
  state_server.imu_state.t_cam0_imu += delta_x_imu.segment<3>(18);

  // Update the camera states.
  auto cam_state_iter = state_server.cam_states.begin();
  for (int i = 0; i < state_server.cam_states.size(); ++i, ++cam_state_iter) {
    
    const VectorXd& delta_x_cam = delta_x.segment<6>(21+i*6);
    const Vector4d dq_cam = smallAngleQuaternion(delta_x_cam.head<3>());
    
    cam_state_iter->second.orientation = quaternionMultiplication(dq_cam, cam_state_iter->second.orientation);
    cam_state_iter->second.position += delta_x_cam.tail<3>();
  }

  // Update SLAM feature inverse depths.
  for (auto& kv : slam_features) {
    SlamFeature& sf = kv.second;
    if (sf.state_index >= 0 && sf.state_index < delta_x.size())
      sf.inv_depth += delta_x(sf.state_index);
  }

  // Update state covariance.
  MatrixXd I_KH = MatrixXd::Identity(K.rows(), H_thin.cols()) - K*H_thin;
  //state_server.state_cov = I_KH*state_server.state_cov*I_KH.transpose() +
  //  K*K.transpose()*Feature::observation_noise;
  state_server.state_cov = I_KH*state_server.state_cov;

  // Fix the covariance to be symmetric
  MatrixXd state_cov_fixed = (state_server.state_cov + state_server.state_cov.transpose()) / 2.0;
  state_server.state_cov = state_cov_fixed;

  return;
}

bool MsckfVio::gatingTest(
    const MatrixXd& H, const VectorXd& r, const int& dof) {

  MatrixXd P1 = H * state_server.state_cov * H.transpose();
  MatrixXd P2 = Feature::observation_noise * MatrixXd::Identity(H.rows(), H.rows());
  double gamma = r.transpose() * (P1+P2).ldlt().solve(r);

  //cout << dof << " " << gamma << " " <<
  //  chi_squared_test_table[dof] << " ";

  if (gamma < chi_squared_test_table[dof]) {
    //cout << "passed" << endl;
    return true;
  } else {
    //cout << "failed" << endl;
    return false;
  }
}

bool MsckfVio::sanitizeSlamStateLayout(const char* context) {

  if (state_server.state_cov.rows() != state_server.state_cov.cols()) {
    ROS_WARN("%s: covariance is not square (%d x %d)", context,
             (int)state_server.state_cov.rows(), (int)state_server.state_cov.cols());
    return false;
  }

  const int cov_size = state_server.state_cov.rows();
  const int imu_cam_dim = 21 + 6 * (int)state_server.cam_states.size();

  if (imu_cam_dim < 21 || imu_cam_dim > cov_size) {
    ROS_WARN("%s: invalid imu/cam dimension imu_cam_dim=%d cov_size=%d", context,
             imu_cam_dim, cov_size);
    return false;
  }

  if (slam_features.empty()) return true;

  const int expected_cov_size = imu_cam_dim + (int)slam_features.size();

  std::set<int> used_indices;
  std::vector<int> sorted_indices;
  sorted_indices.reserve(slam_features.size());
  int invalid_count = 0;
  for (const auto& kv : slam_features) {
    const int idx = kv.second.state_index;
    if (idx < imu_cam_dim || idx >= cov_size) {
      ++invalid_count;
      continue;
    }
    if (!used_indices.insert(idx).second) {
      ++invalid_count;
      continue;
    }
    sorted_indices.push_back(idx);
  }

  std::sort(sorted_indices.begin(), sorted_indices.end());
  bool contiguous_tail = ((int)sorted_indices.size() == (int)slam_features.size());
  if (contiguous_tail) {
    for (int i = 0; i < (int)sorted_indices.size(); ++i) {
      if (sorted_indices[i] != imu_cam_dim + i) {
        contiguous_tail = false;
        break;
      }
    }
  }

  const bool size_mismatch = (cov_size != expected_cov_size);

  if (invalid_count == 0 && !size_mismatch && contiguous_tail)
    return true;

  ROS_WARN("%s: inconsistent SLAM layout (invalid=%d, size_mismatch=%d, contiguous_tail=%d), reset SLAM state for safety",
           context, invalid_count, (int)size_mismatch, (int)contiguous_tail);

  state_server.state_cov = state_server.state_cov.topLeftCorner(imu_cam_dim, imu_cam_dim);
  slam_features.clear();
  return false;
}

void MsckfVio::augmentSlamFeatures() {

  if (!sanitizeSlamStateLayout("SLAM augment precheck"))
    return;

  StateIDType curr_id = state_server.imu_state.id;

  if (state_server.state_cov.rows() != state_server.state_cov.cols()) {
    ROS_WARN("SLAM augment skipped: covariance is not square (%d x %d)",
             (int)state_server.state_cov.rows(), (int)state_server.state_cov.cols());
    return;
  }

  for (auto& item : map_server) {
    auto& feature = item.second;

    // Only consider features still being tracked in the current frame
    if (feature.observations.find(curr_id) == feature.observations.end())
      continue;

    // Check track length threshold
    if ((int)feature.observations.size() < slam_track_threshold)
      continue;

    // Skip if already a SLAM feature
    if (slam_features.find(feature.id) != slam_features.end())
      continue;

    // Check capacity
    if ((int)slam_features.size() >= max_slam_features)
      break;

    // Use the CURRENT frame as anchor (latest cam state, longest survival)
    StateIDType anchor_id = curr_id;
    if (state_server.cam_states.find(anchor_id) == state_server.cam_states.end())
      continue;

    const Vector4d& anchor_obs = feature.observations[curr_id];
    Vector3d anchor_ray(anchor_obs(0), anchor_obs(1), 1.0);

    // Triangulate initial depth using stereo disparity at anchor frame
    // Left: (u0, v0), Right: (u1, v1) — both normalized coordinates
    double u_l = anchor_obs(0);
    double u_r = anchor_obs(2);
    double v_l = anchor_obs(1);
    double v_r = anchor_obs(3);

    // Use T_cam0_cam1 baseline for stereo triangulation
    const Isometry3d& T_cam0_cam1 = CAMState::T_cam0_cam1;
    Vector3d t_01 = T_cam0_cam1.translation();
    Matrix3d R_01 = T_cam0_cam1.linear();

    // Triangulate: transform left ray to right camera frame, solve depth
    Vector3d ray_l(u_l, v_l, 1.0);
    Vector3d m = R_01 * ray_l;
    // Use the same method as Feature::generateInitialGuess
    Vector2d A_vec;
    A_vec(0) = m(0) - u_r * m(2);
    A_vec(1) = m(1) - v_r * m(2);
    Vector2d b_vec;
    b_vec(0) = u_r * t_01(2) - t_01(0);
    b_vec(1) = v_r * t_01(2) - t_01(1);
    double depth = (A_vec.transpose() * A_vec).inverse() * A_vec.transpose() * b_vec;

    if (depth <= 0.1 || depth > 200.0)
      continue;

    double inv_depth = 1.0 / depth;

    // Augment covariance: append 1 row and 1 column
    int old_size = state_server.state_cov.rows();
    if (old_size <= 0) {
      ROS_WARN("SLAM augment skip feature %lld: invalid covariance size=%d",
               (long long)feature.id, old_size);
      continue;
    }
    state_server.state_cov.conservativeResize(old_size + 1, old_size + 1);

    // Cross-correlation terms set to zero
    state_server.state_cov.row(old_size).setZero();
    state_server.state_cov.col(old_size).setZero();

    // Diagonal element: initial inverse depth variance
    state_server.state_cov(old_size, old_size) = init_inv_depth_var;

    // Create SLAM feature
    SlamFeature sf;
    sf.id = feature.id;
    sf.anchor_id = anchor_id;
    sf.anchor_ray = anchor_ray;
    sf.inv_depth = inv_depth;
    sf.state_index = old_size;

    slam_features[feature.id] = sf;

    ROS_INFO("SLAM augment: feature %lld, anchor %lld, inv_depth %.4f",
             (long long)feature.id, (long long)anchor_id, inv_depth);
  }
}

void MsckfVio::updateSlamFeatures() {

  if (!sanitizeSlamStateLayout("SLAM update precheck"))
    return;

  if (slam_features.empty()) return;

  StateIDType curr_cam_id = state_server.imu_state.id;

  // Check that current cam state exists
  if (state_server.cam_states.find(curr_cam_id) == state_server.cam_states.end())
    return;

  const Isometry3d& T_cam0_cam1 = CAMState::T_cam0_cam1;
  Matrix3d R_c0_c1 = T_cam0_cam1.linear();
  Vector3d t_c0_c1 = T_cam0_cam1.translation();

  int slam_update_count = 0;
  int state_dim = state_server.state_cov.cols();
  vector<MatrixXd> H_batch_list;
  vector<Vector4d> r_batch_list;

  // Basic consistency guard: state covariance should be square.
  if (state_server.state_cov.rows() != state_server.state_cov.cols()) {
    ROS_WARN("SLAM update skipped: covariance is not square (%d x %d)",
             (int)state_server.state_cov.rows(), (int)state_server.state_cov.cols());
    return;
  }

  for (auto& kv : slam_features) {
    SlamFeature& sf = kv.second;

    if (sf.state_index < 0 || sf.state_index >= state_dim) {
      ROS_WARN_THROTTLE(1.0,
          "SLAM update skip feature %lld: invalid state_index=%d (state_dim=%d)",
          (long long)sf.id, sf.state_index, state_dim);
      continue;
    }

    if (!std::isfinite(sf.inv_depth) || std::abs(sf.inv_depth) < 1e-8) {
      ROS_WARN_THROTTLE(1.0,
          "SLAM update skip feature %lld: invalid inv_depth=%f",
          (long long)sf.id, sf.inv_depth);
      continue;
    }

    // Check if this feature has an observation in the current frame
    auto feat_iter = map_server.find(sf.id);
    if (feat_iter == map_server.end()) continue;

    const Feature& feature = feat_iter->second;
    if (feature.observations.find(curr_cam_id) == feature.observations.end())
      continue;

    // Get the current observation (normalized coordinates)
    const Vector4d& z = feature.observations.at(curr_cam_id);

    // Anchor frame pose
    auto anchor_iter = state_server.cam_states.find(sf.anchor_id);
    if (anchor_iter == state_server.cam_states.end()) continue;

    // Phase 2.7: skip degenerate case where anchor == observation frame
    // (predicted residual ≡ 0 → zero information, wastes computation)
    if (sf.anchor_id == curr_cam_id) continue;

    const CAMState& anchor_state = anchor_iter->second;
    Matrix3d R_w_a = quaternionToRotation(anchor_state.orientation); // world -> anchor cam0
    const Vector3d& t_a_w = anchor_state.position; // anchor cam0 position in world

    // Observation frame pose
    const CAMState& obs_state = state_server.cam_states[curr_cam_id];
    Matrix3d R_w_o = quaternionToRotation(obs_state.orientation); // world -> obs cam0
    const Vector3d& t_o_w = obs_state.position; // obs cam0 position in world

    // Feature position in world frame
    // p_w = R_a_w * (anchor_ray / inv_depth) + t_a_w
    //      where R_a_w = R_w_a^T
    Vector3d p_anchor = sf.anchor_ray / sf.inv_depth; // in anchor cam0 frame
    Vector3d p_w = R_w_a.transpose() * p_anchor + t_a_w;

    // Feature in obs cam0 frame
    Vector3d p_o0 = R_w_o * (p_w - t_o_w);

    if (p_o0(2) <= 0) continue; // behind camera

    // Feature in obs cam1 frame
    Vector3d p_o1 = R_c0_c1 * p_o0 + t_c0_c1;

    if (p_o1(2) <= 0) continue; // behind camera

    // Predicted normalized coordinates
    Vector2d z_hat_l(p_o0(0) / p_o0(2), p_o0(1) / p_o0(2));
    Vector2d z_hat_r(p_o1(0) / p_o1(2), p_o1(1) / p_o1(2));

    // Residual (4x1)
    Vector4d r_slam;
    r_slam << z(0) - z_hat_l(0), z(1) - z_hat_l(1),
              z(2) - z_hat_r(0), z(3) - z_hat_r(1);

    // === Jacobian computation ===

    // Projection Jacobians (2x3)
    Matrix<double, 2, 3> J_pi_l;
    J_pi_l << 1.0/p_o0(2), 0, -p_o0(0)/(p_o0(2)*p_o0(2)),
              0, 1.0/p_o0(2), -p_o0(1)/(p_o0(2)*p_o0(2));

    Matrix<double, 2, 3> J_pi_r;
    J_pi_r << 1.0/p_o1(2), 0, -p_o1(0)/(p_o1(2)*p_o1(2)),
              0, 1.0/p_o1(2), -p_o1(1)/(p_o1(2)*p_o1(2));

    // Relative rotation: R_obs_anchor = R_w_o * R_w_a^T
    Matrix3d R_o_a = R_w_o * R_w_a.transpose();

    // --- Observation frame Jacobian H_obs (4x6) ---
    // Left cam0:
    //   d(p_o0)/d(theta_o) = [p_o0]_x  (skew symmetric)
    //   d(p_o0)/d(t_o) = -R_w_o
    Matrix<double, 2, 6> H_obs_l;
    H_obs_l.leftCols(3) = J_pi_l * skewSymmetric(p_o0);
    H_obs_l.rightCols(3) = J_pi_l * (-R_w_o);

    // Right cam1: p_o1 = R_c0_c1 * p_o0 + t_c0_c1
    //   d(p_o1)/d(theta_o) = R_c0_c1 * [p_o0]_x
    //   d(p_o1)/d(t_o) = R_c0_c1 * (-R_w_o) = -R_w_c1
    Matrix3d R_w_o1 = R_c0_c1 * R_w_o;
    Matrix<double, 2, 6> H_obs_r;
    H_obs_r.leftCols(3) = J_pi_r * R_c0_c1 * skewSymmetric(p_o0);
    H_obs_r.rightCols(3) = J_pi_r * (-R_w_o1);

    Matrix<double, 4, 6> H_obs;
    H_obs.topRows(2) = H_obs_l;
    H_obs.bottomRows(2) = H_obs_r;

    // --- Anchor frame Jacobian H_anchor (4x6) ---
    // Left cam0:
    //   d(p_o0)/d(theta_a) = -(1/rho) * R_o_a * [anchor_ray]_x
    //   d(p_o0)/d(t_a) = R_w_o  (positive sign!)
    Matrix<double, 2, 6> H_anc_l;
    H_anc_l.leftCols(3) = J_pi_l * (-(1.0/sf.inv_depth) * R_o_a * skewSymmetric(sf.anchor_ray));
    H_anc_l.rightCols(3) = J_pi_l * R_w_o;

    // Right cam1:
    Matrix<double, 2, 6> H_anc_r;
    H_anc_r.leftCols(3) = J_pi_r * R_c0_c1 * (-(1.0/sf.inv_depth) * R_o_a * skewSymmetric(sf.anchor_ray));
    H_anc_r.rightCols(3) = J_pi_r * R_w_o1;

    Matrix<double, 4, 6> H_anchor;
    H_anchor.topRows(2) = H_anc_l;
    H_anchor.bottomRows(2) = H_anc_r;

    // --- Inverse depth Jacobian H_rho (4x1) ---
    // d(p_o0)/d(rho) = -(1/rho^2) * R_o_a * anchor_ray
    Vector3d dp_drho = -(1.0/(sf.inv_depth * sf.inv_depth)) * R_o_a * sf.anchor_ray;
    Matrix<double, 2, 1> H_rho_l = J_pi_l * dp_drho;
    Matrix<double, 2, 1> H_rho_r = J_pi_r * R_c0_c1 * dp_drho;

    Matrix<double, 4, 1> H_rho;
    H_rho.topRows(2) = H_rho_l;
    H_rho.bottomRows(2) = H_rho_r;

    // === Assemble full-state Jacobian H (4 x state_dim) ===
    MatrixXd H = MatrixXd::Zero(4, state_dim);

    // Anchor frame columns
    auto anc_cam_iter = state_server.cam_states.find(sf.anchor_id);
    if (anc_cam_iter == state_server.cam_states.end())
      continue;
    int anc_cam_cntr = std::distance(state_server.cam_states.begin(), anc_cam_iter);
    int anc_col = 21 + 6 * anc_cam_cntr;
    if (anc_col < 0 || anc_col + 6 > state_dim) {
      ROS_WARN_THROTTLE(1.0,
          "SLAM update skip feature %lld: anchor block out of range anc_col=%d state_dim=%d",
          (long long)sf.id, anc_col, state_dim);
      continue;
    }
    H.block<4, 6>(0, anc_col) = H_anchor;

    // Observation frame columns
    auto obs_cam_iter = state_server.cam_states.find(curr_cam_id);
    if (obs_cam_iter == state_server.cam_states.end())
      continue;
    int obs_cam_cntr = std::distance(state_server.cam_states.begin(), obs_cam_iter);
    int obs_col = 21 + 6 * obs_cam_cntr;
    if (obs_col < 0 || obs_col + 6 > state_dim) {
      ROS_WARN_THROTTLE(1.0,
          "SLAM update skip feature %lld: obs block out of range obs_col=%d state_dim=%d",
          (long long)sf.id, obs_col, state_dim);
      continue;
    }
    H.block<4, 6>(0, obs_col) += H_obs;

    // Inverse depth column
    H.block<4, 1>(0, sf.state_index) = H_rho;

    // Noise covariance (4x4)
    MatrixXd noise = Feature::observation_noise * MatrixXd::Identity(4, 4);

    // Gating test (dof = 4)
    if (!gatingTest(H, r_slam, 4))
      continue;

    H_batch_list.push_back(H);
    r_batch_list.push_back(r_slam);
    ++slam_update_count;
  }

  // Batch EKF update: one measurementUpdate call for all valid SLAM features
  if (!H_batch_list.empty()) {
    MatrixXd H_batch(4 * slam_update_count, state_dim);
    VectorXd r_batch(4 * slam_update_count);
    for (int i = 0; i < slam_update_count; ++i) {
      H_batch.block(4*i, 0, 4, state_dim) = H_batch_list[i];
      r_batch.segment(4*i, 4) = r_batch_list[i];
    }
    measurementUpdate(H_batch, r_batch);
    ROS_INFO("SLAM batch update: %d features", slam_update_count);
  }
}

void MsckfVio::pruneSlamFeatures() {

  if (!sanitizeSlamStateLayout("SLAM prune precheck"))
    return;

  if (slam_features.empty()) return;

  StateIDType curr_id = state_server.imu_state.id;

  // Collect IDs of SLAM features to remove
  vector<FeatureIDType> rm_ids;

  for (const auto& kv : slam_features) {
    const SlamFeature& sf = kv.second;
    bool should_remove = false;
    std::string reason;

    // Condition 1: feature lost tracking (not in current frame's map_server
    // observations, or not in map_server at all)
    auto feat_iter = map_server.find(sf.id);
    if (feat_iter == map_server.end()) {
      should_remove = true;
      reason = "not in map_server";
    } else if (feat_iter->second.observations.find(curr_id) ==
               feat_iter->second.observations.end()) {
      should_remove = true;
      reason = "tracking lost";
    }

    // Condition 2: anchor frame no longer exists
    if (!should_remove &&
        state_server.cam_states.find(sf.anchor_id) == state_server.cam_states.end()) {
      should_remove = true;
      reason = "anchor frame marginalized";
    }

    if (should_remove) {
      rm_ids.push_back(sf.id);
      ROS_INFO("SLAM prune: feature %lld (%s)",
               (long long)sf.id, reason.c_str());
    }
  }

  // Remove features from covariance (process from highest state_index first
  // to avoid index invalidation)
  // Sort by state_index descending
  std::sort(rm_ids.begin(), rm_ids.end(),
    [this](FeatureIDType a, FeatureIDType b) {
      return slam_features[a].state_index > slam_features[b].state_index;
    });

  for (const auto& fid : rm_ids) {
    int idx = slam_features[fid].state_index;
    int old_size = state_server.state_cov.rows();

    // Guard against stale/corrupted indices to avoid invalid memory access.
    if (idx < 0 || idx >= old_size) {
      ROS_WARN("SLAM prune skip: feature %lld has invalid state_index=%d (cov_size=%d)",
               (long long)fid, idx, old_size);
      slam_features.erase(fid);
      continue;
    }

    MatrixXd new_cov(old_size - 1, old_size - 1);
    if (idx > 0) {
      new_cov.topLeftCorner(idx, idx) =
          state_server.state_cov.topLeftCorner(idx, idx);
      new_cov.topRightCorner(idx, old_size - idx - 1) =
          state_server.state_cov.block(0, idx + 1, idx, old_size - idx - 1);
      new_cov.bottomLeftCorner(old_size - idx - 1, idx) =
          state_server.state_cov.block(idx + 1, 0, old_size - idx - 1, idx);
    }
    if (old_size - idx - 1 > 0) {
      new_cov.bottomRightCorner(old_size - idx - 1, old_size - idx - 1) =
          state_server.state_cov.block(idx + 1, idx + 1,
                                       old_size - idx - 1, old_size - idx - 1);
    }
    state_server.state_cov = new_cov;

    // Update state_index for remaining SLAM features
    for (auto& kv2 : slam_features) {
      if (kv2.second.state_index > idx)
        kv2.second.state_index -= 1;
    }

    slam_features.erase(fid);
  }
}

void MsckfVio::removeLostFeatures() {

  // Remove the features that lost track.
  // BTW, find the size the final Jacobian matrix and residual vector.
  int jacobian_row_size = 0;
  vector<FeatureIDType> invalid_feature_ids(0);
  vector<FeatureIDType> processed_feature_ids(0);

  for (auto iter = map_server.begin(); iter != map_server.end(); ++iter) {
    // Rename the feature to be checked.
    auto& feature = iter->second;

    // Skip SLAM features — they are handled by the SLAM module
    if (slam_features.find(feature.id) != slam_features.end())
      continue;

    // Pass the features that are still being tracked.
    if (feature.observations.find(state_server.imu_state.id) != feature.observations.end())
        continue;
    if (feature.observations.size() < 3) {
      invalid_feature_ids.push_back(feature.id);
      continue;
    }

    // Check if the feature can be initialized if it has not been.
    if (!feature.is_initialized) {
        
      // translation from first obs-frame to last obs-frame is small(under threshold), invalid  
      if (!feature.checkMotion(state_server.cam_states)) {
        invalid_feature_ids.push_back(feature.id);
        continue;
      } 
      else // enough translation/paradex to triangulate points 
      {
        if(!feature.initializePosition(state_server.cam_states)) {
          invalid_feature_ids.push_back(feature.id);
          continue;
        }
      }
    }

    jacobian_row_size += 4*feature.observations.size() - 3;
    processed_feature_ids.push_back(feature.id);
  }

  //cout << "invalid/processed feature #: " <<
  //  invalid_feature_ids.size() << "/" <<
  //  processed_feature_ids.size() << endl;
  //cout << "jacobian row #: " << jacobian_row_size << endl;

  // Remove the features that do not have enough measurements.
  for (const auto& feature_id : invalid_feature_ids)
    map_server.erase(feature_id);

  // Return if there is no lost feature to be processed.
  if (processed_feature_ids.size() == 0) return;

  MatrixXd H_x = MatrixXd::Zero(jacobian_row_size, state_server.state_cov.cols());
  VectorXd r = VectorXd::Zero(jacobian_row_size);
  int stack_cntr = 0;

  // Process the features which was tracked.
  for (const auto& feature_id : processed_feature_ids) {
    auto& feature = map_server[feature_id];

    vector<StateIDType> cam_state_ids(0);
    for (const auto& measurement : feature.observations)
      cam_state_ids.push_back(measurement.first);

    MatrixXd H_xj;
    VectorXd r_j;
    
    // get jacobian matrix(multiply left-nullspace) for each feature and related obs-cameras
    featureJacobian(feature.id, cam_state_ids, H_xj, r_j);

    if (gatingTest(H_xj, r_j, cam_state_ids.size()-1)) {
      
      H_x.block(stack_cntr, 0, H_xj.rows(), H_xj.cols()) = H_xj;
      r.segment(stack_cntr, r_j.rows()) = r_j;
      stack_cntr += H_xj.rows();
    }

    // Put an upper bound on the row size of measurement Jacobian,
    // which helps guarantee the executation time.
    if (stack_cntr > 1500) break;
  }

  H_x.conservativeResize(stack_cntr, H_x.cols());
  r.conservativeResize(stack_cntr);

  // Perform the measurement update step.
  measurementUpdate(H_x, r);

  // [路B] Cache high-quality triangulated features before erasing.
  // Features in processed_feature_ids have passed checkMotion + initializePosition
  // and gatingTest — they are the best-quality 3D points MSCKF produces.
  // Cache their world position + pixel UV in the most recent cam_state that observed them,
  // so addKeyFrame can use them instead of (or in addition to) live-frame points.
  if (loop_closure_) {
    StateIDType cur_id = state_server.imu_state.id;
    for (const auto& feature_id : processed_feature_ids) {
      const auto& feature = map_server[feature_id];
      if (!feature.is_initialized) continue;
      // Find the observation closest to the current frame (last observed state)
      // Prefer current cam state; fall back to the last available observation.
      StateIDType obs_id = 0;
      bool found = false;
      if (feature.observations.count(cur_id)) {
        obs_id = cur_id;
        found = true;
      } else if (!feature.observations.empty()) {
        obs_id = feature.observations.rbegin()->first;
        found = true;
      }
      if (!found) continue;
      const Vector4d& obs = feature.observations.at(obs_id);
      float u = static_cast<float>(obs(0) * cam0_fx_ + cam0_cx_);
      float v = static_cast<float>(obs(1) * cam0_fy_ + cam0_cy_);
      lost_feature_cache_.push_back({
        cv::Point3f(feature.position(0), feature.position(1), feature.position(2)),
        cv::Point2f(u, v)
      });
    }
  }

  // Remove all processed features from the map.
  for (const auto& feature_id : processed_feature_ids)
    map_server.erase(feature_id);

  return;
}

void MsckfVio::findRedundantCamStates(
    vector<StateIDType>& rm_cam_state_ids) {

  auto key_cam_state_iter = state_server.cam_states.end();
  for (int i = 0; i < 4; ++i)
    --key_cam_state_iter;
  auto cam_state_iter = key_cam_state_iter;
  ++cam_state_iter;
  auto first_cam_state_iter = state_server.cam_states.begin();

  // Pose of the key camera state.
  const Vector3d key_position = key_cam_state_iter->second.position;
  const Matrix3d key_rotation = quaternionToRotation(key_cam_state_iter->second.orientation);

  for (int i = 0; i < 2; ++i) {
    const Vector3d position = cam_state_iter->second.position;
    const Matrix3d rotation = quaternionToRotation(cam_state_iter->second.orientation);

    double distance = (position-key_position).norm();
    double angle = AngleAxisd(rotation*key_rotation.transpose()).angle();

    if (angle < rotation_threshold &&
        distance < translation_threshold &&
        tracking_rate > tracking_rate_threshold) 
    {
      // remove from end
      rm_cam_state_ids.push_back(cam_state_iter->first);
      ++cam_state_iter;
    } 
    else 
    {
      // remove from beginning
      rm_cam_state_ids.push_back(first_cam_state_iter->first);
      ++first_cam_state_iter;
    }
  }

  // Sort the elements in the output vector.
  sort(rm_cam_state_ids.begin(), rm_cam_state_ids.end());

  return;
}

// Helper: perform EKF update and remove a set of camera states.
// This collects features observed by rm_cam_state_ids, triangulates,
// builds Jacobian, does measurement update, then removes states from
// covariance and cam_states map. Identical math to the original code.
void MsckfVio::pruneAndRemoveStates(
    const vector<StateIDType>& rm_cam_state_ids) {

  if (!sanitizeSlamStateLayout("pruneAndRemoveStates precheck"))
    return;

  // Find the size of the Jacobian matrix.
  int jacobian_row_size = 0;
  for (auto& item : map_server)
  {
    auto& feature = item.second;

    // Skip SLAM features — they are handled by the SLAM module
    if (slam_features.find(feature.id) != slam_features.end())
      continue;

    vector<StateIDType> involved_cam_state_ids(0);
    for (const auto& cam_id : rm_cam_state_ids)
    {
      if (feature.observations.find(cam_id) != feature.observations.end())
        involved_cam_state_ids.push_back(cam_id);
    }

    if (involved_cam_state_ids.size() == 0)
        continue;
    if (involved_cam_state_ids.size() == 1) {
      feature.observations.erase(involved_cam_state_ids[0]);
      continue;
    }

    if (!feature.is_initialized) {
      if (!feature.checkMotion(state_server.cam_states))
      {
        for (const auto& cam_id : involved_cam_state_ids)
          feature.observations.erase(cam_id);
        continue;
      }
      else
      {
        if(!feature.initializePosition(state_server.cam_states))
        {
          for (const auto& cam_id : involved_cam_state_ids)
            feature.observations.erase(cam_id);
          continue;
        }
      }
    }

    jacobian_row_size += 4*involved_cam_state_ids.size() - 3;
  }

  // Compute the Jacobian and residual.
  MatrixXd H_x = MatrixXd::Zero(jacobian_row_size,
      state_server.state_cov.cols());
  VectorXd r = VectorXd::Zero(jacobian_row_size);
  int stack_cntr = 0;

  for (auto& item : map_server)
  {
    auto& feature = item.second;

    // Skip SLAM features
    if (slam_features.find(feature.id) != slam_features.end())
      continue;

    vector<StateIDType> involved_cam_state_ids(0);

    for (const auto& cam_id : rm_cam_state_ids)
    {
      if (feature.observations.find(cam_id) != feature.observations.end())
        involved_cam_state_ids.push_back(cam_id);
    }

    if (involved_cam_state_ids.size() == 0)
        continue;

    MatrixXd H_xj;
    VectorXd r_j;
    featureJacobian(feature.id, involved_cam_state_ids, H_xj, r_j);

    if (gatingTest(H_xj, r_j, involved_cam_state_ids.size()))
    {
      H_x.block(stack_cntr, 0, H_xj.rows(), H_xj.cols()) = H_xj;
      r.segment(stack_cntr, r_j.rows()) = r_j;
      stack_cntr += H_xj.rows();
    }

    for (const auto& cam_id : involved_cam_state_ids)
      feature.observations.erase(cam_id);
  }

  H_x.conservativeResize(stack_cntr, H_x.cols());
  r.conservativeResize(stack_cntr);

  // Perform measurement update.
  measurementUpdate(H_x, r);

  // Phase 2.5: Anchor migration — migrate SLAM feature anchors that are in the
  // removal set to a surviving cam state, before their poses are erased.
  {
    std::set<StateIDType> rm_set(rm_cam_state_ids.begin(), rm_cam_state_ids.end());
    for (auto& kv : slam_features) {
      SlamFeature& sf = kv.second;
      if (rm_set.count(sf.anchor_id) == 0) continue;

      auto anchor_it = state_server.cam_states.find(sf.anchor_id);
      if (anchor_it == state_server.cam_states.end()) continue;

      if (!std::isfinite(sf.inv_depth) || sf.inv_depth <= 0) continue;

      const CAMState& old_anchor = anchor_it->second;
      Matrix3d R_w_a = quaternionToRotation(old_anchor.orientation);
      const Vector3d& t_a_w = old_anchor.position;
      Vector3d p_w = R_w_a.transpose() * (sf.anchor_ray / sf.inv_depth) + t_a_w;

      auto feat_it = map_server.find(sf.id);
      if (feat_it == map_server.end()) continue;
      const Feature& feature_ref = feat_it->second;

      // Find the newest surviving cam_state that has an observation of this feature
      StateIDType new_anchor_id = -1;
      for (const auto& obs_kv : feature_ref.observations) {
        StateIDType obs_id = obs_kv.first;
        if (rm_set.count(obs_id)) continue;
        if (state_server.cam_states.find(obs_id) == state_server.cam_states.end()) continue;
        new_anchor_id = obs_id;  // keep updating to get the largest (newest) valid ID
      }
      if (new_anchor_id < 0) continue;

      const CAMState& new_anchor = state_server.cam_states.at(new_anchor_id);
      Matrix3d R_w_na = quaternionToRotation(new_anchor.orientation);
      const Vector3d& t_na_w = new_anchor.position;

      Vector3d p_na = R_w_na * (p_w - t_na_w);
      if (p_na(2) <= 1e-3) continue;

      double rho_new = 1.0 / p_na(2);
      if (!std::isfinite(rho_new) || rho_new <= 0) continue;

      // Jacobian: d(rho_new)/d(rho_old) for covariance re-parametrisation
      Vector3d v = R_w_na * R_w_a.transpose() * sf.anchor_ray;
      double J_s = (rho_new * rho_new) / (sf.inv_depth * sf.inv_depth) * v(2);
      if (!std::isfinite(J_s) || std::abs(J_s) < 1e-8) continue;

      int idx = sf.state_index;
      if (idx >= 0 && idx < (int)state_server.state_cov.rows()) {
        state_server.state_cov.row(idx) *= J_s;
        state_server.state_cov.col(idx) *= J_s;
      }

      ROS_INFO("SLAM anchor migrate: feat %lld %lld->%lld rho %.4f->%.4f",
               (long long)sf.id, (long long)sf.anchor_id,
               (long long)new_anchor_id, sf.inv_depth, rho_new);

      sf.anchor_id = new_anchor_id;
      sf.anchor_ray = Vector3d(p_na(0)/p_na(2), p_na(1)/p_na(2), 1.0);
      sf.inv_depth = rho_new;
    }
  }

  // Remove states from covariance and cam_states map.
  for (const auto& cam_id : rm_cam_state_ids)
  {
    auto cam_it = state_server.cam_states.find(cam_id);
    if (cam_it == state_server.cam_states.end())
      continue;

    int cam_sequence = std::distance(state_server.cam_states.begin(), cam_it);
    int cam_state_start = 21 + 6*cam_sequence;
    int cam_state_end = cam_state_start + 6;

    const int old_size = state_server.state_cov.rows();
    if (cam_state_start < 0 || cam_state_end > old_size) {
      ROS_WARN("pruneAndRemoveStates skip invalid camera block [%d,%d) with cov_size=%d",
               cam_state_start, cam_state_end, old_size);
      state_server.cam_states.erase(cam_id);
      continue;
    }

    MatrixXd new_cov(old_size - 6, old_size - 6);
    if (cam_state_start > 0) {
      new_cov.topLeftCorner(cam_state_start, cam_state_start) =
          state_server.state_cov.topLeftCorner(cam_state_start, cam_state_start);
      new_cov.topRightCorner(cam_state_start, old_size - cam_state_end) =
          state_server.state_cov.block(0, cam_state_end,
                                       cam_state_start, old_size - cam_state_end);
      new_cov.bottomLeftCorner(old_size - cam_state_end, cam_state_start) =
          state_server.state_cov.block(cam_state_end, 0,
                                       old_size - cam_state_end, cam_state_start);
    }
    if (old_size - cam_state_end > 0) {
      new_cov.bottomRightCorner(old_size - cam_state_end, old_size - cam_state_end) =
          state_server.state_cov.block(cam_state_end, cam_state_end,
                                       old_size - cam_state_end, old_size - cam_state_end);
    }
    state_server.state_cov = new_cov;

    state_server.cam_states.erase(cam_id);

    // Update only SLAM indices after the removed camera block.
    // Indices before the removed block remain unchanged.
    for (auto& kv : slam_features) {
      if (kv.second.state_index >= cam_state_end)
        kv.second.state_index -= 6;
      else if (kv.second.state_index >= cam_state_start) {
        // A SLAM index should never fall inside a camera block. If it does,
        // drop this feature to prevent further corruption.
        kv.second.state_index = -1;
      }
    }

    for (auto it = slam_features.begin(); it != slam_features.end();) {
      if (it->second.state_index < 0) {
        ROS_WARN("pruneAndRemoveStates: removing SLAM feature %lld due to invalid state_index",
                 (long long)it->second.id);
        it = slam_features.erase(it);
      } else {
        ++it;
      }
    }
  }

  sanitizeSlamStateLayout("pruneAndRemoveStates postcheck");
}

void MsckfVio::pruneCamStateBuffer() {

  if (!sanitizeSlamStateLayout("pruneCamStateBuffer precheck")) {
    ROS_WARN("pruneCamStateBuffer precheck: SLAM state corrected, skipping cam prune this frame");
    return;
  }

  if (state_server.cam_states.size() < max_cam_state_size)
    return;

  const int N = state_server.cam_states.size();
  const int N_third = N / 3;
  const int N_half = N / 2;

  // Collect the first N/3 cam state IDs and check keyframe status.
  vector<StateIDType> first_third_ids;
  bool all_keyframes = true;
  {
    auto it = state_server.cam_states.begin();
    for (int i = 0; i < N_third; ++i, ++it) {
      first_third_ids.push_back(it->first);
      if (!it->second.is_keyframe)
        all_keyframes = false;
    }
  }

  // ============ Branch (A): all first N/3 frames are keyframes ============
  if (all_keyframes) {
    ROS_INFO("[pruneCam] Branch A: first %d frames all keyframes, batch removal.",
             N_third);

    // Collect features observed by these frames, count observations.
    // We try to triangulate enough features for a good EKF update
    // before removing all N/3 frames.
    //
    // Collect features and sort by observation count (descending).
    struct FeatureObs {
      FeatureIDType id;
      int obs_count;
    };
    vector<FeatureObs> candidate_features;

    for (auto& item : map_server) {
      auto& feature = item.second;
      int count = 0;
      for (const auto& cam_id : first_third_ids) {
        if (feature.observations.find(cam_id) != feature.observations.end())
          ++count;
      }
      if (count >= 2)
        candidate_features.push_back({feature.id, count});
    }

    // Sort descending by observation count.
    sort(candidate_features.begin(), candidate_features.end(),
         [](const FeatureObs& a, const FeatureObs& b) {
           return a.obs_count > b.obs_count;
         });

    // Try to triangulate, collect up to N_f successfully triangulated.
    int triangulated_count = 0;
    for (auto& fc : candidate_features) {
      auto feat_it = map_server.find(fc.id);
      if (feat_it == map_server.end()) continue;
      auto& feature = feat_it->second;

      if (!feature.is_initialized) {
        if (!feature.checkMotion(state_server.cam_states)) continue;
        if (!feature.initializePosition(state_server.cam_states)) continue;
      }
      ++triangulated_count;
      if (triangulated_count >= min_triangulated_features_for_batch_removal)
        break;
    }

    ROS_INFO("[pruneCam] Branch A: triangulated %d features (threshold %d).",
             triangulated_count, min_triangulated_features_for_batch_removal);

    // Remove all N/3 frames from oldest first.
    // Sort IDs so we remove from oldest to newest.
    sort(first_third_ids.begin(), first_third_ids.end());
    pruneAndRemoveStates(first_third_ids);

    ROS_INFO("[pruneCam] Branch A: removed %d frames.", (int)first_third_ids.size());
    return;
  }

  // ============ Branch (B): some non-keyframes in first N/3 ============
  // Look for two frames to remove from the first N/2.
  vector<StateIDType> rm_cam_state_ids;

  // Collect first N/2 cam states.
  vector<pair<StateIDType, bool>> first_half; // (id, is_keyframe)
  {
    auto it = state_server.cam_states.begin();
    for (int i = 0; i < N_half; ++i, ++it) {
      first_half.push_back({it->first, it->second.is_keyframe});
    }
  }

  // Sub-case B1: find two consecutive non-keyframes.
  bool found_consecutive = false;
  for (int i = 0; i + 1 < (int)first_half.size(); ++i) {
    if (!first_half[i].second && !first_half[i+1].second) {
      rm_cam_state_ids.push_back(first_half[i].first);
      rm_cam_state_ids.push_back(first_half[i+1].first);
      found_consecutive = true;
      ROS_INFO("[pruneCam] Branch B1: removing 2 consecutive non-keyframes.");
      break;
    }
  }

  // Sub-case B2: no consecutive non-keyframes found.
  // Pick a non-keyframe and an adjacent keyframe.
  if (!found_consecutive) {
    for (int i = 0; i < (int)first_half.size(); ++i) {
      if (!first_half[i].second) {
        rm_cam_state_ids.push_back(first_half[i].first);
        // Pick an adjacent frame (prefer the one before it).
        if (i > 0) {
          rm_cam_state_ids.push_back(first_half[i-1].first);
        } else if (i + 1 < (int)first_half.size()) {
          rm_cam_state_ids.push_back(first_half[i+1].first);
        }
        ROS_INFO("[pruneCam] Branch B2: removing non-keyframe + adjacent keyframe.");
        break;
      }
    }
  }

  // Fallback: if somehow no frames were selected (shouldn't happen),
  // use the original findRedundantCamStates logic.
  if (rm_cam_state_ids.empty()) {
    ROS_INFO("[pruneCam] Fallback: using original findRedundantCamStates.");
    findRedundantCamStates(rm_cam_state_ids);
  }

  // Sort and remove.
  sort(rm_cam_state_ids.begin(), rm_cam_state_ids.end());
  pruneAndRemoveStates(rm_cam_state_ids);

  ROS_INFO("[pruneCam] Removed %d frames, remaining: %d.",
           (int)rm_cam_state_ids.size(),
           (int)state_server.cam_states.size());
  return;
}

void MsckfVio::onlineReset() {

  // Never perform online reset if position std threshold
  // is non-positive.
  if (position_std_threshold <= 0) return;
  static long long int online_reset_counter = 0;

  // Check the uncertainty of positions to determine if the system can be reset.
  double position_x_std = std::sqrt(state_server.state_cov(12, 12));
  double position_y_std = std::sqrt(state_server.state_cov(13, 13));
  double position_z_std = std::sqrt(state_server.state_cov(14, 14));

  if (position_x_std < position_std_threshold &&
      position_y_std < position_std_threshold &&
      position_z_std < position_std_threshold) return;

  ROS_WARN("Start %lld online reset procedure...",
      ++online_reset_counter);
  ROS_INFO("Stardard deviation in xyz: %f, %f, %f",
      position_x_std, position_y_std, position_z_std);

  // Remove all existing camera states.
  state_server.cam_states.clear();

  // Clear all exsiting features in the map.
  map_server.clear();

  // Clear all SLAM features.
  slam_features.clear();

  // Reset the state covariance.
  double gyro_bias_cov, acc_bias_cov, velocity_cov;
  nh.param<double>("initial_covariance/velocity",
      velocity_cov, 0.25);
  nh.param<double>("initial_covariance/gyro_bias",
      gyro_bias_cov, 1e-4);
  nh.param<double>("initial_covariance/acc_bias",
      acc_bias_cov, 1e-2);

  double extrinsic_rotation_cov, extrinsic_translation_cov;
  nh.param<double>("initial_covariance/extrinsic_rotation_cov",
      extrinsic_rotation_cov, 3.0462e-4);
  nh.param<double>("initial_covariance/extrinsic_translation_cov",
      extrinsic_translation_cov, 1e-4);

  state_server.state_cov = MatrixXd::Zero(21, 21);
  for (int i = 3; i < 6; ++i)
    state_server.state_cov(i, i) = gyro_bias_cov;
  for (int i = 6; i < 9; ++i)
    state_server.state_cov(i, i) = velocity_cov;
  for (int i = 9; i < 12; ++i)
    state_server.state_cov(i, i) = acc_bias_cov;
  for (int i = 15; i < 18; ++i)
    state_server.state_cov(i, i) = extrinsic_rotation_cov;
  for (int i = 18; i < 21; ++i)
    state_server.state_cov(i, i) = extrinsic_translation_cov;

  ROS_WARN("%lld online reset complete...", online_reset_counter);
  return;
}

void MsckfVio::publish(const ros::Time& time) {

  // Convert the IMU frame to the body frame.
  const IMUState& imu_state = state_server.imu_state;
  Eigen::Isometry3d T_i_w = Eigen::Isometry3d::Identity();
  T_i_w.linear() = quaternionToRotation(imu_state.orientation).transpose();
  T_i_w.translation() = imu_state.position;

  Eigen::Isometry3d T_b_w = IMUState::T_imu_body * T_i_w * IMUState::T_imu_body.inverse();
  Eigen::Vector3d body_velocity = IMUState::T_imu_body.linear() * imu_state.velocity;
  Eigen::Isometry3d T_b_w_loop = T_b_w;

#if LOOP_CLOSURE
  auto quinticSmoothstep = [](double u) {
    u = std::max(0.0, std::min(1.0, u));
    return u * u * u * (u * (u * 6.0 - 15.0) + 10.0);
  };

  auto wrapAngle = [](double angle) {
    while (angle > M_PI) angle -= 2.0 * M_PI;
    while (angle < -M_PI) angle += 2.0 * M_PI;
    return angle;
  };

  auto lerpYaw = [&](double from, double to, double t) {
    return from + wrapAngle(to - from) * t;
  };

  auto lerpVec = [&](const Eigen::Vector3d& from,
                      const Eigen::Vector3d& to,
                      double t) {
    return (1.0 - t) * from + t * to;
  };

  if (loop_closure_ && enable_pgo_) {
    Eigen::Vector3d new_drift_p;
    double new_drift_yaw;
    if (loop_closure_->getDriftCorrection(new_drift_p, new_drift_yaw)) {
      bool accept_new_drift = true;
      if (enable_drift_guard_) {
        const double yaw_deg = std::abs(new_drift_yaw) * 180.0 / M_PI;
        const double xy_norm = std::hypot(new_drift_p.x(), new_drift_p.y());
        const double z_abs = std::abs(new_drift_p.z());

        const bool hard_outlier =
            (yaw_deg > drift_guard_max_yaw_deg_) ||
            (xy_norm > drift_guard_max_xy_m_) ||
            (z_abs > drift_guard_max_z_m_);

        if (hard_outlier) {
          accept_new_drift = false;
          drift_guard_consistency_hits_ = 0;
          ROS_WARN_THROTTLE(2.0,
              "[DriftGuard] reject hard outlier: yaw=%.2fdeg xy=%.3fm z=%.3fm (limits yaw=%.2f xy=%.3f z=%.3f)",
              yaw_deg, xy_norm, z_abs,
              drift_guard_max_yaw_deg_, drift_guard_max_xy_m_, drift_guard_max_z_m_);
        } else if (!drift_guard_has_last_) {
          drift_guard_last_p_ = new_drift_p;
          drift_guard_last_yaw_ = new_drift_yaw;
          drift_guard_has_last_ = true;
          drift_guard_consistency_hits_ = 1;
          accept_new_drift = (drift_guard_required_hits_ <= 1);
        } else {
          double dyaw = new_drift_yaw - drift_guard_last_yaw_;
          while (dyaw > M_PI) dyaw -= 2.0 * M_PI;
          while (dyaw < -M_PI) dyaw += 2.0 * M_PI;
          dyaw = std::abs(dyaw);
          const double dp = (new_drift_p - drift_guard_last_p_).norm();

          const bool consistent =
              (dyaw <= drift_guard_consistency_yaw_deg_ * M_PI / 180.0) &&
              (dp <= drift_guard_consistency_pos_m_);

          if (consistent)
            drift_guard_consistency_hits_++;
          else
            drift_guard_consistency_hits_ = 1;

          drift_guard_last_p_ = new_drift_p;
          drift_guard_last_yaw_ = new_drift_yaw;
          accept_new_drift = (drift_guard_consistency_hits_ >= drift_guard_required_hits_);

          if (!accept_new_drift) {
            ROS_INFO_THROTTLE(2.0,
                "[DriftGuard] hold update: hits=%d/%d, candidate yaw=%.2fdeg p=[%.3f %.3f %.3f]",
                drift_guard_consistency_hits_, drift_guard_required_hits_,
                yaw_deg, new_drift_p.x(), new_drift_p.y(), new_drift_p.z());
          }
        }
      }

      if (accept_new_drift) {
        double current_u = 1.0;
        if (enable_smooth_correction_ && loop_smooth_active_) {
          const double denom = std::max(loop_smooth_distance_, 1e-6);
          current_u = std::min(loop_smooth_progress_distance_ / denom, 1.0);
        }
        const double current_lambda = enable_smooth_correction_ ? quinticSmoothstep(current_u) : 1.0;

        loop_smooth_start_p_ = lerpVec(loop_smooth_start_p_, loop_smooth_target_p_, current_lambda);
        loop_smooth_start_yaw_ = lerpYaw(loop_smooth_start_yaw_, loop_smooth_target_yaw_, current_lambda);

        loop_smooth_target_p_ = new_drift_p;
        loop_smooth_target_yaw_ = new_drift_yaw;
        loop_smooth_progress_distance_ = 0.0;
        loop_smooth_active_ = true;

        ROS_INFO_THROTTLE(2.0,
            "[DriftGuard] accept update: yaw=%.2fdeg p=[%.3f %.3f %.3f]",
            std::abs(new_drift_yaw) * 180.0 / M_PI,
            new_drift_p.x(), new_drift_p.y(), new_drift_p.z());
      }
    }

    Eigen::Vector3d current_pos = T_b_w.translation();
    if (loop_smooth_last_position_initialized_) {
      loop_smooth_progress_distance_ += (current_pos - loop_smooth_last_position_).norm();
    }
    loop_smooth_last_position_ = current_pos;
    loop_smooth_last_position_initialized_ = true;

    if (loop_smooth_active_) {
      double u = 1.0;
      if (enable_smooth_correction_) {
        const double denom = std::max(loop_smooth_distance_, 1e-6);
        u = std::min(loop_smooth_progress_distance_ / denom, 1.0);
      }
      const double lambda = enable_smooth_correction_ ? quinticSmoothstep(u) : 1.0;

      const double yaw_apply = lerpYaw(loop_smooth_start_yaw_, loop_smooth_target_yaw_, lambda);
      const Eigen::Vector3d t_apply = lerpVec(loop_smooth_start_p_, loop_smooth_target_p_, lambda);

      Eigen::Matrix3d Rz_apply;
      double cy = cos(yaw_apply), sy = sin(yaw_apply);
      Rz_apply << cy, -sy, 0,
                  sy,  cy, 0,
                  0,   0,  1;

      T_b_w_loop.linear() = Rz_apply * T_b_w_loop.linear();
      T_b_w_loop.translation() = Rz_apply * T_b_w_loop.translation() + t_apply;

      if (u >= 1.0 - 1e-6) {
        loop_smooth_start_p_ = loop_smooth_target_p_;
        loop_smooth_start_yaw_ = loop_smooth_target_yaw_;
      }
    }
  }
#endif

  // Publish tf
  if (publish_tf) {
    tf::Transform T_b_w_tf;
    tf::transformEigenToTF(T_b_w, T_b_w_tf);
    tf_pub.sendTransform(tf::StampedTransform(T_b_w_tf, time, fixed_frame_id, child_frame_id));
  }

  // Publish the odometry
  nav_msgs::Odometry odom_msg;
  odom_msg.header.stamp = time;
  odom_msg.header.frame_id = fixed_frame_id;
  odom_msg.child_frame_id = child_frame_id;

  tf::poseEigenToMsg(T_b_w, odom_msg.pose.pose);
  tf::vectorEigenToMsg(body_velocity, odom_msg.twist.twist.linear);
  
  //--------codes for trajectory---------
  geometry_msgs::PoseStamped pose_stamped;
  pose_stamped.header = odom_msg.header;
  pose_stamped.header.frame_id = fixed_frame_id;
  pose_stamped.pose = odom_msg.pose.pose;
  
  vio_path.header = odom_msg.header;
  vio_path.header.frame_id = fixed_frame_id;
  vio_path.poses.push_back(pose_stamped);
  pub_vio_path.publish(vio_path);

#if LOOP_CLOSURE
  if (loop_closure_ && enable_pgo_) {
    geometry_msgs::PoseStamped loop_pose_stamped;
    loop_pose_stamped.header = odom_msg.header;
    loop_pose_stamped.header.frame_id = fixed_frame_id;
    tf::poseEigenToMsg(T_b_w_loop, loop_pose_stamped.pose);

    vio_path_loop.header = odom_msg.header;
    vio_path_loop.header.frame_id = fixed_frame_id;
    vio_path_loop.poses.push_back(loop_pose_stamped);
    pub_vio_path_loop.publish(vio_path_loop);
  }
#endif

  // TUM format trajectory output
  {
    static bool pose_dir_created = false;
    if (!pose_dir_created) {
      if (system("mkdir -p ./output") != 0) {
        ROS_WARN("Failed to create ./output directory");
      }
      pose_dir_created = true;
    }

    // Trajectory with loop correction (kept separate from the raw filter output)
    {
      Eigen::Quaterniond q_out(T_b_w_loop.linear());
      Eigen::Vector3d t_out = T_b_w_loop.translation();
      static ofstream traj_with_loop("./output/traj_with_loop.txt");
      traj_with_loop.setf(ios::fixed, ios::floatfield);
      traj_with_loop.precision(6);
      traj_with_loop << time.toSec() << " ";
      traj_with_loop.precision(5);
      traj_with_loop << t_out.x() << " "
                     << t_out.y() << " "
                     << t_out.z() << " "
                     << q_out.x() << " "
                     << q_out.y() << " "
                     << q_out.z() << " "
                     << q_out.w() << endl;
    }

#if LOOP_CLOSURE
    // Trajectory without loop correction (original VIO output)
    {
      Eigen::Quaterniond q_orig(T_b_w.linear());
      Eigen::Vector3d t_orig = T_b_w.translation();
      static ofstream traj_no_loop("./output/traj_no_loop.txt");
      traj_no_loop.setf(ios::fixed, ios::floatfield);
      traj_no_loop.precision(6);
      traj_no_loop << time.toSec() << " ";
      traj_no_loop.precision(5);
      traj_no_loop << t_orig.x() << " "
                   << t_orig.y() << " "
                   << t_orig.z() << " "
                   << q_orig.x() << " "
                   << q_orig.y() << " "
                   << q_orig.z() << " "
                   << q_orig.w() << endl;
    }
#endif
  }
  //--------codes for trajectory---------
                   
  
  // Convert the covariance.
  Matrix3d P_oo = state_server.state_cov.block<3, 3>(0, 0);
  Matrix3d P_op = state_server.state_cov.block<3, 3>(0, 12);
  Matrix3d P_po = state_server.state_cov.block<3, 3>(12, 0);
  Matrix3d P_pp = state_server.state_cov.block<3, 3>(12, 12);
  Matrix<double, 6, 6> P_imu_pose = Matrix<double, 6, 6>::Zero();
  P_imu_pose << P_pp, P_po, P_op, P_oo;

  Matrix<double, 6, 6> H_pose = Matrix<double, 6, 6>::Zero();
  H_pose.block<3, 3>(0, 0) = IMUState::T_imu_body.linear();
  H_pose.block<3, 3>(3, 3) = IMUState::T_imu_body.linear();
  Matrix<double, 6, 6> P_body_pose = H_pose *
    P_imu_pose * H_pose.transpose();

  for (int i = 0; i < 6; ++i)
    for (int j = 0; j < 6; ++j)
      odom_msg.pose.covariance[6*i+j] = P_body_pose(i, j);

  // Construct the covariance for the velocity.
  Matrix3d P_imu_vel = state_server.state_cov.block<3, 3>(6, 6);
  Matrix3d H_vel = IMUState::T_imu_body.linear();
  Matrix3d P_body_vel = H_vel * P_imu_vel * H_vel.transpose();
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      odom_msg.twist.covariance[i*6+j] = P_body_vel(i, j);

  odom_pub.publish(odom_msg);

  #if LOOP_CLOSURE
    if (loop_closure_) {
        // 获取当前帧图像
        // 注意：MSCKF 的 cam_state 里并没有存原始图像 cv::Mat
        // 这是一个难点。featureCallback 的 msg 里也没有图像，只有特征点。
        // 我们需要重新思考在哪里获取图像。
    }
  #endif

  // Publish the 3D positions of the features that
  // has been initialized.
  pcl::PointCloud<pcl::PointXYZ>::Ptr feature_msg_ptr(
      new pcl::PointCloud<pcl::PointXYZ>());
  feature_msg_ptr->header.frame_id = fixed_frame_id;
  feature_msg_ptr->height = 1;
  for (const auto& item : map_server) {
    const auto& feature = item.second;
    if (feature.is_initialized) {
      Vector3d feature_position =
        IMUState::T_imu_body.linear() * feature.position;
      feature_msg_ptr->points.push_back(pcl::PointXYZ(
            feature_position(0), feature_position(1), feature_position(2)));
    }
  }
  feature_msg_ptr->width = feature_msg_ptr->points.size();

  feature_pub.publish(feature_msg_ptr);

#if LOOP_CLOSURE
  if (loop_closure_) {
    // Keyframe decimation: only send every Nth frame to loop closure.
    // Without this, every VIO frame becomes a keyframe (~3500 for MH01),
    // creating ~14000 sequential edges that drown out ~200 loop edges in PGO.
    // VINS only sends ~1100 keyframes, giving loop edges 2-3x more leverage.
    static int kf_decimation_counter = 0;
    const int KF_DECIMATION = 3;  // send 1 out of every 3 frames
    kf_decimation_counter++;
    if (kf_decimation_counter % KF_DECIMATION == 0) {

    double current_time = time.toSec();

    cv::Mat image;
    bool found = false;
    int sync_status = 0; // 0=hit,1=empty,2=stale_dropped_empty,3=miss_window
    int sync_buf_before = 0;
    int sync_buf_after = 0;
    int sync_stale_dropped = 0;
    double sync_dt = 999.0;
    double sync_image_time = -1.0;

    {
      std::lock_guard<std::mutex> lock(image_buf_mutex);
      sync_buf_before = (int)image_buffer.size();
      if (image_buffer.empty()) {
        sync_status = 1;
        ROS_WARN_THROTTLE(5.0, "[LoopClosure] image_buffer is EMPTY - rawImageCallback not receiving images?");
      } else {
        // Strict sync with pose/feature timestamp (VINS-style queue semantics):
        // 1) drop stale images older than current_time - eps
        // 2) only accept the earliest remaining image if |dt| <= eps
        // This avoids nearest-neighbor pairing that can mismatch 2D features
        // and grayscale image content.
        const double strict_sync_eps = 0.003; // 3ms

        while (!image_buffer.empty() &&
             image_buffer.begin()->first < current_time - strict_sync_eps) {
          sync_stale_dropped++;
          image_buffer.erase(image_buffer.begin());
        }

        if (!image_buffer.empty()) {
          auto it = image_buffer.begin();
          double dt = it->first - current_time;
          sync_dt = dt;
          sync_image_time = it->first;
          if (std::abs(dt) <= strict_sync_eps) {
            image = it->second;
            found = true;
            sync_status = 0;
            image_buffer.erase(it);
          } else {
            sync_status = 3;
            ROS_WARN_THROTTLE(5.0,
              "[LoopClosure] Strict sync miss: feature_time=%.6f, image_time=%.6f, dt=%.4fs, buf_size=%d",
              current_time, it->first, dt, (int)image_buffer.size());
          }
        } else {
          sync_status = 2;
          ROS_WARN_THROTTLE(5.0,
            "[LoopClosure] Strict sync dropped stale images: feature_time=%.6f, buf_size=%d",
            current_time, (int)image_buffer.size());
        }
      }
      sync_buf_after = (int)image_buffer.size();
    }

    int sync_point3d_count = 0;
    int sync_point2d_count = 0;
    int sync_image_w = 0;
    int sync_image_h = 0;

    if (found) {
        // feature.position is triangulated in camera world frame.
        // Must pass camera pose (not body/IMU pose) to loop closure for consistency.
        // Same computation as stateAugmentation():
        //   R_w_c = R_i_c * R_w_i  (rotation from world to camera)
        //   t_c_w = imu_pos + R_w_i^T * t_c_i  (camera position in world)
        const Matrix3d& R_i_c = state_server.imu_state.R_imu_cam0;
        const Vector3d& t_c_i = state_server.imu_state.t_cam0_imu;

        Matrix3d R_w_i = quaternionToRotation(
            state_server.imu_state.orientation);  // world-to-IMU rotation
        Vector3d T_w_i = state_server.imu_state.position;  // IMU position in world

        Matrix3d R_w_c = R_i_c * R_w_i;  // world-to-camera rotation
        Vector3d t_c_w = T_w_i + R_w_i.transpose() * t_c_i;  // camera position in world

        // Pass camera pose to loop closure:
        // P = camera position in world, R = R_w_c^T (camera-to-world rotation matrix)
        // This matches VINS convention where vio_R_w_i is the orientation matrix (c2w)
        Vector3d P = t_c_w;
        Matrix3d R = R_w_c.transpose();
        
        // [Step 4 新增] 提取当前帧的特征点 3D 坐标和 2D 坐标
        vector<cv::Point3f> point_3d;
        vector<cv::Point2f> point_2d_uv;
        StateIDType current_state_id = state_server.imu_state.id;

        // === SLAM Feature 3D Points (High-Precision Source) ===
        // SLAM features are EKF-refined over 20-175 frames, providing superior 3D accuracy.
        // Use currently-visible SLAM features as primary 3D point source for PnP.
        for (const auto& kv : slam_features) {
            const SlamFeature& sf = kv.second;

            // Check if feature is observed in current frame
            auto feat_iter = map_server.find(sf.id);
            if (feat_iter == map_server.end()) continue;
            const Feature& feat = feat_iter->second;
            if (feat.observations.find(current_state_id) == feat.observations.end())
                continue;

            // Guard against invalid state layout
            if (sf.state_index < 0 || sf.anchor_id == 0)
                continue;

            // Recover anchor camera state
            auto anc_iter = state_server.cam_states.find(sf.anchor_id);
            if (anc_iter == state_server.cam_states.end())
                continue;

            // World position: p_w = R_w_a * (anchor_ray / inv_depth) + t_a_w
            // where a is the anchor frame, inv_depth = 1/Z_anchor
            const CAMState& anchor_cam = anc_iter->second;
            Vector3d p_a = sf.anchor_ray / sf.inv_depth;  // position relative to anchor camera
            Vector3d p_world = quaternionToRotation(anchor_cam.orientation).transpose() * p_a + anchor_cam.position;

            // Current frame 2D observation (already normalized in EKF)
            const Vector4d& obs = feat.observations.at(current_state_id);
            float u_pixel = static_cast<float>(obs(0) * cam0_fx_ + cam0_cx_);
            float v_pixel = static_cast<float>(obs(1) * cam0_fy_ + cam0_cy_);

            point_3d.push_back(cv::Point3f(p_world(0), p_world(1), p_world(2)));
            point_2d_uv.push_back(cv::Point2f(u_pixel, v_pixel));
        }
        int slam_point_count = (int)point_3d.size();

        // === Regular (On-the-fly) Feature 3D Points (Supplementary Source) ===
        // On-the-fly triangulated features with >= 5 observations provide fallback 3D points
        // when SLAM features are insufficient or lost.
        for (auto& item : map_server) {
            auto& feature = item.second;
            if (feature.observations.find(current_state_id) == feature.observations.end())
                continue;

            // Skip if already used as SLAM feature
            if (slam_features.find(feature.id) != slam_features.end())
                continue;

            // Try to initialize uninitialized features on the fly
            // (does not affect EKF state, only provides 3D points for loop closure)
            // Require >= 5 observations: fewer frames means shorter baseline and
            // unstable triangulation, which degrades PnP quality in loop closure.
            if (!feature.is_initialized) {
                if (feature.observations.size() >= 5 &&
                    feature.checkMotion(state_server.cam_states)) {
                    feature.initializePosition(state_server.cam_states);
                }
            }

            if (feature.is_initialized) {
                point_3d.push_back(cv::Point3f(feature.position(0), feature.position(1), feature.position(2)));
                const Vector4d& obs = feature.observations.at(current_state_id);
                float u_pixel = static_cast<float>(obs(0) * cam0_fx_ + cam0_cx_);
                float v_pixel = static_cast<float>(obs(1) * cam0_fy_ + cam0_cy_);
                point_2d_uv.push_back(cv::Point2f(u_pixel, v_pixel));
            }
        }
        int regular_point_count = (int)point_3d.size() - slam_point_count;

        // Disable lost-feature cache merge for loop PnP:
        // cache uv is not guaranteed to belong to the current image, which can
        // introduce stale 3D-2D correspondences and dominate stage3/stage5 fails.
        // Keep the cache collection code for future timestamp-aligned reuse.
        lost_feature_cache_.clear();

        ROS_INFO_THROTTLE(5.0, "[LoopClosure] addKeyFrame: t=%.3f, 3d_pts=%d (slam=%d, regular=%d), 2d_pts=%d, img=%dx%d",
            current_time, (int)point_3d.size(), slam_point_count, regular_point_count, (int)point_2d_uv.size(), image.cols, image.rows);

        sync_point3d_count = (int)point_3d.size();
        sync_point2d_count = (int)point_2d_uv.size();
        sync_image_w = image.cols;
        sync_image_h = image.rows;

        loop_closure_->addKeyFrame(current_time, P, R, image, point_3d, point_2d_uv);
    }

    {
      static std::ofstream sync_log("./output/loop_sync_stats.csv");
      static bool sync_header = false;
      if (!sync_header) {
        if (system("mkdir -p ./output") != 0) {
          ROS_WARN("Failed to create ./output directory");
        }
        sync_log << "timestamp_s,feature_time_s,sync_status,sync_dt_s,sync_image_time_s,buf_before,stale_dropped,buf_after,found,point3d_count,point2d_count,image_w,image_h" << std::endl;
        sync_header = true;
      }
      sync_log << std::fixed << std::setprecision(9)
               << time.toSec() << ","
               << current_time << ","
               << sync_status << ","
               << sync_dt << ","
               << sync_image_time << ","
               << sync_buf_before << ","
               << sync_stale_dropped << ","
               << sync_buf_after << ","
               << (found ? 1 : 0) << ","
               << sync_point3d_count << ","
               << sync_point2d_count << ","
               << sync_image_w << ","
               << sync_image_h << std::endl;
      sync_log.flush();
    }
    }  // end of decimation if
}
#endif
  
  return;
}

//--------loop----------
// [新增] 图像回调函数
void MsckfVio::rawImageCallback(const sensor_msgs::ImageConstPtr& msg) {
    if (!loop_closure_) return;
    ROS_INFO_ONCE("[LoopClosure] rawImageCallback: first image received at t=%.6f", msg->header.stamp.toSec());

    cv_bridge::CvImageConstPtr cv_ptr;
    try {
        cv_ptr = cv_bridge::toCvShare(msg, sensor_msgs::image_encodings::MONO8);
    } catch (cv_bridge::Exception& e) {
        ROS_ERROR("cv_bridge exception: %s", e.what());
        return;
    }

    std::lock_guard<std::mutex> lock(image_buf_mutex);
    // 存入 buffer
    image_buffer[msg->header.stamp.toSec()] = cv_ptr->image.clone();
    
    // 简单的清理逻辑：只保留最近 5 秒的图像，防止内存溢出
    while (image_buffer.size() > 100) { // 假设 20Hz
        image_buffer.erase(image_buffer.begin());
    }
}

} // namespace msckf_vio

