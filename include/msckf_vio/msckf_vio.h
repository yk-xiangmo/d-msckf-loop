/*
 * COPYRIGHT AND PERMISSION NOTICE
 * Penn Software MSCKF_VIO
 * Copyright (C) 2017 The Trustees of the University of Pennsylvania
 * All rights reserved.
 */

#ifndef MSCKF_VIO_H
#define MSCKF_VIO_H

#include <map>
#include <set>
#include <vector>
#include <string>
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <boost/shared_ptr.hpp>

#include <ros/ros.h>
#include <sensor_msgs/Imu.h>
#include <nav_msgs/Odometry.h>
#include <tf/transform_broadcaster.h>
#include <std_srvs/Trigger.h>

#include "imu_state.h"
#include "cam_state.h"
#include "feature.hpp"
#include "slam_feature.h"
#include <msckf_vio/CameraMeasurement.h>

#include "initial_sfm/initial_sfm.h"

//--------loop----------
#include <sensor_msgs/Image.h>
#include <cv_bridge/cv_bridge.h> 

namespace msckf_vio {
/*
 * @brief MsckfVio Implements the algorithm in
 *    Anatasios I. Mourikis, and Stergios I. Roumeliotis,
 *    "A Multi-State Constraint Kalman Filter for Vision-aided
 *    Inertial Navigation",
 *    http://www.ee.ucr.edu/~mourikis/tech_reports/TR_MSCKF.pdf
 */

//--------loop----------
class LoopClosure; 

class MsckfVio {
  public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    // Constructor
    MsckfVio(ros::NodeHandle& pnh);
    // Disable copy and assign constructor
    MsckfVio(const MsckfVio&) = delete;
    MsckfVio operator=(const MsckfVio&) = delete;

    // Destructor
    ~MsckfVio() {}

    /*
     * @brief initialize Initialize the VIO.
     */
    bool initialize();

    /*
     * @brief reset Resets the VIO to initial status.
     */
    void reset();

    typedef boost::shared_ptr<MsckfVio> Ptr;
    typedef boost::shared_ptr<const MsckfVio> ConstPtr;

  private:
    /*
     * @brief StateServer Store one IMU states and several
     *    camera states for constructing measurement
     *    model.
     */
    struct StateServer {
      IMUState imu_state;
      CamStateServer cam_states;

      // State covariance matrix
      Eigen::MatrixXd state_cov;
      Eigen::Matrix<double, 12, 12> continuous_noise_cov;
    };

        // Serialize filter state access across IMU/feature/reset callbacks.
        std::mutex filter_state_mutex_;


    /*
     * @brief loadParameters
     *    Load parameters from the parameter server.
     */
    bool loadParameters();

    /*
     * @brief createRosIO
     *    Create ros publisher and subscirbers.
     */
    bool createRosIO();

    /*
     * @brief imuCallback
     *    Callback function for the imu message.
     * @param msg IMU msg.
     */
    void imuCallback(const sensor_msgs::ImuConstPtr& msg);

    /*
     * @brief featureCallback
     *    Callback function for feature measurements.
     * @param msg Stereo feature measurements.
     */
    void featureCallback(const CameraMeasurementConstPtr& msg);

    /*
     * @brief publish Publish the results of VIO.
     * @param time The time stamp of output msgs.
     */
    void publish(const ros::Time& time);

    /*
     * @brief initializegravityAndBias
     *    Initialize the IMU bias and initial orientation
     *    based on the first few IMU readings.
     */
    void initializeGravityAndBias();
    void resetStateOnly();

    /*
     * @biref resetCallback
     *    Callback function for the reset service.
     *    Note that this is NOT anytime-reset. This function should
     *    only be called before the sensor suite starts moving.
     *    e.g. while the robot is still on the ground.
     */
    bool resetCallback(std_srvs::Trigger::Request& req,
        std_srvs::Trigger::Response& res);

    // Filter related functions
    // Propogate the state
    void batchImuProcessing(
        const double& time_bound);
    void processModel(const double& time,
        const Eigen::Vector3d& m_gyro,
        const Eigen::Vector3d& m_acc);
    void predictNewState(const double& dt,
        const Eigen::Vector3d& gyro,
        const Eigen::Vector3d& acc);

    // Measurement update
    void stateAugmentation(const double& time);
    void addFeatureObservations(const CameraMeasurementConstPtr& msg);
    // This function is used to compute the measurement Jacobian
    // for a single feature observed at a single camera frame.
    void measurementJacobian(const StateIDType& cam_state_id,
        const FeatureIDType& feature_id,
        Eigen::Matrix<double, 4, 6>& H_x,
        Eigen::Matrix<double, 4, 3>& H_f,
        Eigen::Vector4d& r);
    // This function computes the Jacobian of all measurements viewed
    // in the given camera states of this feature.
    void featureJacobian(const FeatureIDType& feature_id,
        const std::vector<StateIDType>& cam_state_ids,
        Eigen::MatrixXd& H_x, Eigen::VectorXd& r);
    void measurementUpdate(const Eigen::MatrixXd& H,
        const Eigen::VectorXd& r);
    bool gatingTest(const Eigen::MatrixXd& H,
        const Eigen::VectorXd&r, const int& dof);
    void removeLostFeatures();
    void findRedundantCamStates(
        std::vector<StateIDType>& rm_cam_state_ids);
    void pruneCamStateBuffer();
    void pruneAndRemoveStates(
        const std::vector<StateIDType>& rm_cam_state_ids);

    // SLAM feature functions
    bool sanitizeSlamStateLayout(const char* context);
    void augmentSlamFeatures();
    void updateSlamFeatures();
    void pruneSlamFeatures();

    // Reset the system online if the uncertainty is too large.
    void onlineReset();

    // Chi squared test table.
    static std::map<int, double> chi_squared_test_table;

    // State vector
    StateServer state_server;
    // Maximum number of camera states
    int max_cam_state_size;

    // Features used
    MapServer map_server;

    // SLAM feature management
    std::map<FeatureIDType, SlamFeature> slam_features;
    int max_slam_features;
    int slam_track_threshold;
    double init_inv_depth_var;

    // IMU data buffer
    // This is buffer is used to handle the unsynchronization or
    // transfer delay between IMU and Image messages.
    std::vector<sensor_msgs::Imu> imu_msg_buffer;

    // Indicate if the gravity vector is set.
    bool is_gravity_set;

    // Indicate if the received image is the first one. The
    // system will start after receiving the first image.
    bool is_first_img;

    // The position uncertainty threshold is used to determine
    // when to reset the system online. Otherwise, the ever-
    // increaseing uncertainty will make the estimation unstable.
    // Note this online reset will be some dead-reckoning.
    // Set this threshold to nonpositive to disable online reset.
    double position_std_threshold;

    // Tracking rate
    double tracking_rate;

    // Threshold for determine keyframes
    double translation_threshold;
    double rotation_threshold;
    double tracking_rate_threshold;

    // Pseudo-keyframe parameters
    double pseudo_kf_translation_threshold;
    int min_triangulated_features_for_batch_removal;

    // Ros node handle
    ros::NodeHandle nh;

    // Subscribers and publishers
    ros::Subscriber imu_sub;
    ros::Subscriber feature_sub;
    ros::Publisher odom_pub;
    ros::Publisher feature_pub;
    tf::TransformBroadcaster tf_pub;
    ros::ServiceServer reset_srv;
    
    // ---trajectory-----
    ros::Publisher pub_vio_path;
    ros::Publisher pub_vio_path_loop;

    // Frame id
    std::string fixed_frame_id;
    std::string child_frame_id;

    // Whether to publish tf or not.
    bool publish_tf;

    // Framte rate of the stereo images. This variable is
    // only used to determine the timing threshold of
    // each iteration of the filter.
    double frame_rate;

    // Debugging variables and functions
    void mocapOdomCallback(
        const nav_msgs::OdometryConstPtr& msg);

    ros::Subscriber mocap_odom_sub;
    ros::Publisher mocap_odom_pub;
    geometry_msgs::TransformStamped raw_mocap_odom_msg;
    Eigen::Isometry3d mocap_initial_frame;
    
    //--------sfm----------
    initial_sfm::InitSFM* initSFM_;
    Matrix3d ric[2];
    Vector3d tic[2];

    // [Log] trajectory output path and static init flag
    std::string pose_output_path_;
    bool force_static_init_;
    
    //--------loop----------
    LoopClosure* loop_closure_;
    // cam0 intrinsics [fx, fy, cx, cy] for loop closure coordinate conversion
    double cam0_fx_, cam0_fy_, cam0_cx_, cam0_cy_;
    // cam0 distortion coefficients [k1, k2, p1, p2] for loop closure keypoint undistortion
    double cam0_k1_ = 0.0, cam0_k2_ = 0.0, cam0_p1_ = 0.0, cam0_p2_ = 0.0;

    // [新增] 图像订阅相关
    ros::Subscriber raw_image_sub;
    void rawImageCallback(const sensor_msgs::ImageConstPtr& msg);
    
    // [新增] 图像缓存队列 (时间戳 -> 图像)
    // 使用 map 方便按时间查找，或者 list/deque
    std::map<double, cv::Mat> image_buffer;
    std::mutex image_buf_mutex;

    // [路B] 高质量3D点缓存：在 removeLostFeatures 里收集刚失去跟踪的三角化特征点，
    // 供下一次 addKeyFrame 使用。这些点经过多帧观测三角化，精度优于当前帧在线三角化的点。
    // 存储格式：(world_pos, pixel_uv_in_last_obs_frame)
    struct CachedFeature {
        cv::Point3f pos_w;    // 世界坐标系3D位置
        cv::Point2f uv;       // 最后一次被观测时的像素坐标（当前关键帧）
    };
    std::vector<CachedFeature> lost_feature_cache_;

    // [B2-1] Drift compensation for loop closure PGO.
    // This only affects the separate loop-smoothed trajectory output, not the filter state.
    double loop_smooth_distance_ = 5.0;
    double loop_smooth_progress_distance_ = 0.0;
    Eigen::Vector3d loop_smooth_last_position_ = Eigen::Vector3d::Zero();
    bool loop_smooth_last_position_initialized_ = false;
    Eigen::Vector3d loop_smooth_start_p_ = Eigen::Vector3d::Zero();
    double loop_smooth_start_yaw_ = 0.0;
    Eigen::Vector3d loop_smooth_target_p_ = Eigen::Vector3d::Zero();
    double loop_smooth_target_yaw_ = 0.0;
    bool loop_smooth_active_ = false;
    bool enable_pgo_ = true;
    bool enable_smooth_correction_ = true;

    // [B3] Drift guard: reject implausible or temporally inconsistent PGO updates.
    bool enable_drift_guard_ = true;
    double drift_guard_max_yaw_deg_ = 8.0;
    double drift_guard_max_xy_m_ = 0.60;
    double drift_guard_max_z_m_ = 0.25;
    double drift_guard_consistency_yaw_deg_ = 3.0;
    double drift_guard_consistency_pos_m_ = 0.25;
    int drift_guard_required_hits_ = 2;

    bool drift_guard_has_last_ = false;
    Eigen::Vector3d drift_guard_last_p_ = Eigen::Vector3d::Zero();
    double drift_guard_last_yaw_ = 0.0;
    int drift_guard_consistency_hits_ = 0;
};

typedef MsckfVio::Ptr MsckfVioPtr;
typedef MsckfVio::ConstPtr MsckfVioConstPtr;



} // namespace msckf_vio

#endif
