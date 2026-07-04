#ifndef MSCKF_VIO_LOOP_CLOSURE_H
#define MSCKF_VIO_LOOP_CLOSURE_H

#include <vector>
#include <string>
#include <iostream>
#include <mutex>
#include <thread>
#include <queue>
#include <condition_variable> 
#include <list>
#include <map>
#include <eigen3/Eigen/Dense>
#include <opencv2/opencv.hpp>
#include <opencv2/core/eigen.hpp>
#include <ceres/ceres.h>
#include <ceres/rotation.h>

// 引用第三方库
#include "ThirdParty/DBoW/DBoW2.h"
#include "ThirdParty/DVision/DVision.h"

using namespace DBoW2;
using namespace DVision;
using namespace Eigen;
using namespace std;

namespace msckf_vio {

// [step 2] Brief 提取器类
class BriefExtractor
{
public:
  virtual void operator()(const cv::Mat &im, vector<cv::KeyPoint> &keys, vector<BRIEF::bitset> &descriptors) const;
  BriefExtractor(const std::string &pattern_file);
  DVision::BRIEF m_brief;
};

class KeyFrame
{
public:
    KeyFrame(double _time_stamp, int _index, Vector3d &_vio_T_w_i, Matrix3d &_vio_R_w_i, cv::Mat &_image,
             vector<cv::Point3f> &_point_3d, vector<cv::Point2f> &_point_2d_uv,
             double fx, double fy, double cx, double cy,
             double k1 = 0.0, double k2 = 0.0, double p1 = 0.0, double p2 = 0.0);
    
    void computeBRIEFPoint();

    // VINS 的辅助函数
    void searchByBRIEFDes(std::vector<cv::Point2f> &matched_2d_old,
                          std::vector<cv::Point2f> &matched_2d_old_norm,
                          std::vector<uchar> &status,
                          const std::vector<BRIEF::bitset> &descriptors_old,
                          const std::vector<cv::KeyPoint> &keypoints_old,
                          const std::vector<cv::KeyPoint> &keypoints_old_norm);

    bool searchInAera(const BRIEF::bitset window_descriptor,
                      const std::vector<BRIEF::bitset> &descriptors_old,
                      const std::vector<cv::KeyPoint> &keypoints_old,
                      const std::vector<cv::KeyPoint> &keypoints_old_norm,
                      cv::Point2f &best_match,
                      cv::Point2f &best_match_norm);

    int HammingDis(const BRIEF::bitset &a, const BRIEF::bitset &b);

    // ORB-based matching (rotation-invariant, replaces BRIEF in findConnection)
    void searchByORBDes(std::vector<cv::Point2f> &matched_2d_old,
                        std::vector<cv::Point2f> &matched_2d_old_norm,
                        std::vector<uchar> &status,
                        const cv::Mat &descriptors_old,
                        const std::vector<cv::KeyPoint> &keypoints_old,
                        const std::vector<cv::KeyPoint> &keypoints_old_norm);

    // [Step 4 新增] 几何验证核心函数
    bool findConnection(KeyFrame* old_kf);
    
    // [Step 4 新增] PnP RANSAC
    void PnPRANSAC(const vector<cv::Point2f> &matched_2d_old_norm,
                   const std::vector<cv::Point3f> &matched_3d,
                   std::vector<uchar> &status,
                   Eigen::Vector3d &PnP_T_old, Eigen::Matrix3d &PnP_R_old);

    // Fundamental matrix RANSAC pre-filter (VINS-style)
    void FundmantalMatrixRANSAC(const std::vector<cv::Point2f> &matched_2d_cur_norm,
                                const std::vector<cv::Point2f> &matched_2d_old_norm,
                                std::vector<uchar> &status);
                   
    // [Step 4 新增] 获取相对位姿
    Eigen::Vector3d getLoopRelativeT();
    Eigen::Quaterniond getLoopRelativeQ();
    double getLoopRelativeYaw();

    double time_stamp;
    int index;
    Vector3d vio_T_w_i;     // may be updated by PGO
    Matrix3d vio_R_w_i;     // may be updated by PGO
    Vector3d origin_vio_T;  // original VIO output, never modified after construction
    Matrix3d origin_vio_R;  // original VIO output, never modified after construction
    cv::Mat image;
    cv::Mat thumbnail;
    
    // [Step 4 新增] 存储特征点数据
    vector<cv::Point3f> point_3d; 
    vector<cv::Point2f> point_2d_uv;
    vector<cv::Point2f> point_2d_norm; // 归一化坐标
    
    vector<cv::KeyPoint> keypoints;
    vector<cv::KeyPoint> keypoints_norm;
    vector<BRIEF::bitset> brief_descriptors;
    vector<BRIEF::bitset> window_brief_descriptors;
    vector<cv::KeyPoint> window_keypoints;

    // ORB keypoints + descriptors for rotation-invariant matching
    // (ORB uses its own detectAndCompute, independent of BRIEF keypoints)
    vector<cv::KeyPoint> orb_keypoints;      // ORB-detected keypoints (pixel)
    vector<cv::KeyPoint> orb_keypoints_norm; // normalized bearing vectors
    cv::Mat orb_descriptors;                 // ORB descriptors for orb_keypoints
    cv::Mat window_orb_descriptors;          // ORB descriptors for window_keypoints
    
    // cam0 intrinsics
    double kf_fx, kf_fy, kf_cx, kf_cy;
    // cam0 radtan distortion coefficients (for undistorting FAST keypoints)
    double kf_k1 = 0.0, kf_k2 = 0.0, kf_p1 = 0.0, kf_p2 = 0.0;

    // 回环结果
    bool has_loop;
    int loop_index;
    Eigen::Matrix<double, 8, 1 > loop_info;
    // Loop quality metrics: [fm_inlier_ratio, pnp_inlier_ratio, median_reproj_px, pnp_inlier_count]
    Eigen::Vector4d loop_quality;
    // Reject stage for diagnostics:
    // 0=success,1=brief_few,2=fm_few,3=pnp_count,4=pnp_ratio,5=reproj,6=physical
    int loop_reject_stage = -1;
    // BRIEF matching diagnostics per findConnection attempt:
    // raw: pass legacy abs-threshold (bestDist<80),
    // ratio: pass abs + ratio,
    // final: pass abs + ratio + unique assignment.
    int brief_raw_match_count = 0;
    int brief_ratio_pass_count = 0;
    int brief_final_count = 0;
};

// [Step 3] 定义一个结构体来暂存主线程发来的数据
struct KeyFrameData {
    double time;
    Vector3d p;
    Matrix3d r;
    cv::Mat image;
    
    // [Step 4 新增]
    vector<cv::Point3f> point_3d;
    vector<cv::Point2f> point_2d_uv;
    
    KeyFrameData(double t, const Vector3d &_p, const Matrix3d &_r, const cv::Mat &_img,
                 const vector<cv::Point3f> &_p3d, const vector<cv::Point2f> &_p2d)
        : time(t), p(_p), r(_r), image(_img.clone()), point_3d(_p3d), point_2d_uv(_p2d) {}
};

class LoopClosure {
public:
    LoopClosure(const std::string &voc_path, const std::string &pattern_path); // 修改了构造函数，增加 pattern路径
    ~LoopClosure();
    
    bool loadVocabulary(const std::string &voc_path);
    
    // [Step 4 修改] 接口增加了 point_3d 和 point_2d
    void addKeyFrame(double time, const Vector3d &p, const Matrix3d &r, cv::Mat &image,
                     vector<cv::Point3f> &point_3d, vector<cv::Point2f> &point_2d_uv);

    KeyFrame* getKeyFrame(int index);

    // [B2-1] Called by main thread to get drift correction from PGO
    bool getDriftCorrection(Eigen::Vector3d &drift_p, double &drift_yaw);

    // Set camera intrinsics for coordinate conversion
    void setCamIntrinsics(double fx, double fy, double cx, double cy) {
        cam0_fx = fx; cam0_fy = fy; cam0_cx = cx; cam0_cy = cy;
    }

    // Set camera distortion coefficients (radtan: k1, k2, p1, p2)
    void setCamDistortion(double k1, double k2, double p1, double p2) {
        cam0_k1 = k1; cam0_k2 = k2; cam0_p1 = p1; cam0_p2 = p2;
    }

    // cam0 intrinsics (set before use)
    double cam0_fx = 458.654, cam0_fy = 457.296, cam0_cx = 367.215, cam0_cy = 248.375;
    // cam0 distortion coefficients (set before use)
    double cam0_k1 = 0.0, cam0_k2 = 0.0, cam0_p1 = 0.0, cam0_p2 = 0.0;

    // [B2-3] PGO enable flag (set by main thread before loop thread runs)
    bool enable_pgo = true;

private:
    // [B2-2] PGO solve (called internally after loop detection)
    void optimizePoseGraph();
    void optimizeThread();
    // [Step 3] 核心处理线程函数
    void processThread();
    
    // [Step 3] 检测回环的核心函数（返回多个候选）
    std::vector<int> detectLoopCandidates(KeyFrame* keyframe, int frame_index);
    
    BriefVocabulary* voc;
    BriefDatabase db;
    
    // [step 2] 存储所有的关键帧
    list<KeyFrame*> keyframelist;
    int global_index;

    // [Step 3] 多线程相关成员
    std::thread loop_thread;
    std::thread pgo_thread;
    std::mutex m_buf;
    std::condition_variable cond;
    std::queue<KeyFrameData*> process_buf;

    // Async optimize queue (VINS-like optimize_buf)
    std::mutex m_optimize_buf;
    std::condition_variable cond_optimize;
    std::queue<int> optimize_buf;
    bool is_running;

    // Last retrieval diagnostics (written in detectLoopCandidates, consumed in processThread)
    int last_ret_size_ = 0;
    int last_candidate_count_ = 0;
    double last_score0_ = 0.0;
    double last_adaptive_score_ = 0.0;

    // [Step 4] 锁
    std::mutex m_keyframelist;

    // [B2-1] PGO drift correction output (written by loop thread, read by main thread)
    mutable std::mutex m_drift;
    bool has_drift_correction_ = false;
    Eigen::Vector3d drift_p_ = Eigen::Vector3d::Zero();
    double drift_yaw_ = 0.0;
};

} // namespace msckf_vio

#endif
