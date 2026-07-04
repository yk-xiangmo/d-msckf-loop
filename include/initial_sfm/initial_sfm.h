#ifndef MSCKF_VIO_INITIAL_SFM_H
#define MSCKF_VIO_INITIAL_SFM_H

#include "integration_base.h"
#include <memory>
#include <mutex>
#include <queue>
#include <vector>
#include <utility>
#include <chrono>
#include <Eigen/Dense>
#include <map>
#include <list>
#include <opencv2/calib3d.hpp> // 原始代码有引用，这里加回来

#define WINDOW_SIZE 10 // 定义窗口大小

using namespace Eigen;

namespace initial_sfm {

struct IMU_MSG {
    double header_;
    Vector3d linearAcc_;
    Vector3d angularVel_;
};
typedef std::shared_ptr<initial_sfm::IMU_MSG> ImuPtr;

struct IMG_MSG {
    double header_;
    std::map<int, Vector4d> features_;
};
typedef std::shared_ptr<initial_sfm::IMG_MSG> ImgPtr;


class CovisibleFeature {
public:
    CovisibleFeature(const Vector4d &_point) {
        point_.x() = _point(0);
        point_.y() = _point(1);
        pointRight_.x() = _point(2);
        pointRight_.y() = _point(3);
        point3d_.x() = _point(0);
        point3d_.y() = _point(1);
        point3d_.z() = 1.0;
    }
    Vector2d  point_;
    Vector2d  pointRight_;
    Vector3d  point3d_;
};

class Feature_sfm {
public:
    Feature_sfm(int featureId, int startFrameId)
        : featureId_(featureId), startFrameId_(startFrameId),
          covisibleNum_(0), estimatedDepth_(-1.0) {}
    const int featureId_;
    int       startFrameId_;
    std::vector<CovisibleFeature> covisibleFeatures_;
    int       covisibleNum_;
    double    estimatedDepth_;
};

class ImageFrame {
public:
    ImageFrame() {};
    ImageFrame(const std::map<int, Vector4d>  &image, double header) 
        : header_ {header}, isKeyframe_ {false} {
        image_ = image;
    };
    std::map<int, Vector4d> image_;
    double      header_;
    Matrix3d    rotation_;
    Vector3d    translation_;
    IntegrationBase* preIntegration_;
    bool        isKeyframe_;
};

class InitSFM {
public:
    InitSFM(Matrix3d R[], Vector3d t[]);
    ~InitSFM() {}

    void pubImuData(ImuPtr imu);
    void pubImageData(ImgPtr image);
    bool initResult();
    Vector3d gyrscopeBias();
    Vector3d gravity();
    Vector3d initialVelocity();
    double scale();
    double initElapsedMs();

private:
    void estimate();
    std::vector<std::pair<std::vector<ImuPtr>, ImgPtr>> getSyncMeasurements();
    
    // [Step 2]
    void processIMU(ImuPtr imuMsg);
    void processImage(ImgPtr imageMsg);
    void addFeature(const std::map<int, Vector4d> &image);
    void setInitResult(bool flag);
    
    // [Step 3]
    void initFramePoseByPnP();
    void triangulate();
    bool solvePoseByPnP(Matrix3d &R, Vector3d &P, std::vector<cv::Point2f> &pts2d,
                        std::vector<cv::Point3f> &pts3d);
    void triangulatePoint(Eigen::Matrix<double, 3, 4> &Pose0, Eigen::Matrix<double, 3, 4> &Pose1,
                          Eigen::Vector2d &point0, Eigen::Vector2d &point1, Eigen::Vector3d &point_3d);
    
    // [Step 4] 恢复所有的核心求解和管理函数
    void solveGyroscopeBias();
    bool linearAligment();
    void slidingWindow();
    void removeOldFeatures();

#ifdef THESIS_LOG
    void logGyroscopeBias(double timestamp);
#endif

    std::queue<ImuPtr>  imuBuf_;
    std::queue<ImgPtr>  imageBuf_;
    
    std::map<double, ImageFrame> allFramesInWindow_;
    std::list<Feature_sfm>  trackedFeatures_;
    
    Matrix3d            ric[2];
    Vector3d            tic[2];
    
    bool                firstImuFlag_;
    double              lastImuTime_;
    
    IntegrationBase*    preIntegrations_[WINDOW_SIZE + 1];
    IntegrationBase*    tmpPreIntegration_;
    int                 frameId_;
    double              headersInWindow_[WINDOW_SIZE + 1];
    
    // parameters in sliding window
    Vector3d            bg_; // output bias
    Vector3d            g;   // output gravity
    Vector3d            v0_init_;  // velocity of last frame from linearAligment
    double              scale_;    // scale factor from linearAligment
    std::chrono::steady_clock::time_point init_start_time_;
    
    // state vectors
    Vector3d            Ps[WINDOW_SIZE + 1];
    Vector3d            Vs[WINDOW_SIZE + 1];
    Matrix3d            Rs[WINDOW_SIZE + 1];
    Vector3d            Bas[WINDOW_SIZE + 1];
    Vector3d            Bgs[WINDOW_SIZE + 1];
    Vector3d            lastAcc_, lastGyr_;

    bool initSuccFlag_;
    std::mutex mutexBuf_;
    std::mutex mutexEstimate_;
    std::mutex mutexResult_;
};

} // namespace initial_sfm

#endif