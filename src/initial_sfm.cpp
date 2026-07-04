#include "initial_sfm/initial_sfm.h"
#include <iostream>
#include <iomanip>
#include <fstream>
#include <utility>
#include <opencv2/core/eigen.hpp>

namespace initial_sfm {

void InitSFM::pubImageData(ImgPtr image) {
    mutexBuf_.lock();
    imageBuf_.push(image);
    mutexBuf_.unlock();
    
    estimate();
}

void InitSFM::pubImuData(ImuPtr imu_data) {
    mutexBuf_.lock();
    imuBuf_.push(imu_data);
    mutexBuf_.unlock();
    
    estimate();
}

void InitSFM::estimate() {
    mutexEstimate_.lock();
    
    if (!initResult()) {
        // 调用数据同步函数
        std::vector<std::pair<std::vector<ImuPtr>, ImgPtr>> measurements = getSyncMeasurements();
        
        // 打印同步结果
        if (!measurements.empty()) {
            std::cout << "[STEP 1] Got " << measurements.size() << " synced measurement(s)." << std::endl;
            for (auto &measurement : measurements) {
                std::cout << "  - Image at " << measurement.second->header_ 
                          << " is synced with " << measurement.first.size() << " IMU messages." << std::endl;
                
                // *** 这里调用最小化的处理函数 ***
                for (auto &imuMsg : measurement.first)
                    processIMU(imuMsg);
                processImage(measurement.second);
            }
        }
    }
    
    mutexEstimate_.unlock();
}

std::vector<std::pair<std::vector<ImuPtr>, ImgPtr>> InitSFM::getSyncMeasurements() {
    std::vector<std::pair<std::vector<ImuPtr>, ImgPtr>> measurements;

    while (true) {
        if (imuBuf_.empty() || imageBuf_.empty())
            return measurements;
        
        if (!(imuBuf_.back()->header_ > imageBuf_.front()->header_)) {
            // IMU 数据不够新，无法覆盖第一帧图像，等待
            // std::cerr << "wait for imu, only should happen at the beginning" << std::endl;
            return measurements;
        }

        if (!(imuBuf_.front()->header_ < imageBuf_.front()->header_)) {
            // 图像太旧了，在第一帧 IMU 之前，丢弃
            // std::cerr << "throw img, only should happen at the beginning" << std::endl;
            imageBuf_.pop();
            continue;
        }
        
        ImgPtr imgMsg = imageBuf_.front();
        imageBuf_.pop();

        std::vector<ImuPtr> IMUs;
        while (imuBuf_.front()->header_ <= imgMsg->header_) {
            IMUs.emplace_back(imuBuf_.front());
            imuBuf_.pop();
        }
        // 我们不关心最后一帧IMU是否在图像之后，因为VINS的逻辑里会插值
        // 这里guisongchen简化了，直接把图像之后的第一帧IMU也pop出来
        // 我们暂时不加那一步
        
        if (IMUs.empty())
            std::cerr << "no imu between two image" << std::endl;
        
        measurements.emplace_back(IMUs, imgMsg);
    }
    
    return measurements;
}

InitSFM::InitSFM(Matrix3d R[], Vector3d t[]) {
    for (int i = 0; i < 2; i++) {
        ric[i] = R[i];
        tic[i] = t[i];
    }
    
    // 初始化状态数组
    for (size_t i = 0; i < WINDOW_SIZE + 1; i++) {
        preIntegrations_[i] = nullptr;
        Rs[i].setIdentity();
        Ps[i].setZero();
        Vs[i].setZero();
        Bas[i].setZero();
        Bgs[i].setZero();
    }
    
    tmpPreIntegration_ = nullptr;
    frameId_ = 0;
    firstImuFlag_ = true;
    initSuccFlag_ = false;
    lastImuTime_ = -1.0;
    v0_init_.setZero();
    scale_ = 0.0;
    init_start_time_ = std::chrono::steady_clock::now();
    
    std::cout << "[STEP 2] InitSFM initialized with Window Size: " << WINDOW_SIZE << std::endl;
}

// [Step 2] 恢复 processIMU 的真实逻辑
void InitSFM::processIMU(ImuPtr imuMsg) {
    if (firstImuFlag_) {
        firstImuFlag_ = false;
        lastAcc_ = imuMsg->linearAcc_;
        lastGyr_ = imuMsg->angularVel_;
        lastImuTime_ = imuMsg->header_;
        return; // 第一帧只记录，不积分
    }
    
    // 引用简化代码
    Vector3d& linearAcc = imuMsg->linearAcc_;
    Vector3d& angularVel = imuMsg->angularVel_;

    // 如果当前帧的预积分对象还没创建，创建它
    if (!preIntegrations_[frameId_]) {
        preIntegrations_[frameId_] = new IntegrationBase{lastAcc_, lastGyr_, Bas[frameId_], Bgs[frameId_]};
    }
    
    // 只有非第0帧才进行预积分（第0帧是世界坐标系原点）
    if (frameId_ != 0) {
        double dt = imuMsg->header_ - lastImuTime_;

        // 核心：IMU 预积分
        preIntegrations_[frameId_]->push_back(dt, linearAcc, angularVel);
        
        // 同时也给临时的预积分对象塞数据（用于帧间预测）
        if(tmpPreIntegration_)
             tmpPreIntegration_->push_back(dt, linearAcc, angularVel);
        
        // 简单的状态传播 (用于粗略估计，非核心优化)
        int currId = frameId_;
        Vector3d predictGyr = 0.5 * (lastGyr_ + angularVel) - Bgs[currId];
        // 更新旋转
        Rs[currId] *= msckf_vio::deltaQ(predictGyr * dt).toRotationMatrix();
        
        // 估算加速度（减去重力 g，这里 g 默认为 0，后续才会计算）
        // 注意：这里的 g 是成员变量，初始化时应设为 0
        Vector3d lastLinearlizedAcc = Rs[currId] * (lastAcc_ - Bas[currId]); // - g 暂时忽略
        Vector3d currLinearlizedAcc = Rs[currId] * (linearAcc - Bas[currId]); // - g 暂时忽略
        Vector3d predictAcc = 0.5 * (lastLinearlizedAcc + currLinearlizedAcc);
        
        // 更新位置和速度
        Ps[currId] += dt * Vs[currId] + 0.5 * dt * dt * predictAcc;
        Vs[currId] += dt * predictAcc;
    }
    
    // 更新上一时刻状态
    lastAcc_ = linearAcc;
    lastGyr_ = angularVel;
    lastImuTime_ = imuMsg->header_;
}

// [Step 2] 恢复 addFeature
void InitSFM::addFeature(const std::map<int, Vector4d> &image) {
    for (auto &id_pts : image) {
        int featureId = id_pts.first;
        Vector4d positionAndPixel = id_pts.second;
        CovisibleFeature currCovFeature(positionAndPixel);
        
        // 查找特征点是否已存在
        auto it = std::find_if(trackedFeatures_.begin(), trackedFeatures_.end(),
                               [featureId] (const Feature_sfm &it) { return it.featureId_ == featureId; });

        if (it == trackedFeatures_.end()) {
            // 新特征点，记录起始帧 ID
            trackedFeatures_.push_back(Feature_sfm(featureId, frameId_));
            trackedFeatures_.back().covisibleFeatures_.push_back(currCovFeature);
        } else if (it->featureId_ == featureId) {
            // 现有特征点，追加观测
            it->covisibleFeatures_.push_back(currCovFeature);
        }
    }
}

// [Step 4] 修改 processImage，启用所有逻辑
void InitSFM::processImage(ImgPtr imageMsg) {
    
    addFeature(imageMsg->features_);
    headersInWindow_[frameId_] = imageMsg->header_;

    ImageFrame imageframe(imageMsg->features_, imageMsg->header_);
    imageframe.preIntegration_ = tmpPreIntegration_;
    allFramesInWindow_.insert(std::make_pair(imageMsg->header_, imageframe));
    
    tmpPreIntegration_ = new IntegrationBase{lastAcc_, lastGyr_, Bas[frameId_], Bgs[frameId_]};
    
    initFramePoseByPnP();
    triangulate();

#ifdef THESIS_LOG
    if (frameId_ >= 2)
        logGyroscopeBias(imageMsg->header_);
#endif

    if (frameId_ == WINDOW_SIZE) {
        
        // 1. 将预积分结果对齐到 PnP 求解出的视觉位姿，为后续求解做准备
        std::map<double, ImageFrame>::iterator frame_it;
        int i = 0;
        for (frame_it = allFramesInWindow_.begin(); frame_it != allFramesInWindow_.end(); frame_it++) {
            frame_it->second.rotation_ = Rs[i];
            frame_it->second.translation_ = Ps[i];
            i++;
        }

        // 2. 求解陀螺仪偏置
        solveGyroscopeBias();
        
        // 3. 联合初始化 (重力、速度、尺度)
        bool flag = linearAligment();
        
        // 4. 设置结果
        // 注意：一旦 flag 为 true，msckf_vio.cpp 就会接管，不再调用 estimate
        setInitResult(flag);
        
        if (flag) {
            std::cout << "[STEP 4] initSFM successed!" << std::endl;
            // 此时 is_gravity_set 会变 true，msckf 开始运行
        } else {
            // 初始化失败，进行滑窗，尝试下一帧
            std::cout << "[STEP 4] initSFM failed, sliding window..." << std::endl;
            slidingWindow();
        }
        
    } else {
        frameId_++;
        int prev = frameId_ - 1;
        Ps[frameId_] = Ps[prev];
        Rs[frameId_] = Rs[prev];
        Bas[frameId_] = Bas[prev];
        Bgs[frameId_] = Bgs[prev];
    }
}

// [Step 3] 恢复 initFramePoseByPnP
void InitSFM::initFramePoseByPnP() {
    if (frameId_ > 0) {
        std::vector<cv::Point2f> pts2d;
        std::vector<cv::Point3f> pts3d;
        
        for (auto &feature : trackedFeatures_) {
            if (feature.estimatedDepth_ > 0) {
                const int index = frameId_ - feature.startFrameId_;
                
                if (static_cast<int>(feature.covisibleFeatures_.size()) >= index+1) {
                    Vector3d ptsInCam = ric[0] * (feature.covisibleFeatures_[0].point3d_*feature.estimatedDepth_) + 
                                        tic[0];
                    Vector3d ptsInWorld = Rs[feature.startFrameId_]*ptsInCam + Ps[feature.startFrameId_];
                    
                    cv::Point3f point3d(ptsInWorld.x(), ptsInWorld.y(), ptsInWorld.z());
                    cv::Point2f point2d(feature.covisibleFeatures_[index].point_.x(),
                                        feature.covisibleFeatures_[index].point_.y());
                    
                    pts3d.push_back(point3d);
                    pts2d.push_back(point2d);
                }
            }
        }
        
        // 打印一下看看 PnP 点数，很有用的调试信息
        // std::cout << "[STEP 3] PnP 3D points size: " << pts3d.size() << std::endl;
        
        Matrix3d RCam = Rs[frameId_-1] * ric[0];
        Vector3d PCam = Ps[frameId_-1] + Rs[frameId_-1]*tic[0];
        
        if (solvePoseByPnP(RCam, PCam, pts2d, pts3d)) {
            Rs[frameId_] = RCam * ric[0].transpose();
            Ps[frameId_] = -RCam * ric[0].transpose() * tic[0] + PCam; 
        } 
        // else std::cout << "solve pnp failed" << std::endl;
    }
}

// [Step 3] 恢复 solvePoseByPnP
bool InitSFM::solvePoseByPnP(Matrix3d &R, Vector3d &P,
                             std::vector<cv::Point2f> &pts2d, std::vector<cv::Point3f> &pts3d) {
    Matrix3d R_init = R.inverse();
    Vector3d P_init = -(R_init * P);
    
    if (pts2d.size() < 4) return false;
    
    cv::Mat r, rvec, t, D, tmp_r;
    cv::eigen2cv(R_init, tmp_r);
    cv::Rodrigues(tmp_r, rvec);
    cv::eigen2cv(P_init, t);
    cv::Mat K = (cv::Mat_<double>(3,3) << 1, 0, 0, 0, 1, 0, 0, 0, 1);
    
    bool result;
    // 使用默认的 PnP 方法 (SOLVEPNP_ITERATIVE = 0)
    result = cv::solvePnP(pts3d, pts2d, K, D, rvec, t, 1);
    
    if (!result) return false;
    
    cv::Rodrigues(rvec, r);
    Eigen::MatrixXd R_pnp;
    cv::cv2eigen(r, R_pnp);
    Eigen::MatrixXd T_pnp;
    cv::cv2eigen(t, T_pnp);
    
    R = R_pnp.transpose();
    P = R * (-T_pnp);
    
    return true;
}

// [Step 3] 恢复 triangulate
void InitSFM::triangulate() {
    for (auto &it_per_id : trackedFeatures_) {
        if (it_per_id.estimatedDepth_ > 0) continue;

        int imu_i = it_per_id.startFrameId_;
        
        Eigen::Matrix<double, 3, 4> leftPose;
        Eigen::Vector3d t0 = Ps[imu_i] + Rs[imu_i] * tic[0];
        Eigen::Matrix3d R0 = Rs[imu_i] * ric[0];
        leftPose.leftCols<3>() = R0.transpose();
        leftPose.rightCols<1>() = -R0.transpose() * t0;

        Eigen::Matrix<double, 3, 4> rightPose;
        Eigen::Vector3d t1 = Ps[imu_i] + Rs[imu_i] * tic[1];
        Eigen::Matrix3d R1 = Rs[imu_i] * ric[1];
        rightPose.leftCols<3>() = R1.transpose();
        rightPose.rightCols<1>() = -R1.transpose() * t1;

        Eigen::Vector2d point0, point1;
        Eigen::Vector3d point3d;
        point0 = it_per_id.covisibleFeatures_[0].point_;
        point1 = it_per_id.covisibleFeatures_[0].pointRight_;

        triangulatePoint(leftPose, rightPose, point0, point1, point3d);
        
        Eigen::Vector3d localPoint;
        localPoint = leftPose.leftCols<3>() * point3d + leftPose.rightCols<1>();
        double depth = localPoint.z();
        if (depth > 0)
            it_per_id.estimatedDepth_ = depth;
        else
            it_per_id.estimatedDepth_ = 5.0; // 默认深度
    }
}

// [Step 3] 恢复 triangulatePoint
void InitSFM::triangulatePoint(Eigen::Matrix<double, 3, 4> &Pose0, Eigen::Matrix<double, 3, 4> &Pose1,
                               Eigen::Vector2d &point0, Eigen::Vector2d &point1, Eigen::Vector3d &point_3d) {
    Eigen::Matrix4d design_matrix = Eigen::Matrix4d::Zero();
    design_matrix.row(0) = point0[0] * Pose0.row(2) - Pose0.row(0);
    design_matrix.row(1) = point0[1] * Pose0.row(2) - Pose0.row(1);
    design_matrix.row(2) = point1[0] * Pose1.row(2) - Pose1.row(0);
    design_matrix.row(3) = point1[1] * Pose1.row(2) - Pose1.row(1);
    
    Eigen::Vector4d triangulated_point;
    triangulated_point = design_matrix.jacobiSvd(Eigen::ComputeFullV).matrixV().rightCols<1>();
    
    point_3d(0) = triangulated_point(0) / triangulated_point(3);
    point_3d(1) = triangulated_point(1) / triangulated_point(3);
    point_3d(2) = triangulated_point(2) / triangulated_point(3);
}

// [Step 4] 恢复 solveGyroscopeBias
void InitSFM::solveGyroscopeBias() {
    Matrix3d A;
    Vector3d b;
    Vector3d delta_bg;
    A.setZero();
    b.setZero();
    std::map<double, ImageFrame>::iterator frame_i;
    std::map<double, ImageFrame>::iterator frame_j;
    
    for (frame_i = allFramesInWindow_.begin(); next(frame_i) != allFramesInWindow_.end(); frame_i++) {
        frame_j = next(frame_i);
        MatrixXd tmp_A(3, 3);
        tmp_A.setZero();
        VectorXd tmp_b(3);
        tmp_b.setZero();
        Eigen::Quaterniond q_ij(frame_i->second.rotation_.transpose() * frame_j->second.rotation_);
        tmp_A = frame_j->second.preIntegration_->jacobian.template block<3, 3>(IntegrationBase::O_R, 
                                                                               IntegrationBase::O_BG);
        tmp_b = 2 * (frame_j->second.preIntegration_->delta_q.inverse() * q_ij).vec();
        A += tmp_A.transpose() * tmp_A;
        b += tmp_A.transpose() * tmp_b;
    }
    
    delta_bg = A.ldlt().solve(b);
    std::cout << "[STEP 4] estimated gyroscope bias: " << delta_bg.transpose() << std::endl;
    
    bg_ = delta_bg;

    for (int i = 0; i <= WINDOW_SIZE; i++)
        Bgs[i] += delta_bg;

    for (frame_i = allFramesInWindow_.begin(); next(frame_i) != allFramesInWindow_.end( ); frame_i++) {
        frame_j = next(frame_i);
        frame_j->second.preIntegration_->repropagate(Vector3d::Zero(), Bgs[0]);
    }
}

// [Step 4] 恢复 linearAligment
bool InitSFM::linearAligment() {
    int frameNum = allFramesInWindow_.size();
    
    // (vx,vy,vz) for each frame, g_c0(gx,gy,gz), s 
    int stateVectorNum = frameNum * 3 + 3 + 1;

    MatrixXd A{stateVectorNum, stateVectorNum};
    A.setZero();
    VectorXd b{stateVectorNum};
    b.setZero();
    VectorXd x{stateVectorNum};
    x.setZero();

    std::map<double, ImageFrame>::iterator frame_i;
    std::map<double, ImageFrame>::iterator frame_j;
    int i = 0;
    for (frame_i = allFramesInWindow_.begin(); next(frame_i) != allFramesInWindow_.end(); frame_i++, i++) {
        frame_j = next(frame_i);

        MatrixXd tmp_A(6, 10);
        tmp_A.setZero();
        VectorXd tmp_b(6);
        tmp_b.setZero();

        // construct H matrix and b vector
        double dt = frame_j->second.preIntegration_->sum_dt;
        tmp_A.block<3, 3>(0, 0) = -dt * Matrix3d::Identity();
        tmp_A.block<3, 3>(0, 6) = frame_i->second.rotation_.transpose() * dt * dt / 2 * Matrix3d::Identity();
        
        // set arbitrary initial scale s = 0.01
        tmp_A.block<3, 1>(0, 9) = frame_i->second.rotation_.transpose() * 
                                 (frame_j->second.translation_ - frame_i->second.translation_) / 100.0;     
        
        tmp_b.block<3, 1>(0, 0) = frame_j->second.preIntegration_->delta_p + frame_i->second.rotation_.transpose() *
                                  frame_j->second.rotation_ * tic[0] - tic[0];

        tmp_A.block<3, 3>(3, 0) = -Eigen::Matrix3d::Identity();
        tmp_A.block<3, 3>(3, 3) = frame_i->second.rotation_.transpose() * frame_j->second.rotation_;
        tmp_A.block<3, 3>(3, 6) = frame_i->second.rotation_.transpose() * dt * Matrix3d::Identity();
        tmp_b.block<3, 1>(3, 0) = frame_j->second.preIntegration_->delta_v;

        // set information matrix as Identity
        Eigen::Matrix<double, 6, 6> cov_inv = Eigen::Matrix<double, 6, 6>::Identity();

        // H^T * H * x = H^T * b
        MatrixXd r_A = tmp_A.transpose() * cov_inv * tmp_A;
        VectorXd r_b = tmp_A.transpose() * cov_inv * tmp_b;

        A.block<6, 6>(i * 3, i * 3) += r_A.topLeftCorner<6, 6>();
        b.segment<6>(i * 3) += r_b.head<6>();

        A.bottomRightCorner<4, 4>() += r_A.bottomRightCorner<4, 4>();
        b.tail<4>() += r_b.tail<4>();

        A.block<6, 4>(i * 3, stateVectorNum - 4) += r_A.topRightCorner<6, 4>();
        A.block<4, 6>(stateVectorNum - 4, i * 3) += r_A.bottomLeftCorner<4, 6>();
    }

    // Scale prior: W_s * ||s - 1||^2  (thesis Eq. 3-25)
    // For stereo mode, W_s is large to enforce s ≈ 1
    {
        double W_s = 1e4;
        int s_idx = stateVectorNum - 1;
        // displacement is scaled by /100, so s_internal = s_physical * 100
        // Prior: s_physical = 1.0  →  s_internal = 100.0
        A(s_idx, s_idx) += W_s;
        b(s_idx) += W_s * 100.0;
    }

    // solve x, by Ax = b
    // maybe for numerical reason, both side multiply 1000
    A = A * 1000.0;
    b = b * 1000.0;
    x = A.ldlt().solve(b);
    
    // divide initial scale we set at first
    double s = x(stateVectorNum - 1) / 100.0;
    std::cout << "[STEP 4] estimated scale: " << s << std::endl;
    
    g = x.segment<3>(stateVectorNum - 4);
    std::cout << "[STEP 4] result g norm: " << g.norm() << " vector: " << g.transpose() << std::endl;
    
    // 检查是否收敛：重力模长接近 9.81，且尺度为正
    // 原始代码 G 定义为 {0,0,9.81}
    if(fabs(g.norm() - 9.81) > 1.0 || s < 0)
        return false;

    // Save velocity of last frame and scale for logging
    v0_init_ = x.segment<3>((frameNum - 1) * 3);
    scale_ = s;

    return true;
}

#ifdef THESIS_LOG
void InitSFM::logGyroscopeBias(double timestamp) {
    // Read-only solve: same A*bg=b construction as solveGyroscopeBias()
    // but uses Rs[] / preIntegrations_[] directly (indexed 0..frameId_),
    // does NOT modify any class member variables.

    if (frameId_ < 2) return;  // need at least 2 frames (1 pair)

    Matrix3d A_bg;
    Vector3d b_bg;
    A_bg.setZero();
    b_bg.setZero();

    // Iterate over consecutive frame pairs [0, frameId_)
    for (int i = 0; i < frameId_; i++) {
        int j = i + 1;
        if (!preIntegrations_[j]) continue;

        Eigen::Quaterniond q_ij(Rs[i].transpose() * Rs[j]);
        Matrix3d J_bg = preIntegrations_[j]->jacobian.template block<3, 3>(
            IntegrationBase::O_R, IntegrationBase::O_BG);
        Vector3d residual = 2 * (preIntegrations_[j]->delta_q.inverse() * q_ij).vec();

        A_bg += J_bg.transpose() * J_bg;
        b_bg += J_bg.transpose() * residual;
    }

    Vector3d bg_est = A_bg.ldlt().solve(b_bg);

    static std::ofstream bg_log("./output/bg_convergence.csv");
    static bool header_written = false;
    if (!header_written) {
        system("mkdir -p ./output");
        bg_log << "timestamp_s,bg_x,bg_y,bg_z,num_frames" << std::endl;
        header_written = true;
    }
    bg_log << std::fixed << std::setprecision(9)
           << timestamp << ","
           << bg_est(0) << "," << bg_est(1) << "," << bg_est(2) << ","
           << (frameId_ + 1) << std::endl;
}
#endif

// [Step 4] 恢复 slidingWindow
void InitSFM::slidingWindow() {
    double t_0 = headersInWindow_[0];
    
    if (frameId_ == WINDOW_SIZE) {
        for (int i = 0; i < WINDOW_SIZE; i++) {
            std::swap(preIntegrations_[i], preIntegrations_[i + 1]);
            headersInWindow_[i] = headersInWindow_[i + 1];
            
            Rs[i].swap(Rs[i + 1]);
            Ps[i].swap(Ps[i + 1]);
            Vs[i].swap(Vs[i + 1]);
            Bas[i].swap(Bas[i + 1]);
            Bgs[i].swap(Bgs[i + 1]);
        }

        headersInWindow_[WINDOW_SIZE] = headersInWindow_[WINDOW_SIZE - 1];
        Ps[WINDOW_SIZE] = Ps[WINDOW_SIZE - 1];
        Vs[WINDOW_SIZE] = Vs[WINDOW_SIZE - 1];
        Rs[WINDOW_SIZE] = Rs[WINDOW_SIZE - 1];
        Bas[WINDOW_SIZE] = Bas[WINDOW_SIZE - 1];
        Bgs[WINDOW_SIZE] = Bgs[WINDOW_SIZE - 1];

        delete preIntegrations_[WINDOW_SIZE];
        preIntegrations_[WINDOW_SIZE] = new IntegrationBase{lastAcc_, lastGyr_, Bas[WINDOW_SIZE], Bgs[WINDOW_SIZE]};
        
        delete allFramesInWindow_[t_0].preIntegration_;
        allFramesInWindow_[t_0].preIntegration_ = nullptr;
        allFramesInWindow_.erase(t_0);

        removeOldFeatures();
    }
}

// [Step 4] 恢复 removeOldFeatures
void InitSFM::removeOldFeatures() {
    for (auto it = trackedFeatures_.begin(), it_next = trackedFeatures_.begin() ; 
         it != trackedFeatures_.end(); it = it_next) {
        it_next++;
        
        if (it->startFrameId_ != 0)
            it->startFrameId_--;
        else {
            it->covisibleFeatures_.erase(it->covisibleFeatures_.begin());
            if (it->covisibleFeatures_.empty())
                trackedFeatures_.erase(it);
        }
    }
}

// 保持不变的辅助函数
bool InitSFM::initResult() {
    std::lock_guard<std::mutex> lock(mutexResult_);
    return initSuccFlag_; 
}
void InitSFM::setInitResult(bool flag) {
    std::lock_guard<std::mutex> lock(mutexResult_);
    initSuccFlag_ = flag; 
}
// 打印日志，确认没被篡改
Vector3d InitSFM::gyrscopeBias() { return bg_; }
Vector3d InitSFM::gravity() { return g; }
Vector3d InitSFM::initialVelocity() { return v0_init_; }
double InitSFM::scale() { return scale_; }
double InitSFM::initElapsedMs() {
    auto now = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(now - init_start_time_).count();
}

} // namespace initial_sfm