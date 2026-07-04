#include "loop_closure/loop_closure.h"
#include <fstream>
#include <iomanip>
#include <algorithm>
#include <ros/console.h>

namespace msckf_vio {

// ================= BriefExtractor 实现 =================
BriefExtractor::BriefExtractor(const std::string &pattern_file) {
  cv::FileStorage fs(pattern_file.c_str(), cv::FileStorage::READ);
  if(!fs.isOpened()) throw string("Could not open file ") + pattern_file;
  vector<int> x1, y1, x2, y2;
  fs["x1"] >> x1; fs["x2"] >> x2; fs["y1"] >> y1; fs["y2"] >> y2;
  m_brief.importPairs(x1, y1, x2, y2);
}
void BriefExtractor::operator() (const cv::Mat &im, vector<cv::KeyPoint> &keys, vector<BRIEF::bitset> &descriptors) const {
  m_brief.compute(im, keys, descriptors);
}

static std::string BRIEF_PATTERN_FILE;


// ================= Utility 实现 =================
class Utility {
public:
    template <typename T>
    static T normalizeAngle(const T& angle_degrees) {
      if (angle_degrees > T(180.0)) return angle_degrees - T(360.0);
      else if (angle_degrees < T(-180.0)) return angle_degrees + T(360.0);
      else return angle_degrees;
    };

    static Eigen::Vector3d R2ypr(const Eigen::Matrix3d &R) {
        Eigen::Vector3d n = R.col(0);
        Eigen::Vector3d o = R.col(1);
        Eigen::Vector3d a = R.col(2);
        Eigen::Vector3d ypr(3);
        double y = atan2(n(1), n(0));
        double p = atan2(-n(2), n(0) * cos(y) + n(1) * sin(y));
        double r = atan2(a(0) * sin(y) - a(1) * cos(y), -o(0) * sin(y) + o(1) * cos(y));
        ypr(0) = y; ypr(1) = p; ypr(2) = r;
        return ypr / M_PI * 180.0;
    }
};

// ================= 辅助函数 =================
template <typename Derived>
static void reduceVector(vector<Derived> &v, vector<uchar> status) {
    int j = 0;
    for (int i = 0; i < int(v.size()); i++)
        if (status[i])
            v[j++] = v[i];
    v.resize(j);
}

// ================= KeyFrame 实现 =================

KeyFrame::KeyFrame(double _time_stamp, int _index, Vector3d &_vio_T_w_i, Matrix3d &_vio_R_w_i, cv::Mat &_image,
                   vector<cv::Point3f> &_point_3d, vector<cv::Point2f> &_point_2d_uv,
                   double fx, double fy, double cx, double cy,
                   double k1, double k2, double p1, double p2)
{
    time_stamp = _time_stamp;
    index = _index;
    vio_T_w_i = _vio_T_w_i;
    vio_R_w_i = _vio_R_w_i;
    origin_vio_T = _vio_T_w_i;
    origin_vio_R = _vio_R_w_i;
    image = _image.clone();
    cv::resize(image, thumbnail, cv::Size(80, 60));

    point_3d = _point_3d;
    point_2d_uv = _point_2d_uv; // now in pixel coordinates

    kf_fx = fx; kf_fy = fy; kf_cx = cx; kf_cy = cy;
    kf_k1 = k1; kf_k2 = k2; kf_p1 = p1; kf_p2 = p2;

    has_loop = false;
    loop_index = -1;
    loop_quality = Eigen::Vector4d::Zero();
    brief_raw_match_count = 0;
    brief_ratio_pass_count = 0;
    brief_final_count = 0;

    computeBRIEFPoint();
}

void KeyFrame::computeBRIEFPoint() {
    if (image.empty()) return;
    const int fast_th = 20;
    cv::FAST(image, keypoints, fast_th, true);

    // BRIEF extraction (still used for DBoW2 retrieval)
    static BriefExtractor extractor(BRIEF_PATTERN_FILE);
    extractor(image, keypoints, brief_descriptors);

    // Extract BRIEF descriptors for window keypoints (MSCKF tracked features)
    window_keypoints.clear();
    for(auto &pt : point_2d_uv) {
        cv::KeyPoint key;
        key.pt = pt;
        window_keypoints.push_back(key);
    }
    extractor(image, window_keypoints, window_brief_descriptors);

    // ORB extraction for rotation-invariant geometric matching.
    // MUST use detectAndCompute (not compute): ORB needs to compute keypoint
    // orientation (gray centroid) before extracting steered BRIEF descriptors.
    // Calling compute() on FAST keypoints (size=1, angle=-1) skips orientation
    // computation, producing non-rotation-invariant or all-zero descriptors.
    static cv::Ptr<cv::ORB> orb = cv::ORB::create(500);
    orb->detectAndCompute(image, cv::noArray(), orb_keypoints, orb_descriptors);

    // Normalize ORB keypoints to bearing vectors
    orb_keypoints_norm.clear();
    for (auto &kp : orb_keypoints) {
        cv::KeyPoint kp_n = kp;
        kp_n.pt.x = (kp.pt.x - kf_cx) / kf_fx;
        kp_n.pt.y = (kp.pt.y - kf_cy) / kf_fy;
        orb_keypoints_norm.push_back(kp_n);
    }

    // ORB for window keypoints (MSCKF tracked features).
    // Set size=31 and angle=-1 so ORB can compute orientation for each patch.
    {
        vector<cv::KeyPoint> win_kps_orb;
        win_kps_orb.reserve(window_keypoints.size());
        for (auto &kp : window_keypoints) {
            cv::KeyPoint k = kp;
            k.size = 31.0f;
            k.angle = -1.0f;
            win_kps_orb.push_back(k);
        }
        orb->compute(image, win_kps_orb, window_orb_descriptors);
        // If ORB filtered some points (near border), pad with zeros to keep 1-1 with window_keypoints
        if ((int)win_kps_orb.size() < (int)window_keypoints.size()) {
            // map by position
            cv::Mat aligned = cv::Mat::zeros((int)window_keypoints.size(), 32, CV_8U);
            int desc_row = 0;
            for (int k = 0; k < (int)window_keypoints.size() && desc_row < (int)win_kps_orb.size(); k++) {
                if (std::abs(win_kps_orb[desc_row].pt.x - window_keypoints[k].pt.x) < 0.5f &&
                    std::abs(win_kps_orb[desc_row].pt.y - window_keypoints[k].pt.y) < 0.5f) {
                    window_orb_descriptors.row(desc_row).copyTo(aligned.row(k));
                    desc_row++;
                }
            }
            window_orb_descriptors = aligned;
        }
    }

    // Normalize FAST keypoints to bearing vectors using camera model undistortion.
    // FAST keypoints are detected on the raw (possibly distorted) image, so a
    // simple linear pinhole normalization introduces error proportional to the
    // radial-tangential distortion. cv::undistortPoints corrects this.
    keypoints_norm.clear();
    {
        cv::Mat K = (cv::Mat_<double>(3,3) << kf_fx, 0, kf_cx, 0, kf_fy, kf_cy, 0, 0, 1);
        cv::Mat D = (cv::Mat_<double>(1,4) << kf_k1, kf_k2, kf_p1, kf_p2);
        vector<cv::Point2f> kp_pixels, kp_undist;
        kp_pixels.reserve(keypoints.size());
        for (auto &kp : keypoints) kp_pixels.push_back(kp.pt);
        if (!kp_pixels.empty())
            cv::undistortPoints(kp_pixels, kp_undist, K, D);
        for (int i = 0; i < (int)keypoints.size(); i++) {
            cv::KeyPoint kp_n = keypoints[i];
            kp_n.pt = kp_undist[i];  // undistorted normalized coords
            keypoints_norm.push_back(kp_n);
        }
    }

    // Normalize window keypoints (MSCKF tracked features).
    // point_2d_uv stores undistorted pixel coordinates (MSCKF already undistorts during
    // tracking), so linear normalization recovers the correct undistorted bearing vector.
    point_2d_norm.clear();
    for (auto &pt : point_2d_uv) {
        cv::Point2f pt_n;
        pt_n.x = (pt.x - kf_cx) / kf_fx;
        pt_n.y = (pt.y - kf_cy) / kf_fy;
        point_2d_norm.push_back(pt_n);
    }
}

// 核心验证函数：寻找连接（VINS-Fusion 移植版）
// Path A: 反转PnP方向 — 用 old_kf 的 3D 点 + 当前帧 2D 观测估计当前帧位姿
// 原因：current KF 的 3D 点带有 VIO 累计漂移，old_kf 创建时局部精度高。
// 改为让 old_kf 搜索 this 的描述子，matched_3d 来自 old_kf->point_3d，
// matched_2d_cur_norm 作为 PnP 的 2D 输入。
bool KeyFrame::findConnection(KeyFrame* old_kf) {
    static const int MIN_LOOP_NUM = 8;
    static const int MIN_PNP_INLIERS = 8;
    static const double MIN_PNP_INLIER_RATIO = 0.20;
    static const double MAX_MEDIAN_REPROJ_PX = 6.0;

    vector<cv::Point2f> matched_2d_cur, matched_2d_old;
    vector<cv::Point2f> matched_2d_cur_norm, matched_2d_old_norm;
    vector<cv::Point3f> matched_3d;
    vector<uchar> status;
    loop_quality = Eigen::Vector4d::Zero();
    loop_reject_stage = -1;

    // [Path A] Use old_kf as 3D source: base arrays from old_kf
    matched_3d = old_kf->point_3d;
    matched_2d_old = old_kf->point_2d_uv;
    matched_2d_old_norm = old_kf->point_2d_norm;

    // Step 1: BRIEF descriptor matching — old_kf searches this KF's descriptors
    // old_kf->window_brief_descriptors correspond to old_kf->point_2d_uv / point_3d
    // status[i]=1 means old_kf's i-th window point matched some keypoint in this KF
    old_kf->searchByBRIEFDes(matched_2d_cur, matched_2d_cur_norm, status,
                              brief_descriptors, keypoints, keypoints_norm);
    // Copy brief match stats to this KF so processThread logging works correctly
    brief_raw_match_count = old_kf->brief_raw_match_count;
    brief_ratio_pass_count = old_kf->brief_ratio_pass_count;
    brief_final_count = old_kf->brief_final_count;
    reduceVector(matched_2d_old, status);
    reduceVector(matched_2d_old_norm, status);
    reduceVector(matched_3d, status);
    reduceVector(matched_2d_cur, status);
    reduceVector(matched_2d_cur_norm, status);

    if ((int)matched_2d_cur.size() <= MIN_LOOP_NUM) {
        loop_reject_stage = 1;
        return false;
    }

    // Step 2: FM pre-filter (geometric consistency)
    const int before_fm = (int)matched_2d_cur.size();
    status.clear();
    FundmantalMatrixRANSAC(matched_2d_cur_norm, matched_2d_old_norm, status);
    reduceVector(matched_2d_cur, status);
    reduceVector(matched_2d_old, status);
    reduceVector(matched_2d_cur_norm, status);
    reduceVector(matched_2d_old_norm, status);
    reduceVector(matched_3d, status);
    double fm_inlier_ratio = before_fm > 0 ?
        static_cast<double>(matched_2d_cur.size()) / static_cast<double>(before_fm) : 0.0;

    if ((int)matched_2d_cur.size() <= MIN_LOOP_NUM) {
        loop_reject_stage = 2;
        return false;
    }

    // Step 3: PnP RANSAC + quality gates
    // [Path A] PnP input: old_kf 3D points + this KF 2D observations → estimates this KF pose
    Eigen::Vector3d PnP_T_cur;
    Eigen::Matrix3d PnP_R_cur;
    Eigen::Vector3d relative_t;
    Quaterniond relative_q;
    double relative_yaw;
    double pnp_inlier_ratio = 0.0;
    double median_reproj_px = 1e9;

    if ((int)matched_2d_cur.size() > MIN_LOOP_NUM)
    {
        const int before_pnp = (int)matched_2d_cur.size();
        status.clear();
        // [Path A] PnP: old_kf's 3D points, this KF's 2D norm observations → current pose
        PnPRANSAC(matched_2d_cur_norm, matched_3d, status, PnP_T_cur, PnP_R_cur);
        reduceVector(matched_2d_cur, status);
        reduceVector(matched_2d_old, status);
        reduceVector(matched_2d_cur_norm, status);
        reduceVector(matched_2d_old_norm, status);
        reduceVector(matched_3d, status);

        pnp_inlier_ratio = before_pnp > 0 ?
            static_cast<double>(matched_2d_cur.size()) / static_cast<double>(before_pnp) : 0.0;

        if (!matched_3d.empty()) {
            std::vector<double> reproj_err_px;
            reproj_err_px.reserve(matched_3d.size());
            const double focal_avg = 0.5 * (kf_fx + kf_fy);
            for (size_t i = 0; i < matched_3d.size(); i++) {
                const Vector3d Xw(matched_3d[i].x, matched_3d[i].y, matched_3d[i].z);
                // [Path A] Reproject into this KF (current frame)
                Vector3d Xc = PnP_R_cur.transpose() * (Xw - PnP_T_cur);
                if (Xc.z() <= 1e-6) continue;
                cv::Point2f pred_norm(static_cast<float>(Xc.x() / Xc.z()),
                                      static_cast<float>(Xc.y() / Xc.z()));
                cv::Point2f obs_norm = matched_2d_cur_norm[i];
                double err_norm = cv::norm(pred_norm - obs_norm);
                reproj_err_px.push_back(err_norm * focal_avg);
            }
            if (!reproj_err_px.empty()) {
                std::nth_element(reproj_err_px.begin(),
                                 reproj_err_px.begin() + reproj_err_px.size() / 2,
                                 reproj_err_px.end());
                median_reproj_px = reproj_err_px[reproj_err_px.size() / 2];
            }
        }
    }

    if ((int)matched_2d_cur.size() > MIN_LOOP_NUM)
    {
        if ((int)matched_2d_cur.size() < MIN_PNP_INLIERS) {
            loop_reject_stage = 3;
            return false;
        }
        if (pnp_inlier_ratio < MIN_PNP_INLIER_RATIO) {
            loop_reject_stage = 4;
            return false;
        }
        if (median_reproj_px > MAX_MEDIAN_REPROJ_PX) {
            loop_reject_stage = 5;
            return false;
        }

        // [Path A] relative_t: R_old^T * (PnP_T_cur - old_vio_T)
        // PGO cost: R_old^T * (p_cur - p_old) = relative_t  (old=j, cur=i in AddResidualBlock)
        const Matrix3d R_old = old_kf->origin_vio_R;
        relative_t = R_old.transpose() * (PnP_T_cur - old_kf->origin_vio_T);
        // [Path A] relative_q: rotation from old to current frame
        relative_q = Quaterniond(R_old.transpose() * PnP_R_cur);
        relative_yaw = Utility::normalizeAngle(Utility::R2ypr(PnP_R_cur).x() - Utility::R2ypr(R_old).x());

        // Soft quality score: avoid brittle hard-threshold behavior.
        // quality = fm_ratio * pnp_ratio * exp(-median_reproj_px/5).
        const double quality_score = fm_inlier_ratio * pnp_inlier_ratio * std::exp(-median_reproj_px / 5.0);

        // Keep permissive yaw gate for V101, but block implausible z jumps.
        if (quality_score >= 0.10 && abs(relative_yaw) < 70.0 && relative_t.norm() < 20.0 && std::abs(relative_t.z()) < 4.0)
        {
            has_loop = true;
            loop_reject_stage = 0;
            loop_index = old_kf->index;
            loop_info << relative_t.x(), relative_t.y(), relative_t.z(),
                         relative_q.w(), relative_q.x(), relative_q.y(), relative_q.z(),
                         relative_yaw;
            loop_quality << fm_inlier_ratio, pnp_inlier_ratio, median_reproj_px,
                            static_cast<double>(matched_2d_cur.size());
            return true;
        }
        loop_reject_stage = 6;
    }

    if (loop_reject_stage < 0) loop_reject_stage = 3;
    return false;
}

void KeyFrame::FundmantalMatrixRANSAC(const std::vector<cv::Point2f> &matched_2d_cur_norm,
                                      const std::vector<cv::Point2f> &matched_2d_old_norm,
                                      vector<uchar> &status)
{
    int n = (int)matched_2d_cur_norm.size();
    for (int i = 0; i < n; i++)
        status.push_back(0);
    if (n >= 8)
    {
        vector<cv::Point2f> tmp_cur(n), tmp_old(n);
        for (int i = 0; i < n; i++)
        {
            double tmp_x, tmp_y;
            tmp_x = kf_fx * matched_2d_cur_norm[i].x + kf_cx;
            tmp_y = kf_fy * matched_2d_cur_norm[i].y + kf_cy;
            tmp_cur[i] = cv::Point2f(tmp_x, tmp_y);

            tmp_x = kf_fx * matched_2d_old_norm[i].x + kf_cx;
            tmp_y = kf_fy * matched_2d_old_norm[i].y + kf_cy;
            tmp_old[i] = cv::Point2f(tmp_x, tmp_y);
        }
        cv::findFundamentalMat(tmp_cur, tmp_old, cv::FM_RANSAC, 3.0, 0.99, status);
    }
}

void KeyFrame::PnPRANSAC(const vector<cv::Point2f> &matched_2d_old_norm,
                         const std::vector<cv::Point3f> &matched_3d,
                         std::vector<uchar> &status,
                         Eigen::Vector3d &PnP_T_old, Eigen::Matrix3d &PnP_R_old)
{
    static bool rng_seeded = false;
    if (!rng_seeded) {
        cv::setRNGSeed(12345); // Reduce run-to-run variance of RANSAC sampling.
        rng_seeded = true;
    }

    cv::Mat r, rvec, t, D, tmp_r;
    cv::Mat K = (cv::Mat_<double>(3, 3) << 1.0, 0, 0, 0, 1.0, 0, 0, 0, 1.0);

    // Do NOT use extrinsic guess for loop closure PnP:
    // In loop closure, the initial guess (current frame's pose) is far from the
    // true solution (old frame's pose), causing iterative PnP to diverge.
    // Let RANSAC+EPNP solve from scratch instead.
    cv::Mat inliers;
    cv::solvePnPRansac(matched_3d, matched_2d_old_norm, K, D, rvec, t, false,
                       100, 20.0 / 460.0, 0.99, inliers);

    for (int i = 0; i < (int)matched_2d_old_norm.size(); i++)
        status.push_back(0);

    for( int i = 0; i < inliers.rows; i++) {
        int n = inliers.at<int>(i);
        status[n] = 1;
    }

    cv::Rodrigues(rvec, r);
    Matrix3d R_pnp;
    cv::cv2eigen(r, R_pnp);
    Vector3d T_pnp;
    cv::cv2eigen(t, T_pnp);

    PnP_R_old = R_pnp.transpose();
    PnP_T_old = PnP_R_old * (-T_pnp);
}

void KeyFrame::searchByBRIEFDes(std::vector<cv::Point2f> &matched_2d_old,
                                std::vector<cv::Point2f> &matched_2d_old_norm,
                                std::vector<uchar> &status,
                                const std::vector<BRIEF::bitset> &descriptors_old,
                                const std::vector<cv::KeyPoint> &keypoints_old,
                                const std::vector<cv::KeyPoint> &keypoints_old_norm)
{
    brief_raw_match_count = 0;
    brief_ratio_pass_count = 0;
    brief_final_count = 0;

    const int n = (int)window_brief_descriptors.size();
    matched_2d_old.assign(n, cv::Point2f(0.f, 0.f));
    matched_2d_old_norm.assign(n, cv::Point2f(0.f, 0.f));
    status.assign(n, 0);
    if (n == 0 || descriptors_old.empty()) return;

    struct BriefBest {
        int best_index;
        int best_dist;
        int second_best_dist;
    };
    std::vector<BriefBest> best_list(n, {-1, 256, 256});

    for (int i = 0; i < n; i++) {
        int best_dist = 256;
        int second_best_dist = 256;
        int best_index = -1;
        for (int j = 0; j < (int)descriptors_old.size(); j++) {
            int dis = HammingDis(window_brief_descriptors[i], descriptors_old[j]);
            if (dis < best_dist) {
                second_best_dist = best_dist;
                best_dist = dis;
                best_index = j;
            } else if (dis < second_best_dist) {
                second_best_dist = dis;
            }
        }
        best_list[i] = {best_index, best_dist, second_best_dist};
    }

    // Single-pass matching: absolute threshold 80 + relaxed ratio 0.95 + unique assignment.
    // ratio=0.95 still filters extreme ambiguities (best/second nearly equal) while
    // passing the majority of good matches that ratio=0.80 was incorrectly rejecting.
    // Upstream FM + PnP stages handle any residual bad matches.
    std::vector<char> old_used(descriptors_old.size(), 0);
    for (int i = 0; i < n; i++) {
        const auto &b = best_list[i];
        bool pass_abs = (b.best_index != -1 && b.best_dist < 80);
        bool pass_ratio = (b.best_index != -1 && b.best_dist < 0.95 * b.second_best_dist);
        bool pass_unique = (b.best_index != -1 && !old_used[b.best_index]);

        if (pass_abs) brief_raw_match_count++;
        if (pass_abs && pass_ratio) brief_ratio_pass_count++;

        if (pass_abs && pass_ratio && pass_unique) {
            old_used[b.best_index] = 1;
            status[i] = 1;
            matched_2d_old[i] = keypoints_old[b.best_index].pt;
            matched_2d_old_norm[i] = keypoints_old_norm[b.best_index].pt;
            brief_final_count++;
        }
    }
}

bool KeyFrame::searchInAera(const BRIEF::bitset window_descriptor,
                            const std::vector<BRIEF::bitset> &descriptors_old,
                            const std::vector<cv::KeyPoint> &keypoints_old,
                            const std::vector<cv::KeyPoint> &keypoints_old_norm,
                            cv::Point2f &best_match,
                            cv::Point2f &best_match_norm)
{
    int bestDist = 128;
    int bestIndex = -1;
    for(int i = 0; i < (int)descriptors_old.size(); i++) {
        int dis = HammingDis(window_descriptor, descriptors_old[i]);
        if(dis < bestDist) {
            bestDist = dis;
            bestIndex = i;
        }
    }
    if (bestIndex != -1 && bestDist < 80) {
      best_match = keypoints_old[bestIndex].pt;
      best_match_norm = keypoints_old_norm[bestIndex].pt;
      return true;
    }
    else
      return false;
}

int KeyFrame::HammingDis(const BRIEF::bitset &a, const BRIEF::bitset &b) {
    BRIEF::bitset xor_of_bitset = a ^ b;
    int dis = xor_of_bitset.count();
    return dis;
}

void KeyFrame::searchByORBDes(std::vector<cv::Point2f> &matched_2d_old,
                               std::vector<cv::Point2f> &matched_2d_old_norm,
                               std::vector<uchar> &status,
                               const cv::Mat &descriptors_old,
                               const std::vector<cv::KeyPoint> &keypoints_old,
                               const std::vector<cv::KeyPoint> &keypoints_old_norm)
{
    if (window_orb_descriptors.empty() || descriptors_old.empty()) {
        // Fallback: mark all unmatched
        for (int i = 0; i < (int)window_keypoints.size(); i++) {
            status.push_back(0);
            matched_2d_old.push_back(cv::Point2f(0.f, 0.f));
            matched_2d_old_norm.push_back(cv::Point2f(0.f, 0.f));
        }
        return;
    }

    // BFMatcher with cross-check for robust matching
    cv::BFMatcher matcher(cv::NORM_HAMMING, true);
    std::vector<cv::DMatch> matches;
    matcher.match(window_orb_descriptors, descriptors_old, matches);
    // Build lookup: query index -> best match
    std::map<int, cv::DMatch> best_matches;
    for (auto &m : matches) {
        best_matches[m.queryIdx] = m;
    }

    int n = (int)window_keypoints.size();
    for (int i = 0; i < n; i++) {
        auto it = best_matches.find(i);
        if (it != best_matches.end() && it->second.distance < 96) {
            int old_idx = it->second.trainIdx;
            matched_2d_old.push_back(keypoints_old[old_idx].pt);
            matched_2d_old_norm.push_back(keypoints_old_norm[old_idx].pt);
            status.push_back(1);
        } else {
            matched_2d_old.push_back(cv::Point2f(0.f, 0.f));
            matched_2d_old_norm.push_back(cv::Point2f(0.f, 0.f));
            status.push_back(0);
        }
    }
}

Eigen::Vector3d KeyFrame::getLoopRelativeT() {
    return Eigen::Vector3d(loop_info(0), loop_info(1), loop_info(2));
}
Eigen::Quaterniond KeyFrame::getLoopRelativeQ() {
    return Eigen::Quaterniond(loop_info(3), loop_info(4), loop_info(5), loop_info(6));
}
double KeyFrame::getLoopRelativeYaw() {
    return loop_info(7);
}

// ================= LoopClosure 实现 =================

LoopClosure::LoopClosure(const std::string &voc_path, const std::string &pattern_path) {
    std::cout << "[LoopClosure] Initializing..." << std::endl;
    BRIEF_PATTERN_FILE = pattern_path;
    loadVocabulary(voc_path);
    global_index = 0;
    
    is_running = true;
    loop_thread = std::thread(&LoopClosure::processThread, this);
    pgo_thread = std::thread(&LoopClosure::optimizeThread, this);
}

LoopClosure::~LoopClosure() {
    is_running = false;
    cond.notify_all();
    cond_optimize.notify_all();
    if (loop_thread.joinable()) loop_thread.join();
    if (pgo_thread.joinable()) pgo_thread.join();

    // Clean up all keyframes
    for (auto* kf : keyframelist)
        delete kf;
    keyframelist.clear();

    // Clean up any remaining items in process buffer
    while (!process_buf.empty()) {
        delete process_buf.front();
        process_buf.pop();
    }

    if (voc) delete voc;
}

bool LoopClosure::loadVocabulary(const std::string &voc_path) {
    voc = new BriefVocabulary();
    std::cout << "[LoopClosure] Loading vocabulary..." << std::endl;
    try {
        voc->loadBin(voc_path);
    } catch (const std::exception &e) {
        std::cerr << "[LoopClosure] Failed to load vocabulary!" << std::endl;
        return false;
    }
    std::cout << "[LoopClosure] Vocabulary loaded! Size: " << voc->size() << std::endl;
    db.setVocabulary(*voc, false, 0);
    return true;
}

KeyFrame* LoopClosure::getKeyFrame(int index) {
    std::lock_guard<std::mutex> lock(m_keyframelist);
    auto it = keyframelist.begin();
    for (; it != keyframelist.end(); it++) {
        if((*it)->index == index) break;
    }
    if (it != keyframelist.end()) return *it;
    else return NULL;
}

void LoopClosure::addKeyFrame(double time, const Vector3d &p, const Matrix3d &r, cv::Mat &image,
                              vector<cv::Point3f> &point_3d, vector<cv::Point2f> &point_2d_uv) {
    std::lock_guard<std::mutex> lock(m_buf);
    process_buf.push(new KeyFrameData(time, p, r, image, point_3d, point_2d_uv));
    cond.notify_one();
}

void LoopClosure::processThread() {
    // Pre-PGO consistency gate state (single-threaded in processThread).
    bool has_pending_loop = false;
    int pending_kf_index = -1;
    int pending_old_index = -1;
    Eigen::Vector3d pending_rel_t = Eigen::Vector3d::Zero();
    double pending_rel_yaw = 0.0;
    Eigen::Matrix<double, 8, 1> pending_loop_info = Eigen::Matrix<double, 8, 1>::Zero();
    Eigen::Vector4d pending_loop_quality = Eigen::Vector4d::Zero();
    double pending_confirm_score = 0.0;

    // === Loop Direction Consistency Check ===
    // Track the rel_yaw of the first accepted loop to reject sign-flipped false loops.
    // In repetitive industrial environments (e.g., MH04), false loops can have nearly
    // identical appearance but opposite geometry. If first accepted loop has rel_yaw ≈ -10°,
    // reject new loops with rel_yaw ≈ +10° (direction reversal >20°).
    bool has_first_accepted_loop = false;
    double first_accepted_loop_yaw = 0.0;
    const double REL_YAW_DIRECTION_THRESHOLD_DEG = 15.0;  // Path B: 20°→15°, tighter direction gate

    // Consistency gate thresholds.
    const int CONSISTENCY_MAX_KF_GAP = 20;
    const int CONSISTENCY_OLD_ID_WINDOW = 12;
    const double CONSISTENCY_YAW_DIFF_DEG = 8.0;
    const double CONSISTENCY_T_DIFF_M = 0.40;
    const double CONSISTENCY_ACCEPT_SCORE = 2.5;  // Requires ~3 consistent loops (each ~1.0 evidence)
    const double CONSISTENCY_REJECT_DECAY = 0.6;

    auto log_loop_edge = [](double ts, int cur_id, int old_id,
                            const Eigen::Matrix<double, 8, 1> &info,
                            const Eigen::Vector4d &quality) {
        static std::ofstream loop_log("./output/loop_log.csv");
        static bool lheader = false;
        if (!lheader) {
            system("mkdir -p ./output");
            loop_log << "timestamp_s,current_kf_id,matched_kf_id,relative_tx,relative_ty,relative_tz,relative_yaw_deg,fm_inlier_ratio,pnp_inlier_ratio,median_reproj_px,pnp_inlier_count" << std::endl;
            lheader = true;
        }
        loop_log << std::fixed << std::setprecision(9)
                 << ts << ","
                 << cur_id << "," << old_id << ","
                 << info(0) << "," << info(1) << "," << info(2) << ","
                 << info(7) << ","
                 << quality(0) << "," << quality(1) << ","
                 << quality(2) << "," << quality(3) << std::endl;
        loop_log.flush();
    };

    auto evidence_score = [](const Eigen::Vector4d &q) {
        // q = [fm_inlier_ratio, pnp_inlier_ratio, median_reproj_px, pnp_inlier_count]
        double s = 1.0;
        s += 0.8 * std::max(0.0, q(0) - 0.60);
        s += 0.8 * std::max(0.0, q(1) - 0.70);
        s -= 0.10 * std::max(0.0, q(2) - 4.0);
        if (s < 0.5) s = 0.5;
        if (s > 1.5) s = 1.5;
        return s;
    };

    while (is_running) {
        KeyFrameData* data = nullptr;
        {
            std::unique_lock<std::mutex> lock(m_buf);
            while (process_buf.empty() && is_running) {
                cond.wait(lock);
            }
            if (!is_running) break;
            data = process_buf.front();
            process_buf.pop();
        }
        
        if (data) {
            std::cout << "[LoopClosure] processThread: creating KF #" << global_index
                      << " t=" << std::fixed << std::setprecision(3) << data->time
                      << " 3d=" << data->point_3d.size()
                      << " 2d=" << data->point_2d_uv.size()
                      << " img=" << data->image.cols << "x" << data->image.rows << std::endl;
            KeyFrame* kf = new KeyFrame(data->time, global_index++, data->p, data->r, data->image,
                                        data->point_3d, data->point_2d_uv,
                                        cam0_fx, cam0_fy, cam0_cx, cam0_cy,
                                        cam0_k1, cam0_k2, cam0_p1, cam0_p2);
            
            {
                std::lock_guard<std::mutex> lock(m_keyframelist);
                keyframelist.push_back(kf);
            }
            
            std::cout << "[LoopClosure] KF#" << kf->index
                      << " FAST_kps=" << kf->keypoints.size()
                      << " brief_desc=" << kf->brief_descriptors.size()
                      << " win_desc=" << kf->window_brief_descriptors.size()
                      << " kps_norm=" << kf->keypoints_norm.size()
                      << std::endl;

            // Always add to database; only query for loop candidates after enough KFs
            std::vector<int> candidates = detectLoopCandidates(kf, kf->index);

            // Expire stale pending loop candidate.
            if (has_pending_loop && (kf->index - pending_kf_index > CONSISTENCY_MAX_KF_GAP)) {
                has_pending_loop = false;
                pending_confirm_score = 0.0;
            }

            // Try each candidate until one passes geometric verification
            bool loop_found = false;
            int accepted_match_id = -1;
            int consistency_hold_count = 0;
            int consistency_reject_count = 0;
            int consistency_accept_count = 0;
            int attempts = 0;
            int stage_count[7] = {0, 0, 0, 0, 0, 0, 0};
            int brief_raw_sum = 0;
            int brief_ratio_sum = 0;
            int brief_final_sum = 0;
            for (int cand_idx : candidates) {
                KeyFrame* old_kf = getKeyFrame(cand_idx);
                if (!old_kf) continue;
                attempts++;

                std::cout << "[LoopClosure] KF#" << kf->index
                          << " trying findConnection with KF#" << cand_idx << std::endl;
                bool connected = kf->findConnection(old_kf);
                std::cout << "[LoopClosure] KF#" << kf->index
                          << " findConnection=" << (connected ? "SUCCESS" : "FAILED") << std::endl;

                brief_raw_sum += kf->brief_raw_match_count;
                brief_ratio_sum += kf->brief_ratio_pass_count;
                brief_final_sum += kf->brief_final_count;

                if (kf->loop_reject_stage >= 0 && kf->loop_reject_stage <= 6)
                    stage_count[kf->loop_reject_stage]++;

                if (connected) {
                     const Eigen::Vector3d rel_t = kf->getLoopRelativeT();
                     const double rel_yaw = kf->getLoopRelativeYaw();

                     // === Direction consistency check: reject sign-flipped false loops ===
                     // If a first accepted loop has been established, reject new loops whose
                     // rel_yaw contradicts the established direction by > threshold.
                     bool direction_consistent = true;
                     if (has_first_accepted_loop) {
                         double yaw_direction_diff = std::abs(rel_yaw - first_accepted_loop_yaw);
                         // Handle yaw wrapping: if difference is > 180°, measure the shorter arc
                         if (yaw_direction_diff > 180.0)
                             yaw_direction_diff = 360.0 - yaw_direction_diff;
                         if (yaw_direction_diff > REL_YAW_DIRECTION_THRESHOLD_DEG) {
                             direction_consistent = false;
                             ROS_DEBUG("[LoopClosure] Reject KF#%d→#%d: direction reversal %.1f° > %.1f°",
                                      kf->index, cand_idx, yaw_direction_diff, REL_YAW_DIRECTION_THRESHOLD_DEG);
                         }
                     }

                     bool pass_consistency = false;
                     const double cur_evidence = evidence_score(kf->loop_quality);
                     if (!has_pending_loop && direction_consistent) {
                         // First hit: hold it and wait for temporal confirmation.
                         has_pending_loop = true;
                         pending_kf_index = kf->index;
                         pending_old_index = cand_idx;
                         pending_rel_t = rel_t;
                         pending_rel_yaw = rel_yaw;
                         pending_loop_info = kf->loop_info;
                         pending_loop_quality = kf->loop_quality;
                         pending_confirm_score = cur_evidence;
                         consistency_hold_count++;
                     } else {
                         const bool close_in_time = (kf->index - pending_kf_index <= CONSISTENCY_MAX_KF_GAP);
                         const bool close_in_old_id = (std::abs(cand_idx - pending_old_index) <= CONSISTENCY_OLD_ID_WINDOW);
                         const bool close_in_yaw = (std::abs(rel_yaw - pending_rel_yaw) <= CONSISTENCY_YAW_DIFF_DEG);
                         const bool close_in_t = ((rel_t - pending_rel_t).norm() <= CONSISTENCY_T_DIFF_M);

                         if (close_in_time && close_in_old_id && close_in_yaw && close_in_t && direction_consistent) {
                             pending_confirm_score += cur_evidence;
                             if (pending_confirm_score >= CONSISTENCY_ACCEPT_SCORE) {
                                 pass_consistency = true;
                                 has_pending_loop = false;
                                 // Record the first accepted loop's direction as baseline
                                 if (!has_first_accepted_loop) {
                                     has_first_accepted_loop = true;
                                     first_accepted_loop_yaw = pending_rel_yaw;
                                     ROS_INFO("[LoopClosure] Baseline loop direction set: yaw = %.1f°",
                                             first_accepted_loop_yaw);
                                 }
                                 consistency_accept_count++;
                             } else {
                                 // Keep integrating evidence with latest compatible hypothesis.
                                 has_pending_loop = true;
                                 pending_kf_index = kf->index;
                                 pending_old_index = cand_idx;
                                 pending_rel_t = rel_t;
                                 pending_rel_yaw = rel_yaw;
                                 pending_loop_info = kf->loop_info;
                                 pending_loop_quality = kf->loop_quality;
                                 consistency_hold_count++;
                             }
                         } else {
                             // Replace pending with latest hypothesis.
                             // Score resets to 0: the new hypothesis must build its own
                             // evidence from scratch. Inheriting the old score would let
                             // two internally-consistent bad loops (that disagree with the
                             // established history) satisfy the gate with only one extra step.
                             has_pending_loop = true;
                             pending_kf_index = kf->index;
                             pending_old_index = cand_idx;
                             pending_rel_t = rel_t;
                             pending_rel_yaw = rel_yaw;
                             pending_loop_info = kf->loop_info;
                             pending_loop_quality = kf->loop_quality;
                             pending_confirm_score = 0.0;
                             consistency_reject_count++;
                         }
                     }

                     if (!pass_consistency) {
                         // Prevent unconfirmed edges from leaking into later PGO runs.
                         kf->has_loop = false;
                         kf->loop_index = -1;
                         kf->loop_info.setZero();
                         kf->loop_quality.setZero();
                         break;
                     }

                     std::cout << "\033[1;32m[LoopClosure] LOOP CONFIRMED! Frame " << kf->index
                              << " -> " << cand_idx
                              << " rel_t=[" << kf->loop_info(0) << "," << kf->loop_info(1) << "," << kf->loop_info(2) << "]"
                              << " rel_yaw=" << kf->loop_info(7) << "deg"
                              << "\033[0m" << std::endl;

                     // On confirmation, release both pending edge and current edge.
                     KeyFrame* pending_kf = getKeyFrame(pending_kf_index);
                     if (pending_kf && pending_kf->index != kf->index) {
                         pending_kf->has_loop = true;
                         pending_kf->loop_index = pending_old_index;
                         pending_kf->loop_info = pending_loop_info;
                         pending_kf->loop_quality = pending_loop_quality;
                         log_loop_edge(pending_kf->time_stamp, pending_kf->index,
                                       pending_old_index, pending_loop_info, pending_loop_quality);
                     }

                     pending_confirm_score = 0.0;

                     log_loop_edge(kf->time_stamp, kf->index, old_kf->index,
                                   kf->loop_info, kf->loop_quality);

                     loop_found = true;
                     accepted_match_id = cand_idx;
                     if (enable_pgo) {
                         {
                             std::lock_guard<std::mutex> lock(m_optimize_buf);
                             if (pending_kf_index >= 0 && pending_kf_index != kf->index)
                                 optimize_buf.push(pending_kf_index);
                             optimize_buf.push(kf->index);
                         }
                         cond_optimize.notify_one();
                     }
                     break;  // Accept first valid loop for this keyframe
                }
            }

            {
                static std::ofstream stage_log("./output/loop_stage_stats.csv");
                static bool sheader = false;
                if (!sheader) {
                    system("mkdir -p ./output");
                    stage_log << "timestamp_s,current_kf_id,ret_size,candidate_count,score0,adaptive_score,attempts,brief_raw_match_count,brief_ratio_pass_count,brief_final_count,loop_found,accepted_match_id,stage0_success,stage1_brief_few,stage2_fm_few,stage3_pnp_count,stage4_pnp_ratio,stage5_reproj,stage6_physical,consistency_hold,consistency_reject,consistency_accept" << std::endl;
                    sheader = true;
                }
                stage_log << std::fixed << std::setprecision(9)
                          << kf->time_stamp << ","
                          << kf->index << ","
                          << last_ret_size_ << ","
                          << last_candidate_count_ << ","
                          << last_score0_ << ","
                          << last_adaptive_score_ << ","
                          << attempts << ","
                          << brief_raw_sum << ","
                          << brief_ratio_sum << ","
                          << brief_final_sum << ","
                          << (loop_found ? 1 : 0) << ","
                          << accepted_match_id << ","
                          << stage_count[0] << ","
                          << stage_count[1] << ","
                          << stage_count[2] << ","
                          << stage_count[3] << ","
                          << stage_count[4] << ","
                          << stage_count[5] << ","
                          << stage_count[6] << ","
                          << consistency_hold_count << ","
                          << consistency_reject_count << ","
                          << consistency_accept_count << std::endl;
                stage_log.flush();
            }
            delete data;
        }
    }
}

void LoopClosure::optimizeThread() {
    while (is_running) {
        int trigger_index = -1;
        {
            std::unique_lock<std::mutex> lock(m_optimize_buf);
            while (optimize_buf.empty() && is_running) {
                cond_optimize.wait(lock);
            }
            if (!is_running) break;

            // Coalesce queued triggers and optimize once on the latest state.
            while (!optimize_buf.empty()) {
                trigger_index = optimize_buf.front();
                optimize_buf.pop();
            }
        }

        if (trigger_index >= 0 && enable_pgo) {
            optimizePoseGraph();
        }
    }
}

bool LoopClosure::getDriftCorrection(Eigen::Vector3d &drift_p, double &drift_yaw) {
    std::lock_guard<std::mutex> lock(m_drift);
    if (!has_drift_correction_) return false;
    drift_p = drift_p_;
    drift_yaw = drift_yaw_;
    has_drift_correction_ = false;  // consume: only trigger smooth ramp once per PGO result
    return true;
}

// [B2-2] 4-DoF Pose Graph Optimization cost functor
// Full 4-DoF cost function.
// yaw_weight: scales the yaw residual relative to translation residuals.
// Set yaw_weight=0.1 for loop edges (VINS-style: yaw is noisy, t is main signal).
// Set yaw_weight=1.0 for sequential edges (VIO yaw is trustworthy).
struct PoseGraph4DoFCost {
    Vector3d relative_t_obs;
    double relative_yaw_obs;
    Matrix3d R_xy_i; // Ry(pitch_i) * Rx(roll_i), constant
    double yaw_weight_;

    PoseGraph4DoFCost(const Vector3d &rel_t, double rel_yaw,
                      double roll_i, double pitch_i, double yaw_weight = 1.0)
        : relative_t_obs(rel_t), relative_yaw_obs(rel_yaw), yaw_weight_(yaw_weight) {
        R_xy_i = (AngleAxisd(pitch_i, Vector3d::UnitY()) *
                  AngleAxisd(roll_i, Vector3d::UnitX())).toRotationMatrix();
    }

    bool operator()(const double* const param_i,
                    const double* const param_j,
                    double* residuals) const {
        // param = [px, py, pz, yaw]
        Vector3d p_i(param_i[0], param_i[1], param_i[2]);
        double yaw_i = param_i[3];
        Vector3d p_j(param_j[0], param_j[1], param_j[2]);
        double yaw_j = param_j[3];

        double dyaw = yaw_j - yaw_i - relative_yaw_obs;
        while (dyaw > M_PI) dyaw -= 2.0 * M_PI;
        while (dyaw < -M_PI) dyaw += 2.0 * M_PI;

        double cy = cos(yaw_i), sy = sin(yaw_i);
        Matrix3d Rz_i;
        Rz_i << cy, -sy, 0,
                sy,  cy, 0,
                0,   0,  1;
        Vector3d dp = R_xy_i.transpose() * Rz_i.transpose() * (p_j - p_i) - relative_t_obs;
        residuals[0] = dp(0);
        residuals[1] = dp(1);
        residuals[2] = dp(2);
        residuals[3] = dyaw * yaw_weight_;
        return true;
    }
};

void LoopClosure::optimizePoseGraph() {
    // 1. Copy all keyframe states under lock
    // IMPORTANT: use origin_vio_T/R for building sequential edges,
    // so that repeated PGO calls don't pollute the optimization basis.
    struct KFState {
        double timestamp;
        Vector3d origin_position;  // original VIO position (immutable)
        Matrix3d origin_rotation;  // original VIO rotation (immutable)
        double yaw, pitch, roll;   // Euler from origin rotation
        int index;
        bool has_loop;
        int loop_index;
        Eigen::Matrix<double, 8, 1> loop_info;
        Eigen::Vector4d loop_quality;
    };

    std::vector<KFState> kf_states;
    {
        std::lock_guard<std::mutex> lock(m_keyframelist);
        for (auto* kf : keyframelist) {
            KFState s;
            s.timestamp = kf->time_stamp;
            s.origin_position = kf->origin_vio_T;
            s.origin_rotation = kf->origin_vio_R;
            // ZYX Euler: R = Rz(yaw) * Ry(pitch) * Rx(roll)
            s.yaw = atan2(s.origin_rotation(1, 0), s.origin_rotation(0, 0));
            s.pitch = asin(-s.origin_rotation(2, 0));
            s.roll = atan2(s.origin_rotation(2, 1), s.origin_rotation(2, 2));
            s.index = kf->index;
            s.has_loop = kf->has_loop;
            s.loop_index = kf->loop_index;
            s.loop_info = kf->loop_info;
            s.loop_quality = kf->loop_quality;
            kf_states.push_back(s);
        }
    }

    int N = (int)kf_states.size();
    if (N < 2) return;

    // Build index map: kf global_index -> array position
    std::map<int, int> index_to_pos;
    for (int i = 0; i < N; i++) {
        index_to_pos[kf_states[i].index] = i;
    }

    // 2. Initialize optimization variables: [px, py, pz, yaw] per keyframe
    //    Start from the original VIO values (not previously optimized values).
    std::vector<std::array<double, 4>> opt_params(N);
    for (int i = 0; i < N; i++) {
        opt_params[i][0] = kf_states[i].origin_position.x();
        opt_params[i][1] = kf_states[i].origin_position.y();
        opt_params[i][2] = kf_states[i].origin_position.z();
        opt_params[i][3] = kf_states[i].yaw;
    }

    // 3. Build Ceres problem
    ceres::Problem problem;

    // Sequential edges: connect each keyframe to its next 1~4 neighbors
    // (VINS-style sparse connectivity for stronger constraints).
    // Use original VIO poses so repeated PGO doesn't pollute the basis.
    for (int i = 0; i < N - 1; i++) {
        for (int gap = 1; gap <= 4 && i + gap < N; gap++) {
            int j = i + gap;
            Matrix3d Ri = kf_states[i].origin_rotation;
            Vector3d rel_t_obs = Ri.transpose() *
                (kf_states[j].origin_position - kf_states[i].origin_position);
            double rel_yaw_obs = kf_states[j].yaw - kf_states[i].yaw;
            while (rel_yaw_obs > M_PI) rel_yaw_obs -= 2.0 * M_PI;
            while (rel_yaw_obs < -M_PI) rel_yaw_obs += 2.0 * M_PI;

            ceres::CostFunction* cost = new ceres::NumericDiffCostFunction<
                PoseGraph4DoFCost, ceres::CENTRAL, 4, 4, 4>(
                new PoseGraph4DoFCost(rel_t_obs, rel_yaw_obs,
                                      kf_states[i].roll, kf_states[i].pitch, 1.0));
            problem.AddResidualBlock(cost, new ceres::HuberLoss(0.1),
                opt_params[i].data(), opt_params[j].data());
        }
    }

    // Loop closure edges
    int num_loop_edges = 0;
    for (int i = 0; i < N; i++) {
        if (!kf_states[i].has_loop) continue;
        auto it = index_to_pos.find(kf_states[i].loop_index);
        if (it == index_to_pos.end()) continue;
        int j = it->second; // position of matched (older) keyframe

        Vector3d loop_rel_t(kf_states[i].loop_info(0),
                            kf_states[i].loop_info(1),
                            kf_states[i].loop_info(2));
        double loop_rel_yaw = kf_states[i].loop_info(7) * M_PI / 180.0;

        // Full 4-DoF loop edge with yaw_weight=0.1 (VINS-style).
        // Translation residuals are the primary signal; yaw is down-weighted
        // because BRIEF rel_yaw is noisy at large rotation angles.
        ceres::CostFunction* cost = new ceres::NumericDiffCostFunction<
            PoseGraph4DoFCost, ceres::CENTRAL, 4, 4, 4>(
            new PoseGraph4DoFCost(loop_rel_t, loop_rel_yaw,
                                  kf_states[j].roll, kf_states[j].pitch, 0.1));
        // HuberLoss(0.3): loop edges with rel_t > 0.3m are downweighted.
        // Tighter than 1.0 to reduce influence of false loops that slip through
        // the consistency gate. Good loops (rel_t ~ 0.1-0.3m) are near the boundary.
        ceres::LossFunction* huber = new ceres::HuberLoss(0.3);
        problem.AddResidualBlock(cost, huber,
            opt_params[j].data(), opt_params[i].data());
        num_loop_edges++;
    }

    if (num_loop_edges == 0) return;

    // Fix first keyframe
    problem.SetParameterBlockConstant(opt_params[0].data());

    // 4. Solve
    ceres::Solver::Options options;
    options.linear_solver_type = ceres::SPARSE_NORMAL_CHOLESKY;
    options.max_num_iterations = 50;
    options.function_tolerance = 1e-6;
    options.minimizer_progress_to_stdout = false;
    ceres::Solver::Summary summary;
    ceres::Solve(options, &problem, &summary);

    std::cout << "[PGO] " << summary.BriefReport() << std::endl;

    // Sanity checks for optimization acceptance.
    double cost_per_loop = summary.final_cost / std::max(num_loop_edges, 1);
    static double last_accepted_cost_per_loop = -1.0;
    const bool high_cost = (cost_per_loop > 1.5);
    const bool cost_jump = (last_accepted_cost_per_loop > 0.0 &&
                            cost_per_loop > 1.35 * last_accepted_cost_per_loop &&
                            cost_per_loop > 1.0);
    if (high_cost || cost_jump) {
        std::cout << "\033[1;31m[PGO] REJECTED: cost_per_loop=" << cost_per_loop
                  << ", last=" << last_accepted_cost_per_loop
                  << " (high_cost=" << high_cost << ", cost_jump=" << cost_jump
                  << "), likely bad loop closure\033[0m" << std::endl;
        return;
    }
    last_accepted_cost_per_loop = cost_per_loop;

    // 5. Compute drift as a rigid transform (VINS-style):

    //    yaw_drift = optimized_yaw - vio_yaw (at the last keyframe)
    //    r_drift   = Rz(yaw_drift)
    //    t_drift   = optimized_T - r_drift * vio_T
    //
    //    Application: T_corrected = r_drift * T_vio + t_drift
    //                 R_corrected = r_drift * R_vio
    int last = N - 1;
    double drift_yaw = opt_params[last][3] - kf_states[last].yaw;
    while (drift_yaw > M_PI) drift_yaw -= 2.0 * M_PI;
    while (drift_yaw < -M_PI) drift_yaw += 2.0 * M_PI;

    Matrix3d r_drift;
    double cy = cos(drift_yaw), sy = sin(drift_yaw);
    r_drift << cy, -sy, 0,
               sy,  cy, 0,
               0,   0,  1;

    Vector3d optimized_T_last(opt_params[last][0], opt_params[last][1], opt_params[last][2]);
    Vector3d t_drift = optimized_T_last - r_drift * kf_states[last].origin_position;

    {
        std::lock_guard<std::mutex> lock(m_drift);
        drift_p_ = t_drift;
        drift_yaw_ = drift_yaw;
        has_drift_correction_ = true;
    }

    // 6. Update keyframe poses:
    //    - For frames within optimization range: use optimized values directly
    //    - For frames after optimization range: propagate drift
    //    - NEVER overwrite origin_vio_T / origin_vio_R
    {
        std::lock_guard<std::mutex> lock(m_keyframelist);
        int idx = 0;
        for (auto* kf : keyframelist) {
            if (idx < N) {
                // Within optimization range: use optimized result
                double opt_yaw = opt_params[idx][3];
                Matrix3d Rz_opt;
                Rz_opt << cos(opt_yaw), -sin(opt_yaw), 0,
                          sin(opt_yaw),  cos(opt_yaw), 0,
                          0,             0,             1;
                Matrix3d R_xy = (AngleAxisd(kf_states[idx].pitch, Vector3d::UnitY()) *
                                 AngleAxisd(kf_states[idx].roll, Vector3d::UnitX())).toRotationMatrix();
                kf->vio_T_w_i = Vector3d(opt_params[idx][0], opt_params[idx][1], opt_params[idx][2]);
                kf->vio_R_w_i = Rz_opt * R_xy;
            } else {
                // After optimization range: propagate drift from original VIO
                kf->vio_T_w_i = r_drift * kf->origin_vio_T + t_drift;
                kf->vio_R_w_i = r_drift * kf->origin_vio_R;
            }
            idx++;
        }
    }

    {
        static std::ofstream pgo_log("./output/pgo_log.csv");
        static bool header = false;
        if (!header) {
            system("mkdir -p ./output");
            pgo_log << "timestamp_s,drift_t_x,drift_t_y,drift_t_z,drift_yaw_deg,num_keyframes,num_loop_edges,ceres_iterations,final_cost" << std::endl;
            header = true;
        }
        pgo_log << std::fixed << std::setprecision(9)
                << kf_states.back().timestamp << ","
                << t_drift.x() << "," << t_drift.y() << "," << t_drift.z() << ","
                << drift_yaw * 180.0 / M_PI << ","
                << N << "," << num_loop_edges << ","
                << summary.iterations.size() << "," << summary.final_cost << std::endl;
        pgo_log.flush();

        std::cout << std::fixed << std::setprecision(4)
                  << "[PGO] drift t=[" << t_drift.x() << "," << t_drift.y() << "," << t_drift.z()
                  << "] yaw=" << drift_yaw * 180.0 / M_PI << "deg"
                  << " kfs=" << N << " loops=" << num_loop_edges << std::endl;
    }
}

std::vector<int> LoopClosure::detectLoopCandidates(KeyFrame* keyframe, int frame_index) {
    std::vector<int> candidates;
    last_ret_size_ = 0;
    last_candidate_count_ = 0;
    last_score0_ = 0.0;
    last_adaptive_score_ = 0.0;

    // Not enough keyframes yet — add to db and return
    // With KF_DECIMATION=3, 50 KFs ≈ 150 original frames ≈ 7.5s
    if (frame_index < 50) {
        db.add(keyframe->brief_descriptors);
        return candidates;
    }

    // VINS-style retrieval with adaptive score gate: query first, then add current frame.
    QueryResults ret;
    db.query(keyframe->brief_descriptors, ret, 20, frame_index - 50);
    db.add(keyframe->brief_descriptors);

    last_ret_size_ = (int)ret.size();

    if (ret.empty()) return candidates;

    const double min_score = 0.015;
    const double adaptive_score = std::max(min_score, 0.25 * ret[0].Score);
    last_score0_ = ret[0].Score;
    last_adaptive_score_ = adaptive_score;
    int fallback_best = -1;
    double fallback_best_score = -1.0;

    // Collect candidate loops from 2nd-best onward.
    for (size_t i = 1; i < ret.size(); i++) {
        const auto &r = ret[i];
        int id = r.Id;
        if (frame_index - id < 50) continue;
        if (r.Score > adaptive_score) {
            candidates.push_back(id);
        }
        if (r.Score > fallback_best_score) {
            fallback_best_score = r.Score;
            fallback_best = id;
        }
    }

    // Fallback: ensure at least one candidate goes to geometric verification.
    if (candidates.empty() && fallback_best != -1) {
        candidates.push_back(fallback_best);
    }

    // ret is sorted by DBoW2 (highest score first), so candidates preserves that order.
    // Limit to top 3 candidates to avoid excessive geometric verification.
    if (candidates.size() > 3)
        candidates.resize(3);

    last_candidate_count_ = (int)candidates.size();

    // Diagnostic log
    std::cout << "[detectLoop] KF#" << frame_index
              << " db=" << db.size()
              << " score0=" << std::fixed << std::setprecision(4)
              << (ret.empty() ? 0.0 : ret[0].Score)
              << " adaptive=" << adaptive_score
              << " candidates=" << candidates.size();
    if (!candidates.empty())
        std::cout << " best_id=" << candidates[0];
    std::cout << std::endl;

    return candidates;
}

} // namespace msckf_vio