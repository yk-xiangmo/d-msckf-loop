#ifndef MSCKF_VIO_SLAM_FEATURE_H
#define MSCKF_VIO_SLAM_FEATURE_H

#include <Eigen/Dense>
#include "imu_state.h"

namespace msckf_vio {

/*
 * @brief SlamFeature represents a long-tracked feature whose
 *    inverse depth is augmented into the EKF state vector for
 *    per-frame direct EKF updates.
 */
struct SlamFeature {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  // Feature ID (matches the id in map_server)
  FeatureIDType id;

  // Anchor frame info (locked at augmentation time)
  StateIDType anchor_id;        // cam_state id of the anchor frame
  Eigen::Vector3d anchor_ray;   // normalized direction [u_a, v_a, 1]^T

  // State
  double inv_depth;             // inverse depth rho = 1/Z_anchor
  int state_index;              // row/col index of rho in covariance matrix

  SlamFeature()
    : id(0), anchor_id(0),
      anchor_ray(Eigen::Vector3d::Zero()),
      inv_depth(0.0), state_index(-1) {}
};

} // namespace msckf_vio

#endif // MSCKF_VIO_SLAM_FEATURE_H
