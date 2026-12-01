/*
 * Copyright (C) 2021 by Autonomous Driving Group, Shanghai AI Laboratory
 * Limited. All rights reserved.
 * Yan Guohang <yanguohang@pjlab.org.cn>
 */

#include "calibration.hpp"

#include <pcl/common/transforms.h>
#include <pcl/conversions.h>
#include <pcl/features/normal_3d.h>
#include <pcl/filters/conditional_removal.h>
#include <pcl/filters/extract_indices.h>
#include <pcl/filters/passthrough.h>
#include <pcl/kdtree/kdtree_flann.h>
#include <pcl/point_types.h>
#include <pcl/registration/gicp.h>
#include <pcl/registration/icp.h>
#include <pcl/registration/icp_nl.h>
#include <pcl/registration/ndt.h>
#include <pcl/sample_consensus/method_types.h>
#include <pcl/sample_consensus/model_types.h>
#include <pcl/segmentation/sac_segmentation.h>

Calibrator::Calibrator() { registrator_.reset(new ICPRegistrator); }

void Calibrator::LoadCalibrationData(
    const std::map<int32_t, pcl::PointCloud<pcl::PointXYZI>> lidar_points,
    const std::map<int32_t, InitialExtrinsic> extrinsics) {
  pcs_ = lidar_points;
  for (auto src : extrinsics) {
    int32_t device_id = src.first;
    InitialExtrinsic extrinsic = src.second;
    Eigen::Matrix3d rotation;
    Eigen::AngleAxisd Rx(
        Eigen::AngleAxisd(extrinsic.euler_angles[0], Eigen::Vector3d::UnitX()));
    Eigen::AngleAxisd Ry(
        Eigen::AngleAxisd(extrinsic.euler_angles[1], Eigen::Vector3d::UnitY()));
    Eigen::AngleAxisd Rz(
        Eigen::AngleAxisd(extrinsic.euler_angles[2], Eigen::Vector3d::UnitZ()));
    rotation = Rz * Ry * Rx;
    Eigen::Matrix3d rot = rotation;
    Eigen::Matrix4d init_ext = Eigen::Matrix4d::Identity();
    init_ext.block<3, 1>(0, 3) = extrinsic.t_matrix;
    init_ext.block<3, 3>(0, 0) = rot;
    init_extrinsics_.insert(std::make_pair(device_id, init_ext));
  }
}

void Calibrator::Calibrate() {
  int32_t master_id = 0;
  auto master_iter = pcs_.find(master_id);
  if (master_iter == pcs_.end()) {
    LOGE("cannot find master lidar, device_id 0\n");
    return;
  }
  pcl::PointCloud<pcl::PointXYZI>::Ptr master_pc_ptr =
      master_iter->second.makeShared();
  registrator_->SetTargetCloud(master_pc_ptr, master_pc_ptr, master_pc_ptr);

  for (auto iter = pcs_.begin(); iter != pcs_.end(); iter++) {
    int32_t slave_id = iter->first;
    if (slave_id == master_id)
      continue;
    if (init_extrinsics_.find(slave_id) == init_extrinsics_.end()) {
      LOGE("cannot find the init extrinsic, id: %d\n", slave_id);
      return;
    }
    Eigen::Matrix4d init_ext = init_extrinsics_[slave_id];
    pcl::PointCloud<pcl::PointXYZI>::Ptr slave_pc_ptr =
        iter->second.makeShared();
    registrator_->SetSourceCloud(slave_pc_ptr, slave_pc_ptr, slave_pc_ptr);
    LOGI("slave %d: no ground align, ICP from user initial\n", slave_id);
    Eigen::Matrix4d final_opt_result;
    registrator_->RegistrationByICP2(init_ext, final_opt_result);
    refined_extrinsics_.insert(std::make_pair(slave_id, final_opt_result));
  }
}

bool Calibrator::GroundPlaneExtraction(
    const pcl::PointCloud<pcl::PointXYZI>::Ptr &in_cloud,
    pcl::PointCloud<pcl::PointXYZI>::Ptr g_cloud,
    pcl::PointCloud<pcl::PointXYZI>::Ptr ng_cloud, PlaneParam &plane) {
  pcl::ModelCoefficients::Ptr coefficients(new pcl::ModelCoefficients);
  pcl::PointIndices::Ptr inliers(new pcl::PointIndices);
  pcl::SACSegmentation<pcl::PointXYZI> seg;
  seg.setOptimizeCoefficients(true);
  seg.setModelType(pcl::SACMODEL_PLANE);
  seg.setMethodType(pcl::SAC_RANSAC);
  seg.setDistanceThreshold(0.2);
  seg.setInputCloud(in_cloud);
  seg.segment(*inliers, *coefficients);
  if (inliers->indices.size() == 0) {
    PCL_ERROR("Could not estimate a planar model for the given dataset.");
    return false;
  }
  pcl::ExtractIndices<pcl::PointXYZI> extract;
  extract.setInputCloud(in_cloud);
  extract.setIndices(inliers);
  extract.filter(*g_cloud);
  extract.setNegative(true);
  extract.filter(*ng_cloud);
  plane.normal(0) = coefficients->values[0];
  plane.normal(1) = coefficients->values[1];
  plane.normal(2) = coefficients->values[2];
  plane.intercept = coefficients->values[3];
  return true;
}

std::map<int32_t, Eigen::Matrix4d> Calibrator::GetFinalTransformation() {
  return refined_extrinsics_;
}