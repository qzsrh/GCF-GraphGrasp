import os
import sys
import torch
import numpy as np
import scipy.io as scio
from PIL import Image
import pdb
import argparse


parser = argparse.ArgumentParser()
parser.add_argument('--dataset_root', default='/home/zhangsai/Downloads/EconomicGrasp/dataset/6dofdata', help='the root of the GraspNet dataset')
parser.add_argument('--camera_type', default='kinect', help='Camera split [realsense/kinect]')

cfgs = parser.parse_args()

obj_data_folders = os.path.join(cfgs.dataset_root, "grasp_label")           ## 物体级别的抓取标签
scenes_data_folders = os.path.join(cfgs.dataset_root, "scenes")           # # 场景数据
collision_data_folders = os.path.join(cfgs.dataset_root, "collision_label")     ## 碰撞检测标签


if __name__ == "__main__":
    keeping_views_numbers = 300

    save_data_folders = os.path.join(cfgs.dataset_root, f"economic_kinect_grasp_label_{keeping_views_numbers}views")
    if not os.path.exists(save_data_folders):
        os.makedirs(save_data_folders)

    # collect the labels from object-level to scene-level
    number = 0
    for label_path in os.listdir(scenes_data_folders):
        print(f"---------The {number} scenes----------")
        meta = scio.loadmat(os.path.join(scenes_data_folders, label_path, cfgs.camera_type, 'meta', '0000.mat'))   #该场景的元信息
        obj_idxs = meta['cls_indexes'].flatten().astype(np.int32)
        object_list = open(os.path.join(scenes_data_folders, label_path, 'object_id_list.txt'), "r")   #该场景的物体列表
        scene_collision = np.load(os.path.join(collision_data_folders, label_path, 'collision_labels.npz'))   #该场景的碰撞检测标签
        scene_points = []
        scene_pointid = []
        scene_scores = []
        scene_width = []
        for i, obj_idx in enumerate(obj_idxs):
            object_labels = np.load(os.path.join(obj_data_folders, f"{str(obj_idx - 1).zfill(3)}_labels.npz"))
            points = torch.from_numpy(object_labels['points'])  #1895
            pointid = torch.ones(points.shape[0]) * i
            width = torch.from_numpy(object_labels['offsets'][:, :, :, :, 2])  #1895×300×12×4个抓取位姿的宽度
            scores = torch.from_numpy(object_labels['scores'])    #1895×300×12×4个抓取位姿的分数
            collision = torch.from_numpy(scene_collision[f'arr_{i}']) #1895×300×12×4个抓取位姿的碰撞
            scores[collision] = 0  #保留不碰撞的抓取位姿分数
            scores[scores < 0] = 0  #负分数的抓取位姿变为0分
            scene_points.append(points)
            scene_pointid.append(pointid)
            scene_scores.append(scores)
            scene_width.append(width)
        scene_points = torch.cat(scene_points, dim=0)
        scene_pointid = torch.cat(scene_pointid, dim=0)
        scene_scores = torch.cat(scene_scores, dim=0)
        scene_width = torch.cat(scene_width, dim=0)         #场景中所有物体的抓取点的宽度标签

        # filtering labels in bad points
        threshold = 0.4
        Ns, V, A, D = scene_scores.size()
        grasp_num = V * A * D
        grasp_mask = (scene_scores <= threshold) & (scene_scores > 0)
        grasp_mask = grasp_mask.float()
        grasp_mask = grasp_mask.view(Ns, -1)
        graspness = torch.sum(grasp_mask, dim=-1).float() / grasp_num  # [objects points, 1]   #对于每个点，计算有效抓取占总抓取数的比例
        filter_mask = (graspness > 0)    #只保留至少有一个有效抓取位姿的点
        ori_number = scene_points.shape[0]   #原抓取点个数
        scene_points = scene_points[filter_mask]  #过滤一个有效抓取位姿也没有的点
        scene_pointid = scene_pointid[filter_mask]
        scene_scores = scene_scores[filter_mask]
        scene_width = scene_width[filter_mask]
        result_number = scene_points.shape[0]
        print(result_number, ori_number)
    #过滤一个有效抓取位姿也没有的点, 进行视角筛选
        # compute view graspness
        view_u_threshold = 0.6
        grasp_view_valid_mask = (scene_scores <= view_u_threshold) & (scene_scores > 0)
        grasp_view_valid = grasp_view_valid_mask.float()
        grasp_view_graspness = torch.sum(torch.sum(grasp_view_valid, dim=-1), dim=-1) / 48  # (Ns, V)   #每个视角有12个角度×4个深度，对于每个点和每个视角，计算有效抓取比例
        view_graspness_min, _ = torch.min(grasp_view_graspness, dim=-1)  # (Ns)
        view_graspness_max, _ = torch.max(grasp_view_graspness, dim=-1)
        view_graspness_max = view_graspness_max.unsqueeze(-1).expand(-1, 300)  # (Ns, V)
        view_graspness_min = view_graspness_min.unsqueeze(-1).expand(-1,
                                                                     300)  # same shape as batch_grasp_view_graspness
        grasp_view_graspness = (grasp_view_graspness - view_graspness_min) / (
                view_graspness_max - view_graspness_min + 1e-5)  # (Ns, V)             #将每个点的视角抓取概率归一化到[0, 1]范围

        # nomalize the score
        label_mask = (scene_scores > 0) & (scene_width <= 0.1)       #原始分数：越小越好（摩擦系数需求小）
        scene_scores[~label_mask] = 0
        po_mask = scene_scores > 0                 #转换后：越大越好（便于后续处理）
        scene_scores[po_mask] = 1.1 - scene_scores[po_mask]

        # only keeping the views
        grasp_score_label = scene_scores
        grasp_width_label = scene_width
        grasp_score_label_max_depth, grasp_score_label_max_depth_idx = grasp_score_label.max(-1)  #在每个点的每个视角、每个角度上，选择4个深度中分数最高的
        grasp_width_label = grasp_width_label.gather(-1, grasp_score_label_max_depth_idx.unsqueeze(-1)).squeeze(-1)
        grasp_score_label_max_angle, grasp_score_label_max_angle_idx = grasp_score_label_max_depth.max(-1)   #在每个点的每个视角上，选择12个角度中分数最高的
        scene_depth = grasp_score_label_max_depth_idx.gather(-1, grasp_score_label_max_angle_idx.unsqueeze(-1)).squeeze(
            -1)
        scene_rotations = grasp_score_label_max_angle_idx
        scene_scores = grasp_score_label_max_angle
        scene_width = grasp_width_label.gather(-1, grasp_score_label_max_angle_idx.unsqueeze(-1)).squeeze(-1)
        #根据最佳角度的索引，获取对应的深度和宽度
        # further view filtering
        values, index = torch.topk(grasp_view_graspness, k=keeping_views_numbers)
        #300个视角中，选择抓取概率最高的300个视角
        scene_rotations = torch.gather(scene_rotations, 1, index)
        scene_depth = torch.gather(scene_depth, 1, index)
        scene_scores = torch.gather(scene_scores, 1, index)
        scene_width = torch.gather(scene_width, 1, index)
        scene_top_view_index = index

        # save the results
        scene_points = scene_points.numpy()
        grasp_rotations = scene_rotations.numpy().astype(np.uint8)
        grasp_depth = scene_depth.numpy().astype(np.uint8)
        grasp_scores = (scene_scores.numpy() * 10).astype(np.uint8)
        grasp_widths = (scene_width.numpy() * 1000).astype(np.uint8)
        scene_pointid = scene_pointid.numpy().astype(np.uint8)
        grasp_view_graspness = grasp_view_graspness.numpy()    #所有点300个视角的可抓取性
        grasp_top_view_index = scene_top_view_index.numpy().astype(np.uint16)   #所有点的300个视角排序
        #抓取压缩到300个，大大减少存储空间
        np.savez(os.path.join(save_data_folders, f"{label_path}_labels.npz"),
                 points=scene_points,
                 rotations=grasp_rotations,
                 depth=grasp_depth,
                 scores=grasp_scores,
                 widths=grasp_widths,
                 pointid=scene_pointid,
                 vgraspness=grasp_view_graspness,
                 topview=grasp_top_view_index)

        number = number + 1

    print(f"---------Finishing----------")

