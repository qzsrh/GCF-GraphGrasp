import os
import sys
import numpy as np
import scipy.io as scio
from PIL import Image
import pdb
import cv2
import torch
import collections.abc as container_abcs
from torch.utils.data import Dataset
from tqdm import tqdm

from utils.arguments import cfgs
from utils.data_utils import CameraInfo, transform_point_cloud, create_point_cloud_from_depth_image, \
    get_workspace_mask, remove_invisible_grasp_points

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)


class GraspNetDataset(Dataset):
    def __init__(self, root, camera='kinect', split='train', num_points=20000,
                 voxel_size=0.005, remove_outlier=False, remove_invisible=True,
                 augment=False, load_label=True):
        self.root = root
        self.split = split
        self.voxel_size = voxel_size
        self.num_points = num_points
        self.remove_outlier = remove_outlier
        self.remove_invisible = remove_invisible
        self.camera = camera
        self.augment = augment
        self.load_label = load_label
        self.collision_labels = {}

        if split == 'train':
            self.sceneIds = list(range(100))             #训练集的100个场景
        elif split == 'test':
            self.sceneIds = list(range(100, 190))
        elif split == 'test_seen':
            self.sceneIds = list(range(100, 130))
        elif split == 'test_similar':
            self.sceneIds = list(range(130, 160))
        elif split == 'test_novel':
            self.sceneIds = list(range(160, 190))

        self.sceneIds = ['scene_{}'.format(str(x).zfill(4)) for x in self.sceneIds]
        print(self.sceneIds)

        self.colorpath = []
        self.depthpath = []
        self.labelpath = []
        self.metapath = []
        self.scenename = []
        self.frameid = []
        self.graspnesspath = []
        self.rgbfeaturepath = []
        self.grasp_labels = {}

        for x in tqdm(self.sceneIds, desc='Loading the scene data and its labels...'):
            for img_num in range(256):
                self.colorpath.append(os.path.join(root, 'scenes', x, camera, 'rgb', str(img_num).zfill(4) + '.png'))
                self.depthpath.append(os.path.join(root, 'scenes', x, camera, 'depth', str(img_num).zfill(4) + '.png'))
                self.rgbfeaturepath.append(os.path.join(root, 'patch_feature', x, camera, str(img_num).zfill(4) + '.npy'))
            
                self.labelpath.append(os.path.join(root, 'ins_sam', x, camera, str(img_num).zfill(4) + '.png'))

                self.metapath.append(os.path.join(root, 'scenes', x, camera, 'meta', str(img_num).zfill(4) + '.mat'))
                
                
                self.graspnesspath.append(os.path.join(root, 'graspness', x, camera, str(img_num).zfill(4) + '.npy'))
                self.scenename.append(x.strip())  # strip is for removing the space at the beginning and the end
                self.frameid.append(img_num)

            if self.load_label:
                self.grasp_labels[x.strip()] = os.path.join(self.root, 'economic_grasp_label_300views', x + '_labels.npz')
            ###加载每个场景的每个视角的rgb，深度，实例分割，可抓取性，场景以及视角的，每个场景的标签路径
    def scene_list(self):
        return self.scenename

    def __len__(self):
        return len(self.depthpath)

    def augment_data(self, point_clouds, object_poses_list):
        # Flipping along the YZ plane
        if np.random.random() > 0.5:
            flip_mat = np.array([[-1, 0, 0],
                                 [0, 1, 0],
                                 [0, 0, 1]])
            point_clouds = transform_point_cloud(point_clouds, flip_mat, '3x3')
            for i in range(len(object_poses_list)):
                object_poses_list[i] = np.dot(flip_mat, object_poses_list[i]).astype(np.float32)

        return point_clouds, object_poses_list

    def __getitem__(self, index):
        if self.load_label:
            return self.get_data_label(index)
        else:
            return self.get_data(index)

    def get_data(self, index, return_raw_cloud=False):
        color = np.array(Image.open(self.colorpath[index]), dtype=np.float32) / 255.0
        depth = np.array(Image.open(self.depthpath[index]))
        seg = np.array(Image.open(self.labelpath[index]))
        rgb_feature = np.load(self.rgbfeaturepath[index]) 
        rgb_heatmap = cv2.resize(rgb_feature,(1280, 720), interpolation=cv2.INTER_LINEAR)

        # camera in
        meta = scio.loadmat(self.metapath[index])
        scene = self.scenename[index]
        try:
            intrinsic = meta['intrinsic_matrix']
            factor_depth = meta['factor_depth']
        except Exception as e:
            print(repr(e))
            print(scene)
        camera = CameraInfo(1280.0, 720.0, intrinsic[0][0], intrinsic[1][1], intrinsic[0][2], intrinsic[1][2],
                            factor_depth)

        # generate cloud
        cloud = create_point_cloud_from_depth_image(depth, camera, organized=True)
        rgb_3d_feature_points = cloud  # 直接用深度图计算的3D坐标 (720,1280,3)
        rgb_3d_feature_values = rgb_heatmap[:, :, np.newaxis]  # 特征值增加一维 (720,1280,1)
        rgb_3d_feature_combined = np.concatenate([rgb_3d_feature_points, rgb_3d_feature_values], axis=-1)

        # get valid points
        depth_mask = (depth > 0)
        seg_mask = (seg > 0)
        if self.remove_outlier:  # they are not the outliers, just the points far away from the objects
            camera_poses = np.load(os.path.join(self.root, 'scenes', scene, self.camera, 'camera_poses.npy'))
            align_mat = np.load(os.path.join(self.root, 'scenes', scene, self.camera, 'cam0_wrt_table.npy'))
            trans = np.dot(align_mat, camera_poses[self.frameid[index]])
            workspace_mask = get_workspace_mask(cloud, seg, trans=trans, organized=True, outlier=0.02)
            mask = (depth_mask & workspace_mask)
        else:
            mask = depth_mask
        cloud_masked = cloud[mask]
        color_masked = color[mask]
        seg_masked = seg[mask]

        rgb_3d_feature_masked = rgb_3d_feature_combined[mask]
        valid_depth = depth[mask]
        depth_ref = np.mean(valid_depth)
        sigma_ref = np.std(valid_depth)
        const = 1.0 / (sigma_ref * np.sqrt(2 * np.pi))
        c = const * np.exp(-0.5 * ((valid_depth - depth_ref) / sigma_ref) ** 2)

        if return_raw_cloud:
            return cloud_masked, color_masked

        # sample points
        if len(cloud_masked) >= self.num_points:
            idxs = np.random.choice(len(cloud_masked), self.num_points, replace=False)
        else:
            idxs1 = np.arange(len(cloud_masked))
            idxs2 = np.random.choice(len(cloud_masked), self.num_points - len(cloud_masked), replace=True)
            idxs = np.concatenate([idxs1, idxs2], axis=0)
        cloud_sampled = cloud_masked[idxs]
        color_sampled = color_masked[idxs]
        seg_sampled = seg_masked[idxs]

        rgb_3d_feature_sampled = rgb_3d_feature_masked[idxs]
        rgb_3d_feature = rgb_3d_feature_sampled[:, 3:]  # 采样后的特征值部分

        c = c[idxs]
        c_min = np.min(c)
        c_max = np.max(c)
        c[:] = (c - c_min) / (c_max - c_min)
        # alpha = 1.0  # 实例区域权重增强系数
        beta = 0.5   # 背景区域权重减小系数
        c_adjusted = c.copy()
        # c_adjusted[seg_mask == 1] *= alpha    # 实例区域权重增强
        c_adjusted[seg_sampled == 0] *= beta     # 背景区域权重减小
        # 重新归一化到[0, 1]
        c_adjusted = np.clip(c_adjusted, 0, 1)
        c_adjusted = (c_adjusted - c_adjusted.min()) / (c_adjusted.max() - c_adjusted.min() + 1e-8)


        ret_dict = {}
        ret_dict['point_clouds'] = cloud_sampled.astype(np.float32)
        ret_dict['cloud_colors'] = color_sampled.astype(np.float32)
        ret_dict['coordinates_for_voxel'] = cloud_sampled.astype(np.float32) / self.voxel_size
        ret_dict['seg'] = seg_sampled.astype(np.float32)
        ret_dict['rgb_features'] = rgb_3d_feature.astype(np.float32)
        ret_dict['c'] = c_adjusted.astype(np.float32)

        return ret_dict

    def get_data_label(self, index):
        color = np.array(Image.open(self.colorpath[index]), dtype=np.float32) / 255.0
        depth = np.array(Image.open(self.depthpath[index]))
        ##################sam##################
        seg0 = Image.open(self.labelpath[index])
        seg = np.array(seg0.convert('L'))    
                #新增加载patch特征
        rgb_feature = np.load(self.rgbfeaturepath[index]) 
        # 使用双线性插值
        rgb_heatmap = cv2.resize(rgb_feature,(1280, 720), interpolation=cv2.INTER_LINEAR)

        meta = scio.loadmat(self.metapath[index])
        scene = self.scenename[index]

        graspness = np.load(self.graspnesspath[index])  # already remove outliers
        try:
            obj_idxs = meta['cls_indexes'].flatten().astype(np.int32)  #0-87~1-88
            poses = meta['poses']   #物体位姿
            intrinsic = meta['intrinsic_matrix']
            factor_depth = meta['factor_depth']
        except Exception as e:
            print(repr(e))
            print(scene)
        camera = CameraInfo(1280.0, 720.0, intrinsic[0][0], intrinsic[1][1], intrinsic[0][2], intrinsic[1][2],
                            factor_depth)

        # generate cloud
        # depth is in millimeters (mm), the transformed cloud is in meters (m).
        cloud = create_point_cloud_from_depth_image(depth, camera, organized=True)          #深度图转点云图  (720,1280,3)
        rgb_3d_feature_points = cloud  # 直接用深度图计算的3D坐标 (720,1280,3)
        rgb_3d_feature_values = rgb_heatmap[:, :, np.newaxis]  # 特征值增加一维 (720,1280,1)
        rgb_3d_feature_combined = np.concatenate([rgb_3d_feature_points, rgb_3d_feature_values], axis=-1)
        # get valid points
        depth_mask = (depth > 0)
        if self.remove_outlier:  # they are not the outliers, just the points far away from the objects
            camera_poses = np.load(os.path.join(self.root, 'scenes', scene, self.camera, 'camera_poses.npy'))
            align_mat = np.load(os.path.join(self.root, 'scenes', scene, self.camera, 'cam0_wrt_table.npy'))
            trans = np.dot(align_mat, camera_poses[self.frameid[index]])
            workspace_mask = get_workspace_mask(cloud, seg, trans=trans, organized=True, outlier=0.02)
            mask = (depth_mask & workspace_mask)
        else:
            mask = depth_mask
        cloud_masked = cloud[mask]        #1280×720
        color_masked = color[mask]
        seg_masked = seg[mask]      #全部是可操作空间内的点 有0
        rgb_3d_feature_masked = rgb_3d_feature_combined[mask]
        valid_depth = depth[mask]
        depth_ref = np.mean(valid_depth)
        sigma_ref = np.std(valid_depth)
        const = 1.0 / (sigma_ref * np.sqrt(2 * np.pi))
        c = const * np.exp(-0.5 * ((valid_depth - depth_ref) / sigma_ref) ** 2)
 

        # sample points
        if len(cloud_masked) >= self.num_points:
            idxs = np.random.choice(len(cloud_masked), self.num_points, replace=False)     #点云采样20000个点
        else:
            idxs1 = np.arange(len(cloud_masked))
            idxs2 = np.random.choice(len(cloud_masked), self.num_points - len(cloud_masked), replace=True)
            idxs = np.concatenate([idxs1, idxs2], axis=0)
        cloud_sampled = cloud_masked[idxs]    #采样后的点云
        color_sampled = color_masked[idxs]
        seg_sampled = seg_masked[idxs]  #语义分割
        graspness_sampled = graspness[idxs]     #可抓取点的抓取性
        objectness_label = seg_sampled.copy()   #物体存在性标签
        segmentation_label = objectness_label.copy()    #物体分割标签
        objectness_label[objectness_label > 1] = 1         #去除背景全部物体mask
        rgb_3d_feature_sampled = rgb_3d_feature_masked[idxs]
        rgb_3d_feature = rgb_3d_feature_sampled[:, 3:]  # 采样后的特征值部分

                # seg_mask = (seg_sampled > 0).astype(np.float32)
        c = c[idxs]
        c_min = np.min(c)
        c_max = np.max(c)
        c[:] = (c - c_min) / (c_max - c_min)
       
        beta = 0.5   # 背景区域权重减小系数
        c_adjusted = c.copy()
      
        c_adjusted[seg_sampled == 0] *= beta     # 背景区域权重减小
     
        c_adjusted = np.clip(c_adjusted, 0, 1)
        c_adjusted = (c_adjusted - c_adjusted.min()) / (c_adjusted.max() - c_adjusted.min() + 1e-8)

       



        object_poses_list = []
        grasp_points_list = []
        grasp_rotations_list = []
        grasp_depth_list = []
        grasp_widths_list = []
        grasp_scores_list = []
        view_graspness_list = []
        top_view_index_list = []

        # load labels
        grasp_labels = np.load(self.grasp_labels[scene])

        points = grasp_labels['points']  #标签抓取点<20000的坐标 2346
        rotations = grasp_labels['rotations'].astype(np.int32)  #234，300 300个视角下最优抓取的旋转角度
        depth = grasp_labels['depth'].astype(np.int32)    #300个视角下最优抓取的深度
        scores = grasp_labels['scores'].astype(np.float32) / 10.   #每个点300个视角的得分
        widths = grasp_labels['widths'].astype(np.float32) / 1000.       #每个点300个视角的夹持宽度，单位m
        topview = grasp_labels['topview'].astype(np.int32)     #每个点的300个视角排序
        view_graspness = grasp_labels['vgraspness'].astype(np.float32)   #每个点300个视角可抓取性
        pointid = grasp_labels['pointid']   #物体个数对齐
        for i, obj_idx in enumerate(obj_idxs):
            object_poses_list.append(poses[:, :, i])
            grasp_points_list.append(points[pointid == i])
            grasp_rotations_list.append(rotations[pointid == i])
            grasp_depth_list.append(depth[pointid == i])
            grasp_scores_list.append(scores[pointid == i])
            grasp_widths_list.append(widths[pointid == i])
            view_graspness_list.append(view_graspness[pointid == i])
            top_view_index_list.append(topview[pointid == i])

        if self.augment:
            cloud_sampled, object_poses_list = self.augment_data(cloud_sampled, object_poses_list)

        ret_dict = {}
        ret_dict['point_clouds'] = cloud_sampled.astype(np.float32)
        ret_dict['rgb_features'] = rgb_3d_feature.astype(np.float32)
        ret_dict['c'] = c_adjusted.astype(np.float32)
        # [scene_points, 3 (coords)]
        ret_dict['cloud_colors'] = color_sampled.astype(np.float32)
        # [scene_points, 3 (rgb)]
        ret_dict['coordinates_for_voxel'] = cloud_sampled.astype(np.float32) / self.voxel_size
        # [scene_points, 3 (coords)]
        ret_dict['graspness_label'] = graspness_sampled.astype(np.float32)
        # [scene_points, 1 (graspness)]
        ret_dict['objectness_label'] = objectness_label.astype(np.int64)    #不是背景的都为1
        # [scene_points, 1 (objectness)]
        ret_dict['segmentation_label'] = segmentation_label.astype(np.int64)   #20000个点物体分割标签
        # [scene_points, 1 (objectness)]
        ret_dict['object_poses_list'] = object_poses_list
        # list has a length of objects amount, each has size [3, 4] (pose matrix)
        ret_dict['grasp_points_list'] = grasp_points_list
        # list has a length of objects amount, each has size [object_points, 3 (coordinate)]
        ret_dict['grasp_rotations_list'] = grasp_rotations_list
        # list has a length of objects amount, each has size [object_points, 60 (view)]
        ret_dict['grasp_depth_list'] = grasp_depth_list
        # list has a length of objects amount, each has size [object_points, 60 (view)]
        ret_dict['grasp_widths_list'] = grasp_widths_list
        # list has a length of objects amount, each has size [object_points, 60 (view)]
        ret_dict['grasp_scores_list'] = grasp_scores_list
        # list has a length of objects amount, each has size [object_points, 60 (view)]
        ret_dict['view_graspness_list'] = view_graspness_list
        # list has a length of objects amount, each has size [object_points, 300 (view graspness)]
        ret_dict['top_view_index_list'] = top_view_index_list    
        # list has a length of objects amount, each has size [object_points, top views index]

        return ret_dict


def collate_fn(batch):
    if type(batch[0]).__module__ == 'numpy':
        return torch.stack([torch.from_numpy(b) for b in batch], 0)
    elif isinstance(batch[0], container_abcs.Mapping):
        return {key: collate_fn([d[key] for d in batch]) for key in batch[0]}
    elif isinstance(batch[0], container_abcs.Sequence):
        return [[torch.from_numpy(sample) for sample in b] for b in batch]

    raise TypeError("batch must contain tensors, dicts or lists; found {}".format(type(batch[0])))