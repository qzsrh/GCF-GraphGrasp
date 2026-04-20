# # # DINOv3 模型使用示例
# # # 本脚本展示了如何使用 Hugging Face transformers 库加载和使用 DINOv3 模型进行图像特征提取

# import torch
# from transformers import AutoImageProcessor, AutoModel
# from transformers.image_utils import load_image
# from tqdm import tqdm
# from PIL import Image
# import numpy as np
# import os
# import matplotlib.pyplot as plt


# imagespath  = "/home/zhangsai/Downloads/EconomicGrasp/dataset/6dofdata"
# sceneIds = list(range(190))

# # 加载测试图像
# # 使用 COCO 数据集中的一张示例图片
# import matplotlib.pyplot as plt
# import numpy as np
# from PIL import Image

# # 设置中文字体（如果需要显示中文标签）
# # plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
# # plt.rcParams['axes.unicode_minus'] = False

# for x in range(1):
#     for img_num in range(256):
#         url = f"{imagespath}/scenes/scene_{sceneIds[x]:04d}/realsense/rgb/{img_num:04d}.png"
#         featurepath = f"{imagespath}/img_feature/scene_{sceneIds[x]:04d}/realsense/{img_num:04d}.npy"
        
#         # 检查文件是否存在
#         if not os.path.exists(url):
#             print(f"图像不存在: {url}")
#             continue
            
#         try:
#             # 1. 加载图像
#             image = Image.open(url).convert("RGB")
            
#             # 2. 检查特征文件
#             feature = None
#             if os.path.exists(featurepath):
#                 feature = np.load(featurepath)
            
#             # 3. 创建图形
#             fig, axes = plt.subplots(1, 3 if feature is not None else 1, figsize=(15, 5))
#             if feature is None:
#                 axes = [axes]  # 确保axes是列表
            
#             # 4. 显示原始图像
#             axes[0].imshow(image)
#             axes[0].set_title(f"原始图像\n{image.size[0]}×{image.size[1]}", fontsize=12)
#             axes[0].axis('off')
            
#             # 5. 如果有特征图，显示它
#             if feature is not None:
#                 # 显示特征图
#                 im1 = axes[1].imshow(feature, cmap='viridis')  # 也可以使用 'hot', 'plasma', 'jet'
#                 axes[1].set_title(f"特征图\n{feature.shape}", fontsize=12)
#                 axes[1].axis('off')
#                 plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
                
#                 # 显示热图叠加
#                 axes[2].imshow(image)
#                 im2 = axes[2].imshow(feature, cmap='hot', alpha=0.6)  # 半透明叠加
#                 axes[2].set_title("特征热图叠加", fontsize=12)
#                 axes[2].axis('off')
#                 plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)
            
#             # 6. 添加整体标题
#             plt.suptitle(f"Scene {sceneIds[x]:04d} - Image {img_num:04d}", fontsize=14, y=1.05)
#             plt.tight_layout()
#             plt.show()
            
#             # 关闭图形释放内存
#             plt.close(fig)
            
#             print(f"已显示: Scene {sceneIds[x]:04d}, Image {img_num:04d}")
            
#         except Exception as e:
#             print(f"处理 {url} 时出错: {e}")
#             continue

    
        
import numpy as np
result = "/home/zhangsai/Downloads/ECOnomicgrasp/results_patch196-1/economicgrasp/test_ep10_seen/scene_0100/realsense/0000.npy"
image_grasp = np.load(result)
print(image_grasp.shape)  # 输出形状以验证加载成功