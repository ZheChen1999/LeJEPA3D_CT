import glob
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from monai.transforms import (
    Compose, LoadImage, EnsureChannelFirst, ScaleIntensityRange,
    RandSpatialCrop, RandRotate90, RandFlip, ToTensor, EnsureType,
    SpatialPad
)

class HealthyLungDataset(Dataset):
    def __init__(self, data_dir, crop_size=(96, 96, 96), samples_per_volume=10):
        """
        data_dir: 存放正常肺部 CT (.nii.gz) 的文件夹路径
        crop_size: 输入模型的 3D Patch 大小
        samples_per_volume: 每个 Epoch 从每个 CT Volume 中随机采样的 Patch 数量
        """
        # 支持 .nii 和 .nii.gz
        self.img_paths = sorted(glob.glob(f"{data_dir}/*.nii*"))
        self.samples_per_volume = samples_per_volume
        self.crop_size = crop_size
        
        if not self.img_paths:
            print(f"Warning: No .nii/.nii.gz files found in {data_dir}")

        # 定义 MONAI 预处理流水线
        self.transforms = Compose([
            LoadImage(image_only=True),
            EnsureChannelFirst(), # 确保是 (C, D, H, W)
            
            # CT 关键步骤：将肺窗 (-1000 到 400) 归一化到 [0, 1]
            ScaleIntensityRange(
                a_min=-1000, a_max=400, 
                b_min=0.0, b_max=1.0, clip=True
            ),
            
            # [核心修复] 空间填充
            # 如果图像任何维度小于 crop_size (例如 45 < 96)，自动用 0 填充边缘
            # 确保后续 RandSpatialCrop 总是能切出完整的 96x96x96
            SpatialPad(spatial_size=crop_size),
            
            # 随机裁剪 3D 块
            RandSpatialCrop(roi_size=crop_size, random_size=False),
            
            # 数据增强：旋转和翻转，增加分布的鲁棒性
            RandRotate90(prob=0.5, spatial_axes=(0, 2)), 
            RandFlip(prob=0.5, spatial_axis=0),
            RandFlip(prob=0.5, spatial_axis=1),
            RandFlip(prob=0.5, spatial_axis=2),
            
            EnsureType()
        ])

    def __len__(self):
        return len(self.img_paths) * self.samples_per_volume

    def __getitem__(self, idx):
        # 映射 idx 到具体的文件
        file_idx = idx // self.samples_per_volume
        path = self.img_paths[file_idx]
        
        try:
            img_tensor = self.transforms(path)
            return img_tensor
        except Exception as e:
            print(f"Error loading {path}: {e}")
            # 返回随机噪声防止训练中断，保持尺寸一致
            return torch.rand((1, *self.crop_size))

def get_dataloader(data_dir, batch_size=8):
    dataset = HealthyLungDataset(data_dir)
    if len(dataset) == 0:
        raise ValueError(f"Dataset is empty. Please check your data_dir path: {data_dir}")
        
    # num_workers=0 表示在主进程加载，最慢但最省内存，防止 Killed 错误
    # pin_memory=False 关闭显存锁定，进一步节省 RAM
    return DataLoader(
        dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=0, 
        pin_memory=False 
    )