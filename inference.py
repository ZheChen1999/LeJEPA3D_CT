import torch
import numpy as np
import nibabel as nib
import argparse
import os
from model import LeJEPA3D
from monai.transforms import Compose, ScaleIntensityRange, EnsureChannelFirst, ToTensor

class AnomalyDetector:
    def __init__(self, model_path, device="cuda"):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        print(f"Loading model from {model_path}...")
        
        # 初始化模型并加载权重
        self.model = LeJEPA3D(feature_dim=256).to(self.device)
        state_dict = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(state_dict)
        self.model.eval()
        
        # 预处理 (必须与训练时一致，但不做随机裁剪)
        self.transforms = Compose([
            EnsureChannelFirst(),
            ScaleIntensityRange(
                a_min=-1000, a_max=400, 
                b_min=0.0, b_max=1.0, clip=True
            ),
            ToTensor()
        ])

    def scan_volume(self, nifti_path, patch_size=(96, 96, 96), stride=32):
        """
        滑窗扫描整个 CT，生成异常分数图
        """
        # 加载 CT
        print(f"Processing {nifti_path}...")
        img_obj = nib.load(nifti_path)
        img_data = img_obj.get_fdata()
        
        # 预处理
        img_tensor = self.transforms(img_data).unsqueeze(0) # (1, C, D, H, W)
        
        _, _, D, H, W = img_tensor.shape
        pd, ph, pw = patch_size
        
        # 结果容器
        anomaly_map = torch.zeros((D, H, W))
        count_map = torch.zeros((D, H, W))
        
        # 将 Tensor 移入设备前先确认尺寸，如果太大可能需要分块
        # 这里假设显存足够处理单张 Patch
        
        with torch.no_grad():
            # Z, Y, X 循环
            for z in range(0, D - pd + 1, stride):
                for y in range(0, H - ph + 1, stride):
                    for x in range(0, W - pw + 1, stride):
                        # 提取 Patch
                        patch = img_tensor[:, :, z:z+pd, y:y+ph, x:x+pw].to(self.device)
                        
                        # 获取 Embedding
                        embedding = self.model(patch) # (1, Feature_Dim)
                        
                        # 计算异常分数: L2 Norm (欧氏距离)
                        # 正常组织 -> 模长接近 sqrt(D) 或某个常数
                        # 异物 -> 模长显著不同
                        score = torch.norm(embedding, p=2, dim=1).item()
                        
                        # 填回 Map (累加)
                        anomaly_map[z:z+pd, y:y+ph, x:x+pw] += score
                        count_map[z:z+pd, y:y+ph, x:x+pw] += 1
        
        # 取平均
        count_map[count_map == 0] = 1.0
        final_map = anomaly_map / count_map
        
        return final_map.numpy(), img_obj.affine

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, required=True, help='Path to .pth checkpoint')
    parser.add_argument('--input', type=str, required=True, help='Path to input .nii.gz CT scan')
    parser.add_argument('--output', type=str, default='anomaly_map.nii.gz', help='Path to save result')
    args = parser.parse_args()
    
    if not os.path.exists(args.input):
        print("Input file not found.")
        exit(1)

    detector = AnomalyDetector(model_path=args.model)
    
    # 扫描
    heatmap, affine = detector.scan_volume(args.input)
    
    # 保存结果
    nib.save(nib.Nifti1Image(heatmap, affine), args.output)
    print(f"Done! Anomaly map saved to {args.output}")
    print("Use ITK-SNAP or 3D Slicer to view the result overlay.")