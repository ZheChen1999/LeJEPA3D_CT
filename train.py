import torch
import torch.optim as optim
import lejepa
import os
import argparse
from dataset import get_dataloader
from model import LeJEPA3D

def train(args):
    # --- 配置 ---
    os.makedirs(args.save_dir, exist_ok=True)
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # --- 初始化 ---
    print(f"Loading data from {args.data_dir}...")
    dataloader = get_dataloader(args.data_dir, batch_size=args.batch_size)
    
    print(f"Initializing model on {DEVICE}...")
    model = LeJEPA3D(img_size=(96,96,96), feature_dim=args.feature_dim).to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    
    # --- LeJEPA SIGReg Loss 定义 ---
    
    # [修复] 使用 n_points 而不是 num_points，且必须为奇数
    univariate_test = lejepa.univariate.EppsPulley(n_points=33)
    
    # 定义多变量切片 Loss
    loss_fn = lejepa.multivariate.SlicingUnivariateTest(
        univariate_test=univariate_test, 
        num_slices=2048, # 切片越多越精确，但更慢
        reduction='mean'
    ).to(DEVICE)

    print("Start training...")
    model.train()
    
    for epoch in range(args.epochs):
        total_loss = 0
        steps = 0
        
        for batch_idx, images in enumerate(dataloader):
            images = images.to(DEVICE)
            
            optimizer.zero_grad()
            
            # Forward: 获取 Embeddings
            embeddings = model(images) # (B, D)
            
            # Loss: 强制 Embeddings 服从标准正态分布 N(0, I)
            loss = loss_fn(embeddings)
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            steps += 1
            
            if batch_idx % 10 == 0:
                print(f"Epoch [{epoch+1}/{args.epochs}] Step [{batch_idx}] Loss: {loss.item():.4f}")

        avg_loss = total_loss / max(steps, 1)
        print(f"==> Epoch {epoch+1} Finished. Avg Loss: {avg_loss:.4f}")
        
        # 保存权重
        if (epoch + 1) % 10 == 0:
            save_path = os.path.join(args.save_dir, f"lejepa_lung_epoch_{epoch+1}.pth")
            torch.save(model.state_dict(), save_path)
            print(f"Model saved to {save_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # 修改这里为你存放 CT 数据的实际路径
    parser.add_argument('--data_dir', type=str, default='./data/normal_train', help='Path to folder with normal CTs')
    parser.add_argument('--save_dir', type=str, default='./checkpoints', help='Path to save models')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=16) # 显存不够就调小
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--feature_dim', type=int, default=256)
    
    args = parser.parse_args()
    
    # 如果没有数据目录，创建一个并生成假数据测试流程
    if not os.path.exists(args.data_dir):
        print(f"Data directory {args.data_dir} not found. Creating dummy data for testing...")
        os.makedirs(args.data_dir, exist_ok=True)
        import nibabel as nib
        import numpy as np
        dummy_img = nib.Nifti1Image(np.random.rand(128, 128, 128), np.eye(4))
        nib.save(dummy_img, os.path.join(args.data_dir, "dummy_scan.nii.gz"))
        
    train(args)