#!/usr/bin/env python3
"""
快速训练测试脚本
验证模型训练是否正常工作
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms, models, datasets
from torch.utils.data import DataLoader
import time
from datetime import datetime

def quick_training_test():
    """快速训练测试"""
    print("=" * 60)
    print("快速训练测试")
    print("=" * 60)
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 数据预处理
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # 加载数据集
    print("加载数据集...")
    train_dataset = datasets.ImageFolder(
        root="garbage_dataset/TRAIN",
        transform=transform
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=8,
        shuffle=True,
        num_workers=0
    )
    
    print(f"数据集大小: {len(train_dataset)}")
    print(f"类别: {train_dataset.classes}")
    
    # 创建模型
    print("创建模型...")
    model = models.efficientnet_b3(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 4)
    model = model.to(device)
    
    # 创建优化器和损失函数
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    
    # 训练几个epoch
    print("开始训练...")
    model.train()
    
    total_loss = 0
    num_batches = 0
    
    start_time = time.time()
    
    for epoch in range(2):  # 只训练2个epoch
        epoch_loss = 0
        batch_count = 0
        
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            batch_count += 1
            
            if batch_idx % 10 == 0:
                print(f"Epoch {epoch+1}, Batch {batch_idx+1}, Loss: {loss.item():.4f}")
            
            # 只训练前50个batch
            if batch_idx >= 50:
                break
        
        avg_epoch_loss = epoch_loss / batch_count
        total_loss += avg_epoch_loss
        num_batches += 1
        
        print(f"Epoch {epoch+1} 完成, 平均损失: {avg_epoch_loss:.4f}")
    
    end_time = time.time()
    training_time = end_time - start_time
    
    print(f"\n训练完成!")
    print(f"总训练时间: {training_time:.2f} 秒")
    print(f"平均损失: {total_loss / num_batches:.4f}")
    
    # 保存测试模型
    test_model_path = "test_training_model.pth"
    torch.save(model.state_dict(), test_model_path)
    print(f"测试模型已保存: {test_model_path}")
    
    return True

if __name__ == "__main__":
    try:
        success = quick_training_test()
        if success:
            print("\n🎉 训练测试成功！模型训练功能正常。")
        else:
            print("\n❌ 训练测试失败。")
    except Exception as e:
        print(f"\n❌ 训练测试出错: {e}")
        import traceback
        traceback.print_exc() 