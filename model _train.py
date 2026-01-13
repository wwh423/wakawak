import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import datetime
import os
from torch.optim.lr_scheduler import ReduceLROnPlateau
from timm.models.layers import trunc_normal_
from torch.cuda.amp import GradScaler, autocast
from thop import profile

adaptive_filter = True  # 需要滤波

folder_path = 'saved_files'
# 如果文件夹不存在，则创建它
if not os.path.exists(folder_path):
    os.makedirs(folder_path)

num_epochs = 300
batch_size = 32

file_path = 'LT-model/LT-model/BB-可见+中远红外-2.csv'
data = pd.read_csv(file_path, header=None)

def add_gaussian_noise(data, noise_level=0.1):

    noise = noise_level * torch.randn_like(data)
    noisy_data = data + noise
    return noisy_data

# 提取反射率数据（从第 1 列开始）
reflectivity = data.iloc[:, 1:].values
# 提取目标数据（从第 1 行开始，第 0 列）
labels = data.iloc[:, 0].values
label_encoder = LabelEncoder()
target = label_encoder.fit_transform(labels)

# 划分数据集
X_train, X_test, Y_train, Y_test = train_test_split(reflectivity, target, test_size=0.1, random_state=41)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

X_train = torch.tensor(X_train_scaled, dtype=torch.float32).to(device)
X_test = torch.tensor(X_test_scaled, dtype=torch.float32).to(device)
Y_train = torch.tensor(Y_train, dtype=torch.long).to(device)
Y_test = torch.tensor(Y_test, dtype=torch.long).to(device)



class MultiScaleConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_sizes):
        super().__init__()
        self.convs = nn.ModuleList([
            nn.Conv1d(in_channels, out_channels, kernel_size, padding=(kernel_size - 1) // 2)
            for kernel_size in kernel_sizes
        ])
        self.act = nn.GELU()

    def forward(self, x):
        x = torch.cat([conv(x) for conv in self.convs], dim=1)
        x = self.act(x)
        return x


class SelfAttention(nn.Module):
    def __init__(self, in_channels, num_heads=5):
        super().__init__()
        self.num_heads = num_heads
        self.attention = nn.MultiheadAttention(embed_dim=in_channels, num_heads=num_heads)
    
    def forward(self, x):
        # 输入 x 的形状是 (batch_size, channels, seq_len)
        # 转换维度为 (seq_len, batch_size, channels)
        x = x.permute(2, 0, 1)
        # 应用自注意力
        attn_output, _ = self.attention(x, x, x)
        # 转换回原来的维度 (batch_size, channels, seq_len)
        x = attn_output.permute(1, 2, 0)
        return x

class ChannelAttention(nn.Module):
    def __init__(self, in_channels, reduction_ratio=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc1 = nn.Linear(in_channels, in_channels // reduction_ratio)
        self.fc2 = nn.Linear(in_channels // reduction_ratio, in_channels)
        self.act = nn.GELU()

    def forward(self, x):
        b, c, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc1(y)
        y = self.act(y)
        y = self.fc2(y)
        y = torch.sigmoid(y).view(b, c, 1)
        return x * y
###多尺度卷积
# class ICB(nn.Module):
#     def __init__(self, in_features, hidden_features, drop=0.):
#         super().__init__()
#         self.conv1 = MultiScaleConv(in_features, hidden_features, [1, 3, 5])
#         self.conv2 = nn.Conv1d(hidden_features * 3, in_features, 1)
#         self.drop = nn.Dropout(drop)
#         self.act = nn.GELU()
#         self.attention = ChannelAttention(in_features)

#     def forward(self, x):
#         x = x.transpose(1, 2)
#         x1 = self.conv1(x)
#         x1 = self.drop(x1)
#         x = self.conv2(x1)
#         x = self.attention(x)
#         x = x.transpose(1, 2)
#         return x


class ICB(nn.Module):
    def __init__(self, in_features, hidden_features, drop=0.):
        super().__init__()
        # 替换 MultiScaleConv 为 SelfAttention 和 1x1 卷积
        self.conv1 = nn.Sequential(
            SelfAttention(in_channels=in_features),
            nn.Conv1d(in_features, hidden_features * 3, kernel_size=1),
            nn.GELU()
        )
        self.conv2 = nn.Conv1d(hidden_features * 3, in_features, 1)
        self.drop = nn.Dropout(drop)
        self.act = nn.GELU()
        self.attention = ChannelAttention(in_features)
    
    def forward(self, x):
        x = x.transpose(1, 2)
        x1 = self.conv1(x)
        x1 = self.drop(x1)
        x = self.conv2(x1)
        x = self.attention(x)
        x = x.transpose(1, 2)
        return x


class Adaptive_Spectral_Block(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.complex_weight_high = nn.Parameter(torch.randn(dim, 2, dtype=torch.float32) * 0.02)
        self.complex_weight = nn.Parameter(torch.randn(dim, 2, dtype=torch.float32) * 0.02)
        trunc_normal_(self.complex_weight_high, std=.02)
        trunc_normal_(self.complex_weight, std=.02)
        self.threshold_param = nn.Parameter(torch.rand(1))

    def create_adaptive_high_freq_mask(self, x_fft):
        B, _, _ = x_fft.shape
        energy = torch.abs(x_fft).pow(2).sum(dim=-1)
        flat_energy = energy.view(B, -1)
        median_energy = flat_energy.median(dim=1, keepdim=True)[0]
        median_energy = median_energy.view(B, 1)
        normalized_energy = energy / (median_energy + 1e-6)
        adaptive_mask = ((
                                     normalized_energy > self.threshold_param).float() - self.threshold_param).detach() + self.threshold_param
        adaptive_mask = adaptive_mask.unsqueeze(-1)
        return adaptive_mask

    def forward(self, x_in):
        B, N, C = x_in.shape
        x = x_in.to(torch.float32)
        x_fft = torch.fft.rfft(x, dim=1, norm='ortho')
        weight = torch.view_as_complex(self.complex_weight)
        x_weighted = x_fft * weight
        if adaptive_filter:
            freq_mask = self.create_adaptive_high_freq_mask(x_fft)
            weight_high = torch.view_as_complex(self.complex_weight_high)
            x_masked = x_fft * freq_mask.to(x.device)
            x_weighted2 = x_masked * weight_high
            x_weighted += x_weighted2
        x = torch.fft.irfft(x_weighted, n=N, dim=1, norm='ortho')
        x = x.view(B, N, C)
        return x

class Net(nn.Module):
    def __init__(self, input_size, num_classes):
        super().__init__()

        self.adaptive_module = Adaptive_Spectral_Block(dim=115)

        self.icb_module = ICB(115, hidden_features=128)
        self.conv_layers = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=13, stride=2),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.Conv1d(16, 32, kernel_size=11, stride=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2, stride=1),
            nn.Conv1d(32, 64, kernel_size=9, stride=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, 64, kernel_size=7, stride=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2, stride=1),
            nn.Conv1d(64, 128, kernel_size=5, stride=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Conv1d(128, 256, kernel_size=3, stride=2),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.MaxPool1d(2, stride=2),
        )

        self.icb_module = ICB(115, hidden_features=128)

        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(29440, 7232),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(7232, 1808),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(1808, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.conv_layers(x)
        x = self.adaptive_module(x)
        x = self.icb_module(x)

        x = self.fc_layers(x)
        return x


    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.conv_layers(x)
        x = self.adaptive_module(x)
        x = self.icb_module(x)


        x = self.fc_layers(x)
        return x

import math
import matplotlib.pyplot as plt


def train_model(model, train_loader, test_loader, epochs, device):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=10, verbose=True)
    scaler = GradScaler()


    train_losses = []
    val_losses = []
    accuracies = []

    for epoch in range(epochs):
        model.train()
        running_train_loss = 0.0

        # 训练阶段
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            with autocast():
                outputs = model(inputs)
                loss = criterion(outputs, targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_train_loss += loss.item()


        epoch_train_loss = running_train_loss / len(train_loader)
        train_losses.append(epoch_train_loss)

        #验证
        model.eval()
        running_val_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for inputs, targets in test_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                running_val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += targets.size(0)
                correct += (predicted == targets).sum().item()

        # 平均验证损失
        epoch_val_loss = running_val_loss / len(test_loader)
        val_losses.append(epoch_val_loss)


        accuracy = 100 * correct / total
        accuracies.append(accuracy)

  
        print(
            f'Epoch [{epoch + 1}/{epochs}], Train Loss: {epoch_train_loss:.4f}, Val Loss: {epoch_val_loss:.4f}, Accuracy: {accuracy:.2f}%')


        scheduler.step(epoch_val_loss)

    #保存模型
    model_save_path = os.path.join(folder_path, 'LT-BB.pth')
    torch.save(model.state_dict(), model_save_path)
    print(f'Model saved to {model_save_path}')


    return train_losses, val_losses, accuracies

# 在主程序入口之前添加计算FLOPS和参数量的函数
def calculate_model_complexity(model, input_size):
    # 创建随机输入tensor
    input_tensor = torch.randn(1, input_size).to(device)
    
    # 计算FLOPS和参数量
    flops, params = profile(model, inputs=(input_tensor,))
    

    def human_format(num):
        magnitude = 0
        while abs(num) >= 1000:
            magnitude += 1
            num /= 1000.0
        return '%.2f%s' % (num, ['', 'K', 'M', 'G', 'T', 'P'][magnitude])
    
    print(f'Number of Parameters: {human_format(params)}')
    print(f'Number of FLOPs: {human_format(flops)}')
    
    return flops, params


if __name__ == '__main__':

    train_loader = DataLoader(TensorDataset(X_train, Y_train),
                              batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(TensorDataset(X_test, Y_test),
                             batch_size=batch_size, shuffle=False)


    num_classes = int(Y_train.max().item()) + 1
    

    model = Net(input_size=X_train.shape[1], num_classes=num_classes).to(device)
    

    flops, params = calculate_model_complexity(model, X_train.shape[1])
    

    complexity_info = {
        'Parameters': params,
        'FLOPs': flops,
        'Date': datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }
    
    complexity_save_path = os.path.join(folder_path, 'model_complexity.txt')
    with open(complexity_save_path, 'w') as f:
        for key, value in complexity_info.items():
            f.write(f'{key}: {value}\n')
    print(f'Model complexity information saved to {complexity_save_path}')

    # 训练模型
    train_losses, val_losses, accuracies = train_model(model, train_loader, test_loader, num_epochs, device)

    # 保存训练损失到CSV文件
    loss_df = pd.DataFrame({
        'Epoch': range(1, num_epochs + 1),
        'Train_Loss': train_losses
    })

    loss_save_path = os.path.join(folder_path, 'BB-train_losses2.csv')
    loss_df.to_csv(loss_save_path, index=False)
    print(f'Train losses saved to {loss_save_path}')

# # 绘制训练损失曲线
# plt.figure(figsize=(10, 5))
# plt.plot(train_losses, label='Train Loss')
# plt.xlabel('Epoch')
# plt.ylabel('Loss')
# plt.title('Training Loss')
# plt.legend()
# plt.show()

# # 绘制准确率曲线
# plt.figure(figsize=(10, 5))
# plt.plot(accuracies, label='Accuracy')
# plt.xlabel('Epoch')
# plt.ylabel('Accuracy (%)')
# plt.title('Model Accuracy')
# plt.legend()
# plt.show()