import torch
import torch.nn as nn
from 最终程序 import Net
import math

def count_conv1d_flops(layer, input_size):
    """计算Conv1d层的FLOPs"""
    out_size = (input_size - layer.kernel_size[0]) // layer.stride[0] + 1
    return 2 * layer.in_channels * layer.out_channels * layer.kernel_size[0] * out_size

def count_linear_flops(layer, input_size):
    """计算Linear层的FLOPs"""
    return 2 * input_size * layer.out_features

def print_model_params_flops(model_path=None):
    """直接计算模型的参数量和FLOPs"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 创建模型
    model = Net(input_size=115, num_classes=4)
    if model_path:
        model.load_state_dict(torch.load(model_path))
    model = model.to(device)
    model.eval()
    
    # 计算参数量
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    params_m = params / (10**6)  # 转换为M
    
    # 手动计算FLOPs
    total_flops = 0
    input_size = 115
    
    # Conv layers FLOPs
    conv_sizes = [
        (1, 16, 13, 2, input_size),  # in_ch, out_ch, kernel, stride, input_size
        (16, 32, 11, 2, input_size//2),
        (32, 64, 9, 1, input_size//4),
        (64, 64, 7, 2, input_size//4),
        (64, 128, 5, 1, input_size//8),
        (128, 256, 3, 2, input_size//8)
    ]
    
    for in_ch, out_ch, kernel, stride, size in conv_sizes:
        flops = 2 * in_ch * out_ch * kernel * ((size - kernel) // stride + 1)
        total_flops += flops
        print(f"Conv1d ({in_ch}->{out_ch}): {flops/10**6:.2f}M FLOPs")
    
    # FC layers FLOPs
    fc_sizes = [
        (29440, 7232),
        (7232, 1808),
        (1808, 256),
        (256, 64),
        (64, 4)
    ]
    
    for in_f, out_f in fc_sizes:
        flops = 2 * in_f * out_f
        total_flops += flops
        print(f"Linear ({in_f}->{out_f}): {flops/10**6:.2f}M FLOPs")
    
    gflops = total_flops / (10**9)
    print(f'\nTotal Parameters: {params_m:.2f}M')
    print(f'Total FLOPs: {gflops:.2f}G')

def calculate_icb_flops(in_features=115, hidden_features=128, sequence_length=115):
    """计算ICB模块的FLOPs"""
    total_flops = 0
    total_params = 0
    
    # 1. SelfAttention
    # Q, K, V projections
    attn_flops = 3 * (2 * sequence_length * in_features * in_features)
    # Attention scores
    attn_flops += 2 * sequence_length * sequence_length * in_features
    # Attention output
    attn_flops += 2 * sequence_length * sequence_length * in_features
    total_flops += attn_flops
    total_params += 3 * in_features * in_features  # QKV参数
    
    # 2. Conv1d (1x1)
    conv1_flops = 2 * in_features * (hidden_features * 3) * sequence_length
    total_flops += conv1_flops
    total_params += in_features * (hidden_features * 3) + (hidden_features * 3)  # 权重+偏置
    
    # 3. Conv2
    conv2_flops = 2 * (hidden_features * 3) * in_features * sequence_length
    total_flops += conv2_flops
    total_params += (hidden_features * 3) * in_features + in_features  # 权重+偏置
    
    # 4. ChannelAttention
    ca_flops = 2 * in_features * (in_features // 16) + 2 * (in_features // 16) * in_features
    total_flops += ca_flops
    total_params += in_features * (in_features // 16) + (in_features // 16) * in_features  # FC层参数
    
    print(f"ICB Module:")
    print(f"Parameters: {total_params/10**6:.3f}M")
    print(f"FLOPs: {total_flops/10**9:.3f}G")
    return total_flops, total_params

def calculate_asb_flops(dim=115, sequence_length=115):
    """计算Adaptive_Spectral_Block模块的FLOPs"""
    total_flops = 0
    total_params = 0
    
    # 1. FFT/IFFT operations (approximate)
    fft_flops = 5 * sequence_length * math.log2(sequence_length) * dim
    total_flops += fft_flops * 2  # FFT + IFFT
    
    # 2. Complex multiplication
    complex_mult_flops = 4 * sequence_length * dim  # 每个复数乘法需要4个实数操作
    total_flops += complex_mult_flops
    
    # 3. Parameters
    total_params += dim * 2 * 2  # complex_weight_high和complex_weight
    total_params += 1  # threshold_param
    
    # 4. Adaptive mask computation
    mask_flops = sequence_length * dim * 3  # power, sum, normalization operations
    total_flops += mask_flops
    
    print(f"\nAdaptive Spectral Block:")
    print(f"Parameters: {total_params/10**6:.3f}M")
    print(f"FLOPs: {total_flops/10**9:.3f}G")
    return total_flops, total_params

if __name__ == '__main__':
    print("Calculating FLOPs and Parameters for custom modules:")
    print("-" * 50)
    icb_flops, icb_params = calculate_icb_flops()
    asb_flops, asb_params = calculate_asb_flops()
    
    print("\nTotal for both modules:")
    print(f"Total Parameters: {(icb_params + asb_params)/10**6:.3f}M")
    print(f"Total FLOPs: {(icb_flops + asb_flops)/10**9:.3f}G") 