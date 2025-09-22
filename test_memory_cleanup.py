#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
显存清理功能测试脚本
用于验证训练过程中的显存清理是否正常工作
"""

import torch
import time

def print_gpu_memory_usage(stage=""):
    """打印GPU内存使用情况"""
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3  # GB
        cached = torch.cuda.memory_reserved() / 1024**3  # GB
        print(f"{stage} - GPU内存: 已分配 {allocated:.2f}GB, 已缓存 {cached:.2f}GB")
    else:
        print(f"{stage} - 未检测到CUDA设备")

def test_memory_cleanup():
    """测试显存清理功能"""
    if not torch.cuda.is_available():
        print("未检测到CUDA设备，无法测试显存清理功能")
        return
    
    print("=== 显存清理功能测试 ===")
    
    # 初始状态
    print_gpu_memory_usage("初始状态")
    
    # 创建一些张量占用显存
    print("\n创建大张量占用显存...")
    tensors = []
    for i in range(5):
        tensor = torch.randn(1000, 1000, device='cuda')
        tensors.append(tensor)
        print_gpu_memory_usage(f"创建张量 {i+1}")
    
    # 删除张量但不清理缓存
    print("\n删除张量但不清理缓存...")
    del tensors
    print_gpu_memory_usage("删除张量后")
    
    # 清理显存缓存
    print("\n清理显存缓存...")
    torch.cuda.empty_cache()
    print_gpu_memory_usage("清理缓存后")
    
    print("\n=== 测试完成 ===")

if __name__ == "__main__":
    test_memory_cleanup()