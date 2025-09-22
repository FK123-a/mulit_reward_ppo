#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
内存问题修复脚本
专门解决第51批次CUDA内存不足的问题
"""

import os
import subprocess
import torch
import gc

def print_gpu_info():
    """打印GPU信息"""
    print("=== GPU信息 ===")
    try:
        result = subprocess.run(['nvidia-smi'], capture_output=True, text=True)
        print(result.stdout)
    except Exception as e:
        print(f"无法获取GPU信息: {e}")

def clear_gpu_memory():
    """清理GPU内存"""
    print("=== 清理GPU内存 ===")
    
    if torch.cuda.is_available():
        # 清理PyTorch缓存
        torch.cuda.empty_cache()
        
        # 强制垃圾回收
        gc.collect()
        
        # 同步CUDA操作
        torch.cuda.synchronize()
        
        # 打印内存使用情况
        allocated = torch.cuda.memory_allocated() / 1024**3
        cached = torch.cuda.memory_reserved() / 1024**3
        print(f"清理后 - GPU内存: 已分配 {allocated:.2f}GB, 已缓存 {cached:.2f}GB")
    else:
        print("未检测到CUDA设备")

def set_memory_optimization_env():
    """设置内存优化环境变量"""
    print("=== 设置内存优化环境变量 ===")
    
    # 设置PyTorch CUDA内存分配器配置
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    print("已设置 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True")
    
    # 设置其他优化选项
    os.environ['CUDA_LAUNCH_BLOCKING'] = '0'  # 异步执行
    os.environ['TORCH_CUDNN_V8_API_ENABLED'] = '1'  # 启用cuDNN v8 API
    
    print("环境变量设置完成")

def kill_gpu_processes():
    """杀死占用GPU的进程（谨慎使用）"""
    print("=== 检查GPU进程 ===")
    try:
        result = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,process_name,used_memory', '--format=csv,noheader,nounits'], 
                              capture_output=True, text=True)
        if result.stdout.strip():
            print("发现以下GPU进程:")
            print(result.stdout)
            
            response = input("是否要杀死这些进程？(y/N): ")
            if response.lower() == 'y':
                lines = result.stdout.strip().split('\n')
                for line in lines:
                    if line.strip():
                        pid = line.split(',')[0].strip()
                        try:
                            subprocess.run(['kill', '-9', pid], check=True)
                            print(f"已杀死进程 {pid}")
                        except subprocess.CalledProcessError:
                            print(f"无法杀死进程 {pid}")
        else:
            print("没有发现GPU进程")
    except Exception as e:
        print(f"检查GPU进程时出错: {e}")

def generate_optimized_training_commands():
    """生成优化的训练命令"""
    print("=== 推荐的训练命令 ===")
    
    commands = [
        "# 最小配置（推荐首次尝试）",
        "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
        "CUDA_VISIBLE_DEVICES=3 python train.py --mode single --reward_models helpful --batch_size 1 --mini_batch_size 1 --max_new_tokens 4",
        "",
        "# 稍大配置",
        "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
        "CUDA_VISIBLE_DEVICES=3 python train.py --mode single --reward_models helpful --batch_size 2 --mini_batch_size 1 --max_new_tokens 8",
        "",
        "# 中等配置",
        "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
        "CUDA_VISIBLE_DEVICES=3 python train.py --mode single --reward_models helpful --batch_size 4 --mini_batch_size 1 --max_new_tokens 16",
    ]
    
    for cmd in commands:
        print(cmd)

def main():
    """主函数"""
    print("内存问题修复脚本")
    print("=" * 50)
    
    # 1. 打印GPU信息
    print_gpu_info()
    
    # 2. 设置环境变量
    set_memory_optimization_env()
    
    # 3. 清理GPU内存
    clear_gpu_memory()
    
    # 4. 检查GPU进程
    kill_gpu_processes()
    
    # 5. 生成优化命令
    generate_optimized_training_commands()
    
    print("\n=== 修复完成 ===")
    print("建议按照上述命令重新开始训练")
    print("如果仍然在第51批次出错，请尝试更小的batch_size")

if __name__ == "__main__":
    main()