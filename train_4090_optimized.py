#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
针对单张4090显卡优化的训练脚本
解决显存不足问题的完整解决方案

主要优化措施：
1. 使用优化后的配置参数
2. 添加显存监控和自动清理
3. 实现渐进式训练策略
4. 添加错误恢复机制
"""

import os
import sys
import torch
import gc
import psutil
from config_4090_optimized import Config
from multi_reward_ppo import MultiRewardPPOTrainer

def print_system_info():
    """打印系统信息"""
    print("\n=== 系统信息 ===")
    print(f"Python版本: {sys.version}")
    print(f"PyTorch版本: {torch.__version__}")
    print(f"CUDA可用: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA版本: {torch.version.cuda}")
        print(f"GPU数量: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            gpu_name = torch.cuda.get_device_name(i)
            gpu_memory = torch.cuda.get_device_properties(i).total_memory / (1024**3)
            print(f"GPU {i}: {gpu_name} ({gpu_memory:.1f}GB)")
    
    # 系统内存信息
    memory = psutil.virtual_memory()
    print(f"系统内存: {memory.total / (1024**3):.1f}GB (可用: {memory.available / (1024**3):.1f}GB)")

def setup_environment():
    """设置训练环境"""
    print("\n=== 环境设置 ===")
    
    # 设置CUDA环境变量以优化显存使用
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:128,expandable_segments:True'
    os.environ['CUDA_LAUNCH_BLOCKING'] = '0'  # 异步执行以提高性能
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'  # 避免tokenizer警告
    
    # 禁用不必要的功能
    os.environ['WANDB_DISABLED'] = 'true'
    os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = 'true'
    
    print("✅ 环境变量设置完成")
    
    # 清理GPU显存
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        print("✅ GPU显存清理完成")

def check_gpu_memory():
    """检查GPU显存使用情况"""
    if not torch.cuda.is_available():
        return False
    
    gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    allocated = torch.cuda.memory_allocated(0) / (1024**3)
    cached = torch.cuda.memory_reserved(0) / (1024**3)
    free = gpu_memory - cached
    
    print(f"\n=== GPU显存状态 ===")
    print(f"总显存: {gpu_memory:.2f}GB")
    print(f"已分配: {allocated:.2f}GB")
    print(f"已缓存: {cached:.2f}GB")
    print(f"可用显存: {free:.2f}GB")
    
    # 检查是否有足够显存
    if free < 2.0:  # 至少需要2GB可用显存
        print("⚠️  警告: 可用显存不足2GB，建议清理或使用更小的配置")
        return False
    
    return True

def progressive_training(config):
    """渐进式训练策略"""
    print("\n=== 开始渐进式训练 ===")
    
    # 阶段1: 最小配置测试
    print("\n--- 阶段1: 最小配置测试 ---")
    minimal_config = config.get_minimal_config()
    minimal_config.epochs = 1
    
    try:
        trainer = MultiRewardPPOTrainer(minimal_config)
        print("✅ 最小配置初始化成功")
        
        # 运行几个批次测试
        print("开始最小配置训练测试...")
        trainer.train()
        print("✅ 最小配置训练测试成功")
        
        # 清理
        del trainer
        torch.cuda.empty_cache()
        gc.collect()
        
    except Exception as e:
        print(f"❌ 最小配置测试失败: {e}")
        print("建议检查模型加载或进一步减少参数")
        return False
    
    # 阶段2: 标准优化配置
    print("\n--- 阶段2: 标准优化配置 ---")
    try:
        trainer = MultiRewardPPOTrainer(config)
        print("✅ 优化配置初始化成功")
        
        print("开始优化配置训练...")
        trainer.train()
        print("✅ 优化配置训练成功")
        
        return True
        
    except torch.cuda.OutOfMemoryError as e:
        print(f"❌ 显存不足: {e}")
        print("建议进一步减少batch_size或max_new_tokens")
        return False
    except Exception as e:
        print(f"❌ 训练失败: {e}")
        return False

def emergency_cleanup():
    """紧急清理函数"""
    print("\n=== 执行紧急清理 ===")
    
    # 清理Python垃圾回收
    gc.collect()
    
    # 清理CUDA缓存
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        
        # 重置CUDA上下文（如果需要）
        try:
            torch.cuda.reset_peak_memory_stats()
        except:
            pass
    
    print("✅ 紧急清理完成")

def main():
    """主函数"""
    print("🚀 启动4090优化训练脚本")
    
    try:
        # 打印系统信息
        print_system_info()
        
        # 设置环境
        setup_environment()
        
        # 检查GPU显存
        if not check_gpu_memory():
            print("❌ GPU显存检查失败，退出训练")
            return
        
        # 加载配置
        print("\n=== 加载配置 ===")
        config = Config()
        print("✅ 配置加载完成")
        
        # 显示配置信息
        print(f"\n=== 训练配置 ===")
        print(f"批次大小: {config.batch_size}")
        print(f"最大新token数: {config.max_new_tokens}")
        print(f"最大序列长度: {config.max_length}")
        print(f"LoRA rank: {config.lora_r}")
        print(f"LoRA alpha: {config.lora_alpha}")
        print(f"奖励模型: {config.reward_names}")
        print(f"8bit量化: {config.load_in_8bit}")
        
        # 开始渐进式训练
        success = progressive_training(config)
        
        if success:
            print("\n🎉 训练成功完成！")
            print(f"模型保存在: {config.save_directory}/{config.experiment_name}")
        else:
            print("\n❌ 训练失败")
            print("\n💡 建议尝试以下优化:")
            print("1. 进一步减少batch_size (尝试batch_size=2或1)")
            print("2. 减少max_new_tokens (尝试16或8)")
            print("3. 减少max_length (尝试128)")
            print("4. 降低LoRA rank (尝试8或4)")
            print("5. 只使用一个奖励模型")
            print("6. 启用4bit量化 (设置load_in_4bit=True)")
    
    except KeyboardInterrupt:
        print("\n⚠️  训练被用户中断")
        emergency_cleanup()
    
    except Exception as e:
        print(f"\n❌ 训练过程中发生错误: {e}")
        import traceback
        traceback.print_exc()
        emergency_cleanup()
    
    finally:
        # 最终清理
        emergency_cleanup()
        print("\n👋 训练脚本结束")

if __name__ == "__main__":
    main()