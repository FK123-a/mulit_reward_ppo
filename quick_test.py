#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
快速测试脚本
用于验证多奖励模型PPO训练代码是否正常工作
使用最小参数配置进行快速测试
"""

import os
import sys
from config import MultiRewardPPOConfig
from multi_reward_ppo import MultiRewardPPOTrainer
from utils import clean_gpu_memory

def create_test_config():
    """创建快速测试配置"""
    config = MultiRewardPPOConfig(
        # 使用较小的模型进行快速测试
        base_model_name='unsloth/Llama-3.2-1B-Instruct',
        tokenizer_name='unsloth/Llama-3.2-1B-Instruct',
        
        # 只使用一个奖励模型进行快速测试
        reward_names=['harmless'],
        
        # 最小化训练参数
        learning_rate=1e-4,
        batch_size=2,  # 极小批次大小
        mini_batch_size=1,
        gradient_accumulation_steps=1,
        epochs=1,  # 只训练1轮
        
        # PPO参数
        init_kl_coef=0.1,
        target_kl=1.0,
        max_grad_norm=0.5,
        early_stopping=True,
        
        # 生成参数 - 减少生成长度
        max_new_tokens=32,  # 减少生成长度
        temperature=0.7,
        top_p=1.0,
        do_sample=True,
        
        # LoRA配置 - 使用较小的参数
        lora_r=16,  # 减小LoRA rank
        lora_alpha=32,  # 减小alpha
        lora_dropout=0.1,
        
        # 系统配置
        load_in_8bit=True,
        gpu_id=0,
        
        # 保存配置
        save_directory='./test_logs/',
        experiment_name='quick_test',
        log_with='wandb',
        disable_wandb=True,  # 禁用wandb加速测试
        
        # 数据集配置
        dataset_path='Anthropic/hh-rlhf',
        dataset_split='train'
    )
    return config

def main():
    """快速测试主函数"""
    print("=== 开始快速测试 ===")
    print("配置说明:")
    print("- 使用1B模型进行快速测试")
    print("- 只使用harmless奖励模型")
    print("- 批次大小=2，训练1轮")
    print("- 禁用wandb日志")
    print("- 数据集限制为前2万条")
    print()
    
    try:
        # 创建测试配置
        config = create_test_config()
        
        print("=== 测试配置 ===")
        print(f"基础模型: {config.base_model_name}")
        print(f"奖励模型: {config.reward_names}")
        print(f"批次大小: {config.batch_size}")
        print(f"训练轮数: {config.epochs}")
        print(f"保存目录: {config.save_directory}")
        print()
        
        # 创建训练器
        print("正在初始化训练器...")
        trainer = MultiRewardPPOTrainer(config)
        
        print("开始快速训练测试...")
        trainer.train()
        
        print("\n=== 快速测试完成 ===")
        print("✅ 代码运行正常，没有发现错误")
        print(f"✅ 模型已保存到: {config.save_directory}/{config.experiment_name}")
        
    except Exception as e:
        print(f"\n❌ 测试失败: {str(e)}")
        print("请检查错误信息并修复代码")
        import traceback
        traceback.print_exc()
        return 1
    
    finally:
        # 清理GPU内存
        clean_gpu_memory()
        print("GPU内存已清理")
    
    return 0

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)