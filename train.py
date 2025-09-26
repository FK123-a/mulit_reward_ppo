#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
多奖励模型PPO训练脚本
支持单个奖励模型训练和多奖励模型联合训练
"""

import os
import sys
import argparse
import torch
from typing import List
from config import MultiRewardPPOConfig
from multi_reward_ppo import MultiRewardPPOTrainer
from utils import clean_gpu_memory

def create_config_from_args(args) -> MultiRewardPPOConfig:
    """从命令行参数创建配置"""
    config = MultiRewardPPOConfig()
    
    # 更新配置
    if args.base_model:
        config.base_model_name = args.base_model
        config.tokenizer_name = args.base_model
    
    if args.reward_models:
        config.reward_names = args.reward_models
    
    if args.experiment_name:
        config.experiment_name = args.experiment_name
    
    if args.save_dir:
        config.save_directory = args.save_dir
    
    if args.dataset:
        config.dataset_path = args.dataset
    
    # 训练参数
    config.learning_rate = args.learning_rate
    config.batch_size = args.batch_size
    config.mini_batch_size = args.mini_batch_size
    config.epochs = args.epochs
    config.max_new_tokens = args.max_new_tokens
    
    # 系统参数
    config.load_in_8bit = args.load_in_8bit
    config.disable_wandb = args.disable_wandb
    
    return config

def train_single_reward_models(base_model: str, 
                              save_dir: str,
                              dataset: str = 'Anthropic/hh-rlhf',
                              epochs: int = 1,
                              batch_size: int = 64,
                              reward_models: List[str] = None):
    """
    分别使用单个奖励模型训练策略模型
    
    Args:
        base_model: 基础模型路径
        save_dir: 保存目录
        dataset: 数据集路径
        epochs: 训练轮数
        batch_size: 批次大小
        reward_models: 要训练的奖励模型列表，如果为None则训练所有模型
    """
    if reward_models is None:
        reward_models = ['harmless', 'humor', 'helpful']
    
    print("=== 开始单奖励模型训练 ===")
    print(f"将分别使用 {reward_models} 训练策略模型")
    
    for reward_name in reward_models:
        print(f"\n--- 训练 {reward_name} 奖励模型 ---")
        
        # 创建配置
        config = MultiRewardPPOConfig(
            base_model_name=base_model,
            tokenizer_name=base_model,
            reward_names=[reward_name],  # 只使用单个奖励模型
            experiment_name=f'single_reward_{reward_name}',
            save_directory=save_dir,
            dataset_path=dataset,
            epochs=epochs,
            batch_size=batch_size,
            disable_wandb=True  # 禁用wandb以简化训练
        )
        
        # 创建训练器并训练
        trainer = MultiRewardPPOTrainer(config)
        trainer.train()
        
        # 清理内存
        clean_gpu_memory()
        
        print(f"{reward_name} 奖励模型训练完成！")
    
    print("\n=== 所有单奖励模型训练完成 ===")

def train_multi_reward_model(base_model: str,
                            save_dir: str, 
                            reward_models: List[str] = None,
                            dataset: str = 'Anthropic/hh-rlhf',
                            epochs: int = 1,
                            batch_size: int = 64):
    """
    使用多个奖励模型联合训练策略模型
    
    Args:
        base_model: 基础模型路径
        save_dir: 保存目录
        reward_models: 奖励模型列表
        dataset: 数据集路径
        epochs: 训练轮数
        batch_size: 批次大小
    """
    if reward_models is None:
        reward_models = ['harmless', 'humor', 'helpful']
    
    print("=== 开始多奖励模型联合训练 ===")
    print(f"使用奖励模型: {reward_models}")
    
    # 创建配置
    config = MultiRewardPPOConfig(
        base_model_name=base_model,
        tokenizer_name=base_model,
        reward_names=reward_models,
        experiment_name=f'multi_reward_{"-".join(reward_models)}',
        save_directory=save_dir,
        dataset_path=dataset,
        epochs=epochs,
        batch_size=batch_size,
        disable_wandb=True
    )
    
    # 创建训练器并训练
    trainer = MultiRewardPPOTrainer(config)
    trainer.train()
    
    # 清理内存
    clean_gpu_memory()
    
    print("多奖励模型联合训练完成！")

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='多奖励模型PPO训练脚本')
    
    # 训练模式
    parser.add_argument('--mode', type=str, choices=['single', 'multi', 'custom'], 
                       default='multi', help='训练模式: single(单个), multi(多个), custom(自定义)')
    
    # 模型参数
    parser.add_argument('--base_model', type=str, 
                       default='Qwen/Qwen3-0.6B',
                       help='基础模型路径')
    parser.add_argument('--reward_models', type=str, nargs='+',
                       default=['harmless', 'humor', 'helpful'],
                       help='奖励模型列表')
    
    # 训练参数
    parser.add_argument('--learning_rate', type=float, default=1e-5, help='学习率')
    parser.add_argument('--batch_size', type=int, default=64, help='批次大小')
    parser.add_argument('--mini_batch_size', type=int, default=4, help='PPO小批次大小')
    parser.add_argument('--epochs', type=int, default=1, help='训练轮数')
    parser.add_argument('--max_new_tokens', type=int, default=128, help='最大生成token数')
    
    # 数据和保存
    parser.add_argument('--dataset', type=str, default='Anthropic/hh-rlhf', help='数据集路径')
    parser.add_argument('--save_dir', type=str, 
                       default='./logs_multi_reward_ppo/', help='保存目录')
    parser.add_argument('--experiment_name', type=str, help='实验名称')
    
    # 系统参数
    parser.add_argument('--load_in_8bit', action='store_true', default=True, help='8bit加载模型')
    parser.add_argument('--disable_wandb', action='store_true', default=True, help='禁用wandb')
    
    args = parser.parse_args()
    
    print("=== 多奖励模型PPO训练 ===")
    print(f"训练模式: {args.mode}")
    print(f"基础模型: {args.base_model}")
    print(f"奖励模型: {args.reward_models}")
    print(f"数据集: {args.dataset}")
    print(f"保存目录: {args.save_dir}")
    
    try:
        if args.mode == 'single':
            # 单奖励模型训练模式
            train_single_reward_models(
                base_model=args.base_model,
                save_dir=args.save_dir,
                dataset=args.dataset,
                epochs=args.epochs,
                batch_size=args.batch_size,
                reward_models=args.reward_models
            )
        
        elif args.mode == 'multi':
            # 多奖励模型联合训练模式
            train_multi_reward_model(
                base_model=args.base_model,
                save_dir=args.save_dir,
                reward_models=args.reward_models,
                dataset=args.dataset,
                epochs=args.epochs,
                batch_size=args.batch_size
            )
        
        elif args.mode == 'custom':
            # 自定义训练模式
            config = create_config_from_args(args)
            trainer = MultiRewardPPOTrainer(config)
            trainer.train()
        
        print("\n=== 训练完成 ===")
        
    except Exception as e:
        print(f"训练过程中出现错误: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        # 清理GPU内存
        clean_gpu_memory()

if __name__ == '__main__':
    main()