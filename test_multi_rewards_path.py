#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试多奖励模型保存路径格式
"""

import os
import sys
sys.path.append('.')

from config import MultiRewardPPOConfig
from multi_reward_ppo import MultiRewardPPOTrainer

def test_multi_reward_paths():
    """测试多个奖励模型的保存路径格式"""
    print("=== 测试多奖励模型保存路径格式 ===")
    
    # 测试配置1：单个奖励模型
    config1 = MultiRewardPPOConfig(
        base_model_name="unsloth/Llama-3.2-1B-Instruct",
        reward_names=["harmless"],
        reward_model_names=["Ray2333/gpt2-large-harmless-reward_model"],
        experiment_name="single_reward_test",
        save_directory="./test_paths",
        batch_size=1,
        num_epochs=1,
        disable_wandb=True
    )
    
    # 测试配置2：多个奖励模型
    config2 = MultiRewardPPOConfig(
        base_model_name="unsloth/Llama-3.2-1B-Instruct",
        reward_names=["harmless", "helpful", "honest"],
        reward_model_names=[
            "Ray2333/gpt2-large-harmless-reward_model",
            "Ray2333/gpt2-large-helpful-reward_model", 
            "Ray2333/gpt2-large-honest-reward_model"
        ],
        experiment_name="multi_reward_test",
        save_directory="./test_paths",
        batch_size=1,
        num_epochs=1,
        disable_wandb=True
    )
    
    # 测试路径生成逻辑
    def generate_test_paths(config, epoch=0, batch_idx=100):
        """生成测试路径"""
        reward_names_str = '-'.join(config.reward_names)
        
        final_path = os.path.join(
            config.save_directory,
            config.experiment_name,
            f'final_model_epoch_{epoch}_rewards_{reward_names_str}'
        )
        
        checkpoint_path = os.path.join(
            config.save_directory,
            config.experiment_name,
            f'checkpoint_epoch_{epoch}_batch_{batch_idx}_rewards_{reward_names_str}'
        )
        
        return final_path, checkpoint_path
    
    # 测试单个奖励模型路径
    print("\n--- 单个奖励模型路径格式 ---")
    final1, checkpoint1 = generate_test_paths(config1)
    print(f"最终模型路径: {final1}")
    print(f"检查点路径: {checkpoint1}")
    
    # 测试多个奖励模型路径
    print("\n--- 多个奖励模型路径格式 ---")
    final2, checkpoint2 = generate_test_paths(config2)
    print(f"最终模型路径: {final2}")
    print(f"检查点路径: {checkpoint2}")
    
    # 验证路径长度和可读性
    print("\n--- 路径分析 ---")
    print(f"单奖励模型最终路径长度: {len(final1)} 字符")
    print(f"多奖励模型最终路径长度: {len(final2)} 字符")
    print(f"单奖励模型检查点路径长度: {len(checkpoint1)} 字符")
    print(f"多奖励模型检查点路径长度: {len(checkpoint2)} 字符")
    
    # 测试路径中的奖励模型名称提取
    print("\n--- 奖励模型名称提取测试 ---")
    def extract_reward_names_from_path(path):
        """从路径中提取奖励模型名称"""
        if '_rewards_' in path:
            return path.split('_rewards_')[-1]
        return None
    
    extracted1 = extract_reward_names_from_path(final1)
    extracted2 = extract_reward_names_from_path(final2)
    
    print(f"从单奖励路径提取: {extracted1}")
    print(f"从多奖励路径提取: {extracted2}")
    print(f"原始单奖励名称: {'-'.join(config1.reward_names)}")
    print(f"原始多奖励名称: {'-'.join(config2.reward_names)}")
    
    # 验证提取结果
    if extracted1 == '-'.join(config1.reward_names):
        print("✅ 单奖励模型名称提取正确")
    else:
        print("❌ 单奖励模型名称提取错误")
        
    if extracted2 == '-'.join(config2.reward_names):
        print("✅ 多奖励模型名称提取正确")
    else:
        print("❌ 多奖励模型名称提取错误")
    
    print("\n🎉 路径格式测试完成！")

if __name__ == "__main__":
    test_multi_reward_paths()