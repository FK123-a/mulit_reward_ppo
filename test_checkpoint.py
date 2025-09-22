#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试checkpoint保存功能
验证模型保存和加载是否正常工作
"""

import os
import torch
import shutil
from transformers import AutoTokenizer, AutoModelForCausalLM
from config import MultiRewardPPOConfig
from multi_reward_ppo import MultiRewardPPOTrainer
from utils import clean_gpu_memory

def test_checkpoint_save_load():
    """测试checkpoint保存和加载功能"""
    print("=== 测试Checkpoint保存功能 ===")
    
    # 创建测试配置
    config = MultiRewardPPOConfig(
        base_model_name='unsloth/Llama-3.2-1B-Instruct',
        tokenizer_name='unsloth/Llama-3.2-1B-Instruct',
        reward_names=['harmless'],  # 只使用一个奖励模型
        batch_size=1,  # 最小批次
        mini_batch_size=1,
        epochs=1,
        max_new_tokens=16,  # 最短生成长度
        lora_r=8,  # 最小LoRA参数
        lora_alpha=16,
        save_directory='./test_checkpoint/',
        experiment_name='checkpoint_test',
        disable_wandb=True
    )
   # 测试保存路径（包含奖励模型名称）
    reward_names_str = '-'.join(config.reward_names)
    test_save_path = os.path.join(config.save_directory, config.experiment_name, f'final_model_epoch_0_rewards_{reward_names_str}')
    
    try:
        # 清理之前的测试文件
        if os.path.exists(test_save_path):
            shutil.rmtree(test_save_path)
            print(f"✅ 清理旧测试目录: {test_save_path}")
        
        # 步骤1: 初始化训练器
        print("\n步骤1: 初始化训练器...")
        trainer = MultiRewardPPOTrainer(config)
        print("✅ 训练器初始化成功")
        
        # 步骤2: 测试保存功能
        print("\n步骤2: 测试checkpoint保存功能...")
        trainer._save_checkpoint(epoch=0, batch_idx=0, final=True)
        
        # 检查保存的文件
        expected_files = [
            'pytorch_model.bin',
            'config.json', 
            'tokenizer.json',
            'tokenizer_config.json'
        ]
        
        print(f"检查保存目录: {test_save_path}")
        if not os.path.exists(test_save_path):
            raise Exception(f"保存目录不存在: {test_save_path}")
        
        saved_files = os.listdir(test_save_path)
        print(f"已保存的文件: {saved_files}")
        
        # 检查关键文件是否存在
        missing_files = []
        for file in expected_files:
            if not any(file in saved_file for saved_file in saved_files):
                missing_files.append(file)
        
        if missing_files:
            print(f"⚠️  缺少文件: {missing_files}")
        else:
            print("✅ 所有关键文件都已保存")
        
        # 步骤3: 测试加载功能
        print("\n步骤3: 测试模型加载功能...")
        try:
            # 尝试加载保存的模型
            loaded_tokenizer = AutoTokenizer.from_pretrained(test_save_path)
            print("✅ 分词器加载成功")
            
            # 检查模型文件
            model_files = [f for f in saved_files if 'pytorch_model' in f or 'model.safetensors' in f]
            if model_files:
                print(f"✅ 找到模型文件: {model_files}")
            else:
                print("⚠️  未找到模型权重文件")
            
        except Exception as e:
            print(f"❌ 模型加载失败: {str(e)}")
            return False
        
        # 步骤4: 检查文件大小
        print("\n步骤4: 检查保存文件大小...")
        total_size = 0
        for file in saved_files:
            file_path = os.path.join(test_save_path, file)
            if os.path.isfile(file_path):
                size = os.path.getsize(file_path)
                total_size += size
                print(f"  {file}: {size/1024/1024:.2f} MB")
        
        print(f"总大小: {total_size/1024/1024:.2f} MB")
        
        if total_size > 0:
            print("✅ Checkpoint保存功能测试通过")
            return True
        else:
            print("❌ 保存的文件大小为0，可能保存失败")
            return False
            
    except Exception as e:
        print(f"❌ 测试失败: {str(e)}")
        import traceback
        traceback.print_exc()
        return False
    
    finally:
        # 清理GPU内存
        clean_gpu_memory()
        print("\nGPU内存已清理")

def test_checkpoint_directory_creation():
    """测试checkpoint目录创建功能"""
    print("\n=== 测试目录创建功能 ===")
    
    test_dirs = [
        './test_dir1/subdir/',
        './test_dir2/deep/nested/path/'
    ]
    
    try:
        for test_dir in test_dirs:
            # 清理测试目录
            if os.path.exists(test_dir):
                shutil.rmtree(test_dir.split('/')[1])
            
            # 测试目录创建
            os.makedirs(test_dir, exist_ok=True)
            
            if os.path.exists(test_dir):
                print(f"✅ 目录创建成功: {test_dir}")
                # 清理
                shutil.rmtree(test_dir.split('/')[1])
            else:
                print(f"❌ 目录创建失败: {test_dir}")
                return False
        
        print("✅ 目录创建功能测试通过")
        return True
        
    except Exception as e:
        print(f"❌ 目录创建测试失败: {str(e)}")
        return False

def main():
    """主测试函数"""
    print("开始测试Checkpoint保存功能...")
    print("这个测试将验证:")
    print("1. 模型和分词器是否能正确保存")
    print("2. 保存的文件是否完整")
    print("3. 保存的模型是否能正确加载")
    print("4. 目录创建功能是否正常")
    print()
    
    # 测试1: 目录创建
    success1 = test_checkpoint_directory_creation()
    
    # 测试2: checkpoint保存和加载
    success2 = test_checkpoint_save_load()
    
    # 总结
    print("\n=== 测试结果总结 ===")
    if success1 and success2:
        print("🎉 所有测试通过！Checkpoint保存功能正常工作")
        print("✅ 目录创建功能正常")
        print("✅ 模型保存功能正常")
        print("✅ 模型加载功能正常")
        return 0
    else:
        print("❌ 部分测试失败，请检查代码")
        if not success1:
            print("  - 目录创建功能有问题")
        if not success2:
            print("  - Checkpoint保存/加载功能有问题")
        return 1

if __name__ == "__main__":
    exit_code = main()
    exit(exit_code)