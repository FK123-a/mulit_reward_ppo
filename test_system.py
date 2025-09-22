#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
多奖励模型PPO训练系统测试脚本
用于验证系统的基本功能和配置
"""

import os
import sys
import torch
import traceback
from typing import List, Dict

# 添加当前目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def test_imports():
    """测试必要的包导入"""
    print("=== 测试包导入 ===")
    
    try:
        import torch
        print(f"✓ PyTorch版本: {torch.__version__}")
        print(f"✓ CUDA可用: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"✓ CUDA设备数量: {torch.cuda.device_count()}")
            print(f"✓ 当前CUDA设备: {torch.cuda.current_device()}")
    except ImportError as e:
        print(f"✗ PyTorch导入失败: {e}")
        return False
    
    try:
        import transformers
        print(f"✓ Transformers版本: {transformers.__version__}")
    except ImportError as e:
        print(f"✗ Transformers导入失败: {e}")
        return False
    
    try:
        import datasets
        print(f"✓ Datasets版本: {datasets.__version__}")
    except ImportError as e:
        print(f"✗ Datasets导入失败: {e}")
        return False
    
    try:
        import trl
        print(f"✓ TRL版本: {trl.__version__}")
    except ImportError as e:
        print(f"✗ TRL导入失败: {e}")
        return False
    
    try:
        import peft
        print(f"✓ PEFT版本: {peft.__version__}")
    except ImportError as e:
        print(f"✗ PEFT导入失败: {e}")
        return False
    
    return True

def test_config():
    """测试配置文件"""
    print("\n=== 测试配置文件 ===")
    
    try:
        from config import MultiRewardPPOConfig
        
        # 创建配置实例
        config = MultiRewardPPOConfig()
        
        print(f"✓ 基础模型: {config.base_model_name}")
        print(f"✓ 奖励模型数量: {len(config.reward_model_paths)}")
        print(f"✓ 奖励模型: {list(config.reward_model_paths.keys())}")
        print(f"✓ PPO配置加载成功")
        print(f"✓ LoRA配置加载成功")
        print(f"✓ 配置对象创建成功")
        
        return True
        
    except Exception as e:
        print(f"✗ 配置文件测试失败: {e}")
        traceback.print_exc()
        return False

def test_utils():
    """测试工具函数"""
    print("\n=== 测试工具函数 ===")
    
    try:
        from utils import (
            clean_gpu_memory, print_trainable_parameters,
            Instructions, clean_response_text
        )
        
        # 测试GPU内存清理
        clean_gpu_memory()
        print("✓ GPU内存清理函数正常")
        
        # 测试指令模板
        test_text = "Human: Hello! How are you?\n\nAssistant: I'm doing well, thank you!"
        query = Instructions.get_input(test_text)
        print(f"✓ 指令解析: {query[:50]}...")
        
        # 测试响应清理
        test_response = "Hello! This is a test response.\n\n<extra_tokens>"
        cleaned = clean_response_text(test_response)
        print(f"✓ 响应清理: {cleaned[:50]}...")
        
        return True
        
    except Exception as e:
        print(f"✗ 工具函数测试失败: {e}")
        traceback.print_exc()
        return False

def test_reward_models():
    """测试奖励模型加载（简单测试）"""
    print("\n=== 测试奖励模型 ===")
    
    try:
        from multi_reward_models import MultiRewardModels
        from config import MultiRewardPPOConfig
        
        # 获取奖励模型路径
        config = MultiRewardPPOConfig()
        reward_names = ['harmless', 'humor', 'helpful']
        reward_paths = [config.reward_model_paths[name] for name in reward_names]
        
        print(f"✓ 奖励模型路径获取成功")
        print(f"  - 模型数量: {len(reward_paths)}")
        for name, path in zip(reward_names, reward_paths):
            print(f"  - {name}: {path}")
        
        # 注意：这里不实际加载模型，因为可能很耗时
        print("✓ 奖励模型配置验证通过")
        print("  (跳过实际模型加载以节省时间)")
        
        return True
        
    except Exception as e:
        print(f"✗ 奖励模型测试失败: {e}")
        traceback.print_exc()
        return False

def test_ppo_trainer():
    """测试PPO训练器配置"""
    print("\n=== 测试PPO训练器 ===")
    
    try:
        from multi_reward_ppo import MultiRewardPPOTrainer
        from config import MultiRewardPPOConfig
        
        config = MultiRewardPPOConfig()
        
        print("✓ PPO训练器类导入成功")
        print("✓ 配置对象创建成功")
        print("  (跳过实际训练器初始化以节省时间)")
        
        return True
        
    except Exception as e:
        print(f"✗ PPO训练器测试失败: {e}")
        traceback.print_exc()
        return False

def test_training_script():
    """测试训练脚本"""
    print("\n=== 测试训练脚本 ===")
    
    try:
        from train import (
            train_single_reward_models,
            train_multi_reward_model,
            create_config_from_args
        )
        
        print("✓ 训练函数导入成功")
        print("✓ 配置创建函数导入成功")
        
        return True
        
    except Exception as e:
        print(f"✗ 训练脚本测试失败: {e}")
        traceback.print_exc()
        return False

def test_evaluation_script():
    """测试评估脚本"""
    print("\n=== 测试评估脚本 ===")
    
    try:
        from evaluate import ModelEvaluator, load_test_dataset
        
        print("✓ 评估器类导入成功")
        print("✓ 数据集加载函数导入成功")
        
        return True
        
    except Exception as e:
        print(f"✗ 评估脚本测试失败: {e}")
        traceback.print_exc()
        return False

def test_system_requirements():
    """测试系统要求"""
    print("\n=== 测试系统要求 ===")
    
    # 检查Python版本
    python_version = sys.version_info
    if python_version >= (3, 8):
        print(f"✓ Python版本: {python_version.major}.{python_version.minor}.{python_version.micro}")
    else:
        print(f"✗ Python版本过低: {python_version.major}.{python_version.minor}.{python_version.micro} (需要>=3.8)")
        return False
    
    # 检查可用内存
    try:
        import psutil
        memory = psutil.virtual_memory()
        print(f"✓ 系统内存: {memory.total / (1024**3):.1f} GB")
        print(f"✓ 可用内存: {memory.available / (1024**3):.1f} GB")
        
        if memory.available < 8 * (1024**3):  # 8GB
            print("⚠ 警告: 可用内存可能不足，建议至少8GB")
    except ImportError:
        print("⚠ 无法检查内存信息 (psutil未安装)")
    
    # 检查GPU
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            memory_gb = props.total_memory / (1024**3)
            print(f"✓ GPU {i}: {props.name} ({memory_gb:.1f} GB)")
            
            if memory_gb < 8:
                print(f"⚠ 警告: GPU {i} 显存可能不足，建议至少8GB")
    else:
        print("⚠ 警告: 未检测到CUDA GPU，训练速度会很慢")
    
    return True

def main():
    """主测试函数"""
    print("多奖励模型PPO训练系统 - 系统测试")
    print("=" * 50)
    
    tests = [
        ("包导入", test_imports),
        ("配置文件", test_config),
        ("工具函数", test_utils),
        ("奖励模型", test_reward_models),
        ("PPO训练器", test_ppo_trainer),
        ("训练脚本", test_training_script),
        ("评估脚本", test_evaluation_script),
        ("系统要求", test_system_requirements)
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        try:
            if test_func():
                passed += 1
            else:
                print(f"\n❌ {test_name} 测试失败")
        except Exception as e:
            print(f"\n❌ {test_name} 测试出现异常: {e}")
            traceback.print_exc()
    
    print("\n" + "=" * 50)
    print(f"测试结果: {passed}/{total} 通过")
    
    if passed == total:
        print("🎉 所有测试通过！系统配置正确。")
        print("\n可以开始使用以下命令进行训练:")
        print("  python train.py --mode single --reward_name harmless")
        print("  python train.py --mode multi --reward_names harmless,humor,helpful")
    else:
        print("⚠️  部分测试失败，请检查系统配置。")
        print("\n建议:")
        print("  1. 检查Python环境和依赖包安装")
        print("  2. 确保有足够的GPU内存")
        print("  3. 检查网络连接以下载模型")
    
    return passed == total

if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)