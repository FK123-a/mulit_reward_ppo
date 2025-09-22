#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
4090显存使用分析脚本
帮助诊断为什么无法在4090上进行微调的具体原因

功能：
1. 分析当前配置的显存需求
2. 提供优化建议
3. 测试不同配置的可行性
4. 生成适合4090的配置
"""

import torch
import psutil
import os
import sys
from typing import Dict, List, Tuple
from dataclasses import asdict

# 导入配置
try:
    from config import Config as OriginalConfig
except ImportError:
    print("警告: 无法导入原始config.py，将使用默认配置")
    OriginalConfig = None

try:
    from config_4090_optimized import Config as OptimizedConfig
except ImportError:
    print("警告: 无法导入优化配置")
    OptimizedConfig = None

class MemoryAnalyzer:
    """显存分析器"""
    
    def __init__(self):
        self.gpu_total_memory = 0
        self.gpu_available = torch.cuda.is_available()
        
        if self.gpu_available:
            self.gpu_total_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    
    def print_system_info(self):
        """打印系统信息"""
        print("\n" + "="*50)
        print("🔍 系统信息分析")
        print("="*50)
        
        # GPU信息
        if self.gpu_available:
            gpu_name = torch.cuda.get_device_name(0)
            print(f"GPU: {gpu_name}")
            print(f"GPU显存: {self.gpu_total_memory:.1f}GB")
            
            # 当前显存使用
            allocated = torch.cuda.memory_allocated(0) / (1024**3)
            cached = torch.cuda.memory_reserved(0) / (1024**3)
            free = self.gpu_total_memory - cached
            
            print(f"当前已分配: {allocated:.2f}GB")
            print(f"当前已缓存: {cached:.2f}GB")
            print(f"当前可用: {free:.2f}GB")
        else:
            print("❌ 未检测到CUDA GPU")
            return False
        
        # 系统内存
        memory = psutil.virtual_memory()
        print(f"系统内存: {memory.total / (1024**3):.1f}GB (可用: {memory.available / (1024**3):.1f}GB)")
        
        # Python和PyTorch版本
        print(f"Python: {sys.version.split()[0]}")
        print(f"PyTorch: {torch.__version__}")
        print(f"CUDA: {torch.version.cuda}")
        
        return True
    
    def estimate_model_memory(self, model_name: str, load_in_8bit: bool = False, load_in_4bit: bool = False) -> float:
        """估算模型显存使用"""
        # 基于模型名称估算参数量和显存使用
        model_sizes = {
            'llama-3.2-1b': 1.0,
            'llama-3.2-3b': 3.0,
            'llama-2-7b': 7.0,
            'llama-2-13b': 13.0,
            'dialogpt-medium': 0.35,
            'gpt2': 0.12,
            'gpt2-medium': 0.35,
            'gpt2-large': 0.77,
        }
        
        # 简化的模型名称匹配
        model_key = None
        model_name_lower = model_name.lower()
        for key in model_sizes:
            if key in model_name_lower:
                model_key = key
                break
        
        if model_key is None:
            # 默认估算为1B模型
            params_gb = 1.0
        else:
            params_gb = model_sizes[model_key]
        
        # 计算显存使用
        if load_in_4bit:
            memory_gb = params_gb * 0.5  # 4bit约为原始的1/2
        elif load_in_8bit:
            memory_gb = params_gb * 0.75  # 8bit约为原始的3/4
        else:
            memory_gb = params_gb * 2.0  # FP16约为参数量的2倍
        
        return memory_gb
    
    def estimate_lora_memory(self, lora_r: int, model_dim: int = 4096) -> float:
        """估算LoRA参数显存使用"""
        # LoRA参数量 = 2 * lora_r * model_dim * num_layers
        # 假设平均32层
        num_layers = 32
        lora_params = 2 * lora_r * model_dim * num_layers
        # 转换为GB (FP16)
        lora_memory_gb = lora_params * 2 / (1024**3)
        return lora_memory_gb
    
    def estimate_batch_memory(self, batch_size: int, max_length: int, vocab_size: int = 32000) -> float:
        """估算批次数据显存使用"""
        # 输入tokens
        input_memory = batch_size * max_length * 4 / (1024**3)  # int32
        
        # 注意力矩阵 (batch_size, num_heads, seq_len, seq_len)
        num_heads = 32  # 假设32个注意力头
        attention_memory = batch_size * num_heads * max_length * max_length * 2 / (1024**3)  # FP16
        
        # 激活值 (粗略估算)
        activation_memory = batch_size * max_length * 4096 * 2 / (1024**3)  # FP16
        
        return input_memory + attention_memory + activation_memory
    
    def estimate_generation_memory(self, batch_size: int, max_new_tokens: int) -> float:
        """估算生成阶段显存使用"""
        # 生成的token存储
        generation_memory = batch_size * max_new_tokens * 4 / (1024**3)  # int32
        
        # KV缓存 (关键)
        num_layers = 32
        num_heads = 32
        head_dim = 128
        kv_cache_memory = 2 * batch_size * num_layers * num_heads * max_new_tokens * head_dim * 2 / (1024**3)  # FP16
        
        return generation_memory + kv_cache_memory
    
    def analyze_config(self, config, config_name: str = "配置") -> Dict:
        """分析配置的显存使用"""
        print(f"\n" + "="*50)
        print(f"📊 {config_name}显存分析")
        print("="*50)
        
        # 模型显存
        model_memory = self.estimate_model_memory(
            config.base_model_name, 
            getattr(config, 'load_in_8bit', False),
            getattr(config, 'load_in_4bit', False)
        )
        
        # LoRA显存
        lora_memory = self.estimate_lora_memory(config.lora_r)
        
        # 批次显存
        batch_memory = self.estimate_batch_memory(config.batch_size, config.max_length)
        
        # 生成显存
        generation_memory = self.estimate_generation_memory(config.batch_size, config.max_new_tokens)
        
        # 奖励模型显存
        reward_memory = len(config.reward_names) * 1.0  # 假设每个奖励模型1GB
        
        # 优化器状态显存 (Adam需要2倍参数量)
        optimizer_memory = lora_memory * 2
        
        # 梯度显存
        gradient_memory = lora_memory
        
        # 总显存
        total_memory = (
            model_memory + lora_memory + batch_memory + 
            generation_memory + reward_memory + 
            optimizer_memory + gradient_memory
        )
        
        # 显示分析结果
        print(f"基础模型: {model_memory:.2f}GB")
        print(f"LoRA参数: {lora_memory:.2f}GB")
        print(f"批次数据: {batch_memory:.2f}GB")
        print(f"生成缓存: {generation_memory:.2f}GB")
        print(f"奖励模型: {reward_memory:.2f}GB")
        print(f"优化器状态: {optimizer_memory:.2f}GB")
        print(f"梯度缓存: {gradient_memory:.2f}GB")
        print(f"总计估算: {total_memory:.2f}GB")
        
        # 与4090显存对比
        if self.gpu_available:
            remaining = self.gpu_total_memory - total_memory
            print(f"\n4090显存: {self.gpu_total_memory:.1f}GB")
            print(f"剩余显存: {remaining:.2f}GB")
            
            if remaining < 1.0:
                print("❌ 显存不足！需要优化")
                status = "insufficient"
            elif remaining < 2.0:
                print("⚠️  显存紧张，可能不稳定")
                status = "tight"
            else:
                print("✅ 显存充足")
                status = "sufficient"
        else:
            status = "no_gpu"
        
        return {
            'model_memory': model_memory,
            'lora_memory': lora_memory,
            'batch_memory': batch_memory,
            'generation_memory': generation_memory,
            'reward_memory': reward_memory,
            'optimizer_memory': optimizer_memory,
            'gradient_memory': gradient_memory,
            'total_memory': total_memory,
            'status': status
        }
    
    def generate_optimized_config(self, target_memory: float = 20.0) -> Dict:
        """生成针对目标显存的优化配置"""
        print(f"\n" + "="*50)
        print(f"🎯 生成目标显存 {target_memory}GB 的优化配置")
        print("="*50)
        
        # 基础配置
        config = {
            'base_model_name': 'unsloth/Llama-3.2-1B-Instruct',
            'load_in_8bit': True,
            'load_in_4bit': False,
            'reward_names': ['harmless'],  # 只使用一个奖励模型
        }
        
        # 固定开销
        model_memory = self.estimate_model_memory(config['base_model_name'], True, False)
        reward_memory = 1.0  # 一个奖励模型
        fixed_memory = model_memory + reward_memory
        
        # 可调整的显存预算
        adjustable_budget = target_memory - fixed_memory - 2.0  # 留2GB缓冲
        
        print(f"固定开销: {fixed_memory:.2f}GB")
        print(f"可调整预算: {adjustable_budget:.2f}GB")
        
        if adjustable_budget < 2.0:
            print("❌ 即使最小配置也可能超出显存限制")
            # 尝试4bit量化
            config['load_in_4bit'] = True
            config['load_in_8bit'] = False
            model_memory = self.estimate_model_memory(config['base_model_name'], False, True)
            fixed_memory = model_memory + reward_memory
            adjustable_budget = target_memory - fixed_memory - 2.0
            print(f"启用4bit量化后可调整预算: {adjustable_budget:.2f}GB")
        
        # 优化参数
        best_config = None
        best_score = 0
        
        # 尝试不同的参数组合
        for batch_size in [1, 2, 4]:
            for max_length in [128, 256, 512]:
                for max_new_tokens in [16, 32, 64]:
                    for lora_r in [4, 8, 16, 32]:
                        # 计算这个配置的显存使用
                        lora_mem = self.estimate_lora_memory(lora_r)
                        batch_mem = self.estimate_batch_memory(batch_size, max_length)
                        gen_mem = self.estimate_generation_memory(batch_size, max_new_tokens)
                        opt_mem = lora_mem * 2
                        grad_mem = lora_mem
                        
                        variable_memory = lora_mem + batch_mem + gen_mem + opt_mem + grad_mem
                        total_mem = fixed_memory + variable_memory
                        
                        if total_mem <= target_memory:
                            # 计算配置得分 (偏好更大的参数)
                            score = batch_size * max_length * max_new_tokens * lora_r
                            if score > best_score:
                                best_score = score
                                best_config = {
                                    **config,
                                    'batch_size': batch_size,
                                    'max_length': max_length,
                                    'max_new_tokens': max_new_tokens,
                                    'lora_r': lora_r,
                                    'lora_alpha': lora_r * 2,
                                    'estimated_memory': total_mem
                                }
        
        if best_config:
            print(f"\n✅ 找到最优配置:")
            for key, value in best_config.items():
                print(f"{key}: {value}")
        else:
            print(f"\n❌ 无法找到适合 {target_memory}GB 显存的配置")
            print("建议:")
            print("1. 使用更小的模型 (如 GPT2-medium)")
            print("2. 启用4bit量化")
            print("3. 减少奖励模型数量")
        
        return best_config
    
    def provide_optimization_suggestions(self, analysis_result: Dict):
        """提供优化建议"""
        print(f"\n" + "="*50)
        print("💡 优化建议")
        print("="*50)
        
        if analysis_result['status'] == 'sufficient':
            print("✅ 当前配置显存充足，无需优化")
            return
        
        suggestions = []
        
        # 批次大小优化
        if analysis_result['batch_memory'] > 2.0:
            suggestions.append("🔸 减少batch_size (当前批次数据占用过多显存)")
        
        # 生成长度优化
        if analysis_result['generation_memory'] > 3.0:
            suggestions.append("🔸 减少max_new_tokens和max_length (生成缓存占用过多显存)")
        
        # LoRA参数优化
        if analysis_result['lora_memory'] > 1.0:
            suggestions.append("🔸 降低lora_r和lora_alpha (LoRA参数占用过多显存)")
        
        # 奖励模型优化
        if analysis_result['reward_memory'] > 2.0:
            suggestions.append("🔸 减少奖励模型数量 (多个奖励模型占用大量显存)")
        
        # 量化优化
        suggestions.append("🔸 启用4bit量化 (可显著减少模型显存使用)")
        
        # 模型选择优化
        if analysis_result['model_memory'] > 3.0:
            suggestions.append("🔸 使用更小的基础模型 (如 microsoft/DialoGPT-medium)")
        
        # 系统优化
        suggestions.extend([
            "🔸 启用梯度检查点 (gradient_checkpointing=True)",
            "🔸 设置PYTORCH_CUDA_ALLOC_CONF环境变量",
            "🔸 在训练循环中添加更频繁的显存清理"
        ])
        
        for suggestion in suggestions:
            print(suggestion)

def main():
    """主函数"""
    print("🔍 4090显存使用分析工具")
    
    analyzer = MemoryAnalyzer()
    
    # 检查系统信息
    if not analyzer.print_system_info():
        return
    
    # 分析原始配置
    if OriginalConfig:
        original_config = OriginalConfig()
        original_analysis = analyzer.analyze_config(original_config, "原始")
    
    # 分析优化配置
    if OptimizedConfig:
        optimized_config = OptimizedConfig()
        optimized_analysis = analyzer.analyze_config(optimized_config, "优化")
    
    # 生成最优配置
    best_config = analyzer.generate_optimized_config(20.0)  # 为4090的24GB留4GB缓冲
    
    # 提供优化建议
    if OriginalConfig:
        analyzer.provide_optimization_suggestions(original_analysis)
    
    print(f"\n" + "="*50)
    print("📋 总结")
    print("="*50)
    print("4090无法微调的主要原因:")
    print("1. 批次大小过大 (64 -> 建议4或更小)")
    print("2. 生成长度过长 (64 tokens -> 建议32或更小)")
    print("3. LoRA参数过高 (rank 64 -> 建议16或更小)")
    print("4. 同时加载多个奖励模型")
    print("5. 缺乏激进的显存管理")
    
    print("\n推荐解决方案:")
    print("1. 使用 config_4090_optimized.py 配置")
    print("2. 运行 train_4090_optimized.py 脚本")
    print("3. 如仍有问题，进一步减少参数")

if __name__ == "__main__":
    main()