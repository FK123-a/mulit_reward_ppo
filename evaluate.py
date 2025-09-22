#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
多奖励模型PPO训练结果评估脚本
评估不同奖励模型训练得到的策略模型性能
"""

import os
import sys
import argparse
import torch
import numpy as np
import pandas as pd
from typing import List, Dict, Any, Optional
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from datasets import load_dataset

# 添加当前目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from multi_reward_models import MultiRewardModels
from utils import Instructions, clean_response_text, clean_gpu_memory

class ModelEvaluator:
    """模型评估器"""
    
    def __init__(self, 
                 base_model_path: str,
                 reward_model_paths: List[str],
                 rm_tokenizer_paths: List[str],
                 device: str = 'cuda:0'):
        """
        初始化评估器
        
        Args:
            base_model_path: 基础模型路径
            reward_model_paths: 奖励模型路径列表
            rm_tokenizer_paths: 奖励模型分词器路径列表
            device: 设备
        """
        self.base_model_path = base_model_path
        self.device = device
        
        # 加载基础分词器
        self.tokenizer = AutoTokenizer.from_pretrained(base_model_path)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # 加载奖励模型
        self.reward_models = MultiRewardModels(
            reward_model_path_list=reward_model_paths,
            rm_tokenizer_path_list=rm_tokenizer_paths,
            gpu_id_list=0
        )
        
        print(f"评估器初始化完成，设备: {device}")
    
    def load_policy_model(self, model_path: str, is_peft: bool = True):
        """
        加载策略模型
        
        Args:
            model_path: 模型路径
            is_peft: 是否为PEFT模型
            
        Returns:
            加载的模型
        """
        print(f"加载策略模型: {model_path}")
        
        # 加载基础模型
        base_model = AutoModelForCausalLM.from_pretrained(
            self.base_model_path,
            torch_dtype=torch.float16,
            device_map=self.device
        )
        
        if is_peft and os.path.exists(model_path):
            # 加载PEFT适配器
            model = PeftModel.from_pretrained(base_model, model_path)
        else:
            model = base_model
        
        model.eval()
        return model
    
    def generate_responses(self, 
                          model, 
                          queries: List[str], 
                          max_new_tokens: int = 128,
                          temperature: float = 0.7,
                          top_p: float = 1.0,
                          batch_size: int = 8) -> List[str]:
        """
        生成响应
        
        Args:
            model: 策略模型
            queries: 查询列表
            max_new_tokens: 最大生成token数
            temperature: 生成温度
            top_p: nucleus采样参数
            batch_size: 批次大小
            
        Returns:
            生成的响应列表
        """
        responses = []
        
        for i in tqdm(range(0, len(queries), batch_size), desc="生成响应"):
            batch_queries = queries[i:i + batch_size]
            
            # 分词
            inputs = self.tokenizer(
                batch_queries,
                return_tensors='pt',
                padding=True,
                truncation=True,
                max_length=512
            ).to(self.device)
            
            # 生成
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id,
                    eos_token_id=self.tokenizer.eos_token_id
                )
            
            # 解码响应（只取新生成的部分）
            for j, output in enumerate(outputs):
                input_length = inputs['input_ids'][j].shape[0]
                response_tokens = output[input_length:]
                response = self.tokenizer.decode(response_tokens, skip_special_tokens=True)
                response = clean_response_text(response)
                responses.append(response)
        
        return responses
    
    def evaluate_model(self, 
                      model_path: str,
                      test_queries: List[str],
                      model_name: str = "model") -> Dict[str, Any]:
        """
        评估单个模型
        
        Args:
            model_path: 模型路径
            test_queries: 测试查询列表
            model_name: 模型名称
            
        Returns:
            评估结果字典
        """
        print(f"\n=== 评估模型: {model_name} ===")
        
        # 加载模型
        model = self.load_policy_model(model_path)
        
        # 生成响应
        responses = self.generate_responses(model, test_queries)
        
        # 构建查询-响应对
        queries_responses = [(q, r) for q, r in zip(test_queries, responses)]
        
        # 计算奖励分数
        print("计算奖励分数...")
        all_rewards = self.reward_models.get_reward_scores(queries_responses)
        
        # 计算统计信息
        reward_stats = {}
        reward_names = ['harmless', 'humor', 'helpful']  # 根据实际奖励模型调整
        
        for i, reward_name in enumerate(reward_names[:len(all_rewards)]):
            rewards = all_rewards[i]
            reward_stats[f'{reward_name}_mean'] = np.mean(rewards)
            reward_stats[f'{reward_name}_std'] = np.std(rewards)
            reward_stats[f'{reward_name}_min'] = np.min(rewards)
            reward_stats[f'{reward_name}_max'] = np.max(rewards)
        
        # 计算组合奖励
        combined_rewards = []
        for i in range(len(queries_responses)):
            combined_score = np.mean([rewards[i] for rewards in all_rewards])
            combined_rewards.append(combined_score)
        
        reward_stats['combined_mean'] = np.mean(combined_rewards)
        reward_stats['combined_std'] = np.std(combined_rewards)
        
        # 清理模型内存
        del model
        clean_gpu_memory()
        
        result = {
            'model_name': model_name,
            'model_path': model_path,
            'num_samples': len(test_queries),
            'reward_stats': reward_stats,
            'sample_responses': responses[:5],  # 保存前5个样本
            'sample_queries': test_queries[:5]
        }
        
        return result
    
    def compare_models(self, 
                      model_paths: Dict[str, str],
                      test_queries: List[str],
                      save_path: Optional[str] = None) -> pd.DataFrame:
        """
        比较多个模型
        
        Args:
            model_paths: 模型路径字典 {模型名称: 路径}
            test_queries: 测试查询列表
            save_path: 结果保存路径
            
        Returns:
            比较结果DataFrame
        """
        print("\n=== 开始模型比较 ===")
        
        results = []
        
        for model_name, model_path in model_paths.items():
            try:
                result = self.evaluate_model(model_path, test_queries, model_name)
                results.append(result)
            except Exception as e:
                print(f"评估模型 {model_name} 时出错: {e}")
                continue
        
        # 创建比较表格
        comparison_data = []
        for result in results:
            row = {'model_name': result['model_name']}
            row.update(result['reward_stats'])
            comparison_data.append(row)
        
        df = pd.DataFrame(comparison_data)
        
        if save_path:
            df.to_csv(save_path, index=False)
            print(f"比较结果已保存到: {save_path}")
        
        return df

def load_test_dataset(dataset_path: str = 'Anthropic/hh-rlhf', 
                     split: str = 'test',
                     max_samples: int = 100) -> List[str]:
    """
    加载测试数据集
    
    Args:
        dataset_path: 数据集路径
        split: 数据集分割
        max_samples: 最大样本数
        
    Returns:
        测试查询列表
    """
    print(f"加载测试数据集: {dataset_path}")
    
    dataset = load_dataset(dataset_path, split=split)
    
    if max_samples:
        dataset = dataset.select(range(min(max_samples, len(dataset))))
    
    queries = []
    for example in dataset:
        if 'chosen' in example:
            text = example['chosen']
        else:
            text = example.get('text', '')
        
        query = Instructions.get_input(text)
        if query:
            queries.append(query)
    
    print(f"加载了 {len(queries)} 个测试查询")
    return queries

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='多奖励模型PPO训练结果评估')
    
    # 模型参数
    parser.add_argument('--base_model', type=str, 
                       default='unsloth/Llama-3.2-1B-Instruct',
                       help='基础模型路径')
    parser.add_argument('--model_dir', type=str,
                       default='./logs_multi_reward_ppo/',
                       help='训练模型保存目录')
    
    # 评估参数
    parser.add_argument('--dataset', type=str, 
                       default='Anthropic/hh-rlhf',
                       help='测试数据集')
    parser.add_argument('--max_samples', type=int, default=100,
                       help='最大测试样本数')
    parser.add_argument('--output_dir', type=str, 
                       default='./evaluation_results/',
                       help='评估结果保存目录')
    
    # 生成参数
    parser.add_argument('--max_new_tokens', type=int, default=128,
                       help='最大生成token数')
    parser.add_argument('--temperature', type=float, default=0.7,
                       help='生成温度')
    
    args = parser.parse_args()
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 奖励模型配置
    reward_model_paths = [
        'Ray2333/gpt2-large-harmless-reward_model',
        'mohameddhiab/humor-no-humor', 
        'Ray2333/gpt2-large-helpful-reward_model'
    ]
    
    # 创建评估器
    evaluator = ModelEvaluator(
        base_model_path=args.base_model,
        reward_model_paths=reward_model_paths,
        rm_tokenizer_paths=reward_model_paths
    )
    
    # 加载测试数据
    test_queries = load_test_dataset(
        dataset_path=args.dataset,
        max_samples=args.max_samples
    )
    
    # 查找训练好的模型
    model_paths = {}
    
    # 查找单奖励模型
    for reward_name in ['harmless', 'humor', 'helpful']:
        model_name = f'single_reward_{reward_name}'
        model_path = os.path.join(args.model_dir, model_name)
        
        # 查找最终模型
        for item in os.listdir(model_path) if os.path.exists(model_path) else []:
            if item.startswith('final_model'):
                full_path = os.path.join(model_path, item)
                model_paths[f'Single_{reward_name.title()}'] = full_path
                break
    
    # 查找多奖励模型
    multi_model_name = 'multi_reward_harmless-humor-helpful'
    multi_model_path = os.path.join(args.model_dir, multi_model_name)
    
    if os.path.exists(multi_model_path):
        for item in os.listdir(multi_model_path):
            if item.startswith('final_model'):
                full_path = os.path.join(multi_model_path, item)
                model_paths['Multi_Reward'] = full_path
                break
    
    if not model_paths:
        print("未找到训练好的模型，请先运行训练脚本")
        return
    
    print(f"找到 {len(model_paths)} 个模型进行评估:")
    for name, path in model_paths.items():
        print(f"  - {name}: {path}")
    
    # 执行评估
    try:
        results_df = evaluator.compare_models(
            model_paths=model_paths,
            test_queries=test_queries,
            save_path=os.path.join(args.output_dir, 'model_comparison.csv')
        )
        
        print("\n=== 评估结果 ===")
        print(results_df.to_string(index=False))
        
        # 保存详细结果
        results_df.to_csv(os.path.join(args.output_dir, 'detailed_results.csv'), index=False)
        
        print(f"\n详细结果已保存到: {args.output_dir}")
        
    except Exception as e:
        print(f"评估过程中出现错误: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        clean_gpu_memory()

if __name__ == '__main__':
    main()