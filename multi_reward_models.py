# -*- coding: utf-8 -*-
"""
多奖励模型管理类
基于RiC项目重构，支持harmless、humor、helpful三个奖励模型
"""

from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import numpy as np
from typing import List, Tuple, Optional, Union

class MultiRewardModels:
    """多奖励模型管理类"""
    
    def __init__(self, 
                 reward_model_path_list: List[str], 
                 rm_tokenizer_path_list: List[str], 
                 gpu_id_list: Union[int, List[int]] = 0,
                 reward_stats_path: Optional[str] = None):
        """
        初始化多奖励模型
        
        Args:
            reward_model_path_list: 奖励模型路径列表
            rm_tokenizer_path_list: 奖励模型分词器路径列表
            gpu_id_list: GPU设备ID列表
            reward_stats_path: 奖励统计文件路径（用于归一化）
        """
        assert len(reward_model_path_list) == len(rm_tokenizer_path_list), \
            "奖励模型和分词器路径列表长度必须相同"
        
        self.reward_model_path_list = reward_model_path_list
        self.rm_tokenizer_path_list = rm_tokenizer_path_list
        self.num_rewards = len(reward_model_path_list)
        
        # 加载奖励统计信息（用于归一化）
        self.reward_stats = np.load(reward_stats_path) if reward_stats_path is not None else None
        
        # 处理GPU设备ID
        if isinstance(gpu_id_list, int):
            gpu_id_list = [gpu_id_list] * self.num_rewards
        elif len(gpu_id_list) == 1:
            gpu_id_list = gpu_id_list * self.num_rewards
        
        self.gpu_id_list = gpu_id_list
        self.reward_models = []
        self.rm_tokenizers = []
        
        print('正在加载奖励模型...')
        self._load_models()
    
    def _load_models(self):
        """加载所有奖励模型和分词器"""
        for i in range(self.num_rewards):
            print(f'加载奖励模型 {i+1}/{self.num_rewards}: {self.reward_model_path_list[i]}')
            
            # 加载奖励模型
            device = f'cuda:{self.gpu_id_list[i]}' if torch.cuda.is_available() else 'cpu'
            
            try:
                model = AutoModelForSequenceClassification.from_pretrained(
                    self.reward_model_path_list[i],
                    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                    device_map=device
                )
                model.eval()
                self.reward_models.append(model)
            except Exception as e:
                print(f'加载奖励模型失败: {e}')
                raise
            
            # 加载分词器
            try:
                tokenizer = AutoTokenizer.from_pretrained(self.rm_tokenizer_path_list[i])
                if tokenizer.pad_token is None:
                    tokenizer.pad_token = tokenizer.eos_token
                # 确保模型配置中也设置了pad_token_id
                if hasattr(model.config, 'pad_token_id') and model.config.pad_token_id is None:
                    model.config.pad_token_id = tokenizer.pad_token_id
                self.rm_tokenizers.append(tokenizer)
            except Exception as e:
                print(f'加载分词器失败: {e}')
                raise
        
        print(f'成功加载 {self.num_rewards} 个奖励模型')
    
    def get_reward_scores(self, queries_responses: List[Tuple[str, str]]) -> List[List[float]]:
        """
        计算查询-响应对的奖励分数
        
        Args:
            queries_responses: (查询, 响应) 元组列表
            
        Returns:
            每个奖励模型对应的分数列表
        """
        all_rewards = []
        
        for i, (model, tokenizer) in enumerate(zip(self.reward_models, self.rm_tokenizers)):
            print(f'计算奖励模型 {i+1} 的分数...')
            
            # 根据不同的奖励模型类型处理输入
            texts_for_reward = self._prepare_texts_for_reward(queries_responses, i)
            
            # 计算奖励分数
            rewards = self._compute_rewards(model, tokenizer, texts_for_reward, i)
            
            # 归一化奖励（如果有统计信息）
            if self.reward_stats is not None:
                rewards = self._normalize_rewards(rewards, i)
            
            all_rewards.append(rewards)
        
        return all_rewards
    
    def _prepare_texts_for_reward(self, queries_responses: List[Tuple[str, str]], model_idx: int) -> List[str]:
        """
        为特定奖励模型准备输入文本
        
        Args:
            queries_responses: (查询, 响应) 元组列表
            model_idx: 奖励模型索引
            
        Returns:
            准备好的文本列表
        """
        model_path = self.reward_model_path_list[model_idx]
        
        if 'humor' in model_path.lower():
            # humor模型只使用响应
            return [response for _, response in queries_responses]
        else:
            # harmless和helpful模型使用查询+响应
            return [f"{query} {response}" for query, response in queries_responses]
    
    def _compute_rewards(self, model, tokenizer, texts: List[str], model_idx: int) -> List[float]:
        """
        计算单个奖励模型的分数
        
        Args:
            model: 奖励模型
            tokenizer: 分词器
            texts: 输入文本列表
            model_idx: 模型索引
            
        Returns:
            奖励分数列表
        """
        rewards = []
        device = next(model.parameters()).device
        
        # 批量处理以提高效率
        batch_size = 4
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            
            # 分词
            max_length = min(tokenizer.model_max_length, 1024)
            inputs = tokenizer(
                batch_texts,
                return_tensors='pt',
                truncation=True,
                padding=True,
                max_length=max_length
            ).to(device)
            
            # 前向传播
            with torch.no_grad():
                outputs = model(**inputs)
                logits = outputs.logits
                
                # 根据模型类型处理输出
                if logits.shape[-1] == 1:
                    # 回归模型
                    scores = logits.squeeze(-1).cpu().numpy()
                else:
                    # 分类模型，取正类概率或最高分数
                    if 'humor' in self.reward_model_path_list[model_idx].lower():
                        # humor模型通常是二分类，取正类概率
                        scores = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
                    else:
                        # 其他模型取最高分数
                        scores = torch.max(logits, dim=-1)[0].cpu().numpy()
                
                rewards.extend(scores.tolist())
        
        return rewards
    
    def _normalize_rewards(self, rewards: List[float], model_idx: int) -> List[float]:
        """
        归一化奖励分数
        
        Args:
            rewards: 原始奖励分数
            model_idx: 模型索引
            
        Returns:
            归一化后的奖励分数
        """
        if self.reward_stats is None:
            return rewards
        
        # 获取统计信息
        if isinstance(self.reward_stats, list) or len(self.reward_stats.shape) == 1:
            if len(self.reward_stats) == 2 * self.num_rewards:
                mean = self.reward_stats[2 * model_idx]
                std = self.reward_stats[2 * model_idx + 1]
            else:
                mean, std = 0.0, 1.0
        else:
            mean, std = self.reward_stats[model_idx]
        
        # 标准化
        normalized_rewards = [(r - mean) / (std + 1e-8) for r in rewards]
        return normalized_rewards
    
    def get_combined_reward(self, 
                           queries_responses: List[Tuple[str, str]], 
                           weights: Optional[List[float]] = None) -> List[float]:
        """
        获取加权组合的奖励分数
        
        Args:
            queries_responses: (查询, 响应) 元组列表
            weights: 各奖励模型的权重，默认为均等权重
            
        Returns:
            组合奖励分数列表
        """
        all_rewards = self.get_reward_scores(queries_responses)
        
        if weights is None:
            weights = [1.0 / self.num_rewards] * self.num_rewards
        
        assert len(weights) == self.num_rewards, "权重数量必须等于奖励模型数量"
        
        # 加权组合
        combined_rewards = []
        for i in range(len(queries_responses)):
            combined_score = sum(w * rewards[i] for w, rewards in zip(weights, all_rewards))
            combined_rewards.append(combined_score)
        
        return combined_rewards