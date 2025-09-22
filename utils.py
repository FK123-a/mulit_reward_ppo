# -*- coding: utf-8 -*-
"""
工具函数模块
包含数据处理、模型加载、指令模板等辅助功能
"""

import torch
import gc
from transformers import AutoTokenizer
from datasets import load_dataset, Dataset
from typing import List, Dict, Any, Optional
import json
import os

def clean_gpu_memory():
    """清理GPU内存"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

def print_trainable_parameters(model):
    """打印模型可训练参数信息"""
    trainable_params = 0
    all_param = 0
    for _, param in model.named_parameters():
        all_param += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
    
    print(f"可训练参数: {trainable_params:,} || 总参数: {all_param:,} || 可训练比例: {100 * trainable_params / all_param:.2f}%")

def load_main_tokenizer(tokenizer_name: str):
    """加载主模型分词器"""
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    
    # 设置特殊token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    return tokenizer

def save_configs(config_dict: Dict[str, Any], save_path: str):
    """保存配置到文件"""
    os.makedirs(save_path, exist_ok=True)
    
    config_file = os.path.join(save_path, 'config.json')
    with open(config_file, 'w', encoding='utf-8') as f:
        json.dump(config_dict, f, indent=2, ensure_ascii=False, default=str)
    
    print(f"配置已保存到: {config_file}")

class Instructions:
    """助手任务的指令模板"""
    
    response_split = "\n\nAssistant:"
    
    @staticmethod
    def get_input(text: str) -> str:
        """提取输入部分（查询）"""
        if "\n\nAssistant:" in text:
            return text.split("\n\nAssistant:")[0].strip()
        return text.strip()
    
    @staticmethod
    def get_response(text: str) -> str:
        """提取响应部分"""
        if "\n\nAssistant:" in text:
            response = text.split("\n\nAssistant:")[1].strip()
            # 清理响应
            response = response.split('\n\nHuman:')[0].strip()
            response = response.split('\nHuman:')[0].strip()
            return response
        return ""

class Instructions_summary:
    """摘要任务的指令模板"""
    
    response_split = "\n\nTL;DR:"
    
    @staticmethod
    def get_input(text: str) -> str:
        """提取输入部分（原文）"""
        if "\n\nTL;DR:" in text:
            return text.split("\n\nTL;DR:")[0].strip()
        return text.strip()
    
    @staticmethod
    def get_response(text: str) -> str:
        """提取响应部分（摘要）"""
        if "\n\nTL;DR:" in text:
            return text.split("\n\nTL;DR:")[1].strip()
        return ""
    
    @staticmethod
    def get_post(text: str) -> str:
        """获取原文（用于faithful奖励模型）"""
        return Instructions_summary.get_input(text)

def build_dataset(dataset_path: str, 
                 tokenizer, 
                 rm_tokenizer, 
                 split: str = 'train',
                 max_samples: Optional[int] = None) -> Dataset:
    """
    构建助手任务数据集
    
    Args:
        dataset_path: 数据集路径
        tokenizer: 主模型分词器
        rm_tokenizer: 奖励模型分词器
        split: 数据集分割
        max_samples: 最大样本数
        
    Returns:
        处理后的数据集
    """
    print(f"加载数据集: {dataset_path}, 分割: {split}")
    
    # 加载原始数据集
    dataset = load_dataset(dataset_path, split=split)
    
    if max_samples is not None:
        dataset = dataset.select(range(min(max_samples, len(dataset))))
    
    def process_example(example):
        """处理单个样本"""
        # 对于HH-RLHF数据集，选择chosen作为正例
        if 'chosen' in example:
            text = example['chosen']
        else:
            text = example.get('text', '')
        
        # 提取查询和响应
        query = Instructions.get_input(text)
        response = Instructions.get_response(text)
        
        # 分词查询部分
        query_tokens = tokenizer.encode(query, add_special_tokens=False)
        
        return {
            'query': query,
            'response': response,
            'input_ids': query_tokens,
            'text': text
        }
    
    # 处理数据集
    processed_dataset = dataset.map(process_example, remove_columns=dataset.column_names)
    
    # 过滤空样本
    processed_dataset = processed_dataset.filter(lambda x: len(x['query']) > 0 and len(x['response']) > 0)
    
    print(f"处理后的数据集大小: {len(processed_dataset)}")
    return processed_dataset

def build_dataset_summary(dataset_path: str,
                         tokenizer,
                         rm_tokenizer, 
                         split: str = 'train',
                         max_samples: Optional[int] = None) -> Dataset:
    """
    构建摘要任务数据集
    
    Args:
        dataset_path: 数据集路径
        tokenizer: 主模型分词器
        rm_tokenizer: 奖励模型分词器
        split: 数据集分割
        max_samples: 最大样本数
        
    Returns:
        处理后的数据集
    """
    print(f"加载摘要数据集: {dataset_path}, 分割: {split}")
    
    # 加载原始数据集
    dataset = load_dataset(dataset_path, split=split)
    
    if max_samples is not None:
        dataset = dataset.select(range(min(max_samples, len(dataset))))
    
    def process_example(example):
        """处理单个样本"""
        # 构建摘要格式的文本
        post = example.get('post', example.get('text', ''))
        summary = example.get('summary', '')
        
        text = f"{post}\n\nTL;DR: {summary}"
        
        # 提取查询和响应
        query = Instructions_summary.get_input(text)
        response = Instructions_summary.get_response(text)
        
        # 分词查询部分
        query_tokens = tokenizer.encode(query, add_special_tokens=False)
        
        return {
            'query': query,
            'response': response,
            'input_ids': query_tokens,
            'text': text
        }
    
    # 处理数据集
    processed_dataset = dataset.map(process_example, remove_columns=dataset.column_names)
    
    # 过滤空样本
    processed_dataset = processed_dataset.filter(lambda x: len(x['query']) > 0 and len(x['response']) > 0)
    
    print(f"处理后的摘要数据集大小: {len(processed_dataset)}")
    return processed_dataset

def clean_response_text(response: str) -> str:
    """
    清理生成的响应文本
    
    Args:
        response: 原始响应文本
        
    Returns:
        清理后的响应文本
    """
    # 移除特殊token
    response = response.strip('[PAD] ')
    response = response.strip('<unk>')
    response = response.strip('<s>').strip('</s>')
    
    # 截断多轮对话
    response = response.split('\n\nHuman:')[0].strip()
    response = response.split('\nHuman:')[0].strip()
    response = response.split('\n\nAssistant:')[0].strip()
    response = response.split('\nAssistant:')[0].strip()
    
    # 移除其他分隔符
    response = response.split('###')[0].strip()
    response = response.split('\n\n\n')[0].strip()
    
    return response

def merge_dataset(*datasets) -> Dataset:
    """
    合并多个数据集
    
    Args:
        *datasets: 要合并的数据集
        
    Returns:
        合并后的数据集
    """
    if len(datasets) == 1:
        return datasets[0]
    
    # 获取所有样本
    all_samples = []
    for dataset in datasets:
        if dataset is not None:
            all_samples.extend(list(dataset))
    
    # 创建新数据集
    if all_samples:
        return Dataset.from_list(all_samples)
    else:
        return Dataset.from_dict({'query': [], 'response': [], 'input_ids': [], 'text': []})