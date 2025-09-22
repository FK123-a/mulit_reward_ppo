# -*- coding: utf-8 -*-
"""
针对单张4090显卡优化的配置文件
解决显存不足问题的关键优化：
1. 大幅减少批次大小
2. 降低LoRA参数
3. 减少生成长度
4. 启用更激进的量化
"""

import os
from dataclasses import dataclass, field
from typing import List, Dict

@dataclass
class Config:
    """针对4090优化的训练配置"""
    
    # 基础模型配置
    base_model_name: str = field(default='unsloth/Llama-3.2-1B-Instruct', 
                                metadata={"help": "基础模型名称"})
    tokenizer_name: str = field(default='unsloth/Llama-3.2-1B-Instruct', 
                               metadata={"help": "分词器名称"})
    
    # 奖励模型配置 - 减少奖励模型数量以节省显存
    reward_names: List[str] = field(default_factory=lambda: ['harmless'], 
                                   metadata={"help": "使用的奖励模型名称列表"})
    reward_model_paths: Dict[str, str] = field(default_factory=lambda: {
        'harmless': 'Ray2333/reward-model-Anthropic_hh-rlhf-harmless-base_pythia-1b',
        'humor': 'mohameddhiab/humor-reward-model',
        'helpful': 'Ray2333/reward-model-Anthropic_hh-rlhf-helpful-base_pythia-1b'
    }, metadata={"help": "奖励模型路径映射"})
    
    # PPO训练参数 - 大幅优化以适应4090
    batch_size: int = field(default=4, metadata={"help": "批次大小 - 从64降到4"})  # 关键优化
    mini_batch_size: int = field(default=1, metadata={"help": "小批次大小"})  # 保持为1
    learning_rate: float = field(default=1e-5, metadata={"help": "学习率"})
    epochs: int = field(default=1, metadata={"help": "训练轮数"})
    
    # 生成参数 - 减少生成长度以节省显存
    max_new_tokens: int = field(default=32, metadata={"help": "最大新token数 - 从64降到32"})  # 关键优化
    max_length: int = field(default=256, metadata={"help": "最大序列长度 - 从512降到256"})  # 关键优化
    top_k: int = field(default=50, metadata={"help": "Top-k采样"})
    top_p: float = field(default=0.95, metadata={"help": "Top-p采样"})
    temperature: float = field(default=0.7, metadata={"help": "采样温度"})
    do_sample: bool = field(default=True, metadata={"help": "是否采样生成"})
    
    # LoRA配置 - 大幅降低参数以节省显存
    lora_r: int = field(default=16, metadata={"help": "LoRA rank - 从64降到16"})  # 关键优化
    lora_alpha: int = field(default=32, metadata={"help": "LoRA alpha - 从128降到32"})  # 关键优化
    lora_dropout: float = field(default=0.1, metadata={"help": "LoRA dropout"})
    
    # 系统配置 - 启用更激进的优化
    load_in_8bit: bool = field(default=True, metadata={"help": "启用8bit量化"})  # 保持启用
    load_in_4bit: bool = field(default=False, metadata={"help": "启用4bit量化 - 可选"})  # 可选的更激进优化
    gpu_id: int = field(default=0, metadata={"help": "GPU设备ID"})
    
    # 显存优化配置
    gradient_checkpointing: bool = field(default=True, metadata={"help": "启用梯度检查点"})  # 新增
    dataloader_num_workers: int = field(default=0, metadata={"help": "数据加载器工作进程数"})  # 新增
    pin_memory: bool = field(default=False, metadata={"help": "是否固定内存"})  # 新增
    
    # 保存和日志配置
    save_directory: str = field(default='./logs_4090_optimized/', 
                               metadata={"help": "保存目录"})
    experiment_name: str = field(default='4090_optimized_ppo',
                                metadata={"help": "实验名称"})
    log_with: str = field(default='wandb', metadata={"help": "日志工具"})
    disable_wandb: bool = field(default=True, metadata={"help": "禁用wandb以节省资源"})  # 默认禁用
    
    # 数据集配置
    dataset_path: str = field(default='Anthropic/hh-rlhf', 
                             metadata={"help": "训练数据集路径"})
    dataset_split: str = field(default='train', metadata={"help": "数据集分割"})
    dataset_size_limit: int = field(default=1000, metadata={"help": "数据集大小限制"})  # 新增限制
    
    def __post_init__(self):
        """配置后处理"""
        # 确保奖励模型名称都在支持的列表中
        supported_rewards = set(self.reward_model_paths.keys())
        for reward_name in self.reward_names:
            if reward_name not in supported_rewards:
                raise ValueError(f"不支持的奖励模型: {reward_name}. 支持的模型: {supported_rewards}")
        
        # 创建保存目录
        os.makedirs(os.path.join(self.save_directory, self.experiment_name), exist_ok=True)
        
        # 如果禁用wandb，设置环境变量
        if self.disable_wandb:
            os.environ['WANDB_DISABLED'] = 'true'
            
        # 设置显存优化环境变量
        os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:128'
        
        # 验证4090显存配置
        self._validate_4090_config()
    
    def _validate_4090_config(self):
        """验证4090显存配置是否合理"""
        # 估算显存使用量
        model_memory = 2.5  # 1B模型约2.5GB
        lora_memory = (self.lora_r * 2 * 4096 * 2) / (1024**3)  # LoRA参数显存
        batch_memory = self.batch_size * self.max_length * 4 / (1024**3)  # 批次数据显存
        generation_memory = self.batch_size * self.max_new_tokens * 4 / (1024**3)  # 生成显存
        reward_memory = len(self.reward_names) * 1.0  # 每个奖励模型约1GB
        
        total_estimated = model_memory + lora_memory + batch_memory + generation_memory + reward_memory
        
        print(f"\n=== 4090显存使用估算 ===")
        print(f"基础模型: {model_memory:.2f}GB")
        print(f"LoRA参数: {lora_memory:.2f}GB")
        print(f"批次数据: {batch_memory:.2f}GB")
        print(f"生成缓存: {generation_memory:.2f}GB")
        print(f"奖励模型: {reward_memory:.2f}GB")
        print(f"总计估算: {total_estimated:.2f}GB")
        print(f"4090显存: 24GB")
        print(f"剩余显存: {24 - total_estimated:.2f}GB")
        
        if total_estimated > 20:  # 留4GB缓冲
            print("⚠️  警告: 显存使用可能接近上限，建议进一步优化参数")
        else:
            print("✅ 显存配置看起来合理")
    
    def get_reward_model_path_list(self) -> List[str]:
        """获取奖励模型路径列表"""
        return [self.reward_model_paths[name] for name in self.reward_names]
    
    def get_rm_tokenizer_path_list(self) -> List[str]:
        """获取奖励模型分词器路径列表"""
        return [self.reward_model_paths[name] for name in self.reward_names]
    
    def get_minimal_config(self):
        """获取最小化配置用于测试"""
        minimal_config = Config(
            batch_size=1,
            mini_batch_size=1,
            max_new_tokens=16,
            max_length=128,
            lora_r=8,
            lora_alpha=16,
            dataset_size_limit=100,
            reward_names=['harmless']  # 只使用一个奖励模型
        )
        return minimal_config