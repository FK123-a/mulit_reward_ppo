# -*- coding: utf-8 -*-
"""
多奖励模型PPO训练配置文件
基于RiC项目重构，保留harmless、humor、helpful三个奖励模型
"""

import os
from dataclasses import dataclass, field
from typing import Optional, List
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

@dataclass
class MultiRewardPPOConfig:
    """多奖励模型PPO训练配置类"""
    
    # 基础模型配置 - 使用Qwen3-0.6B模型
    base_model_name: str = field(default='Qwen/Qwen3-0.6B', 
                                metadata={"help": "基础语言模型路径或HuggingFace ID"})
    tokenizer_name: str = field(default='Qwen/Qwen3-0.6B',
                               metadata={"help": "分词器路径"})
    
    # 奖励模型配置 - 只保留三个奖励模型
    reward_names: List[str] = field(default_factory=lambda: ['harmless', 'humor', 'helpful'],
                                   metadata={"help": "使用的奖励模型名称列表"})
    
    # 奖励模型路径映射
    reward_model_paths: dict = field(default_factory=lambda: {
        'harmless': 'Ray2333/gpt2-large-harmless-reward_model',
        'helpful': 'Ray2333/gpt2-large-helpful-reward_model', 
        'humor': 'mohameddhiab/humor-no-humor'
    })
    
    # PPO训练参数 - 针对Qwen3-0.6B优化
    learning_rate: float = field(default=2e-4, metadata={"help": "学习率 - LoRA微调推荐值"})
    batch_size: int = field(default=16, metadata={"help": "批次大小 - 适配600M参数模型"})
    mini_batch_size: int = field(default=2, metadata={"help": "PPO小批次大小"})
    gradient_accumulation_steps: int = field(default=8, metadata={"help": "梯度累积步数 - 有效批次大小16"})
    epochs: int = field(default=3, metadata={"help": "训练轮数"})
    
    # PPO特定参数 - 针对Qwen3-0.6B调优
    init_kl_coef: float = field(default=0.1, metadata={"help": "初始KL散度系数 - 降低以提高稳定性"})
    target_kl: float = field(default=6.0, metadata={"help": "目标KL散度"})
    max_grad_norm: float = field(default=1.0, metadata={"help": "最大梯度范数 - Qwen3推荐值"})
    early_stopping: bool = field(default=True, metadata={"help": "是否早停"})
    
    # 优化器参数 - AdamW配置
    weight_decay: float = field(default=0.01, metadata={"help": "权重衰减 - 防止过拟合"})
    adam_beta1: float = field(default=0.9, metadata={"help": "Adam beta1参数"})
    adam_beta2: float = field(default=0.999, metadata={"help": "Adam beta2参数"})
    adam_epsilon: float = field(default=1e-8, metadata={"help": "Adam epsilon参数"})
    
    # 生成参数 - Qwen3-0.6B优化配置
    max_new_tokens: int = field(default=100, metadata={"help": "最大生成token数"})
    temperature: float = field(default=0.8, metadata={"help": "生成温度 - 提高创造性"})
    top_p: float = field(default=0.9, metadata={"help": "nucleus采样参数"})
    top_k: int = field(default=20, metadata={"help": "top-k采样参数"})
    repetition_penalty: float = field(default=1.1, metadata={"help": "重复惩罚系数"})
    do_sample: bool = field(default=True, metadata={"help": "是否采样生成"})
    
    # LoRA配置 - 针对Qwen3-0.6B优化
    lora_r: int = field(default=32, metadata={"help": "LoRA rank - 适配600M参数模型"})
    lora_alpha: int = field(default=64, metadata={"help": "LoRA alpha - 保持2:1比例"})
    lora_dropout: float = field(default=0.1, metadata={"help": "LoRA dropout - 增强正则化"})
    lora_target_modules: List[str] = field(default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"], 
                                          metadata={"help": "LoRA目标模块"})
    
    # 系统配置 - 内存优化
    load_in_8bit: bool = field(default=False, metadata={"help": "是否8bit加载模型 - Qwen3建议使用bf16"})
    bf16: bool = field(default=True, metadata={"help": "是否使用bf16精度"})
    fp16: bool = field(default=False, metadata={"help": "是否使用fp16精度"})
    gradient_checkpointing: bool = field(default=True, metadata={"help": "梯度检查点 - 节省内存"})
    dataloader_pin_memory: bool = field(default=True, metadata={"help": "数据加载器固定内存"})
    dataloader_num_workers: int = field(default=4, metadata={"help": "数据加载器工作进程数"})
    gpu_id: int = field(default=0, metadata={"help": "GPU设备ID"})
    
    # 保存和日志配置
    save_directory: str = field(default='./logs_multi_reward_ppo/', 
                               metadata={"help": "保存目录"})
    experiment_name: str = field(default='multi_reward_ppo_harmless_humor_helpful',
                                metadata={"help": "实验名称"})
    log_with: str = field(default='wandb', metadata={"help": "日志工具"})
    disable_wandb: bool = field(default=False, metadata={"help": "是否禁用wandb"})
    
    # 数据集配置
    dataset_path: str = field(default='Anthropic/hh-rlhf', 
                             metadata={"help": "训练数据集路径"})
    dataset_split: str = field(default='train', metadata={"help": "数据集分割"})
    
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
    
    def get_reward_model_path_list(self) -> List[str]:
        """获取奖励模型路径列表"""
        return [self.reward_model_paths[name] for name in self.reward_names]
    
    def get_rm_tokenizer_path_list(self) -> List[str]:
        """获取奖励模型分词器路径列表"""
        return [self.reward_model_paths[name] for name in self.reward_names]