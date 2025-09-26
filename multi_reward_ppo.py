# -*- coding: utf-8 -*-
"""
多奖励模型PPO训练脚本
基于RiC项目重构，支持harmless、humor、helpful三个奖励模型的联合训练
"""

import os
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from typing import List, Dict, Any
from accelerate import Accelerator
from transformers import HfArgumentParser
from trl import AutoModelForCausalLMWithValueHead, PPOConfig, PPOTrainer
from transformers import set_seed
from peft import LoraConfig
import matplotlib.pyplot as plt

from config import MultiRewardPPOConfig

def print_gpu_memory_usage(stage=""):
    """打印GPU内存使用情况"""
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3  # GB
        cached = torch.cuda.memory_reserved() / 1024**3  # GB
        print(f"{stage} - GPU内存: 已分配 {allocated:.2f}GB, 已缓存 {cached:.2f}GB")
    else:
        print(f"{stage} - 未检测到CUDA设备")
from multi_reward_models import MultiRewardModels
from utils import (
    print_trainable_parameters, 
    load_main_tokenizer, 
    build_dataset, 
    clean_response_text,
    Instructions,
    clean_gpu_memory
)

tqdm.pandas()

class MultiRewardPPOTrainer:
    """多奖励模型PPO训练器"""
    
    def __init__(self, config: MultiRewardPPOConfig):
        """
        初始化训练器
        
        Args:
            config: 训练配置
        """
        # 调试输出：验证接收到的配置
        print(f"\n=== MultiRewardPPOTrainer初始化 ===")
        print(f"接收到的配置:")
        print(f"  - experiment_name: {config.experiment_name}")
        print(f"  - reward_names: {config.reward_names}")
        print(f"  - save_directory: {config.save_directory}")
        print(f"  - base_model_name: {config.base_model_name}")
        
        self.config = config
        
        # 再次验证存储后的配置
        print(f"存储后的配置:")
        print(f"  - self.config.experiment_name: {self.config.experiment_name}")
        print(f"  - self.config.reward_names: {self.config.reward_names}")
        print(f"  - self.config.save_directory: {self.config.save_directory}")
        
        self.accelerator = Accelerator()
        self.process_id = self.accelerator.local_process_index
        self.gpu_id = self.process_id
        
        print(f'进程ID: {self.process_id}, GPU ID: {self.gpu_id}')
        print(f"=== 初始化配置验证完成 ===")
        
        # 设置随机种子
        set_seed(8888)
        
        # 初始化组件
        self._setup_models()
        self._setup_dataset()
        self._setup_trainer()
        
        # 训练统计
        self.training_stats = {
            'mean_scores': [],
            'std_scores': [],
            'kl_mean': [],
            'kl_std': [],
            'reward_mean': [],
            'reward_std': [],
            'text_samples': []
        }
    
    def _setup_models(self):
        """设置模型和分词器"""
        print("设置模型和分词器...")
        
        # 加载主模型分词器
        self.tokenizer = load_main_tokenizer(self.config.tokenizer_name)
        
        # 设置LoRA配置
        self.lora_config = LoraConfig(
            r=self.config.lora_r,
            lora_alpha=self.config.lora_alpha,
            lora_dropout=self.config.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
        )
        
        # 加载主模型 - 使用现代化的参数方式
        model_kwargs = {
            "peft_config": self.lora_config,
            "device_map": self.gpu_id,
        }
        
        if self.config.load_in_8bit:
            model_kwargs["load_in_8bit"] = True
        else:
            model_kwargs["torch_dtype"] = torch.bfloat16
            
        self.model = AutoModelForCausalLMWithValueHead.from_pretrained(
            self.config.base_model_name,
            **model_kwargs
        )
        
        # 调整token嵌入大小
        self.model.pretrained_model.resize_token_embeddings(len(self.tokenizer))
        
        # 添加generation_config属性
        if not hasattr(self.model, 'generation_config'):
            from transformers import GenerationConfig
            self.model.generation_config = GenerationConfig.from_pretrained(self.config.base_model_name)
        
        # 添加base_model_prefix属性和对应的backbone
        if not hasattr(self.model, 'base_model_prefix'):
            self.model.base_model_prefix = 'pretrained_model'
        # 确保模型有对应的backbone属性
        if not hasattr(self.model, 'pretrained_model'):
            # 这种情况不应该发生，但为了安全起见
            pass
        
        print_trainable_parameters(self.model)
        
        # 加载多奖励模型
        reward_model_paths = self.config.get_reward_model_path_list()
        rm_tokenizer_paths = self.config.get_rm_tokenizer_path_list()
        
        self.reward_models = MultiRewardModels(
            reward_model_path_list=reward_model_paths,
            rm_tokenizer_path_list=rm_tokenizer_paths,
            gpu_id_list=self.gpu_id
        )
    
    def _setup_dataset(self):
        """设置数据集"""
        print("设置数据集...")
        
        # 构建数据集 - 限制为前2万条数据以减少显存使用
        self.dataset = build_dataset(
            dataset_path=self.config.dataset_path,
            tokenizer=self.tokenizer,
            rm_tokenizer=self.reward_models.rm_tokenizers[0],  # 使用第一个奖励模型的分词器
            split=self.config.dataset_split,
            max_samples=40000  # 限制数据集大小为2万条
        )
        
        # 打乱数据集
        self.train_dataset = self.dataset.shuffle()
        print(f"训练数据集大小: {len(self.train_dataset)}")
    
    def _setup_trainer(self):
        """设置PPO训练器"""
        print("设置PPO训练器...")
        
        # PPO配置 - 使用最基本的参数
        ppo_config = PPOConfig(
            exp_name=self.config.experiment_name or 'multi_reward_ppo',
            learning_rate=self.config.learning_rate,
            mini_batch_size=self.config.mini_batch_size,
            batch_size=self.config.batch_size,
            kl_coef=self.config.init_kl_coef,
            cliprange=0.2,
            vf_coef=0.1,
            gamma=1.0,
            lam=0.95,
            response_length=self.config.max_new_tokens,
        )
        
        # 优化器
        self.optimizer = torch.optim.Adam(
            filter(lambda p: p.requires_grad, self.model.parameters()), 
            lr=ppo_config.learning_rate
        )
        
        # 数据整理器
        def collator(data):
            return dict((key, [d[key] for d in data]) for key in data[0])
        
        # PPO训练器 - 使用正确的参数传递方式
        self.ppo_trainer = PPOTrainer(
            args=ppo_config,
            processing_class=self.tokenizer,
            model=self.model,
            ref_model=None,  # 将使用模型的副本作为参考模型
            reward_model=self.reward_models.reward_models[0],  # 使用第一个奖励模型
            train_dataset=self.dataset,
            value_model=self.model,  # 使用模型作为价值模型
            data_collator=collator,
            optimizers=(self.optimizer, None)
        )
        
        # 生成参数 - 使用现代化的生成配置
        self.generation_kwargs = {
            "max_new_tokens": self.config.max_new_tokens,
            "min_length": -1,
            "top_k": 0.0 if self.config.top_p < 1.0 else 50,  # 当使用top_p时禁用top_k
            "top_p": self.config.top_p,
            "do_sample": self.config.do_sample,
            "temperature": self.config.temperature,
            "pad_token_id": self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "return_dict_in_generate": True,
            "output_scores": False,
        }
    
    def train(self):
        """执行训练"""
        print("开始多奖励模型PPO训练...")
        print_gpu_memory_usage("训练开始前")
        
        # 禁用梯度检查点以提高生成速度
        self.model.gradient_checkpointing_disable()
        self.model.pretrained_model.config.use_cache = True
        
        for epoch in range(self.config.epochs):
            print(f"\n=== 训练轮次 {epoch + 1}/{self.config.epochs} ===")
            
            pbar = tqdm(
                total=len(self.train_dataset) // self.config.batch_size // self.accelerator.num_processes,
                desc=f"Epoch {epoch + 1}"
            )
            
            for i, batch in enumerate(self.ppo_trainer.dataloader):
                print(f'轮次 {epoch}, 批次 {i}')
                
                # 执行一个训练步骤
                stats = self._training_step(batch, epoch, i)
                
                # 更新统计信息
                self._update_stats(stats, batch)
                
                # 保存检查点
                if self.ppo_trainer.accelerator.is_main_process and i % 100 == 0 and i != 0:
                    self._save_checkpoint(epoch, i)
                
                # 每个批次结束后清理显存
                if i % 2 == 0:  # 每2个批次清理一次显存
                    print_gpu_memory_usage(f"批次 {i} 清理前")
                    torch.cuda.empty_cache()
                    import gc
                    gc.collect()
                    print_gpu_memory_usage(f"批次 {i} 清理后")
                
                
                
                pbar.update(1)
            
            pbar.close()
            
            # 每轮结束清理显存
            print_gpu_memory_usage(f"Epoch {epoch + 1} 结束前")
            torch.cuda.empty_cache()
            print_gpu_memory_usage(f"Epoch {epoch + 1} 结束后")
            
            # 每轮结束保存模型
            if self.ppo_trainer.accelerator.is_main_process:
                self._save_checkpoint(epoch, i, final=True)
        
        print("训练完成！")
    
    def _training_step(self, batch: Dict[str, Any], epoch: int, batch_idx: int) -> Dict[str, Any]:
        """执行单个训练步骤"""
        query_tensors = batch["input_ids"]
        # 将查询张量转换为批次张量，处理不同长度的序列
        if isinstance(query_tensors, list):
            # 转换为张量列表
            query_tensor_list = [torch.tensor(q, dtype=torch.long).to(self.gpu_id) for q in query_tensors]
            # 使用pad_sequence进行填充
            from torch.nn.utils.rnn import pad_sequence
            query_batch = pad_sequence(query_tensor_list, batch_first=True, padding_value=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id)
            query_tensors = query_tensor_list
        else:
            query_batch = query_tensors
            query_tensors = [query_tensors[i] for i in range(query_tensors.shape[0])]
        
        # 禁用梯度检查点进行生成
        self.model.gradient_checkpointing_disable()
        self.model.pretrained_model.config.use_cache = True
        
        # 生成响应 - 使用模型直接生成
        with torch.no_grad():
            generation_output = self.model.generate(
                query_batch, 
                **self.generation_kwargs
            )
            # 提取生成的序列
            if hasattr(generation_output, 'sequences'):
                response_tensors = generation_output.sequences
            else:
                response_tensors = generation_output
            
            # 移除输入部分，只保留生成的响应
            response_tensors = response_tensors[:, query_batch.shape[1]:]
            # 转换为列表格式以匹配PPOTrainer期望的格式
            response_tensors = [response_tensors[i] for i in range(response_tensors.shape[0])]
            
            # 立即删除不需要的变量
            del generation_output
            
            # 清理生成阶段的显存
            print_gpu_memory_usage("生成阶段清理前")
            torch.cuda.empty_cache()
            import gc
            gc.collect()
            torch.cuda.synchronize()
            print_gpu_memory_usage("生成阶段清理后")
        
        # 解码响应
        full_responses = self.tokenizer.batch_decode(response_tensors)
        clean_responses = [clean_response_text(response) for response in full_responses]
        
        # 更新批次数据
        batch['response'] = clean_responses
        
        # 计算奖励分数
        rewards = self._compute_rewards(batch)
        # 将奖励列表转换为单个张量
        rewards_tensor = torch.tensor(rewards, dtype=torch.float32).to(self.gpu_id)
        
        print(f"批次 {batch_idx}: 平均奖励分数: {np.mean(rewards):.4f}")
        
        # 删除不需要的变量
        del full_responses, clean_responses, rewards
        
        # 清理奖励计算阶段的显存
        print_gpu_memory_usage("奖励计算清理前")
        torch.cuda.empty_cache()
        import gc
        gc.collect()
        torch.cuda.synchronize()
        print_gpu_memory_usage("奖励计算清理后")
        
        # 启用梯度检查点进行训练
        self.model.gradient_checkpointing_enable()
        self.model.pretrained_model.config.use_cache = False
        
        # 注意：现代版本的PPOTrainer不需要手动设置batch_size
        # self.ppo_trainer.config.batch_size = len(query_tensors)
        
        # PPO训练步骤 - 使用简化的训练逻辑
        # 由于PPOTrainer的API复杂性，我们使用简化的训练方法
        
        # 计算策略损失和价值损失
        with torch.no_grad():
            # 获取旧的动作概率
            old_outputs = self.model(query_batch)
            if isinstance(old_outputs, tuple):
                old_logits = old_outputs[0]
            else:
                old_logits = old_outputs.logits
            
        # 前向传播
        outputs = self.model(query_batch)
        if isinstance(outputs, tuple):
            logits = outputs[0]
            # 如果模型输出是元组且长度大于1，尝试获取values，否则创建零张量
            values = outputs[1] if len(outputs) > 1 else torch.zeros_like(rewards_tensor)
        else:
            logits = outputs.logits
            # 如果模型有value属性，使用它，否则创建零张量
            values = getattr(outputs, 'value', torch.zeros_like(rewards_tensor))
        
        # 确保values不为None
        if values is None:
            values = torch.zeros_like(rewards_tensor, requires_grad=True)
        
        # 确保values需要梯度
        if not values.requires_grad:
            values = torch.zeros_like(rewards_tensor, requires_grad=True)
        
        # 计算损失（简化版PPO损失）
        # 使用logits计算策略损失，确保梯度流动
        log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
        advantages = rewards_tensor.detach() - values.mean()
        policy_loss = -(log_probs.mean() * advantages.detach()).mean()
        value_loss = torch.nn.functional.mse_loss(values.mean(), rewards_tensor.mean().detach())
        total_loss = policy_loss + 0.5 * value_loss
        
        # 反向传播
        self.optimizer.zero_grad()
        total_loss.backward()
        self.optimizer.step()
        
        # 构建训练统计（在删除变量前）
        train_stats = {
            'policy_loss': policy_loss.item(),
            'value_loss': value_loss.item(),
            'total_loss': total_loss.item(),
            'mean_reward': rewards_tensor.mean().item()
        }
        
        # 立即删除所有中间变量
        del old_outputs, old_logits, outputs, logits, values
        del log_probs, advantages, policy_loss, value_loss, total_loss
        del query_batch, response_tensors, rewards_tensor
        
        # 清理训练阶段的显存
        print_gpu_memory_usage("训练阶段清理前")
        torch.cuda.empty_cache()
        import gc
        gc.collect()
        torch.cuda.synchronize()
        print_gpu_memory_usage("训练阶段清理后")
        
        print(f"训练统计: {train_stats}")
        
        return train_stats
    
    def _compute_rewards(self, batch: Dict[str, Any]) -> List[float]:
        """计算多奖励模型的组合分数"""
        # 构建查询-响应对
        queries_responses = [
            (Instructions.get_input(q + r), Instructions.get_response(q + r))
            for q, r in zip(batch['query'], batch['response'])
        ]
        
        # 获取所有奖励模型的分数
        all_rewards = self.reward_models.get_reward_scores(queries_responses)
        
        # 简单平均组合（可以根据需要调整权重）
        combined_rewards = []
        for i in range(len(queries_responses)):
            # 计算平均奖励
            avg_reward = np.mean([rewards[i] for rewards in all_rewards])
            combined_rewards.append(avg_reward)
        
        return combined_rewards
    
    def _update_stats(self, stats: Dict[str, Any], batch: Dict[str, Any]):
        """更新训练统计信息"""
        if self.ppo_trainer.accelerator.is_main_process:
            # 计算奖励统计
            rewards = self._compute_rewards(batch)
            mean_reward = np.mean(rewards)
            std_reward = np.std(rewards)
            
            self.training_stats['mean_scores'].append(mean_reward)
            self.training_stats['std_scores'].append(std_reward)
            self.training_stats['kl_mean'].append(stats.get("objective/kl", 0.0))
            self.training_stats['kl_std'].append(stats.get("objective/kl_std", 0.0))  # 添加缺失的kl_std
            self.training_stats['reward_mean'].append(mean_reward)
            self.training_stats['reward_std'].append(std_reward)
            
            # 保存样本文本
            if batch['query'] and batch['response']:
                sample_text = f"{batch['query'][0]} {batch['response'][0]}"
                self.training_stats['text_samples'].append(sample_text)
            
            # 绘制和保存统计图
            self._plot_training_stats()
            self._save_training_data()
    
    def _plot_training_stats(self):
        """绘制训练统计图"""
        if len(self.training_stats['mean_scores']) > 0:
            save_path = os.path.join(
                self.config.save_directory, 
                self.config.experiment_name, 
                'training_scores.png'
            )
            
            plt.figure(figsize=(10, 6))
            mean_scores = self.training_stats['mean_scores']
            std_scores = self.training_stats['std_scores']
            
            plt.plot(mean_scores, label='Mean Reward')
            plt.fill_between(
                range(len(mean_scores)),
                np.array(mean_scores) - np.array(std_scores),
                np.array(mean_scores) + np.array(std_scores),
                alpha=0.3
            )
            plt.xlabel('Training Steps')
            plt.ylabel('Reward Score')
            plt.title('Multi-Reward PPO Training Progress')
            plt.legend()
            plt.grid(True)
            plt.savefig(save_path)
            plt.close()
    
    def _save_training_data(self):
        """保存训练数据"""
        save_path = os.path.join(
            self.config.save_directory, 
            self.config.experiment_name, 
            'training_data.csv'
        )
        
        df = pd.DataFrame(self.training_stats)
        df.to_csv(save_path, index=False)
    
    def _save_checkpoint(self, epoch: int, batch_idx: int, final: bool = False):
        """保存模型检查点"""
        # 调试输出：打印当前配置信息
        print(f"\n=== 保存checkpoint调试信息 ===")
        print(f"参数: epoch={epoch}, batch_idx={batch_idx}, final={final}")
        print(f"当前配置:")
        print(f"  - experiment_name: {self.config.experiment_name}")
        print(f"  - reward_names: {self.config.reward_names}")
        print(f"  - save_directory: {self.config.save_directory}")
        
        # 获取奖励模型名称字符串
        reward_names_str = '-'.join(self.config.reward_names)
        print(f"生成的reward_names_str: {reward_names_str}")
        
        if final:
            save_path = os.path.join(
                self.config.save_directory, 
                self.config.experiment_name, 
                f'final_model_epoch_{epoch}_rewards_{reward_names_str}'
            )
        else:
            save_path = os.path.join(
                self.config.save_directory, 
                self.config.experiment_name, 
                f'checkpoint_epoch_{epoch}_batch_{batch_idx}_rewards_{reward_names_str}'
            )
        
        print(f"生成的保存路径: {save_path}")
        
        # 创建保存目录
        os.makedirs(save_path, exist_ok=True)
        print(f"创建目录: {save_path}")
        
        # 保存模型和分词器
        self.model.save_pretrained(save_path)
        self.tokenizer.save_pretrained(save_path)
        print(f"✓ 模型已保存到: {save_path}")
        print(f"=== checkpoint保存完成 ===")

def main():
    """主函数"""
    # 解析命令行参数
    parser = HfArgumentParser(MultiRewardPPOConfig)
    config = parser.parse_args_into_dataclasses()[0]
    
    print("=== 多奖励模型PPO训练配置 ===")
    print(f"基础模型: {config.base_model_name}")
    print(f"奖励模型: {config.reward_names}")
    print(f"实验名称: {config.experiment_name}")
    print(f"保存目录: {config.save_directory}")
    
    # 创建训练器并开始训练
    trainer = MultiRewardPPOTrainer(config)
    trainer.train()
    
    # 清理GPU内存
    clean_gpu_memory()
    print("训练完成并清理内存！")

if __name__ == "__main__":
    main()