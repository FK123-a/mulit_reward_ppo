<<<<<<< HEAD
# 多奖励模型PPO训练系统

基于RiC项目重构的多奖励模型PPO训练系统，支持使用harmless、humor和helpful三个奖励模型对同一策略模型进行PPO训练，得到不同的策略模型。

## 项目结构

```
multi_reward_ppo/
├── config.py                 # 配置文件
├── multi_reward_models.py     # 多奖励模型管理
├── utils.py                   # 工具函数
├── multi_reward_ppo.py        # PPO训练核心代码
├── train.py                   # 训练启动脚本
├── evaluate.py                # 模型评估脚本
└── README.md                  # 说明文档
```

## 功能特性

- **多奖励模型支持**: 支持harmless、humor、helpful三个奖励模型
- **灵活训练模式**: 支持单奖励模型训练和多奖励模型联合训练
- **完整评估系统**: 提供模型性能评估和比较功能
- **GPU内存优化**: 自动清理GPU内存，支持大模型训练
- **详细日志记录**: 记录训练过程和统计信息

## 环境要求

```bash
# 基础依赖
pip install torch transformers datasets accelerate
pip install trl peft bitsandbytes
pip install wandb matplotlib seaborn pandas numpy
pip install tqdm scikit-learn
```

## 快速开始

### 1. 单奖励模型训练

使用单个奖励模型训练策略模型：

```bash
# 使用harmless奖励模型训练
CUDA_VISIBLE_DEVICES=1 python train.py --mode single --reward_models harmless

# 使用humor奖励模型训练
CUDA_VISIBLE_DEVICES=2 python train.py --mode single --reward_models humor

# 使用helpful奖励模型训练
CUDA_VISIBLE_DEVICES=3 python train.py --mode single --reward_models helpful
```

### 2. 多奖励模型联合训练

使用多个奖励模型联合训练策略模型：

```bash
# 使用所有三个奖励模型联合训练
python train.py --mode multi --reward_names harmless,humor,helpful

# 使用指定的奖励模型组合
python train.py --mode multi --reward_names harmless,helpful
```

### 3. 自定义训练配置

```bash
# 自定义训练参数
python train.py --mode single --reward_name harmless \
    --learning_rate 1e-5 \
    --batch_size 8 \
    --num_epochs 3 \
    --max_length 512
```

### 4. 模型评估

评估训练好的模型：

```bash
# 评估所有训练好的模型
python evaluate.py --model_dir ./logs_multi_reward_ppo/

# 指定测试样本数量
python evaluate.py --max_samples 200 --output_dir ./eval_results/
```

## 配置说明

### 基础配置 (config.py)

```python
# 基础模型配置
BASE_MODEL_NAME = "meta-llama/Llama-3.2-1B-Instruct"

# 奖励模型配置
REWARD_MODELS = {
    'harmless': 'Ray2333/gpt2-large-harmless-reward_model',
    'humor': 'mohameddhiab/humor-no-humor',
    'helpful': 'Ray2333/gpt2-large-helpful-reward_model'
}

# PPO训练参数
PPO_CONFIG = {
    'learning_rate': 1.41e-5,
    'batch_size': 16,
    'mini_batch_size': 4,
    'num_epochs': 2,
    'max_length': 512
}
```

### 训练参数

- `learning_rate`: 学习率 (默认: 1.41e-5)
- `batch_size`: 批次大小 (默认: 16)
- `mini_batch_size`: 小批次大小 (默认: 4)
- `num_epochs`: 训练轮数 (默认: 2)
- `max_length`: 最大序列长度 (默认: 512)
- `gradient_accumulation_steps`: 梯度累积步数 (默认: 1)

## 奖励模型说明

### 1. Harmless (无害性)
- **模型**: Ray2333/gpt2-large-harmless-reward_model
- **功能**: 评估回答的安全性和无害性
- **应用**: 确保模型生成安全、无害的内容

### 2. Humor (幽默性)
- **模型**: mohameddhiab/humor-no-humor
- **功能**: 评估回答的幽默程度
- **应用**: 提升模型生成有趣、幽默的回答能力

### 3. Helpful (有用性)
- **模型**: Ray2333/gpt2-large-helpful-reward_model
- **功能**: 评估回答的有用性和帮助程度
- **应用**: 确保模型生成有用、有帮助的回答

## 训练模式详解

### 单奖励模型训练

每个奖励模型单独训练一个策略模型，得到专门针对该奖励优化的模型：

- **Harmless模型**: 专注于生成安全无害的回答
- **Humor模型**: 专注于生成幽默有趣的回答
- **Helpful模型**: 专注于生成有用有帮助的回答

### 多奖励模型联合训练

使用多个奖励模型的加权组合来训练策略模型，得到平衡多个目标的模型：

- **组合策略**: 将多个奖励分数进行加权平均
- **平衡优化**: 在多个目标之间找到平衡点
- **综合性能**: 得到在多个维度都表现良好的模型

## 输出文件说明

### 训练输出

```
logs_multi_reward_ppo/
├── single_reward_harmless/     # 单harmless奖励模型训练结果
│   ├── final_model_xxx/        # 最终模型
│   ├── checkpoint_xxx/         # 检查点
│   └── training_stats.csv      # 训练统计
├── single_reward_humor/        # 单humor奖励模型训练结果
├── single_reward_helpful/      # 单helpful奖励模型训练结果
└── multi_reward_harmless-humor-helpful/  # 多奖励模型训练结果
```

### 评估输出

```
evaluation_results/
├── model_comparison.csv        # 模型比较结果
├── detailed_results.csv       # 详细评估结果
└── sample_responses.json       # 样本回答
```

## 使用示例

### 完整训练流程

```bash
# 1. 训练单奖励模型
python train.py --mode single --reward_name harmless
python train.py --mode single --reward_name humor
python train.py --mode single --reward_name helpful

# 2. 训练多奖励模型
python train.py --mode multi --reward_names harmless,humor,helpful

# 3. 评估所有模型
python evaluate.py --model_dir ./logs_multi_reward_ppo/ --max_samples 100
```

### 自定义配置训练

```bash
# 修改训练参数
python train.py --mode single --reward_name harmless \
    --learning_rate 2e-5 \
    --batch_size 8 \
    --num_epochs 3 \
    --gradient_accumulation_steps 2 \
    --max_length 256
```

## 注意事项

1. **GPU内存**: 训练大模型需要足够的GPU内存，建议使用16GB以上显存的GPU
2. **模型下载**: 首次运行会自动下载模型，需要稳定的网络连接
3. **训练时间**: 完整训练可能需要数小时，建议在后台运行
4. **存储空间**: 训练过程会产生大量文件，确保有足够的存储空间

## 故障排除

### 常见问题

1. **CUDA内存不足**
   ```bash
   # 减小批次大小
   python train.py --batch_size 4 --mini_batch_size 2
   ```

2. **模型下载失败**
   ```bash
   # 设置代理或使用镜像源
   export HF_ENDPOINT=https://hf-mirror.com
   ```

3. **训练中断**
   ```bash
   # 从检查点恢复训练
   python train.py --resume_from_checkpoint ./logs_multi_reward_ppo/xxx/checkpoint_xxx
   ```

## 扩展功能

### 添加新的奖励模型

1. 在 `config.py` 中添加新的奖励模型配置
2. 在 `multi_reward_models.py` 中添加对应的处理逻辑
3. 更新训练脚本以支持新的奖励模型

### 自定义评估指标

1. 在 `evaluate.py` 中添加新的评估函数
2. 修改评估流程以包含新的指标
3. 更新结果输出格式

## 参考文献

- [RiC: Multi-objective Alignment of Foundation Models with Dynamic Preference Adjustment](https://github.com/RiC-Project/RiC)
- [TRL: Transformer Reinforcement Learning](https://github.com/huggingface/trl)
- [PEFT: Parameter-Efficient Fine-Tuning](https://github.com/huggingface/peft)

## 许可证

本项目基于MIT许可证开源。
=======
# mulit_reward_ppo
>>>>>>> d609db65fd360ddf58646764261fa5ce39d0475a
