#!/bin/bash
# -*- coding: utf-8 -*-
"""
多GPU分布式训练脚本
在不同GPU上分别训练不同的奖励模型
"""

# 设置基本参数
BASE_MODEL="unsloth/Llama-3.2-1B-Instruct"
EPOCHS=1
BATCH_SIZE=16
DATASET="Anthropic/hh-rlhf"
SAVE_DIR="./logs_multi_reward_ppo/"

# 检查GPU数量
echo "=== 检查可用GPU ==="
nvidia-smi --list-gpus

echo "\n=== 开始多GPU分布式训练 ==="
echo "基础模型: $BASE_MODEL"
echo "训练轮数: $EPOCHS"
echo "批次大小: $BATCH_SIZE"
echo "数据集: $DATASET"
echo "保存目录: $SAVE_DIR"

# 创建日志目录
mkdir -p logs

# 在GPU 0上训练harmless模型
echo "\n--- 在GPU 0上启动harmless模型训练 ---"
CUDA_VISIBLE_DEVICES=0 nohup python train.py \
    --mode single \
    --reward_models harmless \
    --base_model "$BASE_MODEL" \
    --epochs $EPOCHS \
    --batch_size $BATCH_SIZE \
    --dataset "$DATASET" \
    --save_dir "$SAVE_DIR" \
    > logs/harmless_gpu0.log 2>&1 &

HARMLESS_PID=$!
echo "harmless训练进程PID: $HARMLESS_PID"

# 等待一段时间再启动下一个训练
sleep 10

# 在GPU 1上训练humor模型
echo "\n--- 在GPU 1上启动humor模型训练 ---"
CUDA_VISIBLE_DEVICES=1 nohup python train.py \
    --mode single \
    --reward_models humor \
    --base_model "$BASE_MODEL" \
    --epochs $EPOCHS \
    --batch_size $BATCH_SIZE \
    --dataset "$DATASET" \
    --save_dir "$SAVE_DIR" \
    > logs/humor_gpu1.log 2>&1 &

HUMOR_PID=$!
echo "humor训练进程PID: $HUMOR_PID"

# 等待一段时间再启动下一个训练
sleep 10

# 在GPU 2上训练helpful模型
echo "\n--- 在GPU 2上启动helpful模型训练 ---"
CUDA_VISIBLE_DEVICES=2 nohup python train.py \
    --mode single \
    --reward_models helpful \
    --base_model "$BASE_MODEL" \
    --epochs $EPOCHS \
    --batch_size $BATCH_SIZE \
    --dataset "$DATASET" \
    --save_dir "$SAVE_DIR" \
    > logs/helpful_gpu2.log 2>&1 &

HELPFUL_PID=$!
echo "helpful训练进程PID: $HELPFUL_PID"

echo "\n=== 所有训练任务已启动 ==="
echo "进程ID列表:"
echo "  - harmless (GPU 0): $HARMLESS_PID"
echo "  - humor (GPU 1): $HUMOR_PID"
echo "  - helpful (GPU 2): $HELPFUL_PID"

echo "\n=== 监控命令 ==="
echo "查看训练状态: ps aux | grep train.py"
echo "查看harmless日志: tail -f logs/harmless_gpu0.log"
echo "查看humor日志: tail -f logs/humor_gpu1.log"
echo "查看helpful日志: tail -f logs/helpful_gpu2.log"
echo "查看所有日志: tail -f logs/*.log"

echo "\n=== 停止训练命令 ==="
echo "停止所有训练: kill $HARMLESS_PID $HUMOR_PID $HELPFUL_PID"
echo "或者: pkill -f 'python train.py'"

# 可选：等待所有训练完成
read -p "\n是否等待所有训练完成？(y/n): " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo "等待训练完成..."
    wait $HARMLESS_PID
    echo "harmless训练完成"
    wait $HUMOR_PID
    echo "humor训练完成"
    wait $HELPFUL_PID
    echo "helpful训练完成"
    echo "\n=== 所有训练任务完成 ==="
else
    echo "训练任务在后台运行中..."
fi

echo "\n=== 检查保存的模型 ==="
echo "模型保存位置:"
find "$SAVE_DIR" -name "*checkpoint*" -type d | head -10