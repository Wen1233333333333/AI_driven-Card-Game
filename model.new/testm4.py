# testm4.py — 兼容 m4.py 的测试脚本（含进度条）
import os
import sys
import random
import numpy as np
import torch
from tqdm import tqdm

# 允许从当前目录导入 m4.py
sys.path.append(os.path.dirname(__file__))

# 关键：把 train_sanguosha_deepseek 替换成 m4
from m4 import (
    CARDS, BLOOD_VALUES, generate_equip_slots,
    encode_sample, CardNet
)

MODEL_PATH = "sanguosha_model.pth"


def load_model(model_path):
    """加载训练好的模型"""
    dummy = {
        "hand": random.sample(CARDS, 8),
        "my_blood": 4, "enemy_blood": 4,
        "my_equip": [None] * 4,
        "enemy_equip": [None] * 4,
        "labels": [0] * 8
    }
    x, y = encode_sample(dummy)
    input_dim = x.shape[0]
    output_dim = y.shape[0]

    model = CardNet(input_dim, output_dim)
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()
    return model


def batch_generate_samples(n=20):
    """批量生成 n 个测试样本（带进度条）"""
    samples = []
    for _ in tqdm(range(n), desc="Generating test samples"):
        samples.append({
            "hand": random.sample(CARDS, 8),
            "my_blood": random.choice(BLOOD_VALUES),
            "enemy_blood": random.choice(BLOOD_VALUES),
            "my_equip": generate_equip_slots(),
            "enemy_equip": generate_equip_slots(),
            "labels": []
        })
    return samples


def batch_predict(model, samples):
    """批量计算预测"""
    xs = []
    for s in samples:
        x, _ = encode_sample(s)
        xs.append(x)

    X = torch.tensor(np.stack(xs), dtype=torch.float32)

    with torch.no_grad():
        preds = model(X).numpy()

    return preds


def pretty_print(samples, preds):
    """打印预测结果"""
    for i, (sample, pred) in enumerate(zip(samples, preds)):
        print(f"\n===== Test #{i+1} =====")
        print(f"Hand: {sample['hand']}")
        print(f"My Blood: {sample['my_blood']} | Enemy Blood: {sample['enemy_blood']}")
        print(f"My Equip: {sample['my_equip']}")
        print(f"Enemy Equip: {sample['enemy_equip']}")
        print("Predicted values:")
        for card, v in zip(sample["hand"], pred):
            print(f"  {card:<6}: {v:.3f}")
        print("=========================")


if __name__ == "__main__":
    print("Loading model...")
    model = load_model(MODEL_PATH)

    # 生成 20 个测试样本
    samples = batch_generate_samples(20)

    preds = batch_predict(model, samples)

    pretty_print(samples, preds)
