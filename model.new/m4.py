# train_sanguosha_deepseek.py
"""
Strict equipment slots + DeepSeek labeling + PyTorch training script
"""

import os
import json
import random
import time
import hashlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List

import requests
from tqdm import tqdm
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split

# ------------------------- Configuration -------------------------
DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "sk-1d49c85dc4f049a0947ca3f79610f2c3")
API_URL = "https://api.deepseek.ai/v1/predict"
CACHE_FILE = "deepseek_cache.json"
DATASET_FILE = "sanguosha_dataset.jsonl"
MODEL_FILE = "sanguosha_model.pth"

NUM_SAMPLES = 750
MAX_HAND = 8
BATCH_SIZE = 32
EPOCHS = 20
LR = 1e-3
NUM_WORKERS = 8
API_RETRIES = 3
API_BACKOFF = 1.5

# ------------------------- Card Library -------------------------
CARDS = [
    "Slash", "Dodge", "Peach", "Dismantle", "Snatch", "Ex Nihilo", "Harvest", "Nullification",
    "Archery Attack", "Barbarian Invasion", "Steal", "Duel", "Zhangbashemao", "Zhuge Repeating Crossbow", "Green Dragon Crescent Blade",
    "Kirin Bow", "Stone-Shattering Axe", "Sky Piercer", "Ice Sword", "Eight Trigrams Formation", "Renwang Shield", "+1 Horse", "-1 Horse",
    "Twin Swords", "Qinggang Sword", "Lightning", "Indulgence", "Peach Garden Oath"
]
CARDS = list(dict.fromkeys(CARDS))  # Remove duplicates

EQUIP_TYPE = {
    "Weapon": ["Slash", "Zhuge Repeating Crossbow", "Green Dragon Crescent Blade", "Kirin Bow", "Stone-Shattering Axe", "Zhangbashemao", "Sky Piercer", "Ice Sword", "Qinggang Sword", "Twin Swords"],
    "Armor": ["Eight Trigrams Formation", "Renwang Shield"],
    "Mount": ["+1 Horse", "-1 Horse"],
    "Other": ["Twin Swords"]
}
BLOOD_VALUES = [1, 2, 3, 4]

# ------------------------- Cache -------------------------
def load_cache(path=CACHE_FILE):
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}

def save_cache(cache, path=CACHE_FILE):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)

# ------------------------- Prompt & DeepSeek -------------------------
def build_prompt(hand: List[str], my_blood: int, enemy_blood: int,
                 my_equip: List[str], enemy_equip: List[str]) -> str:
    hs = ", ".join(hand)
    meq = ", ".join([e if e else "None" for e in my_equip])
    eeq = ", ".join([e if e else "None" for e in enemy_equip])
    return f"""
You are an expert Sanguosha strategy evaluator (1v1).
My HP: {my_blood}, Enemy HP: {enemy_blood}
My equipment: {meq}, Enemy equipment: {eeq}
Hand cards: {hs}
Strictly consider equipment effects, HP, attack range, and delayed tactic value.
Output JSON list, each card value 0~1.
""".strip()

def prompt_hash(prompt: str) -> str:
    return hashlib.sha1(prompt.encode("utf-8")).hexdigest()

def parse_response_to_list(resp_json) -> List[float]:
    try:
        s = ""
        if isinstance(resp_json, dict):
            for k in ("text", "result", "output", "choices", "data"):
                if k in resp_json:
                    candidate = resp_json[k]
                    if isinstance(candidate, list) and len(candidate) > 0:
                        candidate = candidate[0]
                        if isinstance(candidate, dict) and "text" in candidate:
                            s = candidate["text"]
                        else:
                            s = str(candidate)
                    else:
                        s = str(candidate)
        elif isinstance(resp_json, list):
            s = str(resp_json)
        elif isinstance(resp_json, str):
            s = resp_json
        start = s.find("[")
        end = s.rfind("]")
        if start != -1 and end > start:
            arr = json.loads(s[start:end+1])
            return [float(x) for x in arr]
        parts = [p for p in s.replace("\n", " ").split() if any(ch.isdigit() for ch in p)]
        return [float(p.strip(",[]")) for p in parts]
    except Exception:
        pass
    raise ValueError("Cannot parse API response")

def call_deepseek_with_retry(prompt: str, session: requests.Session):
    headers = {"Authorization": f"Bearer {DEEPSEEK_API_KEY}", "Content-Type": "application/json"}
    payload = {"prompt": prompt, "max_tokens": 200}
    last_exc = None
    for attempt in range(API_RETRIES):
        try:
            resp = session.post(API_URL, headers=headers, json=payload, timeout=12)
            resp.raise_for_status()
            data = resp.json()
            vals = parse_response_to_list(data)
            return vals
        except Exception as e:
            last_exc = e
            time.sleep(API_BACKOFF * (attempt + 1))
    raise last_exc

def heuristic_label(hand: List[str], my_blood: int, enemy_blood: int,
                    my_equip: List[str], enemy_equip: List[str]) -> List[float]:
    out = []
    for c in hand:
        v = 0.5
        if c == "Peach":
            v += 0.3 * (4 - my_blood) / 3
        if c == "Slash":
            v += 0.25 * (4 - enemy_blood) / 3
        if c == "Dodge":
            v += 0.05 * (4 - my_blood) / 3
        if c in ("Zhuge Repeating Crossbow", "Green Dragon Crescent Blade", "Kirin Bow"):
            v += 0.12
        if c in ("Eight Trigrams Formation", "Renwang Shield"):
            v += 0.08
        if "Zhuge Repeating Crossbow" in my_equip and c == "Slash":
            v += 0.08
        if "Eight Trigrams Formation" in enemy_equip and c == "Dodge":
            v += 0.02
        out.append(float(max(0.0, min(1.0, v))))
    return out

def get_values_from_deepseek(hand, my_blood, enemy_blood, my_equip, enemy_equip, cache):
    prompt = build_prompt(hand, my_blood, enemy_blood, my_equip, enemy_equip)
    key = prompt_hash(prompt)
    if key in cache:
        return cache[key]

    session = requests.Session()
    all_vals = []
    for _ in range(3):  # ensemble
        try:
            vals = call_deepseek_with_retry(prompt, session)
            if len(vals) == len(hand):
                all_vals.append(vals)
        except Exception:
            continue
    if not all_vals:
        vals = heuristic_label(hand, my_blood, enemy_blood, my_equip, enemy_equip)
        all_vals.append(vals)
    final_vals = np.mean(all_vals, axis=0).tolist()
    cache[key] = final_vals
    return final_vals

# ------------------------- Equipment Slots -------------------------
def generate_equip_slots():
    return [
        random.choice(EQUIP_TYPE["Weapon"] + [None]),
        random.choice(EQUIP_TYPE["Armor"] + [None]),
        random.choice(EQUIP_TYPE["Mount"] + [None]),
        random.choice(EQUIP_TYPE["Other"] + [None])
    ]

# ------------------------- Data Generation -------------------------
def generate_dataset(num_samples=NUM_SAMPLES):
    cache = load_cache()
    dataset = []
    for _ in tqdm(range(num_samples), desc="Generating dataset"):
        hand = random.sample(CARDS, k=MAX_HAND)
        my_blood = random.choice(BLOOD_VALUES)
        enemy_blood = random.choice(BLOOD_VALUES)
        my_equip = generate_equip_slots()
        enemy_equip = generate_equip_slots()
        labels = get_values_from_deepseek(hand, my_blood, enemy_blood, my_equip, enemy_equip, cache)
        dataset.append({
            "hand": hand,
            "my_blood": my_blood,
            "enemy_blood": enemy_blood,
            "my_equip": my_equip,
            "enemy_equip": enemy_equip,
            "labels": labels
        })
    save_cache(cache)
    with open(DATASET_FILE, "w", encoding="utf-8") as f:
        for s in dataset:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(f"Saved dataset to {DATASET_FILE}")

# ------------------------- Encoding -------------------------
def encode_sample(sample, card_list=CARDS, equip_list=sum(EQUIP_TYPE.values(), []), hand_size=MAX_HAND):
    hand = sample["hand"]
    my_blood = sample["my_blood"]
    enemy_blood = sample["enemy_blood"]
    my_equip = sample["my_equip"]
    enemy_equip = sample["enemy_equip"]
    vec = []
    for i in range(hand_size):
        if i < len(hand):
            c = hand[i]
            vec.extend([1.0 if c == card else 0.0 for card in card_list])
        else:
            vec.extend([0.0] * len(card_list))
    vec.append(my_blood / 4.0)
    for slot in my_equip:
        if slot is None:
            vec.extend([0.0] * len(equip_list))
        else:
            vec.extend([1.0 if slot == e else 0.0 for e in equip_list])
    vec.append(enemy_blood / 4.0)
    for slot in enemy_equip:
        if slot is None:
            vec.extend([0.0] * len(equip_list))
        else:
            vec.extend([1.0 if slot == e else 0.0 for e in equip_list])
    features = np.array(vec, dtype=np.float32)
    labels = sample.get("labels", [])
    lbl = np.array([float(labels[i]) if i < len(labels) else 0.5 for i in range(hand_size)], dtype=np.float32)
    return features, lbl

# ------------------------- Dataset & Model -------------------------
class SanguoshaDataset(Dataset):
    def __init__(self, jsonl_path):
        with open(jsonl_path, "r", encoding="utf-8") as f:
            self.samples = [json.loads(line) for line in f if line.strip()]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        x, y = encode_sample(s)
        return torch.from_numpy(x), torch.from_numpy(y)

class CardNet(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 2048),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(2048, 1024),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Linear(512, output_dim),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)

# ------------------------- Training -------------------------
def train_model(jsonl_path):
    ds = SanguoshaDataset(jsonl_path)
    n_val = max(1, int(0.12 * len(ds)))
    n_train = len(ds) - n_val
    train_ds, val_ds = random_split(ds, [n_train, n_val])
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    x0, y0 = ds[0]
    input_dim = x0.shape[0]
    output_dim = y0.shape[0]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CardNet(input_dim, output_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.MSELoss()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss = 0.0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            preds = model(xb)
            loss = criterion(preds, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * xb.size(0)
        train_loss /= len(train_loader.dataset)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                preds = model(xb)
                val_loss += criterion(preds, yb).item() * xb.size(0)
        val_loss /= len(val_loader.dataset)
        print(f"Epoch {epoch}/{EPOCHS} TrainLoss={train_loss:.5f} ValLoss={val_loss:.5f}")

    torch.save(model.state_dict(), MODEL_FILE)
    print(f"Model saved to {MODEL_FILE}")
    return model

# ------------------------- Testing -------------------------
def run_tests(model):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    test_samples = []
    for _ in range(3):
        test_samples.append({
            "hand": random.sample(CARDS, MAX_HAND),
            "my_blood": random.choice(BLOOD_VALUES),
            "enemy_blood": random.choice(BLOOD_VALUES),
            "my_equip": generate_equip_slots(),
            "enemy_equip": generate_equip_slots()
        })
    for t in test_samples:
        x, _ = encode_sample(t)
        x_tensor = torch.from_numpy(x).unsqueeze(0).to(device)
        with torch.no_grad():
            preds = model(x_tensor).cpu().numpy()[0]
        print(f"Hand: {t['hand']}")
        print(f"MyEquip: {t['my_equip']}, EnemyEquip: {t['enemy_equip']}")
        print(f"Predicted values: {[round(v, 3) for v in preds]}")
        print("-" * 60)

# ------------------------- Main Program -------------------------
if __name__ == "__main__":
    generate_dataset(NUM_SAMPLES)
    model = train_model(DATASET_FILE)
    run_tests(model)