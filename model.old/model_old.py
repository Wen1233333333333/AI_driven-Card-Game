# train_sanguosha.py
"""
Extended Version (C): Complete training script (without hero skills), using DeepSeek API for labeling,
and PyTorch for model training. Includes concurrency, caching, fallback rules, and comprehensive test cases.

Before running:
pip install torch requests scikit-learn tqdm

Set your DeepSeek API Key in environment variables:
Windows: setx DEEPSEEK_API_KEY "your_key"
Or replace DEEPSEEK_API_KEY variable in script (not recommended)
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

# -------------------------
# Configuration (modify as needed)
# -------------------------
DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "XXXXXXXXXXXXXXXXXXXXXXXXXXXX")  # My Own API_KEY,sorry for No shared :>
API_URL = "https://api.deepseek.ai/v1/predict"  # Change if your endpoint differs
USE_PROXIES = False
PROXIES = {  # Enable USE_PROXIES and configure if needed
    "http": "http://127.0.0.1:7890",
    "https": "http://127.0.0.1:7890",
}

CACHE_FILE = "deepseek_cache.json"
DATASET_FILE = "sanguosha_dataset.jsonl"
MODEL_FILE = "sanguosha_model.pth"

NUM_SAMPLES = 10000          # Recommended 500-5000, adjust based on tokens & time
MAX_HAND = 8               # Fixed hand size slots
NUM_WORKERS = 8            # Concurrent requests (adjust based on network & API limits)
API_RETRIES = 3
API_BACKOFF = 1.5

BATCH_SIZE = 32
EPOCHS = 14
LR = 1e-3

# -------------------------
# Complete card library (based on provided card list,尽量覆盖)
# -------------------------
# List common tactics/basic/equipment cards. Expand if needed.
CARDS = [
    # Basic cards
    "Slash","Dodge","Peach",
    # Tactics (partial)
    "Dismantle","Snatch","Ex Nihilo","Harvest","Dismantle","Nullification",
    "Archery Attack","Barbarian Invasion","Steal","Duel","Ex Nihilo","Zhangbashemao",
    "Snatch","Ex Nihilo",
    # Equipment (include equipment cards for hand representation)
    "Zhuge Repeating Crossbow","Green Dragon Crescent Blade","Kirin Bow","Stone-Shattering Axe",
    "Zhangbashemao","Sky Piercer","Ice Sword",
    "Eight Trigrams Formation","Renwang Shield","+1 Horse","-1 Horse",
    "Twin Swords","Qinggang Sword","Ice Sword",
    # Others (judgment related)
    "Lightning","Indulgence","Peach Garden Oath","Green Dragon Crescent Blade"
]

# Deduplicate while preserving order
seen = set()
CARDS = [x for x in CARDS if not (x in seen or seen.add(x))]

# Equipment slots (for equipment bar one-hot)
EQUIPMENTS = [
    "Zhuge Repeating Crossbow","Green Dragon Crescent Blade","Kirin Bow","Stone-Shattering Axe",
    "Zhangbashemao","Sky Piercer","Ice Sword",
    "Eight Trigrams Formation","Renwang Shield","+1 Horse","-1 Horse",
    "Twin Swords","Qinggang Sword","Renwang Shield"
]
# Deduplicate
seen = set()
EQUIPMENTS = [x for x in EQUIPMENTS if not (x in seen or seen.add(x))]

# Health values
BLOOD_VALUES = [1,2,3,4]

# -------------------------
# Helper: cache management
# -------------------------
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

# -------------------------
# Construct prompt (explicitly tell LLM to consider equipment effects)
# -------------------------
def build_prompt(hand: List[str], my_blood: int, enemy_blood: int,
                 my_equip: List[str], enemy_equip: List[str]) -> str:
    # my_equip / enemy_equip: 4 slots arrays, None for empty
    hs = ", ".join(hand)
    meq = ", ".join([e if e is not None else "None" for e in my_equip])
    eeq = ", ".join([e if e is not None else "None" for e in enemy_equip])
    prompt = f"""
You are an expert Sanguosha strategy evaluator (1v1). Strictly evaluate according to Sanguosha rules, considering equipment effects (weapons, mounts, armors, judgment-related).
Current information:
- My HP: {my_blood} (max 4)
- Enemy HP: {enemy_blood} (max 4)
- My equipment slots (weapon, armor, mount, other): {meq}
- Enemy equipment slots (weapon, armor, mount, other): {eeq}
- My hand cards (in slot order): {hs}

Provide a decimal value between 0~1 for each card in hand, representing its current usage value (utility, higher means more recommended to play).
Requirements:
1) Explicitly consider equipment (e.g., Green Dragon Crescent Blade reduces probability of being Slashed, Zhuge Repeating Crossbow changes Slash strategy, Kirin Bow affects range, etc.);
2) If card is delayed tactic or equipment, evaluate its long-term/immediate value;
3) Output pure JSON list (length equals number of hand cards), e.g.: [0.65,0.12,0.80,0.5,0.33], **return only JSON**, no extra text.
"""
    return prompt.strip()

# -------------------------
# DeepSeek call: concurrency + cache + retry + parsing
# -------------------------
def prompt_hash(prompt: str) -> str:
    return hashlib.sha1(prompt.encode("utf-8")).hexdigest()

def parse_response_to_list(resp_json) -> List[float]:
    """
    Attempt to parse API response into float list, supporting various formats.
    """
    # Accept: resp_json may be dict or list or string
    # Try typical keys
    try:
        if isinstance(resp_json, dict):
            # common patterns: {"text": "...[0.1,0.2]..."} or {"result": "..."}
            for k in ("text","result","output","choices","data"):
                if k in resp_json:
                    candidate = resp_json[k]
                    # choices may be list
                    if isinstance(candidate, list) and len(candidate)>0:
                        # if choices contains dict with 'text'
                        if isinstance(candidate[0], dict) and "text" in candidate[0]:
                            s = candidate[0]["text"]
                        else:
                            s = candidate[0]
                    else:
                        s = candidate
                    # normalize to string
                    if isinstance(s, (dict, list)):
                        return [float(x) for x in s]
                    s = str(s)
                    # extract JSON array substring
                    start = s.find("[")
                    end = s.rfind("]")
                    if start!=-1 and end!=-1 and end>start:
                        body = s[start:end+1]
                        try:
                            arr = json.loads(body)
                            return [float(x) for x in arr]
                        except:
                            # fallback: split by non-digit chars
                            inner = body.strip("[]")
                            parts = [p.strip() for p in inner.split(",") if p.strip()]
                            return [float(p) for p in parts]
                    # else split whitespace / commas numbers
                    parts = [p.strip(",") for p in s.replace("\n"," ").split() if any(ch.isdigit() for ch in p)]
                    nums = []
                    for p in parts:
                        try:
                            nums.append(float(p.strip(",[]")))
                        except:
                            continue
                    if nums:
                        return nums
            # if cannot find keys, try to convert full dict to string
            s = json.dumps(resp_json, ensure_ascii=False)
            start = s.find("["); end = s.rfind("]")
            if start!=-1 and end!=-1 and end>start:
                arr = json.loads(s[start:end+1])
                return [float(x) for x in arr]
        elif isinstance(resp_json, list):
            return [float(x) for x in resp_json]
        elif isinstance(resp_json, str):
            s = resp_json
            start = s.find("["); end = s.rfind("]")
            if start!=-1 and end!=-1 and end>start:
                arr = json.loads(s[start:end+1])
                return [float(x) for x in arr]
            parts = [p for p in s.replace("\n"," ").split() if any(ch.isdigit() for ch in p)]
            return [float(p.strip(",[]")) for p in parts]
    except Exception as e:
        raise ValueError(f"parse fail: {e}")
    raise ValueError("Cannot parse API response to numeric list")

def call_deepseek_with_retry(prompt: str, session: requests.Session):
    headers = {"Authorization": f"Bearer {DEEPSEEK_API_KEY}", "Content-Type": "application/json"}
    payload = {"prompt": prompt, "max_tokens": 200}
    last_exc = None
    for attempt in range(API_RETRIES):
        try:
            if USE_PROXIES:
                resp = session.post(API_URL, headers=headers, json=payload, timeout=12, proxies=PROXIES)
            else:
                resp = session.post(API_URL, headers=headers, json=payload, timeout=12)
            resp.raise_for_status()
            data = resp.json()
            vals = parse_response_to_list(data)
            return vals
        except Exception as e:
            last_exc = e
            time.sleep(API_BACKOFF * (attempt+1))
            continue
    raise last_exc

def get_values_cached(prompt: str, cache: dict, session: requests.Session):
    key = prompt_hash(prompt)
    if key in cache:
        return cache[key]
    vals = call_deepseek_with_retry(prompt, session)
    cache[key] = vals
    return vals

# -------------------------
# Heuristic fallback function (when API unavailable)
# -------------------------
def heuristic_label(hand: List[str], my_blood: int, enemy_blood: int,
                    my_equip: List[str], enemy_equip: List[str]) -> List[float]:
    out = []
    for c in hand:
        v = 0.5
        # Peach valuable when low HP
        if c == "Peach":
            v += 0.3 * (4 - my_blood) / 3.0
        if c == "Slash":
            v += 0.25 * (4 - enemy_blood) / 3.0
        if c == "Dodge":
            v += 0.05 * (4 - my_blood) / 3.0
        if c in ("Zhuge Repeating Crossbow","Green Dragon Crescent Blade","Kirin Bow"):
            v += 0.12
        if c in ("Eight Trigrams Formation","Renwang Shield"):
            v += 0.08
        # adjust by equip interactions
        if "Zhuge Repeating Crossbow" in my_equip and c == "Slash":
            v += 0.08
        if "Eight Trigrams Formation" in enemy_equip and c == "Dodge":
            v += 0.02
        out.append(float(max(0.0, min(1.0, v))))
    return out

# -------------------------
# Generate labeled data and write to JSONL (concurrency + cache)
# -------------------------
def generate_and_label(num_samples: int = NUM_SAMPLES, hand_size: int = MAX_HAND,
                       cache_path: str = CACHE_FILE, out_path: str = DATASET_FILE):
    cache = load_cache(cache_path)
    session = requests.Session()
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
    retries = Retry(total=2, backoff_factor=0.3, status_forcelist=[429,500,502,503,504])
    session.mount('https://', HTTPAdapter(max_retries=retries))

    tasks = []
    for _ in range(num_samples):
        hand = random.sample(CARDS, k=hand_size)
        my_blood = random.choice(BLOOD_VALUES)
        enemy_blood = random.choice(BLOOD_VALUES)
        # equip slots: weapon, armor, horse, other — each may be None
        def rand_slot():
            return random.choice(EQUIPMENTS + [None]*2)
        my_equip = [rand_slot() for _ in range(4)]
        enemy_equip = [rand_slot() for _ in range(4)]
        prompt = build_prompt(hand, my_blood, enemy_blood, my_equip, enemy_equip)
        tasks.append((prompt, hand, my_blood, enemy_blood, my_equip, enemy_equip))

    # ensure output file exists (append mode)
    with open(out_path, "a", encoding="utf-8") as out_f:
        with ThreadPoolExecutor(max_workers=NUM_WORKERS) as ex:
            futures = {ex.submit(get_values_cached, t[0], cache, session): t for t in tasks}
            for fut in tqdm(as_completed(futures), total=len(futures), desc="Labeling"):
                t = futures[fut]
                prompt, hand, my_blood, enemy_blood, my_equip, enemy_equip = t
                try:
                    vals = fut.result()
                except Exception as e:
                    # API failed => use heuristic
                    print("API failed for prompt, using heuristic. Error:", e)
                    vals = heuristic_label(hand, my_blood, enemy_blood, my_equip, enemy_equip)
                # normalize/pad/truncate to hand_size
                if len(vals) < len(hand):
                    vals = vals + [0.5] * (len(hand) - len(vals))
                vals = [float(max(0.0, min(1.0, v))) for v in vals[:len(hand)]]
                sample = {
                    "hand": hand,
                    "my_blood": my_blood,
                    "enemy_blood": enemy_blood,
                    "my_equip": my_equip,
                    "enemy_equip": enemy_equip,
                    "labels": vals
                }
                out_f.write(json.dumps(sample, ensure_ascii=False) + "\n")
                # update cache file periodically
                if len(cache) % 50 == 0:
                    save_cache(cache, cache_path)
    save_cache(cache, cache_path)
    print(f"Saved dataset to {out_path} and cache to {cache_path}")

# -------------------------
# Encoding: convert sample to feature vector
# -------------------------
def encode_sample(sample, card_list=CARDS, equip_list=EQUIPMENTS, hand_size=MAX_HAND):
    hand = sample["hand"]
    my_blood = sample["my_blood"]
    enemy_blood = sample["enemy_blood"]
    my_equip = sample["my_equip"]
    enemy_equip = sample["enemy_equip"]

    vec = []
    # hand: each slot is one-hot over card_list
    for i in range(hand_size):
        if i < len(hand):
            c = hand[i]
            onehot = [1.0 if c == card else 0.0 for card in card_list]
        else:
            onehot = [0.0]*len(card_list)
        vec.extend(onehot)
    # my blood normalized
    vec.append(my_blood / 4.0)
    # my equip slots: each slot one-hot over equip_list
    for slot in my_equip:
        if slot is None:
            vec.extend([0.0]*len(equip_list))
        else:
            vec.extend([1.0 if slot == e else 0.0 for e in equip_list])
    # enemy blood
    vec.append(enemy_blood / 4.0)
    # enemy equip slots
    for slot in enemy_equip:
        if slot is None:
            vec.extend([0.0]*len(equip_list))
        else:
            vec.extend([1.0 if slot == e else 0.0 for e in equip_list])
    features = np.array(vec, dtype=np.float32)
    # labels pad
    labels = sample.get("labels", [])
    lbl = np.array([float(labels[i]) if i < len(labels) else 0.5 for i in range(hand_size)], dtype=np.float32)
    return features, lbl

# -------------------------
# Dataset & Model (PyTorch)
# -------------------------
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
            nn.Linear(input_dim, 1024),
            nn.ReLU(),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, output_dim),
            nn.Sigmoid()
        )
    def forward(self, x):
        return self.net(x)

# -------------------------
# Training pipeline
# -------------------------
def train_from_dataset(jsonl_path, epochs=EPOCHS, batch_size=BATCH_SIZE, lr=LR):
    ds = SanguoshaDataset(jsonl_path)
    if len(ds) == 0:
        raise ValueError("Dataset is empty. Please generate dataset first.")
    # split
    n_val = max(1, int(0.12 * len(ds)))
    n_train = len(ds) - n_val
    train_ds, val_ds = random_split(ds, [n_train, n_val])
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    # infer dims
    x0, y0 = ds[0]
    input_dim = x0.shape[0]
    output_dim = y0.shape[0]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CardNet(input_dim, output_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    for epoch in range(1, epochs+1):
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

        # validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device); yb = yb.to(device)
                preds = model(xb)
                val_loss += criterion(preds, yb).item() * xb.size(0)
        val_loss /= len(val_loader.dataset)
        print(f"Epoch {epoch}/{epochs} TrainLoss={train_loss:.5f} ValLoss={val_loss:.5f}")

    torch.save(model.state_dict(), MODEL_FILE)
    print(f"Model saved to {MODEL_FILE}")
    return model

# -------------------------
# Test cases (fixed / extreme / random)
# -------------------------
def run_tests(model):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    tests = []
    tests.append({
        "hand":["Slash","Dodge","Peach","Duel","Eight Trigrams Formation"],
        "my_blood":3,
        "enemy_blood":2,
        "my_equip":["Green Dragon Crescent Blade", None, "-1 Horse", None],
        "enemy_equip":[None,"Eight Trigrams Formation", None, None]
    })
    tests.append({
        "hand":["Slash","Zhuge Repeating Crossbow","Ex Nihilo","Peach","Dodge"],
        "my_blood":1,
        "enemy_blood":4,
        "my_equip":[None,None,None,None],
        "enemy_equip":["Zhuge Repeating Crossbow", None, None, None]
    })
    for _ in range(3):
        hand = random.sample(CARDS, MAX_HAND)
        tests.append({
            "hand":hand,
            "my_blood":random.choice(BLOOD_VALUES),
            "enemy_blood":random.choice(BLOOD_VALUES),
            "my_equip":[random.choice(EQUIPMENTS + [None]) for _ in range(4)],
            "enemy_equip":[random.choice(EQUIPMENTS + [None]) for _ in range(4)]
        })

    for t in tests:
        x, _ = encode_sample(t)
        x_tensor = torch.from_numpy(x).unsqueeze(0).to(device)
        with torch.no_grad():
            preds = model(x_tensor).cpu().numpy()[0]
        print("\n--- TEST ---")
        print("hand:", t["hand"])
        print("my_blood:", t["my_blood"], "enemy_blood:", t["enemy_blood"])
        print("my_equip:", t["my_equip"])
        print("enemy_equip:", t["enemy_equip"])
        for c, p in zip(t["hand"], preds):
            print(f"  {c:12s} -> {p:.3f}")

# -------------------------
# Main pipeline
# -------------------------
if __name__ == "__main__":
    # 1) Generate / label data (skip if dataset file exists)
    if not os.path.exists(DATASET_FILE) or os.path.getsize(DATASET_FILE) < 10:
        print("Generating dataset with DeepSeek labeling (may take time)...")
        generate_and_label(NUM_SAMPLES, MAX_HAND)
    else:
        print(f"Found existing dataset at {DATASET_FILE}, skipping labeling.")

    # 2) Train
    print("Start training from dataset...")
    model = train_from_dataset(DATASET_FILE, epochs=EPOCHS, batch_size=BATCH_SIZE, lr=LR)

    # 3) Test
    print("\nRun tests...")
    run_tests(model)