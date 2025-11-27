#!/usr/bin/env python3
"""
Generate a synthetic message dataset for safe local testing.

Columns:
- msg_id, user_id, timestamp, text, is_suspicious (1 => predator/harasser-like, 0 => benign)

This is synthetic and intentionally simplistic. Replace with real labeled data for production.
"""
import argparse
import random
import csv
from pathlib import Path
from datetime import datetime, timedelta
from tqdm import trange

SUSPICIOUS_PATTERNS = [
    "are you alone", "how old are you", "send me a picture", "can we meet",
    "send nude", "don't tell anyone", "i can help you get $$$", "private chat",
    "text me on my personal", "msg me privately", "give me your number"
]

BENIGN_PATTERNS = [
    "check out this link", "lol that's funny", "thanks for the info", "see you tomorrow",
    "happy birthday", "that's amazing", "i love this song", "great product recommendation",
    "where are you located", "let's meet at the cafe"
]

YOUNG_VOCAB = [
    "school", "homework", "teacher", "play", "class", "snap", "insta", "game"
]

ADULT_VOCAB = [
    "meeting", "project", "invoice", "hiring", "promotion", "schedule"
]

def make_suspicious_text():
    parts = []
    if random.random() < 0.7:
        parts.append(random.choice(SUSPICIOUS_PATTERNS))
    if random.random() < 0.5:
        parts.append(random.choice(["i can be your friend", "you seem young", "no one will know"]))
    if random.random() < 0.5:
        parts.append(random.choice(["message me privately", "my insta is user" + str(random.randint(10,999))]))
    if random.random() < 0.45:
        parts.append(random.choice(YOUNG_VOCAB))
    # add noise
    if random.random() < 0.3:
        parts.append(random.choice(["ok", "pls", "thx", "brb"]))
    return " ".join(parts)

def make_benign_text():
    parts = []
    parts.append(random.choice(BENIGN_PATTERNS))
    if random.random() < 0.3:
        parts.append(random.choice(ADULT_VOCAB))
    if random.random() < 0.2:
        parts.append(" ".join(random.choices(["ok","thanks","yes","no","maybe","see you"], k=random.randint(1,3))))
    return " ".join(parts)

def generate(out_path: Path, n=2000, suspicious_ratio=0.12, seed=42):
    random.seed(seed)
    start = datetime.utcnow() - timedelta(days=180)
    rows = []
    n_sus = int(n * suspicious_ratio)
    n_ben = n - n_sus
    idc = 1
    for _ in trange(n_sus, desc="Generating suspicious"):
        text = make_suspicious_text()
        ts = start + timedelta(minutes=random.randint(0, 60*24*180))
        rows.append({"msg_id": f"M{idc:07d}", "user_id": f"U{random.randint(1,5000):06d}", "timestamp": ts.isoformat(sep=" "), "text": text, "is_suspicious": 1})
        idc += 1
    for _ in trange(n_ben, desc="Generating benign"):
        text = make_benign_text()
        ts = start + timedelta(minutes=random.randint(0, 60*24*180))
        rows.append({"msg_id": f"M{idc:07d}", "user_id": f"U{random.randint(1,5000):06d}", "timestamp": ts.isoformat(sep=" "), "text": text, "is_suspicious": 0})
        idc += 1
    random.shuffle(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["msg_id","user_id","timestamp","text","is_suspicious"])
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
    print(f"Wrote {len(rows)} rows to {out_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", "-o", default="data/messages_synth.csv")
    parser.add_argument("--n", type=int, default=5000)
    parser.add_argument("--suspicious-ratio", type=float, default=0.12)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    generate(Path(args.out), n=args.n, suspicious_ratio=args.suspicious_ratio, seed=args.seed)