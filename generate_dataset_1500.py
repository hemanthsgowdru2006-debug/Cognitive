"""
NEO-EYE  —  generate_dataset.py  (balanced fix)
=================================================
Problem: Previous version produced:
  0 = 1341  (too many)
  1 = 155   (too few)
  2 = 4     (almost nothing — model can't learn this!)

Fix: Deliberately generate balanced groups with
clear feature patterns per class so the model
can actually distinguish all 3 labels.

Target distribution: ~500 each (0, 1, 2)
"""

import pandas as pd
import numpy as np

np.random.seed(42)

def make_group(n, label, em_range, fix_range, pursuit_range, blink_range):
    return {
        "age":          np.random.randint(10, 25, n),
        "gender":       np.random.randint(0, 2, n),
        "emotion":      np.random.randint(0, 5, n),
        "eye_movement": np.round(np.random.uniform(*em_range, n), 3),
        "fixation":     np.round(np.random.uniform(*fix_range, n), 3),
        "pupil":        np.random.randint(200000, 320000, n),
        "pursuit":      np.round(np.random.uniform(*pursuit_range, n), 3),
        "blink_rate":   np.random.randint(*blink_range, n),
        "cognitive":    np.full(n, label)
    }

# ── Class 0: Normal ───────────────────────────────────────────
g0 = make_group(500, label=0,
    em_range      = (0.5, 1.8),
    fix_range     = (0.25, 0.40),
    pursuit_range = (1.5, 3.0),
    blink_range   = (8, 20)
)

# ── Class 1: Mild Concern ─────────────────────────────────────
g1 = make_group(500, label=1,
    em_range      = (1.5, 2.5),
    fix_range     = (0.10, 0.24),
    pursuit_range = (0.5, 1.4),
    blink_range   = (1, 8)
)

# ── Class 2: Significant Concern ─────────────────────────────
g2 = make_group(500, label=2,
    em_range      = (2.0, 2.8),
    fix_range     = (0.0, 0.09),
    pursuit_range = (0.1, 0.49),
    blink_range   = (0, 2)
)

# ── Combine & shuffle ─────────────────────────────────────────
df = pd.concat([
    pd.DataFrame(g0),
    pd.DataFrame(g1),
    pd.DataFrame(g2)
]).sample(frac=1, random_state=42).reset_index(drop=True)

# ── Save ──────────────────────────────────────────────────────
out_path = "backend/neo_eye_dataset_1500.csv"
df.to_csv(out_path, index=False)

print(f"Dataset saved: {out_path}")
print(f"Total rows: {len(df)}")
print("\nCognitive label distribution:")
dist = df["cognitive"].value_counts().sort_index()
for label, count in dist.items():
    bar = "█" * (count // 10)
    names = {0: "Normal         ", 1: "Mild Concern   ", 2: "High Concern   "}
    print(f"  {names[label]} ({label})  {count:>4}  {bar}")

print("\nFeature ranges per class:")
for label in [0, 1, 2]:
    sub = df[df["cognitive"] == label]
    print(f"\n  Class {label}:")
    for col in ["eye_movement", "fixation", "pursuit", "blink_rate"]:
        print(f"    {col:<15} min={sub[col].min():.3f}  max={sub[col].max():.3f}  mean={sub[col].mean():.3f}")