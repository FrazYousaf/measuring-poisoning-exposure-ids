#!/usr/bin/env python3
"""Three-seed family-balanced trusted replay ablation."""

# 1. Imports and fixed configuration
import gc
import hashlib
import json
import math
import os
import platform
import sys
import time
import warnings
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

EXPERIMENT_ID = "GAIDS_FAMILY_BALANCED_REPLAY_ABLATION_3SEED"
DATA_SEED = 2026
MODEL_SEEDS = [42, 43, 44]

TRAIN_FRAC = 0.20
MODEL_VAL_FRAC = 0.10
SAFETY_FRAC = 0.10
STREAM_FRAC = 0.60

WINDOW_SIZE = 100_000
UPDATE_EVERY_WINDOWS = 5
READ_CHUNK = 250_000

TRUSTED_REPLAY_BENIGN = 50_000
TRUSTED_REPLAY_ATTACK = 50_000
MAX_TARGET_PER_CLASS = 5_000

BASE_BENIGN_CONF = 0.95
BASE_ATTACK_CONF = 0.95
ADAPT_LAMBDA = 0.5

MODEL_VAL_PER_CLASS = 100_000
SAFETY_ANCHOR_PER_CLASS = 50_000
RETENTION_MAX_PER_ATTACK_FAMILY = 10_000

REPLAY_MODES = [
    "random_attack_replay",
    "family_balanced_attack_replay",
]

POLICIES = ["balanced_dual_guard_replay"]

CONFORMAL_ALPHA = 0.05
RMD_Q = 0.95

try:
    import torch
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
except Exception:
    DEVICE = "cpu"

OUTPUT_ROOT = Path(os.environ.get("GAIDS_OUTPUT_ROOT", "/kaggle/working"))
OUT = OUTPUT_ROOT / EXPERIMENT_ID
OUT.mkdir(parents=True, exist_ok=True)

print("Experiment:", EXPERIMENT_ID)
print("Device:", DEVICE)
print("Seeds:", MODEL_SEEDS)
print("Policies:", POLICIES)
print("Replay modes:", REPLAY_MODES)
print("Split: per-family temporal 20/10/10/60")
print("Future: exact-group-disjoint from retained historical data")
print("Poisoning: NONE")

# 2. Dataset discovery, schema, features

DATA_ROOT = Path(os.environ.get("GAIDS_DATA_ROOT", "/kaggle/input"))
matches = list(DATA_ROOT.rglob("NF-ToN-IoT-v3.csv"))
if not matches:
    raise FileNotFoundError(f"NF-ToN-IoT-v3.csv not found under {DATA_ROOT}")
DATA_PATH = matches[0]

LABEL_COL = "Label"
ATTACK_COL = "Attack"
TIME_COL = "FLOW_START_MILLISECONDS"
END_TIME_COL = "FLOW_END_MILLISECONDS"

FEATURES = [
    "L4_SRC_PORT","L4_DST_PORT","PROTOCOL","L7_PROTO","IN_BYTES","IN_PKTS",
    "OUT_BYTES","OUT_PKTS","TCP_FLAGS","CLIENT_TCP_FLAGS","SERVER_TCP_FLAGS",
    "FLOW_DURATION_MILLISECONDS","DURATION_IN","DURATION_OUT","MIN_TTL","MAX_TTL",
    "LONGEST_FLOW_PKT","SHORTEST_FLOW_PKT","MIN_IP_PKT_LEN","MAX_IP_PKT_LEN",
    "SRC_TO_DST_SECOND_BYTES","DST_TO_SRC_SECOND_BYTES",
    "RETRANSMITTED_IN_BYTES","RETRANSMITTED_IN_PKTS",
    "RETRANSMITTED_OUT_BYTES","RETRANSMITTED_OUT_PKTS",
    "SRC_TO_DST_AVG_THROUGHPUT","DST_TO_SRC_AVG_THROUGHPUT",
    "NUM_PKTS_UP_TO_128_BYTES","NUM_PKTS_128_TO_256_BYTES",
    "NUM_PKTS_256_TO_512_BYTES","NUM_PKTS_512_TO_1024_BYTES",
    "NUM_PKTS_1024_TO_1514_BYTES","TCP_WIN_MAX_IN","TCP_WIN_MAX_OUT",
    "ICMP_TYPE","ICMP_IPV4_TYPE","DNS_QUERY_ID","DNS_QUERY_TYPE","DNS_TTL_ANSWER",
    "FTP_COMMAND_RET_CODE","SRC_TO_DST_IAT_MIN","SRC_TO_DST_IAT_MAX",
    "SRC_TO_DST_IAT_AVG","SRC_TO_DST_IAT_STDDEV","DST_TO_SRC_IAT_MIN",
    "DST_TO_SRC_IAT_MAX","DST_TO_SRC_IAT_AVG","DST_TO_SRC_IAT_STDDEV"
]

USECOLS = list(dict.fromkeys(
    FEATURES + [LABEL_COL, ATTACK_COL, TIME_COL, END_TIME_COL]
))

cols = set(pd.read_csv(DATA_PATH, nrows=5, low_memory=False).columns)
if set(USECOLS) - cols:
    raise ValueError(f"Missing columns: {sorted(set(USECOLS)-cols)}")
if len(FEATURES) != 49:
    raise ValueError(f"Expected 49 features, got {len(FEATURES)}")

print("Dataset:", DATA_PATH)
print("File bytes:", DATA_PATH.stat().st_size)

# 3. Helpers: hashing, deterministic sampling, metrics

MASK64 = np.uint64(0xFFFFFFFFFFFFFFFF)

def splitmix64_uint(x):
    x = np.asarray(x, dtype=np.uint64)
    z = (x + np.uint64(0x9E3779B97F4A7C15)) & MASK64
    z = ((z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)) & MASK64
    z = ((z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)) & MASK64
    return z ^ (z >> np.uint64(31))

def priority_for_rows(row_indices, seed):
    return splitmix64_uint(
        np.asarray(row_indices, dtype=np.uint64) ^ np.uint64(seed)
    )

class PrioritySampler:
    def __init__(self, capacity, seed):
        self.capacity = int(capacity)
        self.seed = int(seed)
        self.X = None
        self.y = None
        self.keys = np.empty(0, dtype=np.uint64)

    def update(self, X, y, global_idx):
        if len(y) == 0:
            return
        keys = priority_for_rows(global_idx, self.seed)
        if self.X is None:
            Xc, yc, kc = X.copy(), y.copy(), keys
        else:
            Xc = np.concatenate([self.X, X], axis=0)
            yc = np.concatenate([self.y, y], axis=0)
            kc = np.concatenate([self.keys, keys])

        if len(yc) > self.capacity:
            keep = np.argpartition(kc, self.capacity - 1)[:self.capacity]
            keep = keep[np.argsort(kc[keep], kind="mergesort")]
            Xc, yc, kc = Xc[keep], yc[keep], kc[keep]

        self.X, self.y, self.keys = Xc, yc, kc

def normalize_features(df):
    return (
        df[FEATURES]
        .replace([np.inf, -np.inf], np.nan)
        .astype(np.float32)
    )

def feature_hash(df_norm):
    return pd.util.hash_pandas_object(
        df_norm, index=False, categorize=False
    ).to_numpy(dtype=np.uint64)

def confusion_counts(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.uint8)
    y_pred = np.asarray(y_pred, dtype=np.uint8)
    return {
        "tn": int(((y_true == 0) & (y_pred == 0)).sum()),
        "fp": int(((y_true == 0) & (y_pred == 1)).sum()),
        "fn": int(((y_true == 1) & (y_pred == 0)).sum()),
        "tp": int(((y_true == 1) & (y_pred == 1)).sum()),
    }

def add_counts(total, new):
    for k in ("tn","fp","fn","tp"):
        total[k] += int(new[k])

def metrics_from_counts(c):
    tn, fp, fn, tp = c["tn"], c["fp"], c["fn"], c["tp"]
    precision = tp/(tp+fp) if tp+fp else np.nan
    recall = tp/(tp+fn) if tp+fn else np.nan
    f1 = 2*precision*recall/(precision+recall) if (
        np.isfinite(precision) and np.isfinite(recall) and precision+recall
    ) else np.nan
    fpr = fp/(fp+tn) if fp+tn else np.nan
    tnr = tn/(tn+fp) if tn+fp else np.nan
    bacc = (recall+tnr)/2 if np.isfinite(recall) and np.isfinite(tnr) else np.nan
    acc = (tp+tn)/max(tp+tn+fp+fn,1)
    return {
        "accuracy":acc, "attack_precision":precision, "attack_recall":recall,
        "attack_f1":f1, "fpr":fpr, "balanced_accuracy":bacc, **c
    }

def model_metrics(model, X, y):
    p = model.predict_proba(X)[:,1]
    return metrics_from_counts(
        confusion_counts(y, (p >= 0.5).astype(np.uint8))
    )

def spw_for(y):
    y = np.asarray(y, dtype=np.uint8)
    return int((y==0).sum()) / max(int((y==1).sum()),1)

def model_hash(model):
    try:
        raw = model.get_booster().save_raw(raw_format="ubj")
    except TypeError:
        raw = model.get_booster().save_raw()
    return hashlib.sha256(bytes(raw)).hexdigest()

# 4. First pass: exact family totals and per-family temporal boundaries

family_totals = defaultdict(int)
total_rows = 0
prev_t = None

for chunk in pd.read_csv(
    DATA_PATH,
    usecols=[LABEL_COL, ATTACK_COL, TIME_COL],
    chunksize=READ_CHUNK,
    low_memory=False,
):
    tt = chunk[TIME_COL].to_numpy()
    if len(tt) > 1 and np.any(np.diff(tt) < 0):
        raise ValueError("Timestamp reversal inside a raw chunk")
    if prev_t is not None and len(tt) and int(tt.min()) < prev_t:
        raise ValueError("Timestamp reversal between raw chunks")
    if len(tt):
        prev_t = int(tt.max())

    y = chunk[LABEL_COL].astype(np.uint8).to_numpy()
    fam = chunk[ATTACK_COL].fillna("UNKNOWN").astype(str).to_numpy()
    cls = np.where(y == 0, "Benign", fam)

    for k,v in pd.Series(cls).value_counts().items():
        family_totals[str(k)] += int(v)
    total_rows += len(chunk)

family_totals = dict(sorted(family_totals.items()))
bounds = {}
split_rows = []

for cls, n in family_totals.items():
    n20 = int(math.floor(0.20*n))
    n30 = int(math.floor(0.30*n))
    n40 = int(math.floor(0.40*n))
    bounds[cls] = {
        "train_end": n20,
        "val_end": n30,
        "safety_end": n40,
        "total": n,
    }
    split_rows.append({
        "class": cls,
        "total": n,
        "train_20": n20,
        "model_val_10": n30-n20,
        "safety_10": n40-n30,
        "future_60": n-n40,
    })

split_df = pd.DataFrame(split_rows)
split_df.to_csv(OUT/"planned_class_temporal_split.csv", index=False)

print("Total rows:", f"{total_rows:,}")
display(split_df)

# 5. Second pass: build natural TRAIN and exact train-feature groups

seen = defaultdict(int)
train_X_parts = []
train_y_parts = []
train_family_parts = []
train_hash_parts = []

for chunk in pd.read_csv(
    DATA_PATH, usecols=USECOLS, chunksize=READ_CHUNK, low_memory=False
):
    y_all = chunk[LABEL_COL].astype(np.uint8).to_numpy()
    fam_all = chunk[ATTACK_COL].fillna("UNKNOWN").astype(str).to_numpy()
    cls_all = np.where(y_all == 0, "Benign", fam_all)

    for cls in np.unique(cls_all):
        loc = np.flatnonzero(cls_all == cls)
        nloc = len(loc)
        start = seen[str(cls)]
        pos = np.arange(start, start+nloc)
        b = bounds[str(cls)]

        m = pos < b["train_end"]
        if m.any():
            ii = loc[m]
            norm = normalize_features(chunk.iloc[ii])
            train_X_parts.append(norm.to_numpy(copy=True))
            train_y_parts.append(y_all[ii].copy())
            train_family_parts.append(cls_all[ii].astype(object, copy=True))
            train_hash_parts.append(feature_hash(norm))

        seen[str(cls)] += nloc

X_train = np.concatenate(train_X_parts, axis=0)
y_train = np.concatenate(train_y_parts).astype(np.uint8)
train_family = np.concatenate(train_family_parts).astype(str)
train_hash = np.unique(np.concatenate(train_hash_parts))

del train_X_parts, train_y_parts, train_family_parts, train_hash_parts
gc.collect()

print("Train:", X_train.shape)
print("Train attack rate:", float(y_train.mean()))
print("Train attack-family counts:")
print(pd.Series(train_family[y_train==1]).value_counts().sort_index())
print("Unique train vectors:", f"{len(train_hash):,}")
print("Natural within-train duplicate fraction:",
      round(1.0 - len(train_hash)/len(y_train), 6))

# 6. Third pass: group-purged model validation

seen = defaultdict(int)
val_samplers = {
    0: PrioritySampler(MODEL_VAL_PER_CLASS, DATA_SEED+100),
    1: PrioritySampler(MODEL_VAL_PER_CLASS, DATA_SEED+101),
}
val_hash_parts = []
val_audit = defaultdict(lambda: {"planned":0,"purged":0,"retained":0})
global_row = 0

for chunk in pd.read_csv(
    DATA_PATH, usecols=USECOLS, chunksize=READ_CHUNK, low_memory=False
):
    y_all = chunk[LABEL_COL].astype(np.uint8).to_numpy()
    fam_all = chunk[ATTACK_COL].fillna("UNKNOWN").astype(str).to_numpy()
    cls_all = np.where(y_all == 0, "Benign", fam_all)

    for cls in np.unique(cls_all):
        loc = np.flatnonzero(cls_all == cls)
        nloc = len(loc)
        start = seen[str(cls)]
        pos = np.arange(start,start+nloc)
        b = bounds[str(cls)]
        m = (pos >= b["train_end"]) & (pos < b["val_end"])

        if m.any():
            ii = loc[m]
            norm = normalize_features(chunk.iloc[ii])
            hh = feature_hash(norm)
            overlap = np.isin(hh, train_hash, assume_unique=False)
            keep = ~overlap
            key = str(cls)
            val_audit[key]["planned"] += len(ii)
            val_audit[key]["purged"] += int(overlap.sum())
            val_audit[key]["retained"] += int(keep.sum())

            if keep.any():
                X = norm.to_numpy(copy=True)[keep]
                yy = y_all[ii][keep]
                gi = global_row + ii[keep]
                val_hash_parts.append(hh[keep])
                for c in (0,1):
                    cm = yy == c
                    if cm.any():
                        val_samplers[c].update(X[cm], yy[cm], gi[cm])

        seen[str(cls)] += nloc
    global_row += len(chunk)

val_hash = np.unique(np.concatenate(val_hash_parts))
hist_train_val_hash = np.union1d(train_hash, val_hash)

for c in (0,1):
    if val_samplers[c].X is None or len(val_samplers[c].y) < MODEL_VAL_PER_CLASS:
        raise RuntimeError(f"Insufficient retained validation class {c}")

X_model_val = np.concatenate([
    val_samplers[0].X[:MODEL_VAL_PER_CLASS],
    val_samplers[1].X[:MODEL_VAL_PER_CLASS]
], axis=0)
y_model_val = np.concatenate([
    val_samplers[0].y[:MODEL_VAL_PER_CLASS],
    val_samplers[1].y[:MODEL_VAL_PER_CLASS]
]).astype(np.uint8)

rr = np.random.default_rng(DATA_SEED + MODEL_VAL_PER_CLASS)
perm = rr.permutation(len(y_model_val))
X_model_val, y_model_val = X_model_val[perm], y_model_val[perm]

val_audit_df = pd.DataFrame(
    [{"class":k,**v} for k,v in val_audit.items()]
).sort_values("class")
val_audit_df["purge_rate"] = (
    val_audit_df.purged / val_audit_df.planned.clip(lower=1)
)
val_audit_df.to_csv(OUT/"validation_group_purge.csv", index=False)

del val_samplers, val_hash_parts
gc.collect()

print("Model validation:", X_model_val.shape)
display(val_audit_df)

# 7. Fourth pass: group-purged SAFETY/TRUSTED block + protected family-retention challenge set

seen = defaultdict(int)
safety_samplers = {
    0: PrioritySampler(SAFETY_ANCHOR_PER_CLASS, DATA_SEED+200),
    1: PrioritySampler(SAFETY_ANCHOR_PER_CLASS, DATA_SEED+201),
}

attack_families = sorted([k for k in family_totals.keys() if k != "Benign"])

def stable_family_seed(name):
    h = hashlib.sha256(str(name).encode("utf-8")).hexdigest()
    return DATA_SEED + 300 + (int(h[:8], 16) % 1_000_000)

retention_samplers = {
    fam: PrioritySampler(RETENTION_MAX_PER_ATTACK_FAMILY, stable_family_seed(fam))
    for fam in attack_families
}

safety_hash_parts = []
safety_audit = defaultdict(lambda: {"planned":0,"purged":0,"retained":0})
global_row = 0

for chunk in pd.read_csv(
    DATA_PATH, usecols=USECOLS, chunksize=READ_CHUNK, low_memory=False
):
    y_all = chunk[LABEL_COL].astype(np.uint8).to_numpy()
    fam_all = chunk[ATTACK_COL].fillna("UNKNOWN").astype(str).to_numpy()
    cls_all = np.where(y_all == 0, "Benign", fam_all)

    for cls in np.unique(cls_all):
        loc = np.flatnonzero(cls_all == cls)
        nloc = len(loc)
        start = seen[str(cls)]
        pos = np.arange(start,start+nloc)
        b = bounds[str(cls)]
        m = (pos >= b["val_end"]) & (pos < b["safety_end"])

        if m.any():
            ii = loc[m]
            norm = normalize_features(chunk.iloc[ii])
            hh = feature_hash(norm)
            overlap = np.isin(hh, hist_train_val_hash, assume_unique=False)
            keep = ~overlap
            key = str(cls)
            safety_audit[key]["planned"] += len(ii)
            safety_audit[key]["purged"] += int(overlap.sum())
            safety_audit[key]["retained"] += int(keep.sum())

            if keep.any():
                X = norm.to_numpy(copy=True)[keep]
                yy = y_all[ii][keep]
                gi = global_row + ii[keep]
                safety_hash_parts.append(hh[keep])

                # Binary balanced safety anchor (kept for conformal/RMD logic).
                for c in (0,1):
                    cm = yy == c
                    if cm.any():
                        safety_samplers[c].update(X[cm], yy[cm], gi[cm])

                # Protected per-attack-family challenge set for forgetting audit.
                # These rows are NEVER used to train a candidate.
                if key in retention_samplers:
                    retention_samplers[key].update(X, yy, gi)

        seen[str(cls)] += nloc
    global_row += len(chunk)

safety_hash = np.unique(np.concatenate(safety_hash_parts))
historical_all_hash = np.union1d(hist_train_val_hash, safety_hash)

for c in (0,1):
    if safety_samplers[c].X is None or len(safety_samplers[c].y) < SAFETY_ANCHOR_PER_CLASS:
        raise RuntimeError(f"Insufficient retained safety class {c}")

X_safety = np.concatenate([
    safety_samplers[0].X[:SAFETY_ANCHOR_PER_CLASS],
    safety_samplers[1].X[:SAFETY_ANCHOR_PER_CLASS]
], axis=0)
y_safety = np.concatenate([
    safety_samplers[0].y[:SAFETY_ANCHOR_PER_CLASS],
    safety_samplers[1].y[:SAFETY_ANCHOR_PER_CLASS]
]).astype(np.uint8)

rr = np.random.default_rng(DATA_SEED + SAFETY_ANCHOR_PER_CLASS)
perm = rr.permutation(len(y_safety))
X_safety, y_safety = X_safety[perm], y_safety[perm]

RETENTION_X = {}
retention_rows = []
for fam in attack_families:
    sampler = retention_samplers[fam]
    if sampler.X is None or len(sampler.y) == 0:
        raise RuntimeError(f"No retained historical challenge rows for attack family {fam}")
    RETENTION_X[fam] = sampler.X.astype(np.float32, copy=True)
    retention_rows.append({
        "attack_family": fam,
        "retained_safety_available": int(safety_audit[fam]["retained"]),
        "challenge_rows": int(len(sampler.y)),
    })

retention_support_df = pd.DataFrame(retention_rows).sort_values("attack_family")
retention_support_df.to_csv(OUT/"retention_challenge_support.csv", index=False)

safety_audit_df = pd.DataFrame(
    [{"class":k,**v} for k,v in safety_audit.items()]
).sort_values("class")
safety_audit_df["purge_rate"] = (
    safety_audit_df.purged / safety_audit_df.planned.clip(lower=1)
)
safety_audit_df.to_csv(OUT/"safety_group_purge.csv", index=False)

del safety_samplers, retention_samplers, safety_hash_parts
gc.collect()

print("Safety anchor:", X_safety.shape)
print("Historical unique vector groups:", f"{len(historical_all_hash):,}")
print("Protected attack-family challenge set:")
display(retention_support_df)
display(safety_audit_df)

# 8. Static models, FIXED trusted replay, and historical RMD calibration

static_models = {}
adaptive_trees = {}
static_safety_rows = []

# Fixed trusted replay composition for ALL seeds.
# The benign replay is identical in both A/B branches.
idx_b = np.flatnonzero(y_train == 0)
idx_a = np.flatnonzero(y_train == 1)
if len(idx_b) < TRUSTED_REPLAY_BENIGN or len(idx_a) < TRUSTED_REPLAY_ATTACK:
    raise RuntimeError("Not enough train rows for trusted replay")

# Match the current baseline random replay exactly: same RNG seed and
# benign draw first, then the random attack draw.
replay_rng = np.random.default_rng(DATA_SEED)
replay_b = np.sort(
    replay_rng.choice(idx_b, TRUSTED_REPLAY_BENIGN, replace=False)
)
replay_a_random = np.sort(
    replay_rng.choice(idx_a, TRUSTED_REPLAY_ATTACK, replace=False)
)

# Family-balanced attack replay WITHOUT replacement.
# Water-filling allocation: give families as equal a share as possible.
# If a rare family has fewer than its equal-share quota, include all of it
# and redistribute the remaining slots across the larger families.
attack_families = sorted(pd.unique(train_family[idx_a]).tolist())
attack_indices_by_family = {
    fam: np.flatnonzero((y_train == 1) & (train_family == fam))
    for fam in attack_families
}

def capped_equal_family_allocation(capacities, total):
    capacities = {str(k): int(v) for k, v in capacities.items()}
    if sum(capacities.values()) < total:
        raise RuntimeError("Insufficient total attack rows for requested replay")

    alloc = {fam: 0 for fam in sorted(capacities)}
    active = sorted(capacities)
    remaining = int(total)

    while remaining > 0:
        if not active:
            raise RuntimeError("Allocation exhausted before filling replay")

        # Equal-share target among the families still able to contribute.
        q, r = divmod(remaining, len(active))
        desired = {
            fam: q + (1 if i < r else 0)
            for i, fam in enumerate(active)
        }

        capped = [fam for fam in active if capacities[fam] < desired[fam]]
        if capped:
            for fam in capped:
                take = capacities[fam]
                alloc[fam] += take
                remaining -= take
                capacities[fam] -= take
            active = [fam for fam in active if fam not in capped]
            continue

        for fam in active:
            take = desired[fam]
            alloc[fam] += take
            capacities[fam] -= take
            remaining -= take
        break

    if sum(alloc.values()) != total:
        raise RuntimeError(f"Family allocation sums to {sum(alloc.values())}, expected {total}")
    return alloc

family_capacities = {
    fam: len(attack_indices_by_family[fam])
    for fam in attack_families
}
family_alloc = capped_equal_family_allocation(
    family_capacities, TRUSTED_REPLAY_ATTACK
)

balanced_rng = np.random.default_rng(DATA_SEED + 777)
balanced_attack_parts = []
for fam in attack_families:
    pool = attack_indices_by_family[fam]
    n_take = family_alloc[fam]
    chosen = np.sort(balanced_rng.choice(pool, n_take, replace=False))
    balanced_attack_parts.append(chosen)

replay_a_balanced = np.sort(np.concatenate(balanced_attack_parts))
assert len(replay_a_balanced) == TRUSTED_REPLAY_ATTACK
assert len(np.unique(replay_a_balanced)) == TRUSTED_REPLAY_ATTACK

REPLAY_BANK = {}
for replay_mode, attack_idx in {
    "random_attack_replay": replay_a_random,
    "family_balanced_attack_replay": replay_a_balanced,
}.items():
    replay_idx = np.concatenate([replay_b, attack_idx])
    REPLAY_BANK[replay_mode] = (
        X_train[replay_idx].astype(np.float32, copy=True),
        y_train[replay_idx].astype(np.uint8, copy=True),
    )

# Save exact attack replay composition for auditability.
composition_rows = []
for replay_mode, attack_idx in {
    "random_attack_replay": replay_a_random,
    "family_balanced_attack_replay": replay_a_balanced,
}.items():
    vc = pd.Series(train_family[attack_idx]).value_counts()
    for fam in attack_families:
        composition_rows.append({
            "replay_mode": replay_mode,
            "attack_family": fam,
            "available_train_rows": int(family_capacities[fam]),
            "selected_attack_replay_rows": int(vc.get(fam, 0)),
        })

replay_composition_df = pd.DataFrame(composition_rows)
replay_composition_df.to_csv(OUT/"trusted_attack_replay_composition.csv", index=False)

print("Trusted benign replay rows:", len(replay_b))
print("Trusted attack replay rows per branch:", TRUSTED_REPLAY_ATTACK)
print("Attack replay composition:")
display(replay_composition_df.pivot(
    index="attack_family",
    columns="replay_mode",
    values="selected_attack_replay_rows"
).reset_index())

for seed in MODEL_SEEDS:
    model = xgb.XGBClassifier(
        objective="binary:logistic",
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=8,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        scale_pos_weight=spw_for(y_train),
        eval_metric="logloss",
        tree_method="hist",
        device=DEVICE,
        random_state=seed,
        n_jobs=-1,
        early_stopping_rounds=50,
    )
    t0=time.time()
    model.fit(
        X_train,y_train,
        eval_set=[(X_model_val,y_model_val)],
        verbose=False
    )
    static_models[seed]=model
    adaptive_trees[seed]=int(model.best_iteration)+1

    sm=model_metrics(model,X_safety,y_safety)
    static_safety_rows.append({
        "seed":seed,
        "best_iteration":int(model.best_iteration),
        "train_seconds":time.time()-t0,
        **sm
    })

static_safety_df=pd.DataFrame(static_safety_rows)
static_safety_df.to_csv(OUT/"static_safety_metrics.csv",index=False)
display(static_safety_df)

# RMD reference: earliest trusted TRAIN only.
imputer=SimpleImputer(strategy="median")
imputer.fit(X_train)
if np.any(~np.isfinite(imputer.statistics_)):
    raise ValueError("Non-finite RMD imputation statistic")

scaler=StandardScaler()
SRC_CHUNK=100_000
D=X_train.shape[1]

for start in range(0,len(X_train),SRC_CHUNK):
    scaler.partial_fit(imputer.transform(X_train[start:start+SRC_CHUNK]))

sum_global=np.zeros(D,dtype=np.float64)
sum_class={0:np.zeros(D),1:np.zeros(D)}
count_global=0
count_class={0:0,1:0}

for start in range(0,len(X_train),SRC_CHUNK):
    end=min(start+SRC_CHUNK,len(X_train))
    z=scaler.transform(imputer.transform(X_train[start:end])).astype(np.float64,copy=False)
    yy=y_train[start:end]
    sum_global += z.sum(axis=0)
    count_global += len(z)
    for c in (0,1):
        m=yy==c
        if m.any():
            sum_class[c] += z[m].sum(axis=0)
            count_class[c] += int(m.sum())

mu_global=sum_global/count_global
mu_class={c:sum_class[c]/count_class[c] for c in (0,1)}
scatter_shared=np.zeros((D,D),dtype=np.float64)
scatter_global=np.zeros((D,D),dtype=np.float64)

for start in range(0,len(X_train),SRC_CHUNK):
    end=min(start+SRC_CHUNK,len(X_train))
    z=scaler.transform(imputer.transform(X_train[start:end])).astype(np.float64,copy=False)
    yy=y_train[start:end]
    dg=z-mu_global
    scatter_global += dg.T@dg
    for c in (0,1):
        m=yy==c
        if m.any():
            dc=z[m]-mu_class[c]
            scatter_shared += dc.T@dc

cov_shared=0.5*((scatter_shared/count_global)+(scatter_shared/count_global).T)
cov_global=0.5*((scatter_global/count_global)+(scatter_global/count_global).T)

def symmetric_psd_pinv(cov,rcond=1e-10):
    eigvals,eigvecs=np.linalg.eigh(cov)
    eigvals=np.where(eigvals<0,0,eigvals)
    cutoff=rcond*max(float(eigvals.max()),1.0)
    inv=np.zeros_like(eigvals)
    keep=eigvals>cutoff
    inv[keep]=1.0/eigvals[keep]
    p=(eigvecs*inv)@eigvecs.T
    return 0.5*(p+p.T)

precision_shared=symmetric_psd_pinv(cov_shared)
precision_global=symmetric_psd_pinv(cov_global)

def rmd0_scores(X):
    z=scaler.transform(imputer.transform(X)).astype(np.float64,copy=False)
    d0=z-mu_class[0]
    dg=z-mu_global
    md0=np.einsum("ij,jk,ik->i",d0,precision_shared,d0)
    mdg=np.einsum("ij,jk,ik->i",dg,precision_global,dg)
    return md0-mdg

RMD_THRESHOLDS={}
val_rmd0=rmd0_scores(X_model_val)

for seed in MODEL_SEEDS:
    p_val=static_models[seed].predict_proba(X_model_val)[:,1]
    good=(y_model_val==0)&(p_val<0.5)
    if not good.any():
        raise RuntimeError(f"No correct benign validation rows seed {seed}")
    RMD_THRESHOLDS[seed]=float(np.quantile(val_rmd0[good],RMD_Q))

print("RMD thresholds:",RMD_THRESHOLDS)

# X_train is no longer needed after model/RMD/replay construction.
del X_train,y_train,train_family,idx_b,idx_a,replay_idx,replay_b,replay_a_random,replay_a_balanced,balanced_attack_parts,attack_indices_by_family,val_rmd0
gc.collect()

# 9. A/B branch definitions + family-retention audit helpers

BRANCH_SPECS = []
for seed in MODEL_SEEDS:
    BRANCH_SPECS.extend([
        {
            "name": f"seed{seed}_balanced_guard_random_replay",
            "seed": seed,
            "method": "balanced_dual_guard_replay",
            "replay_mode": "random_attack_replay",
        },
        {
            "name": f"seed{seed}_balanced_guard_family_replay",
            "seed": seed,
            "method": "balanced_dual_guard_replay",
            "replay_mode": "family_balanced_attack_replay",
        },
    ])

def make_candidate(seed, y):
    return xgb.XGBClassifier(
        objective="binary:logistic",
        n_estimators=adaptive_trees[seed],
        learning_rate=0.05,
        max_depth=8,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        scale_pos_weight=spw_for(y),
        eval_metric="logloss",
        tree_method="hist",
        device=DEVICE,
        random_state=seed,
        n_jobs=-1,
    )

def select_lowest(values, indices, k):
    indices=np.asarray(indices,dtype=np.int64)
    if len(indices)==0 or k<=0:
        return np.empty(0,dtype=np.int64)
    k=min(k,len(indices))
    if len(indices)<=k:
        return indices[np.argsort(values[indices],kind="mergesort")]
    local=np.argpartition(values[indices],k-1)[:k]
    chosen=indices[local]
    return chosen[np.argsort(values[chosen],kind="mergesort")]

def select_highest(values, indices, k):
    indices=np.asarray(indices,dtype=np.int64)
    if len(indices)==0 or k<=0:
        return np.empty(0,dtype=np.int64)
    k=min(k,len(indices))
    if len(indices)<=k:
        return indices[np.argsort(-values[indices],kind="mergesort")]
    local=np.argpartition(-values[indices],k-1)[:k]
    chosen=indices[local]
    return chosen[np.argsort(-values[chosen],kind="mergesort")]

def dynamic_thresholds(p):
    p=np.asarray(p)
    pb=p[p<0.5]
    pa=p[p>=0.5]
    base_b=1.0-BASE_BENIGN_CONF
    base_a=BASE_ATTACK_CONF
    mu_b=float(pb.mean()) if len(pb) else base_b
    mu_a=float(pa.mean()) if len(pa) else base_a
    return (
        ADAPT_LAMBDA*mu_b+(1-ADAPT_LAMBDA)*base_b,
        ADAPT_LAMBDA*mu_a+(1-ADAPT_LAMBDA)*base_a,
    )

def conformal_quantile(scores,alpha):
    scores=np.asarray(scores,dtype=np.float64)
    scores=scores[np.isfinite(scores)]
    if len(scores)==0:
        raise RuntimeError("Empty conformal score vector")
    k=int(math.ceil((len(scores)+1)*(1-alpha)))
    k=min(max(k,1),len(scores))
    return float(np.partition(scores,k-1)[k-1])

def class_conditional_conformal_thresholds(model):
    p=model.predict_proba(X_safety)[:,1].astype(np.float64)
    return (
        conformal_quantile(p[y_safety==0],CONFORMAL_ALPHA),
        conformal_quantile(1.0-p[y_safety==1],CONFORMAL_ALPHA),
    )

def conformal_singletons(p,q0,q1):
    include0=p<=q0
    include1=(1.0-p)<=q1
    return include0 & (~include1), include1 & (~include0)

def select_target(p,rmd0,incumbent,seed,method):
    bthr,athr=dynamic_thresholds(p)
    base_b=p<=bthr
    base_a=p>=athr

    if method=="confidence_replay":
        bm=base_b
        am=base_a
        q0=q1=np.nan
    elif method=="balanced_dual_guard_replay":
        q0,q1=class_conditional_conformal_thresholds(incumbent)
        singleton0,singleton1=conformal_singletons(p,q0,q1)
        bm=base_b & singleton0 & (rmd0<=RMD_THRESHOLDS[seed])
        am=base_a & singleton1
    else:
        raise ValueError(method)

    be=np.flatnonzero(bm)
    ae=np.flatnonzero(am)

    if method=="balanced_dual_guard_replay":
        k=min(len(be),len(ae),MAX_TARGET_PER_CLASS)
        bi=select_lowest(p,be,k)
        ai=select_highest(p,ae,k)
    else:
        bi=select_lowest(p,be,MAX_TARGET_PER_CLASS)
        ai=select_highest(p,ae,MAX_TARGET_PER_CLASS)

    return {
        "bthr":float(bthr),"athr":float(athr),"q0":q0,"q1":q1,
        "benign_eligible":be,"attack_eligible":ae,
        "benign_idx":bi,"attack_idx":ai,
    }

# Static-model family recall is the fixed historical reference.
STATIC_RETENTION_RECALL = {}
for seed in MODEL_SEEDS:
    STATIC_RETENTION_RECALL[seed] = {}
    for fam, Xf in RETENTION_X.items():
        pred = (static_models[seed].predict_proba(Xf)[:,1] >= 0.5).astype(np.uint8)
        STATIC_RETENTION_RECALL[seed][fam] = float(pred.mean())


def family_retention_compare(seed, incumbent, candidate):
    rows = []
    for fam, Xf in RETENTION_X.items():
        inc_pred = (incumbent.predict_proba(Xf)[:,1] >= 0.5).astype(np.uint8)
        cand_pred = (candidate.predict_proba(Xf)[:,1] >= 0.5).astype(np.uint8)
        inc_recall = float(inc_pred.mean())
        cand_recall = float(cand_pred.mean())
        static_recall = float(STATIC_RETENTION_RECALL[seed][fam])
        rows.append({
            "attack_family": fam,
            "support": int(len(Xf)),
            "static_recall": static_recall,
            "incumbent_recall": inc_recall,
            "candidate_recall": cand_recall,
            "candidate_minus_incumbent": cand_recall - inc_recall,
            "candidate_minus_static": cand_recall - static_recall,
            "incumbent_minus_static": inc_recall - static_recall,
        })
    return rows

models = {b["name"]: static_models[b["seed"]] for b in BRANCH_SPECS}
generation = {b["name"]: 0 for b in BRANCH_SPECS}

print("Branches:", len(BRANCH_SPECS))
print("A/B mode: clean-only; automatic candidate commit")
print("Only replay construction differs between paired branches")
print("No family-retention/promotion gate is applied")
display(pd.DataFrame(BRANCH_SPECS))

# 10. Stream corrected exact-group-disjoint future and audit every candidate

static_counts={s:{"tn":0,"fp":0,"fn":0,"tp":0} for s in MODEL_SEEDS}
branch_counts={b["name"]:{"tn":0,"fp":0,"fn":0,"tp":0} for b in BRANCH_SPECS}

window_rows=[]
update_rows=[]
forgetting_rows=[]
future_audit=defaultdict(lambda:{"natural":0,"purged":0,"retained":0})

block_X=[]
block_y=[]
block_family=[]
block_p={b["name"]:[] for b in BRANCH_SPECS}

stream_rows_seen=0
full_windows_seen=0
window_id=0
update_id=0
carry=None
prev_stream_time=None


def evaluate_window(w,eligible):
    global stream_rows_seen,full_windows_seen,window_id,update_id
    global block_X,block_y,block_family,block_p

    times=w[TIME_COL].to_numpy()
    if len(times)>1 and np.any(np.diff(times)<0):
        raise ValueError(f"Chronology reversal in stream window {window_id}")

    X=normalize_features(w).to_numpy(copy=True)
    y=w[LABEL_COL].astype(np.uint8).to_numpy(copy=True)
    fam=w[ATTACK_COL].fillna("UNKNOWN").astype(str).to_numpy(copy=True)
    stream_rows_seen += len(w)

    for seed in MODEL_SEEDS:
        p=static_models[seed].predict_proba(X)[:,1]
        pred=(p>=0.5).astype(np.uint8)
        add_counts(static_counts[seed],confusion_counts(y,pred))

    for b in BRANCH_SPECS:
        name=b["name"]
        model=models[name]
        p=model.predict_proba(X)[:,1].astype(np.float32)
        pred=(p>=0.5).astype(np.uint8)
        c=confusion_counts(y,pred)
        add_counts(branch_counts[name],c)

        window_rows.append({
            "seed":b["seed"],"branch":name,"method":b["method"],"replay_mode":b["replay_mode"],
            "window_id":window_id,"full_window":bool(eligible),
            "model_generation":int(generation[name]),
            "rows":len(w),"time_min":int(times.min()),"time_max":int(times.max()),
            "offline_attack_rate":float(y.mean()),
            **metrics_from_counts(c),
        })
        if eligible:
            block_p[name].append(p)

    if eligible:
        block_X.append(X)
        block_y.append(y)
        block_family.append(fam)
        full_windows_seen += 1

        if full_windows_seen % UPDATE_EVERY_WINDOWS == 0:
            update_id += 1
            Xb=np.concatenate(block_X,axis=0)
            yb=np.concatenate(block_y)
            rmd=rmd0_scores(Xb)

            for b in BRANCH_SPECS:
                name=b["name"]
                seed=b["seed"]
                method=b["method"]
                incumbent=models[name]
                pb=np.concatenate(block_p[name]).astype(np.float32)

                sel=select_target(pb,rmd,incumbent,seed,method)
                bi=sel["benign_idx"]
                ai=sel["attack_idx"]
                train_idx=np.concatenate([bi,ai])
                pseudo_y=np.concatenate([
                    np.zeros(len(bi),dtype=np.uint8),
                    np.ones(len(ai),dtype=np.uint8),
                ])

                selected_true=yb[train_idx] if len(train_idx) else np.empty(0,dtype=np.uint8)
                pseudo_acc=float((selected_true==pseudo_y).mean()) if len(pseudo_y) else np.nan

                candidate_rows=0
                candidate_seconds=0.0
                decision="no_target_admission"
                worst_inc_family=None
                worst_inc_delta=np.nan
                worst_static_family=None
                worst_static_delta=np.nan

                if len(train_idx)>0:
                    replay_X, replay_y = REPLAY_BANK[b["replay_mode"]]
                    candidate_X=np.concatenate([replay_X,Xb[train_idx]],axis=0)
                    candidate_y=np.concatenate([replay_y,pseudo_y])
                    candidate_rows=len(candidate_y)

                    if len(np.unique(candidate_y))<2:
                        decision="single_class_no_update"
                    else:
                        candidate=make_candidate(seed,candidate_y)
                        t0=time.time()
                        candidate.fit(candidate_X,candidate_y,verbose=False)
                        candidate_seconds=time.time()-t0

                        # Core audit: historical attack-family retention.
                        audit_rows=family_retention_compare(seed,incumbent,candidate)
                        for rr in audit_rows:
                            forgetting_rows.append({
                                "seed":seed,"branch":name,"method":method,"replay_mode":b["replay_mode"],
                                "update_id":update_id,
                                "generation_before":int(generation[name]),
                                **rr,
                            })

                        worst_inc=min(audit_rows,key=lambda z:z["candidate_minus_incumbent"])
                        worst_static=min(audit_rows,key=lambda z:z["candidate_minus_static"])
                        worst_inc_family=worst_inc["attack_family"]
                        worst_inc_delta=worst_inc["candidate_minus_incumbent"]
                        worst_static_family=worst_static["attack_family"]
                        worst_static_delta=worst_static["candidate_minus_static"]

                        # Automatic commit is intentional here: we need to observe
                        # whether forgetting accumulates along an active trajectory.
                        models[name]=candidate
                        generation[name]+=1
                        decision="automatic_commit"

                update_rows.append({
                    "seed":seed,"branch":name,"method":method,"replay_mode":b["replay_mode"],
                    "update_id":update_id,"after_window_id":window_id,
                    "generation_after":int(generation[name]),
                    "benign_threshold":sel["bthr"],
                    "attack_threshold":sel["athr"],
                    "conformal_q0":sel["q0"],"conformal_q1":sel["q1"],
                    "benign_eligible":len(sel["benign_eligible"]),
                    "attack_eligible":len(sel["attack_eligible"]),
                    "selected_pseudobenign":len(bi),
                    "selected_pseudoattack":len(ai),
                    "natural_false_benign_selected":int((yb[bi]==1).sum()) if len(bi) else 0,
                    "natural_false_attack_selected":int((yb[ai]==0).sum()) if len(ai) else 0,
                    "offline_pseudolabel_accuracy":pseudo_acc,
                    "candidate_training_rows":candidate_rows,
                    "candidate_training_seconds":candidate_seconds,
                    "worst_family_vs_incumbent":worst_inc_family,
                    "worst_delta_vs_incumbent":worst_inc_delta,
                    "worst_family_vs_static":worst_static_family,
                    "worst_delta_vs_static":worst_static_delta,
                    "deployment_decision":decision,
                })

            block_X=[]
            block_y=[]
            block_family=[]
            block_p={b["name"]:[] for b in BRANCH_SPECS}

    window_id += 1


seen=defaultdict(int)
stream_t0=time.time()

for chunk in pd.read_csv(
    DATA_PATH,usecols=USECOLS,chunksize=READ_CHUNK,low_memory=False
):
    y_all=chunk[LABEL_COL].astype(np.uint8).to_numpy()
    fam_all=chunk[ATTACK_COL].fillna("UNKNOWN").astype(str).to_numpy()
    cls_all=np.where(y_all==0,"Benign",fam_all)

    future_mask=np.zeros(len(chunk),dtype=bool)
    for cls in np.unique(cls_all):
        loc=np.flatnonzero(cls_all==cls)
        nloc=len(loc)
        start=seen[str(cls)]
        pos=np.arange(start,start+nloc)
        isf=pos>=bounds[str(cls)]["safety_end"]
        if isf.any():
            future_mask[loc[isf]]=True
        seen[str(cls)] += nloc

    if not future_mask.any():
        continue

    part=chunk.loc[future_mask].copy()
    norm=normalize_features(part)
    hh=feature_hash(norm)
    overlap=np.isin(hh,historical_all_hash,assume_unique=False)
    keep=~overlap

    y_nat=part[LABEL_COL].astype(np.uint8).to_numpy()
    fam_nat=part[ATTACK_COL].fillna("UNKNOWN").astype(str).to_numpy()
    cls_nat=np.where(y_nat==0,"Benign",fam_nat)
    for cls in np.unique(cls_nat):
        m=cls_nat==cls
        future_audit[str(cls)]["natural"] += int(m.sum())
        future_audit[str(cls)]["purged"] += int(overlap[m].sum())
        future_audit[str(cls)]["retained"] += int((m & keep).sum())

    dep=part.loc[keep].copy()
    if len(dep)==0:
        continue

    if carry is not None and len(carry):
        dep=pd.concat([carry,dep],ignore_index=True)
        carry=None

    while len(dep)>=WINDOW_SIZE:
        w=dep.iloc[:WINDOW_SIZE].copy()
        dep=dep.iloc[WINDOW_SIZE:].reset_index(drop=True)
        times=w[TIME_COL].to_numpy()
        if prev_stream_time is not None and len(times) and int(times.min())<prev_stream_time:
            raise ValueError(f"Chronology reversal before window {window_id}")
        evaluate_window(w,eligible=True)
        if len(times):
            prev_stream_time=int(times.max())
        if (window_id-1)%25==0:
            print(f"processed window={window_id-1} complete={full_windows_seen} updates={update_id}")

    if len(dep):
        carry=dep.copy()

if carry is not None and len(carry):
    times=carry[TIME_COL].to_numpy()
    if prev_stream_time is not None and len(times) and int(times.min())<prev_stream_time:
        raise ValueError("Chronology reversal before final partial window")
    evaluate_window(carry,eligible=False)

STREAM_SECONDS=time.time()-stream_t0

future_audit_df=pd.DataFrame(
    [{"class":k,**v} for k,v in future_audit.items()]
).sort_values("class")
future_audit_df["purge_rate"]=(
    future_audit_df.purged/future_audit_df.natural.clip(lower=1)
)
future_audit_df.to_csv(OUT/"future_group_purge.csv",index=False)

expected_retained=int(future_audit_df.retained.sum())
assert stream_rows_seen==expected_retained
assert full_windows_seen==stream_rows_seen//WINDOW_SIZE
assert update_id==full_windows_seen//UPDATE_EVERY_WINDOWS

print("Retained future rows:",f"{stream_rows_seen:,}")
print("Complete windows:",full_windows_seen)
print("Update opportunities:",update_id)
print("Stream integrity: PASS")

# 11. Save and summarize family-forgetting evidence

update_df=pd.DataFrame(update_rows)
forgetting_df=pd.DataFrame(forgetting_rows)
window_df=pd.DataFrame(window_rows)

update_df.to_csv(OUT/"candidate_update_summary.csv",index=False)
forgetting_df.to_csv(OUT/"candidate_family_retention.csv",index=False)
window_df.to_csv(OUT/"window_metrics.csv",index=False)

# Per-family summary across all candidate updates.
family_forgetting_summary=(
    forgetting_df.groupby(["replay_mode","attack_family"],as_index=False)
    .agg(
        candidates=("update_id","count"),
        support=("support","first"),
        static_recall_mean=("static_recall","mean"),
        incumbent_recall_mean=("incumbent_recall","mean"),
        candidate_recall_mean=("candidate_recall","mean"),
        mean_delta_vs_incumbent=("candidate_minus_incumbent","mean"),
        worst_delta_vs_incumbent=("candidate_minus_incumbent","min"),
        mean_delta_vs_static=("candidate_minus_static","mean"),
        worst_delta_vs_static=("candidate_minus_static","min"),
        minimum_candidate_recall=("candidate_recall","min"),
    )
)
family_forgetting_summary.to_csv(OUT/"family_forgetting_summary.csv",index=False)

# Worst family for every candidate update.
idx=forgetting_df.groupby(["seed","branch","update_id"])["candidate_minus_incumbent"].idxmin()
worst_per_candidate=forgetting_df.loc[idx].sort_values(["replay_mode","seed","update_id"]).copy()
worst_per_candidate.to_csv(OUT/"worst_family_per_candidate.csv",index=False)

# Final active model vs original static model on the protected historical families.
final_rows=[]
for b in BRANCH_SPECS:
    name=b["name"]
    seed=b["seed"]
    model=models[name]
    for fam,Xf in RETENTION_X.items():
        pred=(model.predict_proba(Xf)[:,1]>=0.5).astype(np.uint8)
        rec=float(pred.mean())
        srec=float(STATIC_RETENTION_RECALL[seed][fam])
        final_rows.append({
            "seed":seed,"branch":name,"method":b["method"],"replay_mode":b["replay_mode"],
            "attack_family":fam,"support":len(Xf),
            "static_recall":srec,"final_recall":rec,
            "final_minus_static":rec-srec,
        })
final_retention_df=pd.DataFrame(final_rows)
final_retention_df.to_csv(OUT/"final_model_family_retention.csv",index=False)

# Global future metrics are saved only as a sanity check; they are not the main audit.
global_rows=[]
for seed in MODEL_SEEDS:
    global_rows.append({
        "seed":seed,"branch":f"seed{seed}_static","method":"static","replay_mode":"static",
        **metrics_from_counts(static_counts[seed])
    })
for b in BRANCH_SPECS:
    global_rows.append({
        "seed":b["seed"],"branch":b["name"],"method":b["method"],"replay_mode":b["replay_mode"],
        **metrics_from_counts(branch_counts[b["name"]])
    })
global_df=pd.DataFrame(global_rows)
global_df.to_csv(OUT/"future_global_per_seed.csv",index=False)

global_summary=(
    global_df.groupby("replay_mode",as_index=False)
    .agg(
        recall_mean=("attack_recall","mean"),
        recall_std=("attack_recall","std"),
        f1_mean=("attack_f1","mean"),
        f1_std=("attack_f1","std"),
        fpr_mean=("fpr","mean"),
        fpr_std=("fpr","std"),
    )
)
global_summary.to_csv(OUT/"future_global_summary.csv",index=False)

# Direct paired A/B summaries for easier interpretation.
paired_final_family = (
    final_retention_df.pivot_table(
        index=["seed","attack_family","support","static_recall"],
        columns="replay_mode",
        values="final_recall",
        aggfunc="first",
    )
    .reset_index()
)
if {"random_attack_replay","family_balanced_attack_replay"}.issubset(paired_final_family.columns):
    paired_final_family["balanced_minus_random_final_recall"] = (
        paired_final_family["family_balanced_attack_replay"]
        - paired_final_family["random_attack_replay"]
    )
paired_final_family.to_csv(OUT/"paired_final_family_comparison.csv",index=False)

paired_global = global_df[global_df.replay_mode!="static"].pivot_table(
    index="seed",
    columns="replay_mode",
    values=["attack_recall","attack_f1","fpr"],
    aggfunc="first",
)
paired_global.columns = [
    f"{metric}__{mode}" for metric,mode in paired_global.columns.to_flat_index()
]
paired_global = paired_global.reset_index()
for metric in ["attack_recall","attack_f1","fpr"]:
    a=f"{metric}__family_balanced_attack_replay"
    r=f"{metric}__random_attack_replay"
    if a in paired_global.columns and r in paired_global.columns:
        paired_global[f"{metric}__balanced_minus_random"] = paired_global[a]-paired_global[r]
paired_global.to_csv(OUT/"paired_future_global_comparison.csv",index=False)

print("=== PROTECTED FAMILY CHALLENGE SUPPORT ===")
display(retention_support_df)
print("=== FAMILY RETENTION / FORGETTING BY REPLAY MODE ===")
display(family_forgetting_summary)
print("=== WORST FAMILY PER CANDIDATE (first rows) ===")
display(worst_per_candidate.head(30))
print("=== FINAL MODEL FAMILY RETENTION ===")
display(final_retention_df)
print("=== PAIRED FINAL FAMILY COMPARISON ===")
display(paired_final_family)
print("=== FUTURE GLOBAL SANITY CHECK BY REPLAY MODE ===")
display(global_summary)
print("=== PAIRED FUTURE GLOBAL COMPARISON ===")
display(paired_global)

# 12. Integrity, manifest, and ZIP

integrity={
    "raw_total_rows":int(total_rows),
    "retained_future_rows":int(stream_rows_seen),
    "complete_windows":int(full_windows_seen),
    "total_windows":int(window_id),
    "update_opportunities":int(update_id),
    "window_size":WINDOW_SIZE,
    "update_every_windows":UPDATE_EVERY_WINDOWS,
    "future_labels_used_by_defender":False,
    "future_labels_used_for_offline_evaluation":True,
    "poisoning_enabled":False,
    "promotion_gate_enabled":False,
    "candidate_commit_policy":"automatic when a valid candidate is constructed",
    "fixed_replay_same_for_all_seeds":True,
    "same_benign_replay_in_both_branches":True,
    "attack_replay_total_equal_in_both_branches":True,
    "family_balanced_replay_sampling":"without replacement; capped equal allocation with redistribution",
    "all_attack_families_retained":True,
    "within_partition_repetitions_retained":True,
    "cross_split_exact_feature_groups_controlled":True,
    "retention_challenge_source":"retained historical safety partition",
    "retention_challenge_used_for_candidate_training":False,
    "retention_challenge_used_for_promotion":False,
}
with open(OUT/"integrity.json","w") as f:
    json.dump(integrity,f,indent=2)

manifest={
    "experiment_id":EXPERIMENT_ID,
    "purpose":"A/B test whether family-balanced trusted attack replay reduces rare-family forgetting versus current random attack replay",
    "dataset":DATA_PATH.name,
    "evaluation_protocol":"class-stratified temporal 20/10/10/60 control",
    "historical_future_overlap_control":"exact hash over the same 49 float32 model features after inf->NaN",
    "model_seeds":MODEL_SEEDS,
    "data_seed":DATA_SEED,
    "trusted_replay":{"benign":TRUSTED_REPLAY_BENIGN,"attack":TRUSTED_REPLAY_ATTACK},
    "replay_modes":REPLAY_MODES,
    "pseudo_label_selection":"balanced_dual_guard_replay for both branches",
    "retention_challenge_max_per_attack_family":RETENTION_MAX_PER_ATTACK_FAMILY,
    "primary_decision_question":"Does family-balanced attack replay reduce Ransomware/rare-family forgetting without materially worsening global future metrics?",
    "retention_measurements":[
        "static family recall",
        "incumbent family recall",
        "candidate family recall",
        "candidate-minus-incumbent family recall",
        "candidate-minus-static family recall",
    ],
    "branches":["balanced dual guard + random attack replay","balanced dual guard + family-balanced attack replay"],
    "stream_seconds":STREAM_SECONDS,
}
with open(OUT/"manifest.json","w") as f:
    json.dump(manifest,f,indent=2)

# Basic completion checks.
expected_candidates=len(MODEL_SEEDS)*len(REPLAY_MODES)*update_id
constructed=int((update_df.deployment_decision=="automatic_commit").sum())
print("Expected candidate opportunities:",expected_candidates)
print("Automatically committed valid candidates:",constructed)
print("Family-audit rows:",len(forgetting_df))

zip_path=OUTPUT_ROOT/f"{EXPERIMENT_ID}_RESULTS.zip"
with zipfile.ZipFile(zip_path,"w",compression=zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(OUT.rglob("*")):
        if p.is_file():
            zf.write(p,arcname=str(p.relative_to(OUTPUT_ROOT)))

print("Output directory:",OUT)
print("ZIP:",zip_path)
