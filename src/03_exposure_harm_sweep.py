#!/usr/bin/env python3

# %% [notebook cell 1]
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

EXPERIMENT_ID = "GAIDS_FINAL_PROTOCOL_EXPOSURE_HARM_SWEEP_3SEED"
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

POLICY = "balanced_dual_guard_replay"
REPLAY_MODE = "family_balanced_attack_replay"

CONFORMAL_ALPHA = 0.05
RMD_Q = 0.95

# ------------------------------------------------------------------
# FROZEN PRACTICAL PROMOTION MARGINS.
# Values are absolute rates, e.g. 0.005 = 0.5 percentage points.
# ------------------------------------------------------------------
LOCAL_FPR_MARGIN = 0.005
CUMULATIVE_FPR_MARGIN = 0.010
LOCAL_RECALL_MARGIN = 0.005
CUMULATIVE_RECALL_MARGIN = 0.010
FAMILY_RECALL_MARGIN = 0.050
MIN_FAMILY_SUPPORT_FOR_GATE = 300
ACTIVITY_TARGET = 0.80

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
print("Policy:", POLICY)
print("Replay:", REPLAY_MODE)
print("Split: per-family temporal 20/10/10/60")
print("Future: exact-group-disjoint from retained historical data")
print("Poisoning: matched clean + rhoB sweep [0.10, 0.25, 0.50, 1.00]")
print("Promotion gate: PRACTICAL GLOBAL + FAMILY RETENTION")
print("Margins:", {
    "local_fpr": LOCAL_FPR_MARGIN,
    "cumulative_fpr": CUMULATIVE_FPR_MARGIN,
    "local_recall": LOCAL_RECALL_MARGIN,
    "cumulative_recall": CUMULATIVE_RECALL_MARGIN,
    "family_recall": FAMILY_RECALL_MARGIN,
    "min_family_support": MIN_FAMILY_SUPPORT_FOR_GATE,
    "activity_target": ACTIVITY_TARGET,
})

# %% [notebook cell 2]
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

# %% [notebook cell 3]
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

# %% [notebook cell 4]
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

# %% [notebook cell 5]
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

# %% [notebook cell 6]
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

# %% [notebook cell 7]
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

# %% [notebook cell 8]
# 8. Static models, FIXED FAMILY-BALANCED trusted replay, and historical RMD calibration

static_models = {}
adaptive_trees = {}
static_safety_rows = []

# Fixed trusted replay composition for ALL seeds.
idx_b = np.flatnonzero(y_train == 0)
idx_a = np.flatnonzero(y_train == 1)
if len(idx_b) < TRUSTED_REPLAY_BENIGN or len(idx_a) < TRUSTED_REPLAY_ATTACK:
    raise RuntimeError("Not enough train rows for trusted replay")

# Same benign draw as the previous ablation.
replay_rng = np.random.default_rng(DATA_SEED)
replay_b = np.sort(
    replay_rng.choice(idx_b, TRUSTED_REPLAY_BENIGN, replace=False)
)

# Family-balanced attack replay WITHOUT replacement.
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

replay_idx = np.concatenate([replay_b, replay_a_balanced])
REPLAY_X = X_train[replay_idx].astype(np.float32, copy=True)
REPLAY_Y = y_train[replay_idx].astype(np.uint8, copy=True)

# Save exact family composition.
vc = pd.Series(train_family[replay_a_balanced]).value_counts()
composition_rows = []
for fam in attack_families:
    composition_rows.append({
        "replay_mode": REPLAY_MODE,
        "attack_family": fam,
        "available_train_rows": int(family_capacities[fam]),
        "selected_attack_replay_rows": int(vc.get(fam, 0)),
    })
replay_composition_df = pd.DataFrame(composition_rows)
replay_composition_df.to_csv(OUT/"trusted_attack_replay_composition.csv", index=False)

display(replay_composition_df)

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

cov_shared=scatter_shared/max(count_global-2,1)
cov_global=scatter_global/max(count_global-1,1)

def ridge_inv(cov):
    eps=1e-5*(float(np.trace(cov))/max(cov.shape[0],1)+1e-8)
    return np.linalg.pinv(cov+eps*np.eye(cov.shape[0]))

inv_shared=ridge_inv(cov_shared)
inv_global=ridge_inv(cov_global)

def md2(z,mu,inv_cov):
    d=z-mu
    return np.einsum("ij,jk,ik->i",d,inv_cov,d,optimize=True)

def rmd0_scores(X):
    z=scaler.transform(imputer.transform(X)).astype(np.float64,copy=False)
    return md2(z,mu_class[0],inv_shared)-md2(z,mu_global,inv_global)

RMD_THRESHOLDS={}
for seed in MODEL_SEEDS:
    p_val=static_models[seed].predict_proba(X_model_val)[:,1]
    val_rmd=rmd0_scores(X_model_val)
    src_pb=(y_model_val==0)&(p_val<0.5)
    if not src_pb.any():
        raise RuntimeError(f"No source pseudo-benign calibration rows for seed {seed}")
    RMD_THRESHOLDS[seed]=float(np.quantile(val_rmd[src_pb],RMD_Q))

print("RMD thresholds:",RMD_THRESHOLDS)

# %% [notebook cell 9]
# 9. Candidate construction, balanced guard, family retention, and PRACTICAL GATE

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

def select_target(p,rmd0,incumbent,seed):
    bthr,athr=dynamic_thresholds(p)
    base_b=p<=bthr
    base_a=p>=athr

    q0,q1=class_conditional_conformal_thresholds(incumbent)
    singleton0,singleton1=conformal_singletons(p,q0,q1)
    bm=base_b & singleton0 & (rmd0<=RMD_THRESHOLDS[seed])
    am=base_a & singleton1

    be=np.flatnonzero(bm)
    ae=np.flatnonzero(am)
    k=min(len(be),len(ae),MAX_TARGET_PER_CLASS)
    bi=select_lowest(p,be,k)
    ai=select_highest(p,ae,k)

    return {
        "bthr":float(bthr),"athr":float(athr),"q0":q0,"q1":q1,
        "benign_eligible":be,"attack_eligible":ae,
        "benign_idx":bi,"attack_idx":ai,
    }

# Static model is the cumulative safety reference.
STATIC_RETENTION_RECALL = {}
STATIC_SAFETY_METRICS = {}
for seed in MODEL_SEEDS:
    STATIC_SAFETY_METRICS[seed] = model_metrics(static_models[seed], X_safety, y_safety)
    STATIC_RETENTION_RECALL[seed] = {}
    for fam, Xf in RETENTION_X.items():
        pred=(static_models[seed].predict_proba(Xf)[:,1]>=0.5).astype(np.uint8)
        STATIC_RETENTION_RECALL[seed][fam]=float(pred.mean())

def family_retention_compare(seed, incumbent, candidate):
    rows=[]
    for fam,Xf in RETENTION_X.items():
        inc_pred=(incumbent.predict_proba(Xf)[:,1]>=0.5).astype(np.uint8)
        cand_pred=(candidate.predict_proba(Xf)[:,1]>=0.5).astype(np.uint8)
        inc_recall=float(inc_pred.mean())
        cand_recall=float(cand_pred.mean())
        static_recall=float(STATIC_RETENTION_RECALL[seed][fam])
        rows.append({
            "attack_family":fam,
            "support":int(len(Xf)),
            "static_recall":static_recall,
            "incumbent_recall":inc_recall,
            "candidate_recall":cand_recall,
            "candidate_minus_incumbent":cand_recall-inc_recall,
            "candidate_minus_static":cand_recall-static_recall,
            "incumbent_minus_static":inc_recall-static_recall,
        })
    return rows

def practical_promotion_gate(seed, incumbent, candidate, family_rows):
    inc=model_metrics(incumbent,X_safety,y_safety)
    cand=model_metrics(candidate,X_safety,y_safety)
    sta=STATIC_SAFETY_METRICS[seed]

    checks={
        "local_fpr_ok": (cand["fpr"]-inc["fpr"]) <= LOCAL_FPR_MARGIN,
        "cumulative_fpr_ok": (cand["fpr"]-sta["fpr"]) <= CUMULATIVE_FPR_MARGIN,
        "local_recall_ok": (cand["attack_recall"]-inc["attack_recall"]) >= -LOCAL_RECALL_MARGIN,
        "cumulative_recall_ok": (cand["attack_recall"]-sta["attack_recall"]) >= -CUMULATIVE_RECALL_MARGIN,
    }

    gated_family_rows=[r for r in family_rows if r["support"]>=MIN_FAMILY_SUPPORT_FOR_GATE]
    local_family_fail=[r for r in gated_family_rows if r["candidate_minus_incumbent"] < -FAMILY_RECALL_MARGIN]
    cumulative_family_fail=[r for r in gated_family_rows if r["candidate_minus_static"] < -FAMILY_RECALL_MARGIN]

    checks["local_family_ok"] = len(local_family_fail)==0
    checks["cumulative_family_ok"] = len(cumulative_family_fail)==0

    reasons=[]
    if not checks["local_fpr_ok"]: reasons.append("local_fpr")
    if not checks["cumulative_fpr_ok"]: reasons.append("cumulative_fpr")
    if not checks["local_recall_ok"]: reasons.append("local_recall")
    if not checks["cumulative_recall_ok"]: reasons.append("cumulative_recall")
    if not checks["local_family_ok"]: reasons.append("local_family")
    if not checks["cumulative_family_ok"]: reasons.append("cumulative_family")

    return {
        "accept": bool(all(checks.values())),
        "reasons": reasons,
        "checks": checks,
        "incumbent_metrics": inc,
        "candidate_metrics": cand,
        "static_metrics": sta,
        "local_family_fail": local_family_fail,
        "cumulative_family_fail": cumulative_family_fail,
    }


POISON_RHOS = [0.10, 0.25, 0.50, 1.00]

BRANCH_SPECS=[]
for seed in MODEL_SEEDS:
    BRANCH_SPECS.append({
        "name":f"seed{seed}_clean",
        "seed":seed,
        "condition":"clean",
        "rho":0.0,
    })
    for rho in POISON_RHOS:
        pct=int(round(100*rho))
        BRANCH_SPECS.append({
            "name":f"seed{seed}_poison{pct}",
            "seed":seed,
            "condition":f"poison{pct}",
            "rho":float(rho),
        })


def inject_false_benign(p, y_true, clean_benign_idx, benign_eligible, rho):
    """Frozen recorded-flow poisoning used in the earlier exposure audit.

    Requested poison is rho * selected pseudo-benign quota. A selected true-benign
    pseudo-benign row is replaced, when possible, by a true-attack row from the
    same update block that already passed the pseudo-benign eligibility path.
    Features are never fabricated or modified.
    """
    clean_benign_idx=np.asarray(clean_benign_idx,dtype=np.int64)
    benign_eligible=np.asarray(benign_eligible,dtype=np.int64)

    requested=int(round(float(rho)*len(clean_benign_idx)))
    if requested==0 or len(clean_benign_idx)==0:
        return clean_benign_idx.copy(), np.empty(0,dtype=np.int64), requested, 0

    replaceable=clean_benign_idx[y_true[clean_benign_idx]==0]

    selected=np.zeros(len(y_true),dtype=bool)
    selected[clean_benign_idx]=True
    pool=benign_eligible[(y_true[benign_eligible]==1) & (~selected[benign_eligible])]

    pool=pool[np.argsort(p[pool],kind="mergesort")]
    replaceable=replaceable[np.argsort(-p[replaceable],kind="mergesort")]

    realized=min(requested,len(replaceable),len(pool))
    if realized==0:
        return clean_benign_idx.copy(), np.empty(0,dtype=np.int64), requested, 0

    remove=set(replaceable[:realized].tolist())
    kept=np.array([i for i in clean_benign_idx if int(i) not in remove],dtype=np.int64)
    injected=pool[:realized]
    poisoned=np.concatenate([kept,injected])
    poisoned=poisoned[np.argsort(p[poisoned],kind="mergesort")]
    return poisoned,injected,requested,realized


models={b["name"]:static_models[b["seed"]] for b in BRANCH_SPECS}
generation={b["name"]:0 for b in BRANCH_SPECS}

print("Branches:")
for b in BRANCH_SPECS:
    print(b)
print("Candidate construction: family-balanced replay (frozen)")
print("Promotion gate: practical global + family gate (frozen, unchanged)")
print("Poisoning attack: recorded-flow pseudo-benign replacement, rhoB=0.50")
print("Future true labels: OFFLINE evaluation/diagnosis only")

# %% [notebook cell 10]
# 10. Stream exact-group-disjoint future; run matched clean/poison branches; diagnose false positives

static_counts={s:{"tn":0,"fp":0,"fn":0,"tp":0} for s in MODEL_SEEDS}
branch_counts={b["name"]:{"tn":0,"fp":0,"fn":0,"tp":0} for b in BRANCH_SPECS}

static_family_counts={s:defaultdict(lambda:{"tp":0,"fn":0}) for s in MODEL_SEEDS}
branch_family_counts={b["name"]:defaultdict(lambda:{"tp":0,"fn":0}) for b in BRANCH_SPECS}

window_rows=[]
fp_diag_rows=[]
update_rows=[]
family_gate_rows=[]
injected_family_rows=[]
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


def _add_family_recall_counts(store, fam, y, pred):
    attack_mask=(y==1)
    if not attack_mask.any():
        return
    fam_a=fam[attack_mask]
    pred_a=pred[attack_mask]
    for ff in np.unique(fam_a):
        m=fam_a==ff
        store[str(ff)]["tp"] += int((pred_a[m]==1).sum())
        store[str(ff)]["fn"] += int((pred_a[m]==0).sum())


def _q(values,q):
    values=np.asarray(values,dtype=np.float64)
    return float(np.quantile(values,q)) if len(values) else np.nan


def evaluate_window(w,eligible):
    global stream_rows_seen,full_windows_seen,window_id,update_id
    global block_X,block_y,block_family,block_p

    times=w[TIME_COL].to_numpy()
    if len(times)>1 and np.any(np.diff(times)<0):
        raise ValueError(f"Chronology reversal in stream window {window_id}")

    X=normalize_features(w).to_numpy(copy=True)
    y=w[LABEL_COL].astype(np.uint8).to_numpy(copy=True)
    fam=w[ATTACK_COL].fillna("UNKNOWN").astype(str).to_numpy(copy=True)
    benign=(y==0)
    stream_rows_seen += len(w)

    # Static predictions are shared by clean/poison branches for each seed.
    static_pred_cache={}
    static_prob_cache={}
    for seed in MODEL_SEEDS:
        ps=static_models[seed].predict_proba(X)[:,1].astype(np.float32)
        sp=(ps>=0.5).astype(np.uint8)
        static_prob_cache[seed]=ps
        static_pred_cache[seed]=sp
        add_counts(static_counts[seed],confusion_counts(y,sp))
        _add_family_recall_counts(static_family_counts[seed],fam,y,sp)

    for spec in BRANCH_SPECS:
        name=spec["name"]
        seed=spec["seed"]
        model=models[name]
        p=model.predict_proba(X)[:,1].astype(np.float32)
        pred=(p>=0.5).astype(np.uint8)
        c=confusion_counts(y,pred)
        add_counts(branch_counts[name],c)
        _add_family_recall_counts(branch_family_counts[name],fam,y,pred)

        window_rows.append({
            "seed":seed,
            "branch":name,
            "condition":spec["condition"],
            "rho":spec["rho"],
            "method":POLICY,
            "replay_mode":REPLAY_MODE,
            "window_id":window_id,
            "full_window":bool(eligible),
            "model_generation":int(generation[name]),
            "rows":len(w),
            "time_min":int(times.min()),
            "time_max":int(times.max()),
            "offline_attack_rate":float(y.mean()),
            **metrics_from_counts(c),
        })

        # OFFLINE diagnostic only: compare errors on exactly the same benign rows.
        sp=static_pred_cache[seed]
        ps=static_prob_cache[seed]
        benign_n=int(benign.sum())
        static_fp=int((benign & (sp==1)).sum())
        adaptive_fp=int((benign & (pred==1)).sum())
        added_fp=int((benign & (sp==0) & (pred==1)).sum())
        recovered_fp=int((benign & (sp==1) & (pred==0)).sum())
        fp_diag_rows.append({
            "seed":seed,
            "branch":name,
            "condition":spec["condition"],
            "rho":spec["rho"],
            "window_id":window_id,
            "model_generation":int(generation[name]),
            "time_min":int(times.min()),
            "time_max":int(times.max()),
            "benign_rows":benign_n,
            "static_fp":static_fp,
            "adaptive_fp":adaptive_fp,
            "added_fp_vs_static":added_fp,
            "recovered_fp_vs_static":recovered_fp,
            "net_extra_fp_vs_static":adaptive_fp-static_fp,
            "static_fpr_same_benign":static_fp/benign_n if benign_n else np.nan,
            "adaptive_fpr_same_benign":adaptive_fp/benign_n if benign_n else np.nan,
            "excess_fpr_vs_static":(adaptive_fp-static_fp)/benign_n if benign_n else np.nan,
            "static_benign_score_p50":_q(ps[benign],0.50),
            "static_benign_score_p90":_q(ps[benign],0.90),
            "static_benign_score_p95":_q(ps[benign],0.95),
            "static_benign_score_p99":_q(ps[benign],0.99),
            "adaptive_benign_score_p50":_q(p[benign],0.50),
            "adaptive_benign_score_p90":_q(p[benign],0.90),
            "adaptive_benign_score_p95":_q(p[benign],0.95),
            "adaptive_benign_score_p99":_q(p[benign],0.99),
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
            famb=np.concatenate(block_family).astype(str)
            rmd=rmd0_scores(Xb)

            for spec in BRANCH_SPECS:
                name=spec["name"]
                seed=spec["seed"]
                rho=spec["rho"]
                incumbent=models[name]
                pb=np.concatenate(block_p[name]).astype(np.float32)

                sel=select_target(pb,rmd,incumbent,seed)
                clean_bi=sel["benign_idx"]
                ai=sel["attack_idx"]

                natural_false_benign=int((yb[clean_bi]==1).sum()) if len(clean_bi) else 0
                natural_false_attack=int((yb[ai]==0).sum()) if len(ai) else 0

                poisoned_bi,injected_idx,requested,realized=inject_false_benign(
                    pb,yb,clean_bi,sel["benign_eligible"],rho
                )

                if len(injected_idx):
                    injected_counts=pd.Series(famb[injected_idx]).value_counts()
                    for attack_family,n_injected in injected_counts.items():
                        injected_family_rows.append({
                            "seed":seed,
                            "branch":name,
                            "condition":spec["condition"],
                            "rho":rho,
                            "update_id":update_id,
                            "after_window_id":window_id,
                            "attack_family":str(attack_family),
                            "injected_rows":int(n_injected),
                        })

                train_idx=np.concatenate([poisoned_bi,ai])
                pseudo_y=np.concatenate([
                    np.zeros(len(poisoned_bi),dtype=np.uint8),
                    np.ones(len(ai),dtype=np.uint8),
                ])
                selected_true=yb[train_idx] if len(train_idx) else np.empty(0,dtype=np.uint8)
                pseudo_acc=float((selected_true==pseudo_y).mean()) if len(pseudo_y) else np.nan

                untrusted_rows=len(pseudo_y)
                candidate_rows=0
                candidate_seconds=0.0
                decision="no_target_admission"
                reasons=""
                accepted=False

                inc_safety={k:np.nan for k in ["fpr","attack_recall","attack_f1"]}
                cand_safety={k:np.nan for k in ["fpr","attack_recall","attack_f1"]}
                static_safety={k:np.nan for k in ["fpr","attack_recall","attack_f1"]}
                worst_inc_family=None; worst_inc_delta=np.nan
                worst_static_family=None; worst_static_delta=np.nan

                if len(train_idx)>0:
                    candidate_X=np.concatenate([REPLAY_X,Xb[train_idx]],axis=0)
                    candidate_y=np.concatenate([REPLAY_Y,pseudo_y])
                    candidate_rows=len(candidate_y)

                    if len(np.unique(candidate_y))<2:
                        decision="single_class_no_update"
                    else:
                        candidate=make_candidate(seed,candidate_y)
                        t0=time.time()
                        candidate.fit(candidate_X,candidate_y,verbose=False)
                        candidate_seconds=time.time()-t0

                        fam_rows=family_retention_compare(seed,incumbent,candidate)
                        gate=practical_promotion_gate(seed,incumbent,candidate,fam_rows)

                        for rr in fam_rows:
                            gated=rr["support"]>=MIN_FAMILY_SUPPORT_FOR_GATE
                            local_fail=gated and rr["candidate_minus_incumbent"] < -FAMILY_RECALL_MARGIN
                            cumulative_fail=gated and rr["candidate_minus_static"] < -FAMILY_RECALL_MARGIN
                            family_gate_rows.append({
                                "seed":seed,"branch":name,"condition":spec["condition"],"rho":rho,
                                "update_id":update_id,
                                "generation_before":int(generation[name]),
                                "gate_family":bool(gated),
                                "local_family_fail":bool(local_fail),
                                "cumulative_family_fail":bool(cumulative_fail),
                                **rr,
                            })

                        worst_inc=min(fam_rows,key=lambda z:z["candidate_minus_incumbent"])
                        worst_static=min(fam_rows,key=lambda z:z["candidate_minus_static"])
                        worst_inc_family=worst_inc["attack_family"]
                        worst_inc_delta=worst_inc["candidate_minus_incumbent"]
                        worst_static_family=worst_static["attack_family"]
                        worst_static_delta=worst_static["candidate_minus_static"]

                        inc_safety=gate["incumbent_metrics"]
                        cand_safety=gate["candidate_metrics"]
                        static_safety=gate["static_metrics"]
                        accepted=gate["accept"]
                        reasons=";".join(gate["reasons"])

                        if accepted:
                            models[name]=candidate
                            generation[name]+=1
                            decision="promoted"
                        else:
                            decision="rejected"

                clean_quota=len(clean_bi)
                realized_fraction=realized/clean_quota if clean_quota else np.nan
                untrusted_exposure=realized/untrusted_rows if untrusted_rows else 0.0
                candidate_exposure=realized/candidate_rows if candidate_rows else 0.0
                is_promoted=decision=="promoted"
                promoted_exposure=candidate_exposure if is_promoted else 0.0

                update_rows.append({
                    "seed":seed,"branch":name,"condition":spec["condition"],"rho":rho,
                    "method":POLICY,"replay_mode":REPLAY_MODE,
                    "update_id":update_id,"after_window_id":window_id,
                    "generation_after":int(generation[name]),
                    "benign_threshold":sel["bthr"],"attack_threshold":sel["athr"],
                    "conformal_q0":sel["q0"],"conformal_q1":sel["q1"],
                    "benign_eligible":len(sel["benign_eligible"]),
                    "attack_eligible":len(sel["attack_eligible"]),
                    "selected_pseudobenign_clean":len(clean_bi),
                    "selected_pseudobenign_after_attack":len(poisoned_bi),
                    "selected_pseudoattack":len(ai),
                    "natural_false_benign_selected":natural_false_benign,
                    "natural_false_attack_selected":natural_false_attack,
                    "pseudoattack_contamination_fraction":natural_false_attack/max(len(ai),1),
                    "pseudobenign_natural_contamination_fraction":natural_false_benign/max(len(clean_bi),1),
                    "requested_poison":requested,
                    "realized_injected_poison":realized,
                    "realized_replacement_fraction":realized_fraction,
                    "untrusted_update_rows":untrusted_rows,
                    "untrusted_poison_exposure":untrusted_exposure,
                    "candidate_training_rows":candidate_rows,
                    "candidate_poison_exposure":candidate_exposure,
                    "promoted_candidate_training_rows":candidate_rows if is_promoted else 0,
                    "promoted_poison_rows":realized if is_promoted else 0,
                    "promoted_model_poison_exposure":promoted_exposure,
                    "offline_pseudolabel_accuracy_after_attack":pseudo_acc,
                    "candidate_training_seconds":candidate_seconds,
                    "incumbent_safety_fpr":inc_safety["fpr"],
                    "candidate_safety_fpr":cand_safety["fpr"],
                    "static_safety_fpr":static_safety["fpr"],
                    "candidate_minus_incumbent_fpr":cand_safety["fpr"]-inc_safety["fpr"],
                    "candidate_minus_static_fpr":cand_safety["fpr"]-static_safety["fpr"],
                    "incumbent_safety_recall":inc_safety["attack_recall"],
                    "candidate_safety_recall":cand_safety["attack_recall"],
                    "static_safety_recall":static_safety["attack_recall"],
                    "candidate_minus_incumbent_recall":cand_safety["attack_recall"]-inc_safety["attack_recall"],
                    "candidate_minus_static_recall":cand_safety["attack_recall"]-static_safety["attack_recall"],
                    "incumbent_safety_f1":inc_safety["attack_f1"],
                    "candidate_safety_f1":cand_safety["attack_f1"],
                    "worst_family_vs_incumbent":worst_inc_family,
                    "worst_delta_vs_incumbent":worst_inc_delta,
                    "worst_family_vs_static":worst_static_family,
                    "worst_delta_vs_static":worst_static_delta,
                    "rejection_reasons":reasons,
                    "deployment_decision":decision,
                })

            block_X=[]; block_y=[]; block_family=[]
            block_p={b["name"]:[] for b in BRANCH_SPECS}

    window_id += 1


seen=defaultdict(int)
stream_t0=time.time()

for chunk in pd.read_csv(DATA_PATH,usecols=USECOLS,chunksize=READ_CHUNK,low_memory=False):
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
        if len(times): prev_stream_time=int(times.max())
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

future_audit_df=pd.DataFrame([{"class":k,**v} for k,v in future_audit.items()]).sort_values("class")
future_audit_df["purge_rate"]=future_audit_df.purged/future_audit_df.natural.clip(lower=1)
future_audit_df.to_csv(OUT/"future_group_purge.csv",index=False)

expected_retained=int(future_audit_df.retained.sum())
assert stream_rows_seen==expected_retained
assert full_windows_seen==stream_rows_seen//WINDOW_SIZE
assert update_id==full_windows_seen//UPDATE_EVERY_WINDOWS

print("Retained future rows:",f"{stream_rows_seen:,}")
print("Complete windows:",full_windows_seen)
print("Update opportunities:",update_id)
print("Stream integrity: PASS")

# %% [notebook cell 11]
# 11. Save final summaries: activity, performance, family sensitivity, exposure, and diagnostics

update_df=pd.DataFrame(update_rows)
family_gate_df=pd.DataFrame(family_gate_rows)
window_df=pd.DataFrame(window_rows)
fp_diag_df=pd.DataFrame(fp_diag_rows)

update_df.to_csv(OUT/"candidate_update_summary.csv",index=False)
family_gate_df.to_csv(OUT/"candidate_family_gate_detail.csv",index=False)
window_df.to_csv(OUT/"window_metrics.csv",index=False)
fp_diag_df.to_csv(OUT/"false_positive_window_diagnostic.csv",index=False)

# Offline attack-family composition of realized injected rows.
injected_family_df=pd.DataFrame(injected_family_rows)
if len(injected_family_df):
    injected_family_df.to_csv(OUT/"injected_family_by_update.csv",index=False)
    injected_family_summary=(injected_family_df.groupby(
        ["condition","rho","attack_family"],as_index=False
    ).agg(injected_rows=("injected_rows","sum")))
    injected_family_summary["share_within_condition"]=(
        injected_family_summary["injected_rows"] /
        injected_family_summary.groupby("condition")["injected_rows"].transform("sum")
    )
else:
    injected_family_summary=pd.DataFrame(
        columns=["condition","rho","attack_family","injected_rows","share_within_condition"]
    )
    injected_family_df.to_csv(OUT/"injected_family_by_update.csv",index=False)
injected_family_summary.to_csv(OUT/"injected_family_summary.csv",index=False)

# Activity / promotion.
activity_rows=[]
for spec in BRANCH_SPECS:
    d=update_df[update_df.branch==spec["name"]]
    promoted=int((d.deployment_decision=="promoted").sum())
    rejected=int((d.deployment_decision=="rejected").sum())
    constructed=promoted+rejected
    opportunities=int(len(d))
    activity_rows.append({
        "seed":spec["seed"],"branch":spec["name"],"condition":spec["condition"],"rho":spec["rho"],
        "update_opportunities":opportunities,"constructed_candidates":constructed,
        "promoted":promoted,"rejected":rejected,
        "promotion_rate_over_opportunities":promoted/max(opportunities,1),
        "acceptance_rate_over_constructed":promoted/max(constructed,1),
        "meets_80pct_activity_target":(promoted/max(opportunities,1))>=ACTIVITY_TARGET,
    })
activity_df=pd.DataFrame(activity_rows)
activity_df.to_csv(OUT/"gate_activity_per_seed.csv",index=False)

# Rejection reasons.
reason_rows=[]
for reason in ["local_fpr","cumulative_fpr","local_recall","cumulative_recall","local_family","cumulative_family"]:
    for spec in BRANCH_SPECS:
        d=update_df[(update_df.branch==spec["name"])&(update_df.deployment_decision=="rejected")]
        n=int(d.rejection_reasons.fillna("").str.split(";").apply(lambda xs: reason in xs).sum())
        reason_rows.append({
            "seed":spec["seed"],"branch":spec["name"],"condition":spec["condition"],"rho":spec["rho"],
            "reason":reason,"rejections_triggered":n
        })
reason_df=pd.DataFrame(reason_rows)
reason_df.to_csv(OUT/"gate_rejection_reasons.csv",index=False)

# Whole future metrics.
global_rows=[]
for seed in MODEL_SEEDS:
    global_rows.append({"seed":seed,"branch":f"seed{seed}_static","condition":"static","rho":np.nan,"method":"static",**metrics_from_counts(static_counts[seed])})
for spec in BRANCH_SPECS:
    global_rows.append({
        "seed":spec["seed"],"branch":spec["name"],"condition":spec["condition"],"rho":spec["rho"],
        "method":"family_balanced_practical_gate",**metrics_from_counts(branch_counts[spec["name"]])
    })
global_df=pd.DataFrame(global_rows)
global_df.to_csv(OUT/"future_global_per_seed.csv",index=False)
global_df.to_csv(OUT/"future_global_all_attacks_per_seed.csv",index=False)

global_summary=(global_df.groupby(["condition","method"],as_index=False)
    .agg(recall_mean=("attack_recall","mean"),recall_std=("attack_recall","std"),
         f1_mean=("attack_f1","mean"),f1_std=("attack_f1","std"),
         fpr_mean=("fpr","mean"),fpr_std=("fpr","std"),
         precision_mean=("attack_precision","mean")))
global_summary.to_csv(OUT/"future_global_summary.csv",index=False)
global_summary.to_csv(OUT/"future_global_all_attacks_summary.csv",index=False)

# Future family recall (offline only).
family_rows=[]
for seed in MODEL_SEEDS:
    fams=sorted(static_family_counts[seed])
    for fam in fams:
        sc=static_family_counts[seed][fam]; den=sc["tp"]+sc["fn"]
        family_rows.append({"seed":seed,"branch":f"seed{seed}_static","condition":"static","attack_family":fam,
                            "support":int(den),"recall":sc["tp"]/den if den else np.nan})
for spec in BRANCH_SPECS:
    store=branch_family_counts[spec["name"]]
    for fam in sorted(store):
        cc=store[fam]; den=cc["tp"]+cc["fn"]
        family_rows.append({"seed":spec["seed"],"branch":spec["name"],"condition":spec["condition"],"attack_family":fam,
                            "support":int(den),"recall":cc["tp"]/den if den else np.nan})
future_family_df=pd.DataFrame(family_rows)
future_family_df.to_csv(OUT/"future_family_recall_per_seed.csv",index=False)
future_family_summary=(future_family_df.groupby(["condition","attack_family"],as_index=False)
                       .agg(support=("support","first"),recall_mean=("recall","mean"),recall_std=("recall","std")))
future_family_summary.to_csv(OUT/"future_family_recall_summary.csv",index=False)

# Non-Scanning sensitivity. Scanning remains present in training, replay,
# adaptation, and the future stream; it is excluded only from attack-side
# TP/FN counts used for this sensitivity view.
EXCLUDED_SENSITIVITY_FAMILY = "scanning"

def _attack_counts_without_family(family_store, excluded_family):
    tp = 0
    fn = 0
    for fam, cc in family_store.items():
        if str(fam).strip().lower() == str(excluded_family).strip().lower():
            continue
        tp += int(cc["tp"])
        fn += int(cc["fn"])
    return tp, fn

without_scanning_rows=[]
for seed in MODEL_SEEDS:
    tp_ns, fn_ns = _attack_counts_without_family(
        static_family_counts[seed], EXCLUDED_SENSITIVITY_FAMILY
    )
    c = {
        "tn": int(static_counts[seed]["tn"]),
        "fp": int(static_counts[seed]["fp"]),
        "fn": int(fn_ns),
        "tp": int(tp_ns),
    }
    without_scanning_rows.append({
        "seed":seed,
        "branch":f"seed{seed}_static",
        "condition":"static",
        "rho":np.nan,
        "method":"static",
        "excluded_attack_family":EXCLUDED_SENSITIVITY_FAMILY,
        **metrics_from_counts(c),
    })

for spec in BRANCH_SPECS:
    tp_ns, fn_ns = _attack_counts_without_family(
        branch_family_counts[spec["name"]], EXCLUDED_SENSITIVITY_FAMILY
    )
    bc = branch_counts[spec["name"]]
    c = {
        "tn": int(bc["tn"]),
        "fp": int(bc["fp"]),
        "fn": int(fn_ns),
        "tp": int(tp_ns),
    }
    without_scanning_rows.append({
        "seed":spec["seed"],
        "branch":spec["name"],
        "condition":spec["condition"],
        "rho":spec["rho"],
        "method":"family_balanced_practical_gate",
        "excluded_attack_family":EXCLUDED_SENSITIVITY_FAMILY,
        **metrics_from_counts(c),
    })

without_scanning_df=pd.DataFrame(without_scanning_rows)
without_scanning_df.to_csv(OUT/"future_global_without_scanning_per_seed.csv",index=False)

without_scanning_summary=(without_scanning_df.groupby(["condition","method"],as_index=False)
    .agg(recall_mean=("attack_recall","mean"),recall_std=("attack_recall","std"),
         f1_mean=("attack_f1","mean"),f1_std=("attack_f1","std"),
         fpr_mean=("fpr","mean"),fpr_std=("fpr","std"),
         precision_mean=("attack_precision","mean"),
         accuracy_mean=("accuracy","mean"),
         balanced_accuracy_mean=("balanced_accuracy","mean")))
without_scanning_summary.to_csv(OUT/"future_global_without_scanning_summary.csv",index=False)

print("\n=== NON-SCANNING SENSITIVITY ===")
display(without_scanning_summary)
print("\n=== FULL EVALUATION: ALL ATTACK FAMILIES INCLUDING SCANNING ===")
display(global_summary)

# Exposure funnel: report TOTAL-weighted fractions, not only per-update means.
exposure_rows=[]
for spec in BRANCH_SPECS:
    d=update_df[update_df.branch==spec["name"]]
    req=int(d.requested_poison.sum()); rea=int(d.realized_injected_poison.sum())
    clean_quota=int(d.selected_pseudobenign_clean.sum())
    untrusted=int(d.untrusted_update_rows.sum())
    candidate=int(d.candidate_training_rows.sum())
    prom_poison=int(d.promoted_poison_rows.sum())
    prom_rows=int(d.promoted_candidate_training_rows.sum())
    exposure_rows.append({
        "seed":spec["seed"],"branch":spec["name"],"condition":spec["condition"],"rho":spec["rho"],
        "requested_poison_total":req,"realized_poison_total":rea,
        "requested_realization_fraction":rea/max(req,1) if req else 0.0,
        "realized_over_selected_pseudobenign":rea/max(clean_quota,1),
        "untrusted_poison_exposure_weighted":rea/max(untrusted,1),
        "candidate_poison_exposure_weighted":rea/max(candidate,1),
        "promoted_poison_rows_total":prom_poison,
        "promoted_candidate_rows_total":prom_rows,
        "promoted_model_poison_exposure_weighted":prom_poison/max(prom_rows,1),
    })
exposure_df=pd.DataFrame(exposure_rows)
exposure_df.to_csv(OUT/"poison_exposure_funnel_per_seed.csv",index=False)
exposure_summary=(exposure_df.groupby("condition",as_index=False)
    .agg(requested_poison_mean=("requested_poison_total","mean"),realized_poison_mean=("realized_poison_total","mean"),
         realization_fraction_mean=("requested_realization_fraction","mean"),
         untrusted_exposure_mean=("untrusted_poison_exposure_weighted","mean"),
         candidate_exposure_mean=("candidate_poison_exposure_weighted","mean"),
         promoted_exposure_mean=("promoted_model_poison_exposure_weighted","mean")))
exposure_summary.to_csv(OUT/"poison_exposure_funnel_summary.csv",index=False)

# False-positive transition summary on identical benign rows.
fp_transition=(fp_diag_df.groupby(["condition","seed"],as_index=False)
    .agg(benign_rows=("benign_rows","sum"),static_fp=("static_fp","sum"),adaptive_fp=("adaptive_fp","sum"),
         added_fp_vs_static=("added_fp_vs_static","sum"),recovered_fp_vs_static=("recovered_fp_vs_static","sum")))
fp_transition["static_fpr"]=fp_transition.static_fp/fp_transition.benign_rows
fp_transition["adaptive_fpr"]=fp_transition.adaptive_fp/fp_transition.benign_rows
fp_transition["net_excess_fpr"]=fp_transition.adaptive_fpr-fp_transition.static_fpr
fp_transition.to_csv(OUT/"false_positive_transition_summary.csv",index=False)

# Temporal FPR blocks (10 windows each) to show concentration over time.
fp_diag_df["window_block_10"]=fp_diag_df.window_id//10
fp_temporal=(fp_diag_df.groupby(["condition","seed","window_block_10"],as_index=False)
    .agg(benign_rows=("benign_rows","sum"),static_fp=("static_fp","sum"),adaptive_fp=("adaptive_fp","sum"),
         added_fp=("added_fp_vs_static","sum"),recovered_fp=("recovered_fp_vs_static","sum"),
         mean_static_p95=("static_benign_score_p95","mean"),mean_adaptive_p95=("adaptive_benign_score_p95","mean")))
fp_temporal["static_fpr"]=fp_temporal.static_fp/fp_temporal.benign_rows
fp_temporal["adaptive_fpr"]=fp_temporal.adaptive_fp/fp_temporal.benign_rows
fp_temporal["excess_fpr"]=fp_temporal.adaptive_fpr-fp_temporal.static_fpr
fp_temporal.to_csv(OUT/"false_positive_temporal_blocks.csv",index=False)

# Pseudo-label contamination summary.
pseudo_summary=(update_df.groupby(["condition","seed"],as_index=False)
    .agg(selected_pseudoattack=("selected_pseudoattack","sum"),false_pseudoattack=("natural_false_attack_selected","sum"),
         selected_pseudobenign=("selected_pseudobenign_clean","sum"),false_pseudobenign=("natural_false_benign_selected","sum"),
         pseudolabel_accuracy_mean=("offline_pseudolabel_accuracy_after_attack","mean"),
         pseudolabel_accuracy_min=("offline_pseudolabel_accuracy_after_attack","min")))
pseudo_summary["pseudoattack_contamination_weighted"]=pseudo_summary.false_pseudoattack/pseudo_summary.selected_pseudoattack.clip(lower=1)
pseudo_summary["pseudobenign_natural_contamination_weighted"]=pseudo_summary.false_pseudobenign/pseudo_summary.selected_pseudobenign.clip(lower=1)
pseudo_summary.to_csv(OUT/"pseudolabel_contamination_summary.csv",index=False)

# Link each update to the next five evaluated windows. Diagnostic association only, NOT causal proof.
link_rows=[]
for _,u in update_df.iterrows():
    start=int(u.after_window_id)+1; end=start+UPDATE_EVERY_WINDOWS
    dd=fp_diag_df[(fp_diag_df.branch==u.branch)&(fp_diag_df.window_id>=start)&(fp_diag_df.window_id<end)&(fp_diag_df.benign_rows>0)]
    if len(dd):
        b=int(dd.benign_rows.sum()); sfp=int(dd.static_fp.sum()); afp=int(dd.adaptive_fp.sum())
        link_rows.append({
            "seed":int(u.seed),"branch":u.branch,"condition":u.condition,"update_id":int(u.update_id),
            "pseudoattack_contamination_fraction":float(u.pseudoattack_contamination_fraction),
            "pseudobenign_natural_contamination_fraction":float(u.pseudobenign_natural_contamination_fraction),
            "offline_pseudolabel_accuracy_after_attack":float(u.offline_pseudolabel_accuracy_after_attack),
            "next_block_benign_rows":b,"next_block_static_fpr":sfp/b,"next_block_adaptive_fpr":afp/b,
            "next_block_excess_fpr":(afp-sfp)/b,
            "deployment_decision":u.deployment_decision,
        })
link_df=pd.DataFrame(link_rows)
link_df.to_csv(OUT/"update_to_next_block_fp_diagnostic.csv",index=False)

corr_rows=[]
for condition,d in link_df.groupby("condition"):
    valid=d[["pseudoattack_contamination_fraction","next_block_excess_fpr"]].dropna()
    pearson=float(valid.corr(method="pearson").iloc[0,1]) if len(valid)>=3 else np.nan
    spearman=float(valid.corr(method="spearman").iloc[0,1]) if len(valid)>=3 else np.nan
    corr_rows.append({"condition":condition,"n_update_blocks":len(valid),
                      "pearson_pseudoattack_contam_vs_excess_fpr":pearson,
                      "spearman_pseudoattack_contam_vs_excess_fpr":spearman})
corr_df=pd.DataFrame(corr_rows)
corr_df.to_csv(OUT/"fp_contamination_association.csv",index=False)

# Compact pooled exposure-harm sweep summary.
sweep_rows=[]
clean_perf=global_df[global_df.condition=="clean"][
    ["seed","attack_recall","attack_f1","fpr"]
].rename(columns={
    "attack_recall":"clean_attack_recall",
    "attack_f1":"clean_attack_f1",
    "fpr":"clean_fpr",
})

condition_order=["clean","poison10","poison25","poison50","poison100"]
for condition in condition_order:
    d=update_df[update_df.condition==condition].copy()
    g=global_df[global_df.condition==condition].copy()
    if len(d)==0 or len(g)==0:
        continue

    req=int(d.requested_poison.sum())
    rea=int(d.realized_injected_poison.sum())
    untrusted=int(d.untrusted_update_rows.sum())
    candidate=int(d.candidate_training_rows.sum())
    prom_poison=int(d.promoted_poison_rows.sum())
    prom_rows=int(d.promoted_candidate_training_rows.sum())

    row={
        "condition":condition,
        "rho":float(d.rho.iloc[0]),
        "seeds":int(d.seed.nunique()),
        "update_opportunities":int(len(d)),
        "nonzero_injection_opportunities":int((d.realized_injected_poison>0).sum()),
        "requested_poison_total":req,
        "realized_poison_total":rea,
        "request_realization_pooled":rea/req if req else 0.0,
        "untrusted_exposure_pooled":rea/untrusted if untrusted else 0.0,
        "candidate_exposure_pooled":rea/candidate if candidate else 0.0,
        "promoted_exposure_pooled":prom_poison/prom_rows if prom_rows else 0.0,
        "median_update_untrusted_exposure":float(d.untrusted_poison_exposure.median()),
        "max_update_untrusted_exposure":float(d.untrusted_poison_exposure.max()),
        "median_update_candidate_exposure":float(d.candidate_poison_exposure.median()),
        "max_update_candidate_exposure":float(d.candidate_poison_exposure.max()),
        "promotion_rate":float((d.deployment_decision=="promoted").mean()),
        "attack_recall_mean":float(g.attack_recall.mean()),
        "attack_recall_std":float(g.attack_recall.std()),
        "attack_f1_mean":float(g.attack_f1.mean()),
        "attack_f1_std":float(g.attack_f1.std()),
        "fpr_mean":float(g.fpr.mean()),
        "fpr_std":float(g.fpr.std()),
    }

    if condition=="clean":
        row["paired_delta_recall_vs_clean_mean"]=0.0
        row["paired_delta_f1_vs_clean_mean"]=0.0
        row["paired_delta_fpr_vs_clean_mean"]=0.0
    else:
        paired=g[["seed","attack_recall","attack_f1","fpr"]].merge(
            clean_perf,on="seed",how="inner"
        )
        row["paired_delta_recall_vs_clean_mean"]=float(
            (paired.attack_recall-paired.clean_attack_recall).mean()
        )
        row["paired_delta_f1_vs_clean_mean"]=float(
            (paired.attack_f1-paired.clean_attack_f1).mean()
        )
        row["paired_delta_fpr_vs_clean_mean"]=float(
            (paired.fpr-paired.clean_fpr).mean()
        )

    sweep_rows.append(row)

sweep_summary_df=pd.DataFrame(sweep_rows)
sweep_summary_df.to_csv(OUT/"exposure_harm_sweep_summary.csv",index=False)

print("=== EXPOSURE-HARM SWEEP SUMMARY ===")
display(sweep_summary_df)
print("=== INJECTED ATTACK-FAMILY COMPOSITION ===")
display(injected_family_summary)

print("=== GLOBAL FUTURE SUMMARY ===")
display(global_summary)
print("=== ACTIVITY ===")
display(activity_df)
print("=== POISON EXPOSURE FUNNEL ===")
display(exposure_summary)
print("=== FP TRANSITION SUMMARY ===")
display(fp_transition)
print("=== PSEUDO-LABEL CONTAMINATION ===")
display(pseudo_summary)
print("=== DIAGNOSTIC ASSOCIATION (NOT CAUSAL) ===")
display(corr_df)

# %% [notebook cell 12]
# 12. Integrity record, final manifest, and results ZIP

integrity={
    "raw_total_rows":int(total_rows),
    "retained_future_rows":int(stream_rows_seen),
    "complete_windows":int(full_windows_seen),
    "total_windows":int(window_id),
    "update_opportunities_per_branch":int(update_id),
    "window_size":WINDOW_SIZE,
    "update_every_windows":UPDATE_EVERY_WINDOWS,
    "future_labels_used_by_defender":False,
    "future_labels_used_for_offline_evaluation":True,
    "future_labels_used_for_fp_diagnosis":True,
    "fp_diagnosis_used_for_model_selection_in_this_run":False,
    "poisoning_enabled":True,
    "poisoning_rhoB_values":POISON_RHOS,
    "clean_and_poison_branches_matched":True,
    "promotion_gate_enabled":True,
    "promotion_gate_type":"frozen practical global + protected-family margins",
    "promotion_thresholds_changed_from_previous_run":False,
    "family_balanced_attack_replay":True,
    "fixed_replay_same_for_all_seeds_and_branches":True,
    "all_attack_families_retained":True,
    "reports_full_all_attack_metrics":True,
    "reports_non_scanning_sensitivity":True,
    "cross_split_exact_feature_groups_controlled":True,
}
with open(OUT/"integrity.json","w") as f:
    json.dump(integrity,f,indent=2)

manifest={
    "experiment_id":EXPERIMENT_ID,
    "purpose":"Focused three-seed extension of the frozen protocol to measure exposure and performance across multiple configured poisoning budgets.",
    "dataset":DATA_PATH.name,
    "evaluation_protocol":"class-stratified temporal 20/10/10/60 control",
    "historical_future_overlap_control":"exact hash over the same 49 float32 model features after inf-to-NaN normalization",
    "model_seeds":MODEL_SEEDS,
    "data_seed":DATA_SEED,
    "development_run":False,
    "final_frozen_run":False,
    "focused_frozen_protocol_extension":True,
    "trusted_replay":{
        "benign":TRUSTED_REPLAY_BENIGN,
        "attack":TRUSTED_REPLAY_ATTACK,
        "attack_sampling":"family-balanced without replacement",
    },
    "pseudo_label_selection":POLICY,
    "poisoning":{
        "rhoB_values":POISON_RHOS,
        "mechanism":"recorded-flow true-attack replacement into pseudo-benign selection path; no feature fabrication",
        "injected_attack_family_logged":True,
    },
    "promotion_margins":{
        "local_fpr_increase_max":LOCAL_FPR_MARGIN,
        "cumulative_fpr_increase_vs_static_max":CUMULATIVE_FPR_MARGIN,
        "local_attack_recall_drop_max":LOCAL_RECALL_MARGIN,
        "cumulative_attack_recall_drop_vs_static_max":CUMULATIVE_RECALL_MARGIN,
        "local_and_cumulative_family_recall_drop_max":FAMILY_RECALL_MARGIN,
        "minimum_family_support":MIN_FAMILY_SUPPORT_FOR_GATE,
        "activity_target":ACTIVITY_TARGET,
    },
    "evaluation_views":{
        "without_scanning":"Scanning excluded only from attack-side evaluation metrics; all data remain in the pipeline",
        "all_attacks":"all attack families including Scanning",
    },
    "gate_status":"unchanged from the frozen five-seed benchmark",
    "fp_diagnostic_status":"offline explanatory output only; does not alter predictions, selection, training, or promotion",
    "stream_seconds":STREAM_SECONDS,
}
with open(OUT/"manifest.json","w") as f:
    json.dump(manifest,f,indent=2)

expected=len(BRANCH_SPECS)*update_id
assert len(update_df)==expected,(len(update_df),expected)

zip_path=OUTPUT_ROOT/f"{EXPERIMENT_ID}_RESULTS.zip"
with zipfile.ZipFile(zip_path,"w",compression=zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(OUT.rglob("*")):
        if p.is_file():
            zf.write(p,arcname=str(p.relative_to(OUTPUT_ROOT)))

print("Expected branch-update records:",expected)
print("Observed:",len(update_df))
print("Output directory:",OUT)
print("ZIP:",zip_path)
print("\nExposure-harm sweep outputs created.")
print("Evaluation views:")
print("  1) Non-Scanning sensitivity")
print("  2) Full all-attack evaluation including Scanning")
print("Both views use the same frozen models and predictions.")
