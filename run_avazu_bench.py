#!/usr/bin/env python3
"""
PrivNoise-Bench: Avazu Dataset Experiments
==========================================
8 noise profiles × 7 methods × 3 seeds
Dataset-adaptive feature groups (Avazu: 21 features, Group C = 48%)

Usage:
    python3 run_avazu_bench.py
"""

import os, sys, time, copy, warnings, hashlib, json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score, log_loss
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import MiniBatchKMeans

warnings.filterwarnings('ignore')

# ============================================================
# Config
# ============================================================
class Config:
    input_dim: int = 21  # Avazu: 21 features
    hidden_dims = [128, 64]
    hidden_dim = 64  # last hidden dim
    dropout = 0.1
    lr = 1e-3
    weight_decay = 1e-5
    batch_size = 8192
    warmup_epochs = 5
    rampup_epochs = 5
    epochs = 30
    patience = 5
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    ema_decay = 0.999
    emb_dim = 32

config = Config()
N_SEEDS = 3
SEED_LIST = [42, 123, 456]

print(f"PyTorch: {torch.__version__}")
print(f"Device: {config.device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# ============================================================
# Feature Group Definitions — Avazu
# ============================================================
# Group A (first-party): banner_pos, site_id, site_domain, site_category,
#                        app_id, app_domain, app_category  [7 features]
# Group B (contextual):  C1, device_model, device_type, device_conn_type  [4 features]
# Group C (cross-site):  device_id, device_ip, C14-C21  [10 features]

GROUP_A_COLS = list(range(0, 7))    # First-party (7 features)
GROUP_B_COLS = list(range(7, 11))   # Contextual (4 features)
GROUP_C_COLS = list(range(11, 21))  # Cross-site tracking (10 features)

print(f"\nAvazu Feature Groups:")
print(f"  Group A (first-party):  cols 0-6   ({len(GROUP_A_COLS)} features)")
print(f"  Group B (contextual):   cols 7-10  ({len(GROUP_B_COLS)} features)")
print(f"  Group C (cross-site):   cols 11-20 ({len(GROUP_C_COLS)} features)")
print(f"  Group C share: {len(GROUP_C_COLS)/(len(GROUP_A_COLS)+len(GROUP_B_COLS)+len(GROUP_C_COLS)):.0%}")

# ============================================================
# Data Loading
# ============================================================
class ConversionDataset(Dataset):
    def __init__(self, X, y, t):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)
        self.t = torch.FloatTensor(t)
    def __len__(self): return len(self.y)
    def __getitem__(self, idx): return self.X[idx], self.y[idx], self.t[idx]

HASH_DIM = 10000

def _hash_feature(val):
    return int(hashlib.md5(str(val).encode()).hexdigest(), 16) % HASH_DIM / HASH_DIM

GROUP_A_NAMES = ['banner_pos', 'site_id', 'site_domain', 'site_category',
                 'app_id', 'app_domain', 'app_category']
GROUP_B_NAMES = ['C1', 'device_model', 'device_type', 'device_conn_type']
GROUP_C_NAMES = ['device_id', 'device_ip', 'C14', 'C15', 'C16', 'C17', 'C18', 'C19', 'C20', 'C21']
ALL_FEATURE_NAMES = GROUP_A_NAMES + GROUP_B_NAMES + GROUP_C_NAMES

def load_avazu_data(data_path="./data/avazu/", seed=42, n_samples=1_000_000):
    os.makedirs(data_path, exist_ok=True)
    cache_file = os.path.join(data_path, f"avazu_processed_{n_samples}.npz")
    if os.path.exists(cache_file):
        print(f"  [Data] Loading cached Avazu ({n_samples} samples)...")
        data = np.load(cache_file)
        return data["X"], data["y"], data["t"]
    raw_file = os.path.join(data_path, "train")
    if not os.path.exists(raw_file):
        raw_file = os.path.join(data_path, "train.csv")
    if not os.path.exists(raw_file):
        raise FileNotFoundError(f"No Avazu data found in {data_path}")
    print(f"  [Data] Loading raw Avazu data (first {n_samples} rows)...")
    df = pd.read_csv(raw_file, nrows=n_samples, dtype=str)
    y = df['click'].astype(np.float32).values
    hour_vals = df['hour'].astype(int).values
    days = (hour_vals % 10000) // 100
    hours = hour_vals % 100
    t = (days * 24 + hours).astype(np.float32)
    t_min, t_max = t.min(), t.max()
    if t_max > t_min:
        t = (t - t_min) / (t_max - t_min) * 30.0
    X = np.zeros((len(df), len(ALL_FEATURE_NAMES)), dtype=np.float32)
    for i, col_name in enumerate(ALL_FEATURE_NAMES):
        if col_name not in df.columns:
            continue
        vals = df[col_name].fillna('__NA__').astype(str)
        X[:, i] = vals.apply(_hash_feature).values.astype(np.float32)
    np.savez_compressed(cache_file, X=X, y=y, t=t)
    print(f"  [Data] Avazu: {len(y)} samples, {X.shape[1]} features, pos_rate={y.mean():.3f}")
    return X, y, t

def temporal_split(X, y, t, train_frac=0.7, val_frac=0.15):
    n = len(X)
    # Sort by time for temporal split
    sort_idx = np.argsort(t)
    X, y, t = X[sort_idx], y[sort_idx], t[sort_idx]
    i1, i2 = int(n * train_frac), int(n * (train_frac + val_frac))
    splits = {
        "X_train": X[:i1], "y_train": y[:i1], "t_train": t[:i1],
        "X_val": X[i1:i2], "y_val": y[i1:i2], "t_val": t[i1:i2],
        "X_test": X[i2:], "y_test": y[i2:], "t_test": t[i2:],
    }
    scaler = StandardScaler().fit(splits["X_train"])
    for k in ["X_train", "X_val", "X_test"]:
        splits[k] = scaler.transform(splits[k]).astype(np.float32)
    print(f"  [Split] Train={len(splits['X_train'])}, Val={len(splits['X_val'])}, Test={len(splits['X_test'])}")
    return splits

# ============================================================
# Noise Injectors (adapted for Avazu feature groups)
# ============================================================
SEVERITY = {'easy': 0, 'medium': 1, 'hard': 2, 'extreme': 3}

def noise_att_optout(y, severity='medium', rng=None):
    rates = [0.30, 0.50, 0.75, 0.90]
    rate = rates[SEVERITY[severity]]
    rng = rng or np.random.RandomState(42)
    y_n = y.copy()
    pos_idx = np.where(y == 1)[0]
    n_hide = int(len(pos_idx) * rate)
    hide_idx = rng.choice(pos_idx, n_hide, replace=False)
    y_n[hide_idx] = 0
    return y_n, {"type": "false_negative", "rate": rate}

def noise_dp_flip(y, severity='medium', rng=None):
    epsilons = [6.0, 4.0, 2.0, 1.0]
    eps = epsilons[SEVERITY[severity]]
    p_flip = 1.0 / (1.0 + np.exp(eps / 2.0))
    rng = rng or np.random.RandomState(42)
    y_n = y.copy()
    flip_mask = rng.random(len(y)) < p_flip
    y_n[flip_mask] = 1 - y_n[flip_mask]
    return y_n, {"type": "symmetric", "rate": p_flip, "epsilon": eps}

def noise_skan_delay(y, t, severity='medium', rng=None):
    loss_rates = [0.15, 0.35, 0.55, 0.70]
    target_loss = loss_rates[SEVERITY[severity]]
    rng = rng or np.random.RandomState(42)
    y_n = y.copy()
    pos_idx = np.where(y == 1)[0]
    conv_delay = rng.exponential(scale=5.0, size=len(pos_idx))
    obs_window = np.percentile(conv_delay, (1 - target_loss) * 100)
    delayed_mask = conv_delay > obs_window
    delayed_idx = pos_idx[delayed_mask]
    y_n[delayed_idx] = 0
    actual_loss = len(delayed_idx) / max(len(pos_idx), 1)
    return y_n, {"type": "false_negative", "rate": actual_loss}

def noise_aggregation(y, X, severity='medium', rng=None):
    group_sizes = [50, 200, 1000, 5000]
    gs = group_sizes[SEVERITY[severity]]
    n = len(y)
    n_groups = max(n // gs, 1)
    rng = rng or np.random.RandomState(42)
    y_n = y.copy().astype(np.float32)
    km = MiniBatchKMeans(n_clusters=n_groups, random_state=42, batch_size=10000)
    group_ids = km.fit_predict(X[:, GROUP_A_COLS + GROUP_B_COLS])
    for g in range(n_groups):
        mask = group_ids == g
        if mask.sum() > 0:
            y_n[mask] = y[mask].mean()
    fn_rate = float(((y == 1) & (y_n < 0.5)).sum() / max((y == 1).sum(), 1))
    return y_n, {"type": "soft_label", "rate": fn_rate}

def noise_cookie_expiry(X, severity='medium', rng=None):
    params = [(0.20, 0.30), (0.40, 0.50), (0.60, 0.70), (0.80, 0.90)]
    user_frac, feat_frac = params[SEVERITY[severity]]
    rng = rng or np.random.RandomState(42)
    X_n = X.copy()
    n = len(X)
    n_affected = int(n * user_frac)
    affected_idx = rng.choice(n, n_affected, replace=False)
    n_feat_zero = int(len(GROUP_C_COLS) * feat_frac)
    for idx in affected_idx:
        cols_to_zero = rng.choice(GROUP_C_COLS, n_feat_zero, replace=False)
        X_n[idx, cols_to_zero] = 0.0
    return X_n

def noise_idfa_missing(X, severity='medium', rng=None):
    buckets = [1000, 100, 10, 1]
    n_buckets = buckets[SEVERITY[severity]]
    X_n = X.copy()
    for col in GROUP_C_COLS:
        X_n[:, col] = np.round(X_n[:, col] * n_buckets) / n_buckets
    return X_n

def noise_k_anonymity(X, severity='medium', rng=None):
    k_values = [5, 20, 100, 500]
    k = k_values[SEVERITY[severity]]
    X_n = X.copy()
    for col in GROUP_C_COLS:
        vals, counts = np.unique(X_n[:, col], return_counts=True)
        rare_vals = vals[counts < k]
        if len(rare_vals) > 0:
            col_median = np.median(X_n[:, col])
            for v in rare_vals:
                X_n[X_n[:, col] == v, col] = col_median
    return X_n

def noise_topics_api(X, severity='medium', rng=None):
    n_topics = [500, 100, 50, 10]
    nt = n_topics[SEVERITY[severity]]
    X_n = X.copy()
    for col in GROUP_C_COLS:
        X_n[:, col] = np.round(X_n[:, col] * nt) / nt
    return X_n

def apply_noise_profile(X_train, y_train, t_train, profile_name, severity_overrides, rng=None):
    X_n = X_train.copy()
    y_n = y_train.copy().astype(np.float32)
    rng = rng or np.random.RandomState(42)
    fn_rates, sym_rates, noise_types = [], [], []
    for noise_type, sev in severity_overrides.items():
        if noise_type == 'att_optout':
            y_n, info = noise_att_optout(y_n, sev, rng)
            fn_rates.append(info['rate']); noise_types.append(info['type'])
        elif noise_type == 'dp_flip':
            y_n, info = noise_dp_flip(y_n, sev, rng)
            sym_rates.append(info['rate']); noise_types.append(info['type'])
        elif noise_type == 'skan_delay':
            y_n, info = noise_skan_delay(y_n, t_train, sev, rng)
            fn_rates.append(info['rate']); noise_types.append(info['type'])
        elif noise_type == 'aggregation':
            y_n, info = noise_aggregation(y_n, X_n, sev, rng)
            fn_rates.append(info['rate']); noise_types.append(info['type'])
        elif noise_type == 'cookie_expiry':
            X_n = noise_cookie_expiry(X_n, sev, rng)
        elif noise_type == 'idfa_missing':
            X_n = noise_idfa_missing(X_n, sev, rng)
        elif noise_type == 'k_anonymity':
            X_n = noise_k_anonymity(X_n, sev, rng)
        elif noise_type == 'topics_api':
            X_n = noise_topics_api(X_n, sev, rng)
    composite_fn = 1.0 - np.prod([1.0 - r for r in fn_rates]) if fn_rates else 0.0
    composite_sym = max(sym_rates) if sym_rates else 0.0
    obs_pos = float(y_n.mean())
    est_true_pos = min(obs_pos / max(1.0 - composite_fn, 0.01), 0.5) if composite_fn < 1.0 else obs_pos
    noise_info = {
        'fn_rate': composite_fn, 'sym_rate': composite_sym,
        'noise_types': noise_types, 'class_prior': est_true_pos,
        'observed_pos_rate': obs_pos, 'estimated_true_pos_rate': est_true_pos,
    }
    print(f"    FN={composite_fn:.2f}, Sym={composite_sym:.3f}, obs_pos={obs_pos:.3f}, est_π={est_true_pos:.3f}")
    return X_n, y_n, noise_info

# ============================================================
# Profiles (same as Criteo)
# ============================================================
PROFILES = {
    'label_light': {'description': 'Light label noise (ATT 30% + SKAN 15% + DP easy)',
                    'noise': {'att_optout': 'easy', 'skan_delay': 'easy', 'dp_flip': 'easy'}},
    'label_heavy': {'description': 'Heavy label noise (ATT 75% + SKAN 55% + DP hard)',
                    'noise': {'att_optout': 'hard', 'skan_delay': 'hard', 'dp_flip': 'hard'}},
    'feature_light': {'description': 'Light feature noise (Cookie easy + IDFA easy)',
                      'noise': {'cookie_expiry': 'easy', 'idfa_missing': 'easy'}},
    'feature_heavy': {'description': 'Heavy feature noise (Cookie hard + IDFA hard + Topics hard)',
                      'noise': {'cookie_expiry': 'hard', 'idfa_missing': 'hard', 'topics_api': 'hard'}},
    'ios_user': {'description': 'iPhone user: ATT 75% + SKAN hard + IDFA hard',
                 'noise': {'att_optout': 'hard', 'skan_delay': 'hard', 'idfa_missing': 'hard'}},
    'chrome_2025': {'description': 'Chrome 2025: Cookie hard + Topics hard + DP medium',
                    'noise': {'cookie_expiry': 'hard', 'topics_api': 'hard', 'dp_flip': 'medium'}},
    'gdpr_strict': {'description': 'GDPR strict: k-anon hard + Aggregation medium + DP hard',
                    'noise': {'k_anonymity': 'hard', 'aggregation': 'medium', 'dp_flip': 'hard'}},
    'worst_case': {'description': 'All 8 noise types at Hard level',
                   'noise': {'att_optout': 'hard', 'dp_flip': 'hard', 'skan_delay': 'hard',
                             'aggregation': 'hard', 'cookie_expiry': 'hard', 'idfa_missing': 'hard',
                             'k_anonymity': 'hard', 'topics_api': 'hard'}},
}

# ============================================================
# Models
# ============================================================
class BaseMLP(nn.Module):
    def __init__(self, input_dim=None, hidden_dim=None, out_dim=None, cfg=None):
        super().__init__()
        if cfg is not None:
            input_dim = cfg.input_dim
            hidden_dims = cfg.hidden_dims
        else:
            hidden_dims = [256, 128, hidden_dim or 64]
        layers = []
        in_dim = input_dim or 21
        for h in hidden_dims:
            layers += [nn.Linear(in_dim, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(0.1)]
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)
    def forward(self, x):
        return self.net(x).squeeze(-1)

class VanillaCE(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.mlp = BaseMLP(cfg=cfg)
    def forward(self, x, y, t, epoch, cfg):
        logits = self.mlp(x)
        loss = F.binary_cross_entropy_with_logits(logits, y)
        return loss, torch.sigmoid(logits).detach()

class LabelSmoothing(nn.Module):
    def __init__(self, cfg, alpha=0.1):
        super().__init__()
        self.mlp = BaseMLP(cfg=cfg)
        self.alpha = alpha
    def forward(self, x, y, t, epoch, cfg):
        logits = self.mlp(x)
        y_smooth = y * (1 - self.alpha) + 0.5 * self.alpha
        loss = F.binary_cross_entropy_with_logits(logits, y_smooth)
        return loss, torch.sigmoid(logits).detach()

class CoTeaching(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.mlp1 = BaseMLP(cfg=cfg)
        self.mlp2 = BaseMLP(cfg=cfg)
    def forward(self, x, y, t, epoch, cfg):
        logits1 = self.mlp1(x)
        logits2 = self.mlp2(x)
        loss1 = F.binary_cross_entropy_with_logits(logits1, y, reduction='none')
        loss2 = F.binary_cross_entropy_with_logits(logits2, y, reduction='none')
        forget_rate = min(0.5, 0.1 + epoch * 0.02)
        k = max(1, int(len(y) * (1 - forget_rate)))
        _, idx1 = torch.topk(loss1, k, largest=False)
        _, idx2 = torch.topk(loss2, k, largest=False)
        loss = F.binary_cross_entropy_with_logits(logits1[idx2], y[idx2]) + \
               F.binary_cross_entropy_with_logits(logits2[idx1], y[idx1])
        preds = torch.sigmoid((logits1 + logits2) / 2).detach()
        return loss, preds

class DivideMix(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.mlp = BaseMLP(cfg=cfg)
    def forward(self, x, y, t, epoch, cfg):
        logits = self.mlp(x)
        per_sample_loss = F.binary_cross_entropy_with_logits(logits, y, reduction='none')
        if epoch < 3:
            loss = per_sample_loss.mean()
        else:
            with torch.no_grad():
                l = per_sample_loss.detach().cpu().numpy().reshape(-1, 1)
                from sklearn.mixture import GaussianMixture
                gmm = GaussianMixture(n_components=2, max_iter=10, random_state=42)
                gmm.fit(l)
                probs = gmm.predict_proba(l)
                clean_comp = np.argmin(gmm.means_.flatten())
                w = torch.FloatTensor(probs[:, clean_comp]).to(x.device)
            loss = (w * per_sample_loss).mean()
        return loss, torch.sigmoid(logits).detach()

class ConfidentLearning(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.mlp = BaseMLP(cfg=cfg)
        self.clean_mask = None
    def forward(self, x, y, t, epoch, cfg):
        logits = self.mlp(x)
        if self.clean_mask is not None and len(self.clean_mask) == len(y):
            mask = self.clean_mask[:len(y)].to(x.device)
            if mask.sum() > 0:
                loss = F.binary_cross_entropy_with_logits(logits[mask], y[mask])
            else:
                loss = F.binary_cross_entropy_with_logits(logits, y)
        else:
            loss = F.binary_cross_entropy_with_logits(logits, y)
        return loss, torch.sigmoid(logits).detach()

class DISC(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.mlp = BaseMLP(cfg=cfg)
        self.correction_start = 5
    def forward(self, x, y, t, epoch, cfg):
        logits = self.mlp(x)
        if epoch < self.correction_start:
            loss = F.binary_cross_entropy_with_logits(logits, y)
            return loss, torch.sigmoid(logits).detach()
        with torch.no_grad():
            probs = torch.sigmoid(logits)
            confidence = torch.where(y > 0.5, probs, 1.0 - probs)
            threshold = confidence.median().clamp(0.3, 0.7)
            noisy_mask = confidence < threshold
            ramp = min(1.0, (epoch - self.correction_start) / 10.0)
            corrected_y = y.clone()
            if noisy_mask.sum() > 0:
                model_label = (probs[noisy_mask] > 0.5).float()
                corrected_y[noisy_mask] = (1 - ramp) * y[noisy_mask] + ramp * model_label
        loss = F.binary_cross_entropy_with_logits(logits, corrected_y)
        return loss, torch.sigmoid(logits).detach()

class ConvCleanV8(nn.Module):
    """ConvClean v8: Privacy-Aware Label Correction via PU Learning."""
    def __init__(self, cfg):
        super().__init__()
        layers = []
        in_dim = cfg.input_dim
        for h in cfg.hidden_dims:
            layers += [nn.Linear(in_dim, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(cfg.dropout)]
            in_dim = h
        self.backbone = nn.Sequential(*layers)
        self.head = nn.Linear(cfg.hidden_dims[-1], 1)
        self.teacher_backbone = None
        self.teacher_head = None
        self.ema_decay = cfg.ema_decay
        self.fn_rate = 0.0
        self.sym_rate = 0.0
        self.class_prior = 0.16  # Avazu default
        self.has_soft_labels = False
        self.extreme_fn = False
        self.warmup_epochs = max(3, cfg.warmup_epochs)
        self.total_epochs = cfg.epochs
        self.recovery_start = 0.80
        self.recovery_end = 0.55
        self._clamp_count = 0
        self._total_count = 0

    def _init_teacher(self):
        self.teacher_backbone = copy.deepcopy(self.backbone)
        self.teacher_head = copy.deepcopy(self.head)
        for p in self.teacher_backbone.parameters():
            p.requires_grad = False
        for p in self.teacher_head.parameters():
            p.requires_grad = False

    def _get_recovery_threshold(self, epoch):
        ramp_start = self.warmup_epochs
        ramp_end = self.warmup_epochs + int(0.6 * (self.total_epochs - self.warmup_epochs))
        if epoch <= ramp_start:
            return self.recovery_start
        elif epoch >= ramp_end:
            return self.recovery_end
        else:
            t = (epoch - ramp_start) / (ramp_end - ramp_start)
            return self.recovery_start + t * (self.recovery_end - self.recovery_start)

    def set_noise_info(self, noise_info):
        self.fn_rate = noise_info.get('fn_rate', 0.0)
        self.sym_rate = noise_info.get('sym_rate', 0.0)
        self.class_prior = noise_info.get('class_prior', 0.16)
        noise_types = noise_info.get('noise_types', [])
        self.has_soft_labels = 'soft_label' in noise_types
        self.extreme_fn = (self.fn_rate > 0.95)

    @torch.no_grad()
    def update_teacher(self):
        if self.teacher_backbone is None:
            return
        for tp, sp in zip(self.teacher_backbone.parameters(), self.backbone.parameters()):
            tp.data.mul_(self.ema_decay).add_(sp.data, alpha=1 - self.ema_decay)
        for tp, sp in zip(self.teacher_head.parameters(), self.head.parameters()):
            tp.data.mul_(self.ema_decay).add_(sp.data, alpha=1 - self.ema_decay)

    def _get_teacher_probs(self, x, probs):
        with torch.no_grad():
            if self.teacher_backbone is not None:
                t_h = self.teacher_backbone(x)
                t_logits = self.teacher_head(t_h).squeeze(-1)
                return torch.sigmoid(t_logits)
            return probs.detach()

    def _loss_nnpu(self, logits, y, x, probs, epoch):
        pi = self.class_prior
        is_pos = (y > 0.5)
        is_neg = ~is_pos
        loss_pos_as_pos = F.binary_cross_entropy_with_logits(logits, torch.ones_like(y), reduction='none')
        loss_as_neg = F.binary_cross_entropy_with_logits(logits, torch.zeros_like(y), reduction='none')
        term_positive = pi * loss_pos_as_pos[is_pos].mean() if is_pos.any() else torch.tensor(0.0, device=x.device)
        term_neg_uncorrected = loss_as_neg[is_neg].mean() if is_neg.any() else torch.tensor(0.0, device=x.device)
        term_neg_correction = pi * loss_as_neg[is_pos].mean() if is_pos.any() else torch.tensor(0.0, device=x.device)
        term_negative_raw = term_neg_uncorrected - term_neg_correction
        self._total_count += 1
        if term_negative_raw.item() < 0:
            self._clamp_count += 1
        term_negative = term_negative_raw.clamp(min=0.0)
        pu_loss = term_positive + term_negative
        if self.sym_rate > 0.01:
            pu_loss = pu_loss / max(0.5, 1.0 - self.sym_rate * 0.5)
        return pu_loss

    def _loss_soft_label(self, logits, y, x, probs, epoch):
        teacher_prob = self._get_teacher_probs(x, probs)
        ramp = min(1.0, max(0.0, (epoch - self.warmup_epochs) / 10.0))
        ramp = ramp * ramp * (3 - 2 * ramp)
        teacher_weight = 0.5 * ramp
        blended_target = (1 - teacher_weight) * y + teacher_weight * teacher_prob
        blended_target = blended_target.clamp(0.001, 0.999)
        loss = F.binary_cross_entropy_with_logits(logits, blended_target)
        if self.sym_rate > 0.01:
            loss = loss / max(0.5, 1.0 - self.sym_rate * 0.5)
        return loss

    def _loss_extreme_fn(self, logits, y, x, probs, epoch):
        loss = F.binary_cross_entropy_with_logits(logits, y)
        if self.sym_rate > 0.01:
            loss = loss / max(0.5, 1.0 - self.sym_rate * 0.5)
        return loss

    def _recovery_loss(self, logits, probs, y, x, epoch):
        teacher_prob = self._get_teacher_probs(x, probs)
        ramp = min(1.0, (epoch - self.warmup_epochs) / 10.0)
        ramp = ramp * ramp * (3 - 2 * ramp)
        if ramp < 0.1:
            return torch.tensor(0.0, device=x.device)
        threshold = self._get_recovery_threshold(epoch)
        with torch.no_grad():
            is_low = (y < 0.3) if self.has_soft_labels else (y < 0.5)
            model_thinks_pos = probs > threshold
            teacher_thinks_pos = teacher_prob > threshold
            likely_fn = is_low & model_thinks_pos & teacher_thinks_pos
        if likely_fn.sum() == 0:
            return torch.tensor(0.0, device=x.device)
        with torch.no_grad():
            soft_target = teacher_prob[likely_fn].clamp(0.5, 1.0)
        recovery_loss = ramp * F.binary_cross_entropy_with_logits(logits[likely_fn], soft_target)
        if self.extreme_fn:
            recovery_loss = recovery_loss * 3.0
        return recovery_loss

    def forward(self, x, y, t, epoch, cfg):
        if self.teacher_backbone is None and self.training:
            self._init_teacher()
        h = self.backbone(x)
        logits = self.head(h).squeeze(-1)
        probs = torch.sigmoid(logits)
        if epoch <= self.warmup_epochs:
            loss = F.binary_cross_entropy_with_logits(logits, y)
            return loss, probs.detach()
        pi = self.class_prior
        if pi < 0.01 and self.fn_rate < 0.01 and self.sym_rate < 0.01:
            main_loss = F.binary_cross_entropy_with_logits(logits, y)
        elif self.extreme_fn:
            main_loss = self._loss_extreme_fn(logits, y, x, probs, epoch)
        elif self.has_soft_labels:
            main_loss = self._loss_soft_label(logits, y, x, probs, epoch)
        elif pi > 0.01 and self.fn_rate > 0.01:
            main_loss = self._loss_nnpu(logits, y, x, probs, epoch)
        else:
            main_loss = F.binary_cross_entropy_with_logits(logits, y)
            if self.sym_rate > 0.01:
                main_loss = main_loss / max(0.5, 1.0 - self.sym_rate * 0.5)
        recovery_loss = self._recovery_loss(logits, probs, y, x, epoch)
        loss = main_loss + 0.3 * recovery_loss
        return loss, probs.detach()

# ============================================================
# Training & Evaluation
# ============================================================
def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def evaluate(model, X, y, cfg, model_name=""):
    model.eval()
    ds = ConversionDataset(X, y, np.zeros(len(y)))
    dl = DataLoader(ds, batch_size=cfg.batch_size*2, shuffle=False)
    all_preds, all_labels = [], []
    with torch.no_grad():
        for xb, yb, tb in dl:
            xb, yb, tb = xb.to(cfg.device), yb.to(cfg.device), tb.to(cfg.device)
            _, preds = model(xb, yb, tb, 999, cfg)
            all_preds.append(preds.cpu().numpy())
            all_labels.append(yb.cpu().numpy())
    preds = np.concatenate(all_preds)
    labels = np.concatenate(all_labels)
    auc = roc_auc_score(labels, preds)
    ll = log_loss(labels, np.clip(preds, 1e-7, 1-1e-7))
    n_bins = 20
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (preds >= bin_boundaries[i]) & (preds < bin_boundaries[i+1])
        if mask.sum() > 0:
            ece += mask.sum() / len(labels) * abs(preds[mask].mean() - labels[mask].mean())
    top_k = min(1000, len(preds))
    top_idx = np.argsort(preds)[-top_k:]
    f1 = labels[top_idx].sum() / top_k
    return {'AUC': auc, 'LogLoss': ll, 'ECE': ece, 'F1@1000': f1}

def train_model(model, X_train, y_train, t_train, X_val, y_val, cfg, model_name="Model"):
    model = model.to(cfg.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    train_ds = ConversionDataset(X_train, y_train, t_train)
    train_dl = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, drop_last=True)
    best_auc, best_state, patience_counter = 0, None, 0
    start_time = time.time()

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        total_loss = 0
        for xb, yb, tb in train_dl:
            xb, yb, tb = xb.to(cfg.device), yb.to(cfg.device), tb.to(cfg.device)
            loss, _ = model(xb, yb, tb, epoch, cfg)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
            # Update EMA teacher for ConvClean
            if hasattr(model, 'update_teacher'):
                model.update_teacher()
        scheduler.step()

        # ConfidentLearning: identify clean samples at epoch 5
        if isinstance(model, ConfidentLearning) and epoch == 5:
            model.eval()
            all_preds = []
            with torch.no_grad():
                temp_dl = DataLoader(train_ds, batch_size=cfg.batch_size*2, shuffle=False)
                for xb, yb, tb in temp_dl:
                    xb = xb.to(cfg.device)
                    logits = model.mlp(xb).squeeze(-1)
                    all_preds.append(torch.sigmoid(logits).cpu())
            preds_all = torch.cat(all_preds)
            y_tensor = torch.FloatTensor(y_train)
            agree = ((preds_all > 0.5).float() == y_tensor).float()
            model.clean_mask = agree > 0.5

        val_metrics = evaluate(model, X_val, y_val, cfg)
        if epoch == 1 or epoch % 10 == 0 or epoch == cfg.epochs:
            elapsed = time.time() - start_time
            print(f"    [{model_name}] Ep {epoch:3d} | AUC={val_metrics['AUC']:.4f} | {elapsed:.0f}s")

        if val_metrics['AUC'] > best_auc:
            best_auc = val_metrics['AUC']
            best_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= cfg.patience:
                print(f"    [{model_name}] Early stop at epoch {epoch}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model

# ============================================================
# Run Experiments
# ============================================================
MODEL_FACTORIES = {
    'VanillaCE':         lambda cfg: VanillaCE(cfg),
    'LabelSmoothing':    lambda cfg: LabelSmoothing(cfg),
    'CoTeaching':        lambda cfg: CoTeaching(cfg),
    'DivideMix':         lambda cfg: DivideMix(cfg),
    'ConfidentLearning': lambda cfg: ConfidentLearning(cfg),
    'DISC':              lambda cfg: DISC(cfg),
    'ConvClean':         lambda cfg: ConvCleanV8(cfg),
}

# Load data
print("\n" + "=" * 70)
print("  Loading Avazu dataset...")
print("=" * 70)
X_all, y_all, t_all = load_avazu_data(n_samples=200_000)
splits = temporal_split(X_all, y_all, t_all)
config.input_dim = X_all.shape[1]  # 21

# Run all experiments
all_results_per_seed = {}

print("\n" + "=" * 70)
print(f"  PrivNoise-Bench: AVAZU Dataset")
print(f"  {len(PROFILES)} profiles × {len(MODEL_FACTORIES)} models × {N_SEEDS} seeds")
print("=" * 70)

for seed_idx, current_seed in enumerate(SEED_LIST[:N_SEEDS]):
    print(f"\n{'#' * 70}")
    print(f"  SEED {seed_idx+1}/{N_SEEDS}: {current_seed}")
    print(f"{'#' * 70}")
    all_results_per_seed[current_seed] = {}

    for profile_name, profile_cfg in PROFILES.items():
        print(f"\n{'=' * 60}")
        print(f"  Profile: {profile_name} (seed={current_seed})")
        print(f"  {profile_cfg['description']}")
        print(f"{'=' * 60}")

        set_seed(current_seed)
        rng = np.random.RandomState(current_seed)
        X_noisy, y_noisy, noise_info = apply_noise_profile(
            splits['X_train'], splits['y_train'], splits['t_train'],
            profile_name, profile_cfg['noise'], rng
        )

        profile_results = {}
        for model_name, factory in MODEL_FACTORIES.items():
            print(f"\n  --- {model_name} ---")
            set_seed(current_seed)
            model = factory(config)
            if hasattr(model, 'set_noise_info'):
                model.set_noise_info(noise_info)
            model = train_model(
                model, X_noisy, y_noisy, splits['t_train'],
                splits['X_val'], splits['y_val'], config, model_name
            )
            test_metrics = evaluate(model, splits['X_test'], splits['y_test'], config)
            print(f"    [{model_name}] TEST  AUC={test_metrics['AUC']:.4f} LL={test_metrics['LogLoss']:.4f} ECE={test_metrics['ECE']:.4f} F1={test_metrics['F1@1000']:.4f}")
            profile_results[model_name] = test_metrics
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        all_results_per_seed[current_seed][profile_name] = profile_results

# ============================================================
# Aggregate & Report
# ============================================================
print("\n" + "=" * 70)
print("  AGGREGATING RESULTS")
print("=" * 70)

all_results = {}
for profile_name in PROFILES:
    all_results[profile_name] = {}
    for model_name in MODEL_FACTORIES:
        seed_metrics = []
        for seed in SEED_LIST[:N_SEEDS]:
            if profile_name in all_results_per_seed.get(seed, {}) and \
               model_name in all_results_per_seed[seed][profile_name]:
                seed_metrics.append(all_results_per_seed[seed][profile_name][model_name])
        if seed_metrics:
            avg = {}
            for key in seed_metrics[0]:
                vals = [m[key] for m in seed_metrics]
                avg[key] = np.mean(vals)
                avg[f'{key}_std'] = np.std(vals)
            all_results[profile_name][model_name] = avg

# Print summary tables
model_names = list(MODEL_FACTORIES.keys())

print("\n--- AUC (mean ± std) ---")
for profile_name in PROFILES:
    print(f"\n  {profile_name}:")
    for m in model_names:
        if m in all_results.get(profile_name, {}):
            auc = all_results[profile_name][m]['AUC']
            std = all_results[profile_name][m].get('AUC_std', 0)
            print(f"    {m:20s} | AUC={auc:.4f}±{std:.4f}")

# Key findings
print("\n" + "=" * 70)
print(f"  KEY FINDINGS — AVAZU (across {N_SEEDS} seeds)")
print("=" * 70)

print("\n1. ConvClean vs VanillaCE (AUC delta in bps):")
for profile_name in PROFILES:
    if profile_name not in all_results:
        continue
    cc = all_results[profile_name].get('ConvClean', {}).get('AUC', 0)
    va = all_results[profile_name].get('VanillaCE', {}).get('AUC', 0)
    delta = (cc - va) * 10000
    best_m = max(
        [m for m in model_names if m in all_results[profile_name]],
        key=lambda m: all_results[profile_name][m].get('AUC', 0)
    )
    best_auc = all_results[profile_name][best_m]['AUC']
    print(f"    {profile_name:20s} | Vanilla={va:.4f} | ConvClean={cc:.4f} ({delta:+.0f} bps) | Best={best_m} ({best_auc:.4f})")

print("\n2. Method Robustness (avg rank):")
for m in model_names:
    ranks = []
    for p in PROFILES:
        if p not in all_results:
            continue
        ranked = sorted(
            [mn for mn in model_names if mn in all_results[p]],
            key=lambda mn: all_results[p][mn].get('AUC', 0), reverse=True
        )
        if m in ranked:
            ranks.append(ranked.index(m) + 1)
    if ranks:
        print(f"    {m:20s} | Avg Rank={np.mean(ranks):.1f} | Best={min(ranks)} | Worst={max(ranks)}")

print("\n3. Calibration (ECE) — ios_user profile:")
if 'ios_user' in all_results:
    for m in model_names:
        if m in all_results['ios_user']:
            ece = all_results['ios_user'][m].get('ECE', 0)
            ece_std = all_results['ios_user'][m].get('ECE_std', 0)
            print(f"    {m:20s} | ECE={ece:.4f}±{ece_std:.4f}")

# Save results
results_file = './avazu_3seed_results.json'
with open(results_file, 'w') as f:
    json.dump(all_results, f, indent=2, default=float)
print(f"\n✅ Results saved to {results_file}")

# Save human-readable summary
summary_file = './avazu_3seed_results.txt'
with open(summary_file, 'w') as f:
    f.write(f"PrivNoise-Bench: AVAZU Results ({N_SEEDS} seeds)\n")
    f.write("=" * 70 + "\n\n")
    f.write("1. ConvClean vs VanillaCE (AUC delta in bps):\n")
    for profile_name in PROFILES:
        if profile_name not in all_results:
            continue
        cc = all_results[profile_name].get('ConvClean', {}).get('AUC', 0)
        cc_std = all_results[profile_name].get('ConvClean', {}).get('AUC_std', 0)
        va = all_results[profile_name].get('VanillaCE', {}).get('AUC', 0)
        delta = (cc - va) * 10000
        best_m = max(
            [m for m in model_names if m in all_results[profile_name]],
            key=lambda m: all_results[profile_name][m].get('AUC', 0)
        )
        best_auc = all_results[profile_name][best_m]['AUC']
        f.write(f"    {profile_name:20s} | Vanilla={va:.4f} | ConvClean={cc:.4f} ({delta:+.0f} bps ±{cc_std*10000:.0f}) | Best={best_m} ({best_auc:.4f})\n")
    f.write("\n2. Method Robustness (avg rank):\n")
    for m in model_names:
        ranks = []
        for p in PROFILES:
            if p not in all_results:
                continue
            ranked = sorted(
                [mn for mn in model_names if mn in all_results[p]],
                key=lambda mn: all_results[p][mn].get('AUC', 0), reverse=True
            )
            if m in ranked:
                ranks.append(ranked.index(m) + 1)
        if ranks:
            f.write(f"    {m:20s} | Avg Rank={np.mean(ranks):.1f} | Best={min(ranks)} | Worst={max(ranks)}\n")
    f.write("\n3. Calibration (ECE) — ios_user:\n")
    if 'ios_user' in all_results:
        for m in model_names:
            if m in all_results['ios_user']:
                ece = all_results['ios_user'][m].get('ECE', 0)
                ece_std = all_results['ios_user'][m].get('ECE_std', 0)
                f.write(f"    {m:20s} | ECE={ece:.4f}±{ece_std:.4f}\n")
    f.write("\n4. Full AUC Table:\n")
    for profile_name in PROFILES:
        f.write(f"\n  {profile_name}:\n")
        for m in model_names:
            if m in all_results.get(profile_name, {}):
                auc = all_results[profile_name][m]['AUC']
                std = all_results[profile_name][m].get('AUC_std', 0)
                ll = all_results[profile_name][m].get('LogLoss', 0)
                ece = all_results[profile_name][m].get('ECE', 0)
                f1 = all_results[profile_name][m].get('F1@1000', 0)
                f.write(f"    {m:20s} | AUC={auc:.4f}±{std:.4f} | LL={ll:.4f} | ECE={ece:.4f} | F1={f1:.4f}\n")

print(f"✅ Summary saved to {summary_file}")
print("\n" + "=" * 70)
print("  AVAZU BENCHMARK COMPLETE")
print("=" * 70)
