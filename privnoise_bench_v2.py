# ============================================================
# PrivNoise-Bench v2: Privacy-Induced Noise Benchmark
# Revised: Feature noise ONLY affects Group C (cross-site tracking)
# 8 noise types × 4 severity levels + 4 composite profiles
# 6 models (VanillaCE, LabelSmoothing, CoTeaching, DivideMix,
#           ConfidentLearning, ConvClean)
# 1 seed, ~45-60 min on Colab A100
# ============================================================

# ============================================================
# Cell 0: Mount Google Drive & Set Working Directory
# ============================================================
from google.colab import drive
drive.mount('/content/drive')

import os
WORK_DIR = '/content/drive/MyDrive/ConvClean'
os.makedirs(WORK_DIR, exist_ok=True)
os.chdir(WORK_DIR)
os.makedirs('./data/criteo', exist_ok=True)
print(f'Working directory: {os.getcwd()}')


# ============================================================
# Cell 0.5: Download Criteo Dataset (skips if already exists)
# ============================================================
import os, subprocess, sys

CRITEO_DIR = './data/criteo'
os.makedirs(CRITEO_DIR, exist_ok=True)

data_files = [f for f in os.listdir(CRITEO_DIR) if f.endswith('.txt') or f.endswith('.npz')]

if data_files:
    print(f'Criteo data already exists: {data_files}')
    print('Skipping download.')
else:
    print('Downloading Criteo 2M dataset from Kaggle...')
    os.makedirs(os.path.expanduser('~/.kaggle'), exist_ok=True)
    kaggle_json = os.path.expanduser('~/.kaggle/kaggle.json')
    if not os.path.exists(kaggle_json):
        import json
        with open(kaggle_json, 'w') as f:
            json.dump({'username': 'dalacoli', 'key': 'bbe335fb9e746cd77c9ee01e07faa6b9'}, f)
        os.chmod(kaggle_json, 0o600)
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'kaggle'])
    subprocess.check_call(['kaggle', 'datasets', 'download', '-d',
                           'larrylinyz/criteo-datasets-2m',
                           '-p', CRITEO_DIR, '--unzip'])
    print('Download complete!')
    print(f'Files: {os.listdir(CRITEO_DIR)}')


# ============================================================
# Cell 1: Environment Setup
# ============================================================
subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q',
                       'torch', 'scikit-learn', 'matplotlib', 'pandas'])

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score, log_loss, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import MiniBatchKMeans
from dataclasses import dataclass, field
from typing import List, Dict
import time, copy, warnings, hashlib
import pandas as pd

warnings.filterwarnings('ignore')

print(f'PyTorch: {torch.__version__}')
print(f'CUDA: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)}')


# ============================================================
# Cell 2: Config & Feature Group Definitions
# ============================================================
@dataclass
class Config:
    input_dim: int = 39
    hidden_dims: List[int] = field(default_factory=lambda: [256, 128, 64])
    dropout: float = 0.1
    lr: float = 1e-3
    weight_decay: float = 1e-5
    batch_size: int = 4096
    warmup_epochs: int = 10
    rampup_epochs: int = 10
    epochs: int = 50
    patience: int = 7
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    criteo_path: str = './data/criteo/'
    ema_decay: float = 0.999
    memory_size: int = 16384
    emb_dim: int = 32

SEED = 42
config = Config()

# -------------------------------------------------------
# Feature Group Definitions (Criteo dataset mapping)
# -------------------------------------------------------
# Group A: First-party data (never affected by privacy)
#   → I1-I8: numerical features like page depth, on-site clicks
#   → Columns 0-7
# Group B: Contextual data (rarely affected)
#   → I9-I13: time, device, geo-related numerical features
#   → Columns 8-12
# Group C: Cross-site tracking data (affected by privacy)
#   → C1-C26: hashed categorical features (user IDs, interests)
#   → Columns 13-38
# -------------------------------------------------------

GROUP_A_COLS = list(range(0, 8))    # First-party (8 cols)
GROUP_B_COLS = list(range(8, 13))   # Contextual (5 cols)
GROUP_C_COLS = list(range(13, 39))  # Cross-site tracking (26 cols)

print(f"Feature Groups:")
print(f"  Group A (first-party):     cols {GROUP_A_COLS[0]}-{GROUP_A_COLS[-1]} ({len(GROUP_A_COLS)} features) — NEVER affected")
print(f"  Group B (contextual):      cols {GROUP_B_COLS[0]}-{GROUP_B_COLS[-1]} ({len(GROUP_B_COLS)} features) — NEVER affected")
print(f"  Group C (cross-site):      cols {GROUP_C_COLS[0]}-{GROUP_C_COLS[-1]} ({len(GROUP_C_COLS)} features) — affected by privacy")
print(f"  Total: {len(GROUP_A_COLS) + len(GROUP_B_COLS) + len(GROUP_C_COLS)} features")
print(f"  Group C share: {len(GROUP_C_COLS)/(len(GROUP_A_COLS)+len(GROUP_B_COLS)+len(GROUP_C_COLS)):.0%}")


# ============================================================
# Cell 3: Data Loading
# ============================================================
class ConversionDataset(Dataset):
    def __init__(self, X, y, t):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)
        self.t = torch.FloatTensor(t)
    def __len__(self): return len(self.y)
    def __getitem__(self, idx): return self.X[idx], self.y[idx], self.t[idx]


def load_criteo_data(data_path="./data/criteo/", seed=42, n_samples=1_000_000):
    os.makedirs(data_path, exist_ok=True)
    sample_file = os.path.join(data_path, f"criteo_processed_{n_samples}.npz")
    if os.path.exists(sample_file):
        print(f"  [Data] Loading cached Criteo ({n_samples} samples)...")
        data = np.load(sample_file)
        return data["X"], data["y"], data["t"]
    csv_file = os.path.join(data_path, "criteo_2m.txt")
    tsv_file = os.path.join(data_path, "train.txt")
    if os.path.exists(csv_file):
        df = pd.read_csv(csv_file, nrows=n_samples)
    elif os.path.exists(tsv_file):
        cols = ['label'] + [f'I{i}' for i in range(1, 14)] + [f'C{i}' for i in range(1, 27)]
        df = pd.read_csv(tsv_file, sep='\t', header=None, names=cols, nrows=n_samples)
    else:
        raise FileNotFoundError(f"No Criteo data found in {data_path}")
    y = df['label'].values.astype(np.float32)
    num_cols = [f'I{i}' for i in range(1, 14)]
    X_num = np.nan_to_num(df[num_cols].values.astype(np.float64), nan=0.0)
    X_num = (np.sign(X_num) * np.log1p(np.abs(X_num))).astype(np.float32)
    cat_cols = [f'C{i}' for i in range(1, 27)]
    HASH_DIM = 10000
    X_cat = np.zeros((len(df), len(cat_cols)), dtype=np.float32)
    for i, col in enumerate(cat_cols):
        vals = df[col].fillna('__NA__').astype(str)
        hashed = vals.apply(lambda x: int(hashlib.md5(x.encode()).hexdigest(), 16) % HASH_DIM)
        X_cat[:, i] = hashed.values.astype(np.float32) / HASH_DIM
    X = np.hstack([X_num, X_cat]).astype(np.float32)
    rng = np.random.RandomState(seed)
    t = np.sort(rng.uniform(0, 30, len(y)).astype(np.float32))
    np.savez_compressed(sample_file, X=X, y=y, t=t)
    print(f"  [Data] Criteo: {len(y)} samples, {X.shape[1]} features, pos_rate={y.mean():.3f}")
    return X, y, t


def temporal_split(X, y, t, train_frac=0.7, val_frac=0.15):
    n = len(X)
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


X_all, y_all, t_all = load_criteo_data(config.criteo_path, n_samples=1_000_000)
splits = temporal_split(X_all, y_all, t_all)
config.input_dim = X_all.shape[1]


# ============================================================
# Cell 4: Privacy Noise Injectors (8 types)
# Feature noise (types 5-8) ONLY affects Group C columns
# ============================================================

# --- Severity Levels ---
SEVERITY = {
    'easy':    0,
    'medium':  1,
    'hard':    2,
    'extreme': 3,
}

# -------------------------------------------------------
# TYPE 1: ATT Opt-out (Label — one-directional)
# Simulates iOS users refusing tracking.
# Positive labels are hidden (flipped to 0) at rate p.
# Ref: Apple ATT framework — ~75% opt-out rate on iOS
# -------------------------------------------------------
def noise_att_optout(y, severity='medium', rng=None):
    rates = [0.30, 0.50, 0.75, 0.90]
    rate = rates[SEVERITY[severity]]
    rng = rng or np.random.RandomState(42)
    y_n = y.copy()
    pos_idx = np.where(y == 1)[0]
    n_hide = int(len(pos_idx) * rate)
    hide_idx = rng.choice(pos_idx, n_hide, replace=False)
    y_n[hide_idx] = 0
    print(f"    [ATT Opt-out] rate={rate:.0%} | {n_hide} positives hidden ({n_hide/max(len(pos_idx),1):.1%} of all positives)")
    return y_n


# -------------------------------------------------------
# TYPE 2: DP Label Flip (Label — bidirectional)
# Simulates differential privacy randomized response.
# Each label is flipped with probability p = 1/(1+exp(ε/2))
# Ref: Google ARA event-level noise mechanism
# -------------------------------------------------------
def noise_dp_flip(y, severity='medium', rng=None):
    epsilons = [6.0, 4.0, 2.0, 1.0]
    eps = epsilons[SEVERITY[severity]]
    p_flip = 1.0 / (1.0 + np.exp(eps / 2.0))
    rng = rng or np.random.RandomState(42)
    y_n = y.copy()
    flip_mask = rng.random(len(y)) < p_flip
    y_n[flip_mask] = 1 - y_n[flip_mask]
    n_flipped = flip_mask.sum()
    print(f"    [DP Flip] ε={eps}, p_flip={p_flip:.3f} | {n_flipped} labels flipped ({n_flipped/len(y):.1%})")
    return y_n


# -------------------------------------------------------
# TYPE 3: SKAN Delay (Label — one-directional, time-dependent)
# Simulates SKAdNetwork postback delay.
# Conversions arriving after observation window are lost.
# Ref: Apple SKAN 4 — postback windows 0-2d, 3-7d, 8-35d
# -------------------------------------------------------
def noise_skan_delay(y, t, severity='medium', rng=None):
    loss_rates = [0.15, 0.35, 0.55, 0.70]
    target_loss = loss_rates[SEVERITY[severity]]
    rng = rng or np.random.RandomState(42)
    y_n = y.copy()
    pos_idx = np.where(y == 1)[0]
    # Simulate conversion delay: exponential distribution (mean=5 days)
    conv_delay = rng.exponential(scale=5.0, size=len(pos_idx))
    # Observation window chosen to achieve target loss rate
    obs_window = np.percentile(conv_delay, (1 - target_loss) * 100)
    delayed_mask = conv_delay > obs_window
    delayed_idx = pos_idx[delayed_mask]
    y_n[delayed_idx] = 0
    actual_loss = len(delayed_idx) / max(len(pos_idx), 1)
    print(f"    [SKAN Delay] obs_window={obs_window:.1f}d | {len(delayed_idx)} positives delayed ({actual_loss:.0%} loss rate)")
    return y_n


# -------------------------------------------------------
# TYPE 4: Aggregation Noise (Label — group averaging)
# Simulates aggregate measurement APIs.
# Individual labels are replaced by group mean.
# Ref: Google ARA aggregate reports
# -------------------------------------------------------
def noise_aggregation(y, X, severity='medium', rng=None):
    group_sizes = [50, 200, 1000, 5000]
    gs = group_sizes[SEVERITY[severity]]
    n = len(y)
    n_groups = max(n // gs, 1)
    rng = rng or np.random.RandomState(42)
    y_n = y.copy().astype(np.float32)
    # Assign groups based on feature similarity (KMeans on Group A+B only)
    km = MiniBatchKMeans(n_clusters=n_groups, random_state=42, batch_size=10000)
    group_ids = km.fit_predict(X[:, GROUP_A_COLS + GROUP_B_COLS])
    for g in range(n_groups):
        mask = group_ids == g
        if mask.sum() > 0:
            y_n[mask] = y[mask].mean()
    print(f"    [Aggregation] {n_groups} groups (size≈{gs}) | labels → group means")
    return y_n


# -------------------------------------------------------
# TYPE 5: Cookie Expiry (Feature — Group C only)
# Simulates third-party cookie deprecation.
# A fraction of users lose a fraction of Group C features.
# Ref: Chrome 3rd-party cookie phase-out (2025)
# -------------------------------------------------------
def noise_cookie_expiry(X, severity='medium', rng=None):
    # (user_frac, feature_frac) — fraction of users affected, fraction of Group C zeroed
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
    print(f"    [Cookie Expiry] {n_affected} users ({user_frac:.0%}) lose {n_feat_zero}/{len(GROUP_C_COLS)} Group C features ({feat_frac:.0%})")
    return X_n


# -------------------------------------------------------
# TYPE 6: IDFA Missing (Feature — Group C only)
# Simulates loss of device advertising ID.
# Group C categorical features are coarsened to fewer buckets.
# Ref: Apple ATT — IDFA unavailable without consent
# -------------------------------------------------------
def noise_idfa_missing(X, severity='medium', rng=None):
    buckets = [1000, 100, 10, 1]
    n_buckets = buckets[SEVERITY[severity]]
    X_n = X.copy()
    for col in GROUP_C_COLS:
        # Original values are in [0, 1] (hashed / HASH_DIM)
        # Coarsen by rounding to fewer buckets
        X_n[:, col] = np.round(X_n[:, col] * n_buckets) / n_buckets
    print(f"    [IDFA Missing] {len(GROUP_C_COLS)} Group C features coarsened to {n_buckets} buckets")
    return X_n


# -------------------------------------------------------
# TYPE 7: k-Anonymity (Feature — Group C only)
# Simulates k-anonymity generalization.
# Rare feature values in Group C are replaced by group median.
# Ref: GDPR k-anonymity requirements
# -------------------------------------------------------
def noise_k_anonymity(X, severity='medium', rng=None):
    k_values = [5, 20, 50, 100]
    k = k_values[SEVERITY[severity]]
    X_n = X.copy()
    n_generalized = 0
    for col in GROUP_C_COLS:
        vals = X_n[:, col]
        # Discretize into 1000 bins for counting
        bins = np.round(vals * 1000).astype(int)
        unique, counts = np.unique(bins, return_counts=True)
        rare_bins = set(unique[counts < k])
        if len(rare_bins) > 0:
            rare_mask = np.array([b in rare_bins for b in bins])
            if rare_mask.sum() > 0:
                X_n[rare_mask, col] = np.median(vals)
                n_generalized += len(rare_bins)
    print(f"    [k-Anonymity] k={k} | {n_generalized} rare feature values generalized across Group C")
    return X_n


# -------------------------------------------------------
# TYPE 8: Topics API (Feature — Group C only)
# Simulates Google Topics API replacing detailed interests
# with coarse topic categories.
# Group C dimensions are compressed via random projection.
# Ref: Google Privacy Sandbox Topics API
# -------------------------------------------------------
def noise_topics_api(X, severity='medium', rng=None):
    retain_fracs = [0.50, 0.25, 0.10, 0.05]
    retain = retain_fracs[SEVERITY[severity]]
    rng = rng or np.random.RandomState(42)
    X_n = X.copy()
    n_c = len(GROUP_C_COLS)
    n_keep = max(int(n_c * retain), 1)
    # Random projection: project 26 Group C dims → n_keep dims, then pad with zeros
    proj_matrix = rng.randn(n_c, n_keep).astype(np.float32) / np.sqrt(n_keep)
    X_c = X[:, GROUP_C_COLS]
    X_proj = X_c @ proj_matrix  # (N, n_keep)
    # Reconstruct: project back and normalize
    X_recon = X_proj @ proj_matrix.T  # (N, n_c)
    # Normalize to [0, 1] range per column
    for i in range(n_c):
        col_min, col_max = X_recon[:, i].min(), X_recon[:, i].max()
        if col_max > col_min:
            X_recon[:, i] = (X_recon[:, i] - col_min) / (col_max - col_min)
        else:
            X_recon[:, i] = 0.0
    X_n[:, GROUP_C_COLS] = X_recon
    print(f"    [Topics API] {n_c}→{n_keep} dims (retain={retain:.0%}) via random projection on Group C")
    return X_n


# -------------------------------------------------------
# Composite Noise Application
# -------------------------------------------------------
def apply_noise_profile(X_train, y_train, t_train, profile_name, severity_overrides=None, rng=None):
    """Apply a composite noise profile.
    severity_overrides: dict mapping noise_type -> severity string
    """
    X_n = X_train.copy()
    y_n = y_train.copy().astype(np.float32)
    rng = rng or np.random.RandomState(42)

    if severity_overrides is None:
        severity_overrides = {}

    for noise_type, sev in severity_overrides.items():
        if noise_type == 'att_optout':
            y_n = noise_att_optout(y_n, sev, rng)
        elif noise_type == 'dp_flip':
            y_n = noise_dp_flip(y_n, sev, rng)
        elif noise_type == 'skan_delay':
            y_n = noise_skan_delay(y_n, t_train, sev, rng)
        elif noise_type == 'aggregation':
            y_n = noise_aggregation(y_n, X_n, sev, rng)
        elif noise_type == 'cookie_expiry':
            X_n = noise_cookie_expiry(X_n, sev, rng)
        elif noise_type == 'idfa_missing':
            X_n = noise_idfa_missing(X_n, sev, rng)
        elif noise_type == 'k_anonymity':
            X_n = noise_k_anonymity(X_n, sev, rng)
        elif noise_type == 'topics_api':
            X_n = noise_topics_api(X_n, sev, rng)

    return X_n, y_n


# -------------------------------------------------------
# Define Composite Profiles
# -------------------------------------------------------
PROFILES = {
    # --- Label-only profiles (main battleground for denoising) ---
    'label_light': {
        'description': 'Light label noise only (ATT 30% + SKAN 15% + DP easy)',
        'noise': {'att_optout': 'easy', 'skan_delay': 'easy', 'dp_flip': 'easy'},
    },
    'label_heavy': {
        'description': 'Heavy label noise only (ATT 75% + SKAN 55% + DP hard)',
        'noise': {'att_optout': 'hard', 'skan_delay': 'hard', 'dp_flip': 'hard'},
    },
    # --- Feature-only profiles (Group C degradation) ---
    'feature_light': {
        'description': 'Light feature noise (Cookie easy + IDFA easy)',
        'noise': {'cookie_expiry': 'easy', 'idfa_missing': 'easy'},
    },
    'feature_heavy': {
        'description': 'Heavy feature noise on Group C (Cookie hard + IDFA hard + Topics hard)',
        'noise': {'cookie_expiry': 'hard', 'idfa_missing': 'hard', 'topics_api': 'hard'},
    },
    # --- Realistic composite profiles ---
    'ios_user': {
        'description': 'iPhone user: ATT 75% + SKAN hard + IDFA hard',
        'noise': {'att_optout': 'hard', 'skan_delay': 'hard', 'idfa_missing': 'hard'},
    },
    'chrome_2025': {
        'description': 'Chrome 2025: Cookie hard + Topics hard + DP medium (Group C only)',
        'noise': {'cookie_expiry': 'hard', 'topics_api': 'hard', 'dp_flip': 'medium'},
    },
    'gdpr_strict': {
        'description': 'GDPR strict: k-anon hard + Aggregation medium + DP hard',
        'noise': {'k_anonymity': 'hard', 'aggregation': 'medium', 'dp_flip': 'hard'},
    },
    'worst_case': {
        'description': 'All 8 noise types at Hard level',
        'noise': {
            'att_optout': 'hard', 'dp_flip': 'hard', 'skan_delay': 'hard',
            'aggregation': 'hard', 'cookie_expiry': 'hard', 'idfa_missing': 'hard',
            'k_anonymity': 'hard', 'topics_api': 'hard',
        },
    },
}

print(f"\nDefined {len(PROFILES)} composite profiles:")
for name, p in PROFILES.items():
    print(f"  {name}: {p['description']}")


# ============================================================
# Cell 5: Model Definitions
# ============================================================

# --- Base MLP ---
class BaseMLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        layers = []
        in_dim = cfg.input_dim
        for h in cfg.hidden_dims:
            layers += [nn.Linear(in_dim, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(cfg.dropout)]
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)
    def forward(self, x):
        return self.net(x).squeeze(-1)

# --- VanillaCE ---
class VanillaCE(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.mlp = BaseMLP(cfg)
    def forward(self, x, y, t, epoch, cfg):
        logits = self.mlp(x)
        loss = F.binary_cross_entropy_with_logits(logits, y)
        return loss, torch.sigmoid(logits).detach()

# --- LabelSmoothing ---
class LabelSmoothing(nn.Module):
    def __init__(self, cfg, alpha=0.1):
        super().__init__()
        self.mlp = BaseMLP(cfg)
        self.alpha = alpha
    def forward(self, x, y, t, epoch, cfg):
        logits = self.mlp(x)
        y_smooth = y * (1 - self.alpha) + 0.5 * self.alpha
        loss = F.binary_cross_entropy_with_logits(logits, y_smooth)
        return loss, torch.sigmoid(logits).detach()

# --- CoTeaching ---
class CoTeaching(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.mlp1 = BaseMLP(cfg)
        self.mlp2 = BaseMLP(cfg)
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

# --- DivideMix ---
class DivideMix(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.mlp = BaseMLP(cfg)
        self.loss_history = None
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

# --- ConfidentLearning ---
class ConfidentLearning(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.mlp = BaseMLP(cfg)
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

# --- ConvClean (v6 — time-aware Dup Estimator) ---
class DelayEstimator(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.hidden_dims[-1] + 1, 64), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, 1), nn.Sigmoid()
        )
    def forward(self, h, t):
        return self.net(torch.cat([h, t.unsqueeze(-1)], dim=-1)).squeeze(-1)

class DuplicationEstimatorV6(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.emb_dim = cfg.emb_dim
        self.proj = nn.Sequential(
            nn.Linear(cfg.hidden_dims[-1], cfg.emb_dim),
            nn.ReLU(),
            nn.Linear(cfg.emb_dim, cfg.emb_dim)
        )
        self.time_proj = nn.Linear(1, cfg.emb_dim)
        self.score_net = nn.Sequential(
            nn.Linear(3, 16), nn.ReLU(), nn.Linear(16, 1), nn.Sigmoid()
        )
        self.register_buffer('memory_feats', torch.zeros(cfg.memory_size, cfg.emb_dim))
        self.register_buffer('memory_times', torch.zeros(cfg.memory_size))
        self.register_buffer('mem_ptr', torch.zeros(1, dtype=torch.long))
        self.register_buffer('mem_count', torch.zeros(1, dtype=torch.long))
    def forward(self, h, t):
        z = F.normalize(self.proj(h), dim=-1)
        t_emb = self.time_proj(t.unsqueeze(-1))
        current_count = self.mem_count.item()
        if current_count < 10:
            dup_score = torch.zeros(len(h), device=h.device)
        else:
            valid = min(current_count, self.memory_feats.size(0))
            mem_z = self.memory_feats[:valid]
            mem_t = self.memory_times[:valid]
            sim = torch.mm(z, mem_z.t())
            top_sim, top_idx = sim.topk(min(5, valid), dim=1)
            avg_sim = top_sim.mean(dim=1)
            max_sim = top_sim[:, 0]
            top_times = mem_t[top_idx]
            time_diff = (t.unsqueeze(1) - top_times).abs().mean(dim=1)
            time_proximity = torch.exp(-time_diff)
            feat_in = torch.stack([avg_sim, max_sim, time_proximity], dim=1)
            dup_score = self.score_net(feat_in).squeeze(-1)
        if self.training:
            bs = len(z)
            ptr = self.mem_ptr.item()
            mem_size = self.memory_feats.size(0)
            end = min(ptr + bs, mem_size)
            n_store = end - ptr
            self.memory_feats[ptr:end] = z[:n_store].detach()
            self.memory_times[ptr:end] = t[:n_store].detach()
            self.mem_ptr[0] = end % mem_size
            self.mem_count[0] = min(self.mem_count.item() + n_store, mem_size)
        return dup_score

class AttributionEstimator(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.hidden_dims[-1], 64), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, 1), nn.Sigmoid()
        )
        self.register_buffer('pos_center', torch.zeros(cfg.hidden_dims[-1]))
        self.register_buffer('neg_center', torch.zeros(cfg.hidden_dims[-1]))
        self.register_buffer('center_count', torch.zeros(2))
    def forward(self, h, y):
        if self.training:
            with torch.no_grad():
                pos_mask = y > 0.5
                neg_mask = y <= 0.5
                if pos_mask.sum() > 0:
                    mom = 0.99
                    self.pos_center = mom * self.pos_center + (1-mom) * h[pos_mask].mean(0)
                    self.center_count[0] += pos_mask.sum()
                if neg_mask.sum() > 0:
                    self.neg_center = mom * self.neg_center + (1-mom) * h[neg_mask].mean(0)
                    self.center_count[1] += neg_mask.sum()
        dist_to_pos = torch.norm(h - self.pos_center.unsqueeze(0), dim=1)
        dist_to_neg = torch.norm(h - self.neg_center.unsqueeze(0), dim=1)
        relative_dist = dist_to_pos / (dist_to_neg + 1e-8)
        misattrib_signal = torch.where(
            y > 0.5,
            relative_dist,
            torch.zeros_like(relative_dist)
        )
        return self.net(h).squeeze(-1) * 0.5 + misattrib_signal * 0.5

class ConvClean(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        layers = []
        in_dim = cfg.input_dim
        for h in cfg.hidden_dims:
            layers += [nn.Linear(in_dim, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(cfg.dropout)]
            in_dim = h
        self.backbone = nn.Sequential(*layers)
        self.head = nn.Linear(cfg.hidden_dims[-1], 1)
        self.delay_est = DelayEstimator(cfg)
        self.dup_est = DuplicationEstimatorV6(cfg)
        self.attrib_est = AttributionEstimator(cfg)
        self.agg_weights = nn.Parameter(torch.ones(3))
        self.ema_model = None
        self.ema_decay = cfg.ema_decay

    def _init_ema(self):
        self.ema_model = copy.deepcopy(self)
        self.ema_model.ema_model = None
        for p in self.ema_model.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def _update_ema(self):
        if self.ema_model is None: return
        for p_ema, p_model in zip(self.ema_model.parameters(), self.parameters()):
            p_ema.data.mul_(self.ema_decay).add_(p_model.data, alpha=1-self.ema_decay)

    def forward(self, x, y, t, epoch, cfg):
        if self.ema_model is None and self.training:
            self._init_ema()
        h = self.backbone(x)
        logits = self.head(h).squeeze(-1)
        base_loss = F.binary_cross_entropy_with_logits(logits, y, reduction='none')
        if epoch < cfg.warmup_epochs:
            loss = base_loss.mean()
            if self.training:
                self._update_ema()
            return loss, torch.sigmoid(logits).detach()
        delay_score = self.delay_est(h, t)
        dup_score = self.dup_est(h, t)
        attrib_score = self.attrib_est(h, y)
        w = F.softmax(self.agg_weights, dim=0)
        noise_score = w[0]*delay_score + w[1]*dup_score + w[2]*attrib_score
        conf = 1.0 - noise_score.clamp(0, 1)
        # Ramp-up: gradually increase confidence influence
        ramp = min(1.0, (epoch - cfg.warmup_epochs) / cfg.rampup_epochs)
        ramp = ramp * ramp * (3 - 2 * ramp)  # smoothstep
        effective_conf = (1 - ramp) + ramp * conf
        weighted_loss = (effective_conf * base_loss).mean()
        # Auxiliary losses
        aux_loss = 0.0
        # EMA teacher signal for delay estimation
        if self.ema_model is not None:
            with torch.no_grad():
                ema_h = self.ema_model.backbone(x)
                ema_logits = self.ema_model.head(ema_h).squeeze(-1)
                ema_prob = torch.sigmoid(ema_logits)
            teacher_disagree = ((ema_prob > 0.5).float() != y).float()
            aux_loss += F.binary_cross_entropy(delay_score.clamp(1e-7, 1-1e-7), teacher_disagree) * 0.3
        # Confidence regularization
        aux_loss += F.relu(0.3 - conf.mean()) * 0.5
        loss = weighted_loss + aux_loss
        if self.training:
            self._update_ema()
        return loss, torch.sigmoid(logits).detach()

print("Models defined: VanillaCE, LabelSmoothing, CoTeaching, DivideMix, ConfidentLearning, ConvClean")


# ============================================================
# Cell 6: Training & Evaluation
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
    # ECE
    n_bins = 20
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (preds >= bin_boundaries[i]) & (preds < bin_boundaries[i+1])
        if mask.sum() > 0:
            avg_conf = preds[mask].mean()
            avg_acc = labels[mask].mean()
            ece += mask.sum() / len(labels) * abs(avg_conf - avg_acc)
    # F1@1000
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

    # ConfidentLearning: pre-identify noisy samples at epoch 5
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
            # Update EMA teacher after optimizer step (ConvClean only)
            if hasattr(model, 'update_teacher'):
                model.update_teacher()
            total_loss += loss.item()
        scheduler.step()
        avg_loss = total_loss / len(train_dl)

        # ConfidentLearning: identify clean samples at epoch 5
        if isinstance(model, ConfidentLearning) and epoch == 5:
            model.eval()
            all_preds = []
            with torch.no_grad():
                temp_dl = DataLoader(train_ds, batch_size=cfg.batch_size*2, shuffle=False)
                for xb, yb, tb in temp_dl:
                    xb = xb.to(cfg.device)
                    yb_d = yb.to(cfg.device)
                    tb_d = tb.to(cfg.device)
                    logits = model.mlp(xb).squeeze(-1)
                    all_preds.append(torch.sigmoid(logits).cpu())
            preds_all = torch.cat(all_preds)
            y_tensor = torch.FloatTensor(y_train)
            agree = ((preds_all > 0.5).float() == y_tensor).float()
            model.clean_mask = agree > 0.5
            n_clean = model.clean_mask.sum().item()
            print(f"    [{model_name}] ConfidentLearning: {n_clean}/{len(y_train)} samples marked clean ({n_clean/len(y_train):.1%})")

        # Evaluate on validation set
        val_metrics = evaluate(model, X_val, y_val, cfg)
        elapsed = time.time() - start_time

        if epoch == 1 or epoch % 5 == 0 or epoch == cfg.epochs:
            print(f"    [{model_name}] Ep {epoch:3d} | loss={avg_loss:.4f} | AUC={val_metrics['AUC']:.4f} | {elapsed:.0f}s")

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
# Cell 7: Run All Experiments
# ============================================================

MODEL_FACTORIES = {
    'VanillaCE':         lambda cfg: VanillaCE(cfg),
    'LabelSmoothing':    lambda cfg: LabelSmoothing(cfg),
    'CoTeaching':        lambda cfg: CoTeaching(cfg),
    'DivideMix':         lambda cfg: DivideMix(cfg),
    'ConfidentLearning': lambda cfg: ConfidentLearning(cfg),
    'ConvClean':         lambda cfg: ConvClean(cfg),
}

all_results = {}

print("=" * 70)
print("  PrivNoise-Bench v2: Privacy-Induced Noise Benchmark")
print("  Feature noise ONLY affects Group C (cross-site tracking features)")
print("  8 noise types × 8 profiles × 6 models")
print("=" * 70)

for profile_name, profile_cfg in PROFILES.items():
    print(f"\n{'=' * 70}")
    print(f"  Profile: {profile_name}")
    print(f"{'=' * 70}")
    print(f"  [{profile_name}] {profile_cfg['description']}")

    # Apply noise
    set_seed(SEED)
    rng = np.random.RandomState(SEED)
    X_noisy, y_noisy = apply_noise_profile(
        splits['X_train'], splits['y_train'], splits['t_train'],
        profile_name, profile_cfg['noise'], rng
    )

    # Stats
    pos_rate_clean = splits['y_train'].mean()
    pos_rate_noisy = (y_noisy > 0.5).mean() if y_noisy.dtype == np.float32 else y_noisy.mean()
    print(f"  Clean pos_rate={pos_rate_clean:.3f} → Noisy pos_rate={pos_rate_noisy:.3f}")

    profile_results = {}

    for model_name, factory in MODEL_FACTORIES.items():
        print(f"\n  --- {model_name} ---")
        set_seed(SEED)
        model = factory(config)
        model = train_model(
            model, X_noisy, y_noisy, splits['t_train'],
            splits['X_val'], splits['y_val'], config, model_name
        )
        # Test on CLEAN test set
        test_metrics = evaluate(model, splits['X_test'], splits['y_test'], config)
        print(f"    [{model_name}] TEST  AUC={test_metrics['AUC']:.4f} LL={test_metrics['LogLoss']:.4f} ECE={test_metrics['ECE']:.4f} F1={test_metrics['F1@1000']:.4f}")
        profile_results[model_name] = test_metrics

    all_results[profile_name] = profile_results

    # Print profile summary
    print(f"\n  --- {profile_name} Summary ---")
    df = pd.DataFrame(profile_results).T
    df.columns = ['AUC', 'LogLoss', 'ECE', 'F1@1000']
    print(df.to_string())


# ============================================================
# Cell 8: Cross-Profile Summary Table
# ============================================================

print("\n" + "=" * 70)
print("  CROSS-PROFILE SUMMARY")
print("=" * 70)

# AUC table
print("\n--- AUC (higher is better) ---")
auc_data = {}
for profile_name in PROFILES:
    auc_data[profile_name] = {m: all_results[profile_name][m]['AUC'] for m in MODEL_FACTORIES}
auc_df = pd.DataFrame(auc_data).T
print(auc_df.to_string(float_format='%.4f'))

# Best method per profile
print("\n--- Best Method per Profile ---")
for profile_name in PROFILES:
    aucs = {m: all_results[profile_name][m]['AUC'] for m in MODEL_FACTORIES}
    best = max(aucs, key=aucs.get)
    vanilla_auc = aucs['VanillaCE']
    convclean_auc = aucs['ConvClean']
    delta = (convclean_auc - vanilla_auc) * 10000
    print(f"  {profile_name:20s} | Best: {best:20s} ({aucs[best]:.4f}) | ConvClean vs Vanilla: {delta:+.0f} bps")

# LogLoss table
print("\n--- LogLoss (lower is better) ---")
ll_data = {}
for profile_name in PROFILES:
    ll_data[profile_name] = {m: all_results[profile_name][m]['LogLoss'] for m in MODEL_FACTORIES}
ll_df = pd.DataFrame(ll_data).T
print(ll_df.to_string(float_format='%.4f'))

# ECE table
print("\n--- ECE (lower is better) ---")
ece_data = {}
for profile_name in PROFILES:
    ece_data[profile_name] = {m: all_results[profile_name][m]['ECE'] for m in MODEL_FACTORIES}
ece_df = pd.DataFrame(ece_data).T
print(ece_df.to_string(float_format='%.4f'))


# ============================================================
# Cell 9: Key Findings
# ============================================================

print("\n" + "=" * 70)
print("  KEY FINDINGS")
print("=" * 70)

# 1. Label noise vs feature noise
label_profiles = ['label_light', 'label_heavy']
feature_profiles = ['feature_light', 'feature_heavy']

print("\n1. Label Noise vs Feature Noise Impact:")
for ptype, profiles in [('Label Noise', label_profiles), ('Feature Noise', feature_profiles)]:
    print(f"\n  {ptype}:")
    for p in profiles:
        if p in all_results:
            vanilla = all_results[p]['VanillaCE']['AUC']
            convclean = all_results[p]['ConvClean']['AUC']
            best_name = max(all_results[p], key=lambda m: all_results[p][m]['AUC'])
            best_auc = all_results[p][best_name]['AUC']
            print(f"    {p:20s} | Vanilla={vanilla:.4f} | ConvClean={convclean:.4f} ({(convclean-vanilla)*10000:+.0f} bps) | Best={best_name} ({best_auc:.4f})")

# 2. Realistic profiles
print("\n2. Realistic Composite Profiles:")
realistic = ['ios_user', 'chrome_2025', 'gdpr_strict', 'worst_case']
for p in realistic:
    if p in all_results:
        vanilla = all_results[p]['VanillaCE']['AUC']
        convclean = all_results[p]['ConvClean']['AUC']
        best_name = max(all_results[p], key=lambda m: all_results[p][m]['AUC'])
        best_auc = all_results[p][best_name]['AUC']
        print(f"    {p:20s} | Vanilla={vanilla:.4f} | ConvClean={convclean:.4f} ({(convclean-vanilla)*10000:+.0f} bps) | Best={best_name} ({best_auc:.4f})")

# 3. Method robustness: which method never crashes?
print("\n3. Method Robustness (avg rank across all profiles):")
method_ranks = {m: [] for m in MODEL_FACTORIES}
for p in all_results:
    aucs = [(m, all_results[p][m]['AUC']) for m in MODEL_FACTORIES]
    aucs.sort(key=lambda x: x[1], reverse=True)
    for rank, (m, _) in enumerate(aucs, 1):
        method_ranks[m].append(rank)
for m in MODEL_FACTORIES:
    avg_rank = np.mean(method_ranks[m])
    min_rank = min(method_ranks[m])
    max_rank = max(method_ranks[m])
    print(f"    {m:20s} | Avg Rank={avg_rank:.1f} | Best={min_rank} | Worst={max_rank}")

print("\n" + "=" * 70)
print("  BENCHMARK COMPLETE")
print("=" * 70)
