"""
SSVEP Classification Pipeline v2 — Accuracy-Optimized
======================================================
Key changes from v1:
  - Wider bandpass (6–40 Hz) to capture any residual harmonics + richer spectral info
  - Data augmentation: Gaussian noise, amplitude scaling, time shift
  - Label smoothing (0.1) to reduce overconfident predictions & overfitting
  - Channel attention module in CNN
  - Larger window (404 samples = 2s) for better frequency resolution
  - CCA uses n_harmonics=1 (correct for sinusoidal stimulation)
  - PSDA (Power Spectral Density Analysis) added as 2nd baseline
  - Cosine annealing scheduler (smoother than OneCycleLR)

Usage:
  python ssvep_v2.py --data ./data219 --folds 5 --epochs 50
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    confusion_matrix, classification_report, accuracy_score
)
from sklearn.manifold import TSNE
from sklearn.cross_decomposition import CCA as skCCA
import pandas as pd
import numpy as np
import os, math, argparse, warnings
from tqdm import tqdm
import matplotlib.pyplot as plt
import matplotlib
from scipy.signal import butter, filtfilt, welch

warnings.filterwarnings("ignore")
try:
    from sklearn.metrics import silhouette_score
except ImportError:
    silhouette_score = None


# ==========================================================================
# 0. Plot Style
# ==========================================================================
def setup_plot_style():
    matplotlib.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 10, "axes.titlesize": 12, "axes.labelsize": 11,
        "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 9,
        "lines.linewidth": 1.5, "lines.markersize": 4,
        "axes.linewidth": 0.8, "axes.grid": False,
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.direction": "in", "ytick.direction": "in",
        "figure.dpi": 300, "savefig.dpi": 300,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.05,
    })

setup_plot_style()

COLORS = {
    "train": "#0072B2", "val": "#D55E00",
    "cls": ["#0072B2", "#D55E00", "#009E73", "#CC79A7",
            "#E69F00", "#56B4E9", "#F0E442", "#999999"],
}


# ==========================================================================
# 1. File-Level Dataset
# ==========================================================================
class EEGFileDataset:
    def __init__(self, root_folder, sampling_rate=202,
                 lowcut=6.0, highcut=40.0, filter_order=4):
        self.sampling_rate = sampling_rate
        self.lowcut = lowcut
        self.highcut = highcut
        self.filter_order = filter_order

        self.classes = sorted(
            [d for d in os.listdir(root_folder)
             if os.path.isdir(os.path.join(root_folder, d))],
            key=lambda x: float(x)
        )
        self.label_encoder = LabelEncoder().fit(self.classes)
        self.num_classes = len(self.classes)
        print(f"[Dataset] Classes: {self.classes}")
        print(f"[Dataset] Bandpass: {lowcut}–{highcut} Hz")

        self.files = []
        for label_str in self.classes:
            folder = os.path.join(root_folder, label_str)
            label_int = self.label_encoder.transform([label_str])[0]
            for fname in sorted(os.listdir(folder)):
                if not fname.endswith(".csv"):
                    continue
                fpath = os.path.join(folder, fname)
                try:
                    raw = pd.read_csv(fpath, skiprows=1,
                                      usecols=[1, 2, 3, 4, 5, 6, 7]).values
                    filtered = self._preprocess(raw)
                    self.files.append((filtered, label_int, fname))
                except Exception as e:
                    print(f"  [skip] {fname}: {e}")

        self.file_labels = np.array([f[1] for f in self.files])
        print(f"[Dataset] Total files: {len(self.files)}")
        for c in range(self.num_classes):
            print(f"  Class {self.classes[c]}: {np.sum(self.file_labels == c)} files")

    def _preprocess(self, raw):
        nyq = 0.5 * self.sampling_rate
        b, a = butter(self.filter_order,
                      [self.lowcut / nyq, self.highcut / nyq], btype="band")
        filtered = np.apply_along_axis(lambda x: filtfilt(b, a, x), 0, raw)
        mu = filtered.mean(axis=0, keepdims=True)
        sigma = filtered.std(axis=0, keepdims=True)
        sigma[sigma == 0] = 1.0
        return (filtered - mu) / sigma

    @staticmethod
    def window_files(file_list, window_size=404, stride=50):
        X, y = [], []
        for arr, label, _ in file_list:
            T = arr.shape[0]
            if T < window_size:
                padded = np.pad(arr, ((0, window_size - T), (0, 0)))
                X.append(padded)
                y.append(label)
            else:
                start = 0
                while start + window_size <= T:
                    X.append(arr[start:start + window_size])
                    y.append(label)
                    start += stride
        return np.array(X, dtype=np.float32), np.array(y, dtype=np.int64)


# ==========================================================================
# 2. Data Augmentation (applied during training only)
# ==========================================================================
class AugmentedDataset(torch.utils.data.Dataset):
    """Wraps a TensorDataset with online augmentation for training."""

    def __init__(self, X, y, augment=True,
                 noise_std=0.1, scale_range=(0.8, 1.2), shift_max=20):
        self.X = torch.from_numpy(X)
        self.y = torch.from_numpy(y)
        self.augment = augment
        self.noise_std = noise_std
        self.scale_range = scale_range
        self.shift_max = shift_max

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = self.X[idx].clone()  # (T, C)
        y = self.y[idx]

        if self.augment:
            # 1. Gaussian noise
            x = x + torch.randn_like(x) * self.noise_std

            # 2. Random amplitude scaling (per channel)
            lo, hi = self.scale_range
            scale = torch.empty(1, x.shape[1]).uniform_(lo, hi)
            x = x * scale

            # 3. Random circular time shift
            shift = torch.randint(-self.shift_max, self.shift_max + 1, (1,)).item()
            if shift != 0:
                x = torch.roll(x, shifts=shift, dims=0)

        return x, y


# ==========================================================================
# 3. Model — EEGBiFormer v2 with Channel Attention
# ==========================================================================
class ChannelAttention(nn.Module):
    """Squeeze-and-excitation style channel attention."""
    def __init__(self, channels, reduction=4):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction),
            nn.ReLU(),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        # x: (B, C, T)
        w = x.mean(dim=-1)          # (B, C) — global avg pool over time
        w = self.fc(w).unsqueeze(-1) # (B, C, 1)
        return x * w


class SinusoidalPE(nn.Module):
    def __init__(self, d_model, max_len=1024):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32)
                        * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]


class EEGBiFormer(nn.Module):
    def __init__(self, num_classes, in_channels=7, dim=128,
                 n_heads=8, n_layers=4, ff_mult=4, dropout=0.15):
        super().__init__()
        self.input_norm = nn.BatchNorm1d(in_channels)

        # CNN with channel attention after each block
        self.cnn = nn.Sequential(
            nn.Conv1d(in_channels, 64, 5, padding=2),
            nn.ReLU(), nn.BatchNorm1d(64),
            ChannelAttention(64),
            nn.Conv1d(64, 128, 5, padding=2),
            nn.ReLU(), nn.BatchNorm1d(128),
            ChannelAttention(128),
            nn.Conv1d(128, dim, 5, padding=2),
            nn.ReLU(), nn.BatchNorm1d(dim),
            ChannelAttention(dim),
        )

        self.pe = SinusoidalPE(dim, max_len=1024)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=n_heads,
            dim_feedforward=dim * ff_mult,
            dropout=dropout, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=n_layers)

        self.head = nn.Sequential(
            nn.Linear(dim, dim), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(dim, num_classes),
        )

    def forward(self, x, return_features=False):
        x = x.transpose(1, 2)          # (B, C, T)
        x = self.input_norm(x)
        x = self.cnn(x)
        x = x.transpose(1, 2)          # (B, T, dim)
        x = self.pe(x)
        x = self.transformer(x)
        feat = x.mean(dim=1)
        logits = self.head(feat)
        if return_features:
            return logits, feat
        return logits


# ==========================================================================
# 4. CCA Baseline (n_harmonics=1 for sinusoidal stimulation)
# ==========================================================================
def cca_classify(X_windows, y_true, freqs, fs, n_harmonics=1):
    """CCA with n_harmonics=1 (only fundamental — correct for sinusoidal stim)."""
    T = X_windows.shape[1]
    t = np.arange(T) / fs
    refs = {}
    for f in freqs:
        Y = []
        for h in range(1, n_harmonics + 1):
            Y.append(np.sin(2 * np.pi * h * f * t))
            Y.append(np.cos(2 * np.pi * h * f * t))
        refs[f] = np.array(Y).T

    y_pred = []
    for i in range(len(X_windows)):
        x = X_windows[i]
        best_corr, best_class = -1, 0
        for cls_idx, f in enumerate(freqs):
            try:
                cca = skCCA(n_components=1)
                cca.fit(x, refs[f])
                x_c, y_c = cca.transform(x, refs[f])
                corr = np.abs(np.corrcoef(x_c[:, 0], y_c[:, 0])[0, 1])
            except Exception:
                corr = 0.0
            if corr > best_corr:
                best_corr = corr
                best_class = cls_idx
        y_pred.append(best_class)
    return np.array(y_pred)


# ==========================================================================
# 5. PSDA Baseline
# ==========================================================================
def psda_classify(X_windows, y_true, freqs, fs):
    """Power Spectral Density Analysis — picks frequency with highest PSD peak."""
    y_pred = []
    for i in range(len(X_windows)):
        x = X_windows[i]  # (T, C)
        # Average PSD across channels
        total_psd = np.zeros(len(freqs))
        for ch in range(x.shape[1]):
            f_axis, pxx = welch(x[:, ch], fs=fs, nperseg=min(x.shape[0], 256))
            for fi, freq in enumerate(freqs):
                # Find nearest frequency bin
                idx = np.argmin(np.abs(f_axis - freq))
                # Sum PSD in ±0.5 Hz window
                mask = (f_axis >= freq - 0.5) & (f_axis <= freq + 0.5)
                total_psd[fi] += np.sum(pxx[mask])
        y_pred.append(np.argmax(total_psd))
    return np.array(y_pred)


# ==========================================================================
# 6. Training
# ==========================================================================
def train_one_fold(model, train_loader, val_loader,
                   epochs=50, patience=20, device="cuda", fold_idx=0,
                   label_smoothing=0.1):
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.02)

    # Cosine annealing — smoother than OneCycleLR
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2, eta_min=1e-5
    )

    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None
    best_val_acc = 0.0
    patience_ctr = 0
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    for epoch in range(epochs):
        model.train()
        rl, ra, nb = 0., 0., 0
        for xb, yb in tqdm(train_loader,
                           desc=f"  F{fold_idx+1} E{epoch+1}/{epochs}",
                           leave=False):
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()

            if scaler:
                with torch.amp.autocast("cuda"):
                    logits = model(xb)
                    loss = criterion(logits, yb)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            scheduler.step(epoch + nb / len(train_loader))
            rl += loss.item(); ra += (logits.argmax(1) == yb).float().mean().item()
            nb += 1

        tl, ta = rl / nb, ra / nb

        model.eval()
        rl, ra, nb = 0., 0., 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                if scaler:
                    with torch.amp.autocast("cuda"):
                        logits = model(xb); loss = criterion(logits, yb)
                else:
                    logits = model(xb); loss = criterion(logits, yb)
                rl += loss.item(); ra += (logits.argmax(1) == yb).float().mean().item()
                nb += 1

        vl, va = rl / nb, ra / nb
        history["train_loss"].append(tl); history["val_loss"].append(vl)
        history["train_acc"].append(ta); history["val_acc"].append(va)

        if va > best_val_acc:
            best_val_acc = va
            torch.save(model.state_dict(), f"best_fold{fold_idx}.pth")
            patience_ctr = 0
        else:
            patience_ctr += 1
            if patience_ctr >= patience:
                print(f"    Early stop @ epoch {epoch+1}")
                break

    model.load_state_dict(torch.load(f"best_fold{fold_idx}.pth", weights_only=True))
    return best_val_acc, history


# ==========================================================================
# 7. Collect Predictions
# ==========================================================================
@torch.no_grad()
def collect_predictions(model, loader, device):
    model.eval()
    all_logits, all_labels, all_feats = [], [], []
    for xb, yb in loader:
        xb = xb.to(device)
        logits, feats = model(xb, return_features=True)
        all_logits.append(logits.cpu()); all_labels.append(yb)
        all_feats.append(feats.cpu())
    return (torch.cat(all_logits).numpy(),
            torch.cat(all_labels).numpy(),
            torch.cat(all_feats).numpy())


# ==========================================================================
# 8. Figures
# ==========================================================================
def plot_training_curves(history):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 2.8))
    ep = range(1, len(history["train_loss"]) + 1)
    ax1.plot(ep, history["train_loss"], color=COLORS["train"], label="Training")
    ax1.plot(ep, history["val_loss"], color=COLORS["val"], label="Validation")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Cross-Entropy Loss")
    ax1.legend(frameon=False); ax1.set_title("(a)", loc="left", fontweight="bold")

    ax2.plot(ep, [a*100 for a in history["train_acc"]], color=COLORS["train"], label="Training")
    ax2.plot(ep, [a*100 for a in history["val_acc"]], color=COLORS["val"], label="Validation")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy (%)")
    ax2.legend(frameon=False); ax2.set_title("(b)", loc="left", fontweight="bold")
    fig.tight_layout(w_pad=3); plt.show()


def plot_confusion_matrix(y_true, y_pred, class_names, title_suffix=""):
    cm = confusion_matrix(y_true, y_pred, normalize="true") * 100
    n = len(class_names)
    hz = [f"{c} Hz" for c in class_names]
    fig, ax = plt.subplots(figsize=(max(3.5, n * 0.55), max(3.2, n * 0.50)))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues", vmin=0, vmax=100)
    for i in range(n):
        for j in range(n):
            v = cm[i, j]
            ax.text(j, i, f"{v:.1f}", ha="center", va="center",
                    fontsize=max(6, 10 - n // 3),
                    fontweight="bold", color="white" if v > 60 else "black")
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(hz, rotation=45, ha="right")
    ax.set_yticklabels(hz)
    ax.set_xlabel("Predicted Class"); ax.set_ylabel("True Class")
    if title_suffix:
        ax.set_title(title_suffix, fontsize=10)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Classification Rate (%)", fontsize=9)
    fig.tight_layout(); plt.show()


def plot_tsne(features, labels, class_names):
    hz = [f"{c} Hz" for c in class_names]
    if len(features) > 2000:
        rng = np.random.RandomState(42)
        idx = rng.choice(len(features), 2000, replace=False)
        features, labels = features[idx], labels[idx]
    tsne = TSNE(n_components=2, perplexity=30, init="pca",
                random_state=42, learning_rate="auto")
    emb = tsne.fit_transform(features)
    sil = None
    if silhouette_score and len(np.unique(labels)) > 1:
        sil = silhouette_score(emb, labels)
        print(f"[t-SNE] Silhouette = {sil:.3f}")
    fig, ax = plt.subplots(figsize=(4.5, 4.0))
    for ci in range(len(class_names)):
        mask = labels == ci
        ax.scatter(emb[mask, 0], emb[mask, 1],
                   c=COLORS["cls"][ci % len(COLORS["cls"])],
                   s=12, alpha=0.6, edgecolors="none", label=hz[ci])
    ax.legend(frameon=True, framealpha=0.9, edgecolor="0.8",
              fontsize=7, markerscale=1.5, ncol=2)
    ax.set_xlabel("t-SNE Dim 1"); ax.set_ylabel("t-SNE Dim 2")
    if sil: ax.set_title(f"Silhouette = {sil:.3f}", fontsize=10)
    ax.set_xticklabels([]); ax.set_yticklabels([])
    fig.tight_layout(); plt.show()


def plot_method_comparison(dl_acc, cca_acc, psda_acc, class_names):
    hz = [f"{c} Hz" for c in class_names]
    n = len(class_names)
    x = np.arange(n)
    w = 0.25
    fig, ax = plt.subplots(figsize=(max(5, n * 0.8), 3.2))
    b1 = ax.bar(x - w, [a*100 for a in dl_acc], w, color=COLORS["train"], label="EEGBiFormer")
    b2 = ax.bar(x,     [a*100 for a in cca_acc], w, color=COLORS["val"], label="CCA")
    b3 = ax.bar(x + w, [a*100 for a in psda_acc], w, color="#009E73", label="PSDA")
    for bars in [b1, b2, b3]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., h + 1,
                    f"{h:.0f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels(hz, rotation=45, ha="right")
    ax.set_ylabel("Accuracy (%)"); ax.set_ylim(0, 110)
    ax.legend(frameon=False, fontsize=8)
    # Chance level line
    chance = 100.0 / n
    ax.axhline(y=chance, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
    ax.text(n - 0.5, chance + 2, f"Chance ({chance:.1f}%)", fontsize=7, color="gray")
    fig.tight_layout(); plt.show()


# ==========================================================================
# 9. Main
# ==========================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="/Users/jerry.z/Desktop/Sciencefair26/DeepLearning/data219")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--window", type=int, default=404)  # 2s at 202Hz
    parser.add_argument("--stride", type=int, default=50)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--lowcut", type=float, default=6.0)
    parser.add_argument("--highcut", type=float, default=40.0)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] {device}")

    ds = EEGFileDataset(args.data, lowcut=args.lowcut, highcut=args.highcut)
    class_names = ds.classes
    num_classes = ds.num_classes
    freqs = [float(c) for c in class_names]

    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=42)
    file_indices = np.arange(len(ds.files))

    fold_dl, fold_cca, fold_psda = [], [], []
    all_dl_p, all_dl_l = [], []
    all_cca_p, all_cca_l = [], []
    all_psda_p, all_psda_l = [], []
    last_feats, last_labels, last_hist = None, None, None

    for fold, (tr_idx, va_idx) in enumerate(skf.split(file_indices, ds.file_labels)):
        print(f"\n{'='*60}")
        print(f"  FOLD {fold+1}/{args.folds}  |  Train: {len(tr_idx)} files  Val: {len(va_idx)} files")
        print(f"{'='*60}")

        X_tr, y_tr = EEGFileDataset.window_files(
            [ds.files[i] for i in tr_idx], args.window, args.stride)
        X_va, y_va = EEGFileDataset.window_files(
            [ds.files[i] for i in va_idx], args.window, args.stride)
        print(f"  Windows — Train: {len(X_tr)}  Val: {len(X_va)}")

        # Augmented training set, plain val
        train_ds = AugmentedDataset(X_tr, y_tr, augment=True)
        val_ds = TensorDataset(torch.from_numpy(X_va), torch.from_numpy(y_va))
        train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                                  shuffle=True, num_workers=0)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size,
                                shuffle=False, num_workers=0)

        # --- DL ---
        model = EEGBiFormer(num_classes=num_classes).to(device)
        if fold == 0:
            npar = sum(p.numel() for p in model.parameters())
            print(f"  [Model] Parameters: {npar:,}")

        best_acc, hist = train_one_fold(
            model, train_loader, val_loader,
            epochs=args.epochs, patience=args.patience,
            device=device, fold_idx=fold
        )
        fold_dl.append(best_acc)
        print(f"  [DL]   Fold acc = {best_acc*100:.2f}%")

        logits, labels, feats = collect_predictions(model, val_loader, device)
        preds = logits.argmax(1)
        all_dl_p.extend(preds); all_dl_l.extend(labels)
        last_feats, last_labels, last_hist = feats, labels, hist

        # --- CCA (1 harmonic) ---
        cca_p = cca_classify(X_va, y_va, freqs, ds.sampling_rate, n_harmonics=1)
        cca_a = accuracy_score(y_va, cca_p)
        fold_cca.append(cca_a)
        all_cca_p.extend(cca_p); all_cca_l.extend(y_va)
        print(f"  [CCA]  Fold acc = {cca_a*100:.2f}%")

        # --- PSDA ---
        psda_p = psda_classify(X_va, y_va, freqs, ds.sampling_rate)
        psda_a = accuracy_score(y_va, psda_p)
        fold_psda.append(psda_a)
        all_psda_p.extend(psda_p); all_psda_l.extend(y_va)
        print(f"  [PSDA] Fold acc = {psda_a*100:.2f}%")

    # === Summary ===
    all_dl_p, all_dl_l = np.array(all_dl_p), np.array(all_dl_l)
    all_cca_p, all_cca_l = np.array(all_cca_p), np.array(all_cca_l)
    all_psda_p, all_psda_l = np.array(all_psda_p), np.array(all_psda_l)

    print(f"\n{'='*60}")
    print(f"  CROSS-VALIDATION RESULTS ({args.folds}-Fold)")
    print(f"{'='*60}")
    print(f"  EEGBiFormer : {np.mean(fold_dl)*100:.2f} ± {np.std(fold_dl)*100:.2f} %")
    print(f"  CCA (1f)    : {np.mean(fold_cca)*100:.2f} ± {np.std(fold_cca)*100:.2f} %")
    print(f"  PSDA        : {np.mean(fold_psda)*100:.2f} ± {np.std(fold_psda)*100:.2f} %")

    print("\n[DL] Classification Report:")
    print(classification_report(all_dl_l, all_dl_p,
          target_names=[f"{c} Hz" for c in class_names], digits=4))

    # === Figures ===
    if last_hist:
        plot_training_curves(last_hist)

    plot_confusion_matrix(all_dl_l, all_dl_p, class_names, "EEGBiFormer")
    plot_confusion_matrix(all_cca_l, all_cca_p, class_names, "CCA Baseline")

    if last_feats is not None:
        plot_tsne(last_feats, last_labels, class_names)

    # Per-class comparison
    dl_pc, cca_pc, psda_pc = [], [], []
    for ci in range(num_classes):
        m = all_dl_l == ci
        dl_pc.append(accuracy_score(all_dl_l[m], all_dl_p[m]) if m.sum() > 0 else 0)
        m = all_cca_l == ci
        cca_pc.append(accuracy_score(all_cca_l[m], all_cca_p[m]) if m.sum() > 0 else 0)
        m = all_psda_l == ci
        psda_pc.append(accuracy_score(all_psda_l[m], all_psda_p[m]) if m.sum() > 0 else 0)

    plot_method_comparison(dl_pc, cca_pc, psda_pc, class_names)
    print("\n[Done]")


if __name__ == "__main__":
    main()