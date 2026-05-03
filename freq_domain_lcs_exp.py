#!/usr/bin/env python3
"""
Frequency-Domain LCS Experiment
Idea: Nova 0503-PM — DWT wavelet decomposition on video frames,
DINOv2 L2 distance on low-frequency (LL) sub-band as semantic drift proxy.
LC-VAE (2604.16479) confirms VAE latents have excessive high-freq components.
If semantic drift lives in high-freq, LL-band DINOv2 should anti-correlate with it.

Minimal experiment:
  - CIFAR-10 synthetic (5 classes, 20 img each = 100 img)
  - Compute DINOv2 L2 on original vs DWT-LL reconstruction
  - Silhouette score to check cluster separation
Failure: silhouette < 0.05 → idea dies
"""

import os
import sys
import json
import warnings
warnings.filterwarnings("ignore")

import torch
import numpy as np
import pywt
import torchvision
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import LabelEncoder

# --- DINOv2 load (torch.hub, verified working as of 0502-AM) ---
print("Loading DINOv2 (ViT-B/14, 768-dim)...", flush=True)
model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14')
model.eval()
device = torch.device("cpu")
model.to(device)
print("DINOv2 loaded OK", flush=True)

# --- Dataset: CIFAR-10 test set (10 classes, already downloaded) ---
print("Loading CIFAR-10 test set...", flush=True)
transform = torchvision.transforms.Compose([
    torchvision.transforms.Resize((224, 224)),
    torchvision.transforms.ToTensor(),
])
cifar_path = os.path.expanduser("~/.cache/torchvision/datasets/cifar10")
cifar_ds = torchvision.datasets.CIFAR10(root=cifar_path, train=False, download=False, transform=transform)

# Sample: 5 classes × 20 img = 100 images (to match Exp-Nova-10 design)
np.random.seed(42)
selected_classes = [0, 1, 2, 3, 4]  # airplane, automobile, bird, cat, deer
indices = []
for cls in selected_classes:
    cls_indices = [i for i, (_, label) in enumerate(cifar_ds) if label == cls][:20]
    indices.extend(cls_indices)
indices = indices[:100]

imgs = []
labels = []
for idx in indices:
    img, label = cifar_ds[idx]
    imgs.append(img)
    labels.append(label)

labels = np.array(labels)

def dwt_ll_decompose(img_tensor, wavelet='haar', levels=1):
    """Decompose image via 2D DWT, return LL (low-freq) approximation."""
    # img_tensor: [3, H, W] → [H, W, 3] → grayscale for DWT
    arr = img_tensor.permute(1, 2, 0).numpy()
    gray = np.mean(arr, axis=2)  # [H, W] grayscale
    coeffs = pywt.wavedec2(gray, wavelet, level=levels)
    # coeffs[0] = LL band at finest scale
    ll = coeffs[0]
    return ll

def dwt_reconstruct_from_ll(ll, wavelet='haar'):
    """Reconstruct grayscale image from LL band only (set high-freq bands to zero)."""
    # pywt.waverec2 expects: [cA, (cH, cV, cD)] for level=1
    # Each sub-band has same shape as cA for haar wavelet
    rec = pywt.waverec2([ll, (np.zeros_like(ll), np.zeros_like(ll), np.zeros_like(ll))], wavelet)
    return rec

def extract_dinov2_ll_feat(img_tensor):
    """Extract DINOv2 feat from DWT-LL reconstructed grayscale image."""
    ll = dwt_ll_decompose(img_tensor, wavelet='haar')
    rec = dwt_reconstruct_from_ll(ll, wavelet='haar')
    # Resize to 224x224 for DINOv2
    rec_resized = np.clip(rec, 0, 1)
    rec_tensor = torch.from_numpy(rec_resized).unsqueeze(0).unsqueeze(0).repeat(1, 3, 1, 1)  # [1,3,H,W]
    rec_tensor = torch.nn.functional.interpolate(rec_tensor, size=(224, 224), mode='bilinear', align_corners=False)
    rec_tensor = rec_tensor.to(device)
    with torch.no_grad():
        feat = model(rec_tensor)  # [1, 768]
    return feat[0].cpu().numpy()

def extract_dinov2_original_feat(img_tensor):
    """Extract DINOv2 feat from original image (resized to 224)."""
    orig = torch.nn.functional.interpolate(img_tensor.unsqueeze(0), size=(224, 224), mode='bilinear', align_corners=False)
    orig = orig.to(device)
    with torch.no_grad():
        feat = model(orig)  # [1, 768]
    return feat[0].cpu().numpy()

# --- Feature extraction (original vs DWT-LL) ---
print("Extracting DINOv2 features (original + DWT-LL) for n=100...", flush=True)
feats_original = []
feats_ll = []
for i, img in enumerate(imgs):
    if i % 20 == 0:
        print(f"  [{i}/{len(imgs)}]", flush=True)
    feats_original.append(extract_dinov2_original_feat(img))
    feats_ll.append(extract_dinov2_ll_feat(img))

feats_original = np.array(feats_original)  # [100, 768]
feats_ll = np.array(feats_ll)              # [100, 768]

# --- L2 distance between original and DWT-LL reconstruction per image ---
l2_dist = np.linalg.norm(feats_original - feats_ll, axis=1)
print(f"\nL2 distance stats: mean={l2_dist.mean():.4f}, std={l2_dist.std():.4f}", flush=True)
print(f"L2 distance per class mean: {[f'{l2_dist[labels==c].mean():.4f}' for c in selected_classes]}", flush=True)

# --- Silhouette score: does L2 distance separate classes? ---
# Use DWT-LL L2 distance as feature, labels as ground truth
# (Higher L2 = more semantic drift in low-freq band)
X_drift = l2_dist.reshape(-1, 1)
le = LabelEncoder()
y_enc = le.fit_transform(labels)
sil_orig = silhouette_score(X_drift, y_enc)
print(f"\nSilhouette score (DWT-LL L2 distance as drift feature): {sil_orig:.4f}", flush=True)

# Also compute silhouette on raw DINOv2 L2 feat for comparison
sil_dino = silhouette_score(feats_ll, y_enc)
print(f"Silhouette (DWT-LL DINOv2 features): {sil_dino:.4f}", flush=True)
print(f"Silhouette (original DINOv2 features): {silhouette_score(feats_original, y_enc):.4f}", flush=True)

# --- Failure condition check ---
FAIL_THRESHOLD = 0.05
passed = sil_orig >= FAIL_THRESHOLD
print(f"\n{'PASS' if passed else 'FAIL'} — silhouette {sil_orig:.4f} {'≥' if passed else '<'} {FAIL_THRESHOLD}", flush=True)
print("Failure condition: silhouette < 0.05 → Frequency-Domain LCS idea dies", flush=True)

# Save results
results = {
    "idea": "Frequency-Domain LCS",
    "date": "2026-05-03",
    "n_images": len(imgs),
    "n_classes": len(selected_classes),
    "wavelet": "haar",
    "l2_distance_mean": float(l2_dist.mean()),
    "l2_distance_std": float(l2_dist.std()),
    "l2_per_class_mean": [float(l2_dist[labels==c].mean()) for c in selected_classes],
    "silhouette_dwt_ll_l2": float(sil_orig),
    "silhouette_dwt_ll_dino": float(sil_dino),
    "silhouette_original": float(silhouette_score(feats_original, y_enc)),
    "failure_threshold": FAIL_THRESHOLD,
    "passed": passed,
    "model": "dinov2_vitb14",
    "feature_dim": 768,
}
out_path = "/home/kas/.openclaw/workspace-domain/research/0503-pm-window/freq_domain_lcs_results.json"
with open(out_path, "w") as f:
    json.dump(results, f, indent=2)
print(f"\nResults saved to {out_path}", flush=True)
print("DONE", flush=True)