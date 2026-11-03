"""
2D → 3D pose lifting (Martinez-style residual MLP).

Pipeline inspired by Martinez et al., ICCV 2017:
  detect 2D joints → lift to 3D with a residual fully-connected network.

Because campus video is monocular and low-res, depth is noisy; this module
is trained on synthetic COCO-topology poses (random valid skeletons +
weak-perspective projection) so it needs no Human3.6M download.

Output per frame: (17, 4) = x, y, z, conf  (root-relative, shoulder-normalized).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

# COCO-17 skeleton edges + approximate bone lengths (relative to shoulder width = 1)
BONES = [
    (5, 6, 1.00),   # shoulders
    (5, 7, 0.55), (7, 9, 0.50),
    (6, 8, 0.55), (8, 10, 0.50),
    (5, 11, 0.70), (6, 12, 0.70),
    (11, 12, 0.90),
    (11, 13, 0.85), (13, 15, 0.80),
    (12, 14, 0.85), (14, 16, 0.80),
    (0, 5, 0.45), (0, 6, 0.45),
    (0, 1, 0.15), (0, 2, 0.15),
    (1, 3, 0.12), (2, 4, 0.12),
]


class ResidualBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.25):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.Dropout(dropout),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(x + self.net(x))


class MartinezLifter(nn.Module):
    """Maps flattened root-relative 2D (34,) → root-relative 3D (51,)."""

    def __init__(self, hidden: int = 1024, n_blocks: int = 2, dropout: float = 0.25):
        super().__init__()
        self.inp = nn.Sequential(
            nn.Linear(34, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.blocks = nn.Sequential(*[ResidualBlock(hidden, dropout) for _ in range(n_blocks)])
        self.out = nn.Linear(hidden, 51)

    def forward(self, x2d: torch.Tensor) -> torch.Tensor:
        # x2d: (B, 34)
        h = self.inp(x2d)
        h = self.blocks(h)
        return self.out(h)


def _root_relative_2d(kpts_xy: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """kpts_xy (17,2) → root-relative / shoulder-scale, mid_hip, scale."""
    mid = 0.5 * (kpts_xy[11] + kpts_xy[12])
    sh = float(np.linalg.norm(kpts_xy[5] - kpts_xy[6]) + 1e-6)
    rel = (kpts_xy - mid) / sh
    return rel.astype(np.float32), mid.astype(np.float32), sh


def synthesize_batch(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """
    Synthetic 3D poses → weak-perspective 2D.
    Returns x2d (N,34), x3d (N,51) both root-relative / shoulder-normalized.
    """
    x2d = np.zeros((n, 34), dtype=np.float32)
    x3d = np.zeros((n, 51), dtype=np.float32)
    for i in range(n):
        pose = np.zeros((17, 3), dtype=np.float32)
        # Start from a T-pose-like template then jitter
        pose[11] = [-0.45, 0.0, 0.0]
        pose[12] = [0.45, 0.0, 0.0]
        pose[5] = [-0.50, -0.70, 0.05]
        pose[6] = [0.50, -0.70, 0.05]
        pose[0] = [0.0, -1.05, 0.08]
        pose[1] = [-0.08, -1.10, 0.10]
        pose[2] = [0.08, -1.10, 0.10]
        pose[3] = [-0.18, -1.08, 0.05]
        pose[4] = [0.18, -1.08, 0.05]
        pose[7] = [-0.55, -0.25, 0.10]
        pose[8] = [0.55, -0.25, 0.10]
        pose[9] = [-0.50, 0.15, 0.15]
        pose[10] = [0.50, 0.15, 0.15]
        pose[13] = [-0.40, 0.85, 0.0]
        pose[14] = [0.40, 0.85, 0.0]
        pose[15] = [-0.38, 1.65, 0.0]
        pose[16] = [0.38, 1.65, 0.0]
        pose += rng.normal(0, 0.04, size=pose.shape).astype(np.float32)
        # Random yaw / pitch (body facing)
        yaw = float(rng.uniform(-0.9, 0.9))
        pitch = float(rng.uniform(-0.25, 0.25))
        cy, sy = np.cos(yaw), np.sin(yaw)
        cp, sp = np.cos(pitch), np.sin(pitch)
        Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
        Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], dtype=np.float32)
        pose = (pose @ Ry.T) @ Rx.T
        mid = 0.5 * (pose[11] + pose[12])
        pose = pose - mid
        sh = float(np.linalg.norm(pose[5, :2] - pose[6, :2]) + 1e-6)
        pose = pose / sh
        # Weak perspective: drop z for 2D + small noise
        p2 = pose[:, :2] + rng.normal(0, 0.01, size=(17, 2)).astype(np.float32)
        x2d[i] = p2.reshape(-1)
        x3d[i] = pose.reshape(-1)
    return x2d, x3d


def train_lifter(
    out_path: Path,
    *,
    samples: int = 20000,
    epochs: int = 40,
    batch: int = 256,
    lr: float = 1e-3,
    seed: int = 0,
    device: str | torch.device = "cpu",
) -> MartinezLifter:
    """Train Martinez lifter on synthetic data and save checkpoint."""
    rng = np.random.default_rng(seed)
    device = torch.device(device)
    model = MartinezLifter().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.MSELoss()

    x2d, x3d = synthesize_batch(samples, rng)
    # hold out 10%
    n_val = max(500, samples // 10)
    Xtr, Ytr = x2d[n_val:], x3d[n_val:]
    Xv, Yv = x2d[:n_val], x3d[:n_val]

    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(len(Xtr))
        total = 0.0
        for s in range(0, len(Xtr), batch):
            idx = perm[s : s + batch]
            xb = torch.from_numpy(Xtr[idx]).to(device)
            yb = torch.from_numpy(Ytr[idx]).to(device)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
            total += float(loss.item()) * len(idx)
        model.eval()
        with torch.no_grad():
            vloss = float(crit(model(torch.from_numpy(Xv).to(device)), torch.from_numpy(Yv).to(device)).item())
        if ep == 1 or ep % 10 == 0:
            print(f"  lifter epoch {ep:03d}  train_mse={total / len(Xtr):.5f}  val_mse={vloss:.5f}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "kind": "martinez_synthetic"}, out_path)
    print(f"Saved lifter -> {out_path}")
    return model


def load_lifter(path: Path, device: str | torch.device = "cpu") -> MartinezLifter:
    model = MartinezLifter()
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model.to(device)


def geometric_lift_frame(kpts_xy: np.ndarray) -> np.ndarray:
    """
    Fallback bone-length foreshortening lift (no NN).
    Returns (17, 3) root-relative / shoulder-normalized.
    """
    rel, _, _ = _root_relative_2d(kpts_xy)
    pose = np.zeros((17, 3), dtype=np.float32)
    pose[:, :2] = rel
    # Assume camera looks +Z toward subject; limbs bend in Z via foreshortening
    for a, b, length in BONES:
        dxy = pose[b, :2] - pose[a, :2]
        d2 = float(np.dot(dxy, dxy))
        rem = max(0.0, length * length - d2)
        # Prefer positive Z (toward camera) for arms, mixed for legs
        sign = 1.0 if a in (5, 6, 7, 8) or b in (7, 8, 9, 10) else -1.0
        pose[b, 2] = pose[a, 2] + sign * np.sqrt(rem)
    # Re-root
    mid = 0.5 * (pose[11] + pose[12])
    pose = pose - mid
    sh = float(np.linalg.norm(pose[5, :2] - pose[6, :2]) + 1e-6)
    pose = pose / sh
    return pose


@torch.no_grad()
def lift_frame_xy(
    kpts_xy: np.ndarray,
    model: MartinezLifter | None,
    device: torch.device,
) -> np.ndarray:
    """Lift one frame (17,2) → (17,3) normalized."""
    rel, _, _ = _root_relative_2d(kpts_xy)
    if model is None:
        return geometric_lift_frame(kpts_xy)
    inp = torch.from_numpy(rel.reshape(1, -1)).to(device)
    out = model(inp).cpu().numpy().reshape(17, 3)
    return out.astype(np.float32)


def lift_sequence(
    kpts_2d: np.ndarray,
    model: MartinezLifter | None,
    device: str | torch.device = "cpu",
) -> np.ndarray:
    """
    kpts_2d: (T, 17, 3) with x,y,conf → (T, 17, 4) x,y,z,conf
    x,y,z are root-relative / shoulder-normalized (not pixel coords).
    """
    device = torch.device(device)
    if model is not None:
        model = model.to(device)
        model.eval()
    T = kpts_2d.shape[0]
    out = np.zeros((T, 17, 4), dtype=np.float32)
    for t in range(T):
        xyz = lift_frame_xy(kpts_2d[t, :, :2], model, device)
        out[t, :, :3] = xyz
        out[t, :, 3] = kpts_2d[t, :, 2]
    return out


def ensure_lifter(path: Path, cfg: dict | None = None) -> MartinezLifter:
    """Load lifter or train synthetic Martinez weights once."""
    if path.exists():
        return load_lifter(path)
    print(f"Training synthetic Martinez lifter (one-time) -> {path}")
    lift_cfg = (cfg or {}).get("lift3d", {})
    return train_lifter(
        path,
        samples=int(lift_cfg.get("synth_samples", 20000)),
        epochs=int(lift_cfg.get("synth_epochs", 40)),
        seed=int(lift_cfg.get("seed", 0)),
        device="cpu",
    )
