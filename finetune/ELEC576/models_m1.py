"""
models_m1.py - M1: PrecisionNet (ResUnet_VB) with position-conditioned feature modulation (FiLM/SFT).

The backbone is the unchanged ResUnet_VB from models/resunet_vb2.py inside MyEnsemble, exactly as
B0, so B0 weights load into it as they are. The conditioning branch attaches with forward hooks on
the GroupNorm layers, so no original code is edited.

    position (x_n, y_n) in [-1, 1]
      -> Fourier features: x, y, sin/cos(k*pi*x), sin/cos(k*pi*y), k = 1, 2         10 channels
      -> encoder: 1x1 conv 10->64, SiLU, 1x1 conv 64->64, SiLU                     4,864 params
      -> one head per residual block: 1x1 conv 64 -> 2C (gamma, beta), zero-init  83,200 params
    In each of the 11 ResnetBlocks, after block1's GroupNorm and before its SiLU:
        h = h * (1 + gamma) + beta

Two input forms, same weights:
    coords (B, 2)        one position per crop -> per-channel gamma/beta (FiLM). Used in training:
                         every crop is blurred by one PSF, so its position is a single point.
    coords (B, 2, h, w)  coordinate map at any resolution -> per-pixel gamma/beta (SFT), bilinearly
                         resized to each block's resolution. Used for full-frame inference, where
                         position varies across the image. For a constant map the two forms are
                         identical, so a model trained with (B, 2) runs on maps unchanged.
    coords None          conditioning off -> exactly the backbone (B0/B1 behaviour).

Heads start at zero, so gamma = beta = 0 and M1 initially computes exactly what B0 computes.
"""
import math

import torch
import torch.nn.functional as F
from torch import nn

import elec576_paths  # noqa: F401  (puts the original finetune folder on sys.path)
import models.ensemble as ensemble
from models.resunet_vb2 import ResUnet_VB, ResnetBlock
from manifest_dataset import normalize_coords

FREQS = (1.0, 2.0)
N_FEATURES = 2 + 4 * len(FREQS)


def build_backbone():
    """Same construction as the baseline training script and eval_baseline2.py."""
    return ensemble.MyEnsemble(ResUnet_VB(channels=1, dim=16, out_dim=1, dim_mults=(1, 2, 4, 8),
                                          resnet_block_groups=8))


def load_b0(path=None, map_location="cpu"):
    net = build_backbone()
    net.load_state_dict(torch.load(path or elec576_paths.B0_CHECKPOINT, map_location=map_location))
    return net


def fourier_features(c):
    """c: (B, 2, h, w) normalized coordinates -> (B, 10, h, w)."""
    feats = [c]
    for k in FREQS:
        feats += [torch.sin(k * math.pi * c), torch.cos(k * math.pi * c)]
    return torch.cat(feats, dim=1)


def sensor_coord_map(x0_px, y0_px, height, width, stride=8, device=None):
    """Normalized coordinate map for an image whose top-left pixel is at sensor (x0_px, y0_px).

    Sampled at the centres of stride x stride cells (the modulation is smooth, so a coarse map
    bilinearly resized per block is enough and saves memory at 3072 x 3072).
    Assumes SensorX_px = column and SensorY_px = row on the sensor.
    Returns (1, 2, ceil(H/stride), ceil(W/stride)).
    """
    h, w = math.ceil(height / stride), math.ceil(width / stride)
    cx = x0_px + torch.arange(w, dtype=torch.float64) * stride + (stride - 1) / 2.0
    cy = y0_px + torch.arange(h, dtype=torch.float64) * stride + (stride - 1) / 2.0
    xn, yn = normalize_coords(cx.numpy(), cy.numpy())
    xn = torch.from_numpy(xn).view(1, 1, 1, w).expand(1, 1, h, w)
    yn = torch.from_numpy(yn).view(1, 1, h, 1).expand(1, 1, h, w)
    cmap = torch.cat([xn, yn], dim=1).float()
    return cmap if device is None else cmap.to(device)


class PositionConditionedNet(nn.Module):
    def __init__(self, backbone, hidden=64):
        super().__init__()
        self.net = backbone
        self.encoder = nn.Sequential(nn.Conv2d(N_FEATURES, hidden, 1), nn.SiLU(),
                                     nn.Conv2d(hidden, hidden, 1), nn.SiLU())
        self.heads = nn.ModuleList()
        self.block_channels = []
        self._enc = None
        blocks = [m for m in self.net.modules() if isinstance(m, ResnetBlock)]
        if len(blocks) != 11:
            raise RuntimeError("Expected 11 ResnetBlocks in ResUnet_VB, found %d" % len(blocks))
        for i, block in enumerate(blocks):
            norm = block.block1.norm
            head = nn.Conv2d(hidden, 2 * norm.num_channels, 1)
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
            self.heads.append(head)
            self.block_channels.append(norm.num_channels)
            norm.register_forward_hook(self._make_hook(i))

    def _make_hook(self, i):
        def hook(module, inputs, out):
            enc = self._enc
            if enc is None:
                return None                                   # conditioning off: output unchanged
            gb = self.heads[i](enc)
            if gb.shape[-2:] != (1, 1) and gb.shape[-2:] != out.shape[-2:]:
                gb = F.interpolate(gb, size=out.shape[-2:], mode="bilinear", align_corners=False)
            gamma, beta = gb.chunk(2, dim=1)
            return out * (1 + gamma) + beta
        return hook

    def encode(self, coords):
        if coords.dim() == 2:
            coords = coords[:, :, None, None]
        return self.encoder(fourier_features(coords))

    def forward(self, meas, coords=None):
        if coords is None:
            return self.net(meas)
        self._enc = self.encode(coords.to(device=meas.device, dtype=meas.dtype))
        try:
            return self.net(meas)
        finally:
            self._enc = None

    def new_parameters(self):
        return list(self.encoder.parameters()) + list(self.heads.parameters())

    def backbone_parameters(self):
        return list(self.net.parameters())

    @torch.no_grad()
    def modulation_stats(self, coords):
        """coords (P, 2) positions -> how strongly and how position-dependently M1 modulates.

        gamma_abs / beta_abs: mean |gamma| / |beta| over positions, blocks and channels.
        gamma_pos_std / beta_pos_std: std across the P positions, averaged over blocks and channels
        (0 means the conditioning does the same thing everywhere).
        """
        enc = self.encode(coords)
        g_abs, b_abs, g_std, b_std, n = 0.0, 0.0, 0.0, 0.0, 0
        for head in self.heads:
            gamma, beta = head(enc).flatten(1).chunk(2, dim=1)      # (P, C) each
            c = gamma.shape[1]
            g_abs += gamma.abs().mean().item() * c
            b_abs += beta.abs().mean().item() * c
            g_std += gamma.std(dim=0).mean().item() * c
            b_std += beta.std(dim=0).mean().item() * c
            n += c
        return {"gamma_abs": g_abs / n, "beta_abs": b_abs / n,
                "gamma_pos_std": g_std / n, "beta_pos_std": b_std / n}


def count_params(module):
    return sum(p.numel() for p in module.parameters())
