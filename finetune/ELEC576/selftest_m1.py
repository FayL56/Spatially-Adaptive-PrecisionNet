"""
selftest_m1.py - checks that M1 is wired correctly before spending GPU hours on it. ~1 minute.

    1. parameter counts: 1.61M backbone + 88,064 added (encoder 4,864 + heads 83,200)
    2. at initialization M1 == B0 exactly (zero-initialized heads)
    3. with non-zero heads: the conditioning changes the output, position matters,
       coords=None still gives the pure backbone, and a constant coordinate map at any
       resolution gives the same result as the per-crop (B, 2) form (FiLM == SFT for constant maps)
    4. (--fullframe) runtime and peak memory at 3072 x 3072 for B0 and M1 with a varying map

Usage (from ELEC576_project/finetune):
    python ELEC576/selftest_m1.py
    python ELEC576/selftest_m1.py --fullframe
"""
import argparse
import time

import elec576_paths as P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=None, help="Default: GPU 1, or cuda:0 if CUDA_VISIBLE_DEVICES is set")
    ap.add_argument("--fullframe", action="store_true")
    a = ap.parse_args()

    import numpy as np
    import torch
    from models_m1 import PositionConditionedNet, load_b0, count_params, sensor_coord_map
    from manifest_dataset import normalize_coords

    torch.manual_seed(0)
    dev = torch.device(P.default_device(a.device))
    print("device %s: %s" % (dev, torch.cuda.get_device_name(dev)))
    b0 = load_b0().to(dev).eval()
    m1 = PositionConditionedNet(load_b0()).to(dev).eval()
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print("[%s] %s %s" % ("PASS" if cond else "FAIL", name, detail))

    # 1. parameters
    n_b0, n_m1 = count_params(b0), count_params(m1)
    n_enc = sum(p.numel() for p in m1.encoder.parameters())
    n_heads = sum(p.numel() for p in m1.heads.parameters())
    check("parameter counts", n_m1 - n_b0 == 88064 and n_enc == 4864 and n_heads == 83200,
          "(B0 %d, added %d = encoder %d + heads %d; block channels %s)"
          % (n_b0, n_m1 - n_b0, n_enc, n_heads, m1.block_channels))

    # inputs: 4 random crops at four real calibration points (corner (1,1), center, two others)
    x = torch.rand(4, 1, 320, 320, device=dev)
    xn, yn = normalize_coords([1221, 2597, 3982, 1894], [493, 1889, 1898, 3267])
    coords = torch.from_numpy(np.stack([xn, yn], 1)).to(dev)             # (4, 2)

    with torch.no_grad():
        ref = b0(x)
        # 2. identity at init
        d = (m1(x, coords) - ref).abs().max().item()
        check("M1 == B0 at initialization", d < 1e-6, "(max |diff| = %.3g)" % d)

        # 3. perturb the heads so the conditioning does something
        for h in m1.heads:
            torch.nn.init.normal_(h.weight, std=0.02)
            torch.nn.init.normal_(h.bias, std=0.02)
        out_vec = m1(x, coords)
        d_on = (out_vec - ref).abs().max().item()
        check("conditioning changes the output", d_on > 1e-4, "(max |diff| = %.3g)" % d_on)
        swapped = m1(x, coords.flip(0))                                    # same images, other positions
        d_pos = (swapped - out_vec).abs().max().item()
        check("output depends on position", d_pos > 1e-4, "(max |diff| = %.3g)" % d_pos)
        d_off = (m1(x) - ref).abs().max().item()
        check("coords=None gives the backbone", d_off < 1e-6, "(max |diff| = %.3g)" % d_off)
        # Exact equivalence is a statement about the math, so compare in strict fp32: with TF32 (the
        # default for convolutions on RTX 30/40 GPUs) a 1x1 and a 40x40 input take different cuDNN
        # paths and differ by ~1e-4 from rounding alone.
        tf32 = (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)
        torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
        out_vec32 = m1(x, coords)
        for res in [(40, 40), (320, 320), (7, 13)]:
            cmap = coords[:, :, None, None].expand(-1, -1, *res)
            d_map = (m1(x, cmap) - out_vec32).abs().max().item()
            check("constant %dx%d map == per-crop vector (strict fp32)" % res, d_map < 1e-5,
                  "(max |diff| = %.3g)" % d_map)
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = tf32

    # 4. full-frame cost (cudnn.benchmark off and default TF32 for both models, so they compare fairly)
    if a.fullframe:
        m1 = PositionConditionedNet(load_b0()).to(dev).eval()
        big = torch.rand(1, 1, 3072, 3072, device=dev)
        cmap = sensor_coord_map(620, 684, 3072, 3072, stride=8, device=dev)   # notebook crop offsets
        for name, fn in [("B0", lambda: b0(big)), ("M1", lambda: m1(big, cmap))]:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)
            with torch.no_grad():
                for _ in range(3):
                    fn()
                torch.cuda.synchronize(dev)
                ts = []
                for _ in range(10):
                    t = time.perf_counter()
                    fn()
                    torch.cuda.synchronize(dev)
                    ts.append(time.perf_counter() - t)
            ts.sort()
            print("  %s 3072x3072: median %.1f ms, peak %.2f GiB"
                  % (name, 1e3 * ts[len(ts) // 2], torch.cuda.max_memory_allocated(dev) / 2 ** 30))

    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
    print("original code + B0 from: %s" % P.ORIG_FINETUNE)


if __name__ == "__main__":
    main()
