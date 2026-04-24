# 2025 DEPA Foundation — CC0 1.0 Universal
"""Load trained BRATS U-Net weights and save side-by-side Flair / GT / prediction PNGs."""

from __future__ import annotations

import argparse
import json
import os
import sys
from glob import glob

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file as st_load
from torchvision.transforms import ToTensor

# pytrain ModelFactory (same as training container)
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(_REPO_ROOT, "src", "train"))
from pytrain.utilities.model_constructor import ModelFactory  # noqa: E402


def _collect_pairs(data_root: str, max_samples: int, skip_empty_mask: bool) -> list[tuple[str, str]]:
    flair_paths = sorted(glob(os.path.join(os.path.abspath(data_root), "**", "*_flair.png"), recursive=True))
    pairs: list[tuple[str, str]] = []
    for fp in flair_paths:
        seg = fp.replace("_flair.png", "_seg.png")
        if not os.path.isfile(seg):
            continue
        if skip_empty_mask:
            m = np.array(Image.open(seg).convert("L"))
            if m.size == 0 or np.all(m == 0):
                continue
        pairs.append((fp, seg))
        if len(pairs) >= max_samples:
            break
    return pairs


def _load_flair_tensor(path: str) -> torch.Tensor:
    x = ToTensor()(Image.open(path).convert("L"))
    return x.unsqueeze(0)


def _load_mask_display(path: str) -> np.ndarray:
    m = ToTensor()(Image.open(path).convert("L"))
    return (m.squeeze().numpy() > 0).astype(np.float32)


def main() -> None:
    p = argparse.ArgumentParser(description="Visualize BRATS segmentation predictions vs ground truth.")
    p.add_argument(
        "--data-root",
        default=os.path.join(_REPO_ROOT, "scenarios", "brats", "data", "brats_A", "preprocessed"),
        help="Directory tree containing BraTS20_Training_* / *_flair.png (recursive glob).",
    )
    p.add_argument(
        "--weights",
        default=os.path.join(_REPO_ROOT, "scenarios", "brats", "modeller", "output", "trained_model.safetensors"),
        help="Trained safetensors from depa training run.",
    )
    p.add_argument(
        "--model-config",
        default=os.path.join(_REPO_ROOT, "scenarios", "brats", "config", "model_config.json"),
        help="Same model_config.json used for training.",
    )
    p.add_argument(
        "--out",
        default=os.path.join(_REPO_ROOT, "scenarios", "brats", "modeller", "output", "inference_viz"),
        help="Output directory for PNG figures.",
    )
    p.add_argument("--num-samples", type=int, default=15)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--device", default="cpu")
    p.add_argument(
        "--no-skip-empty",
        action="store_true",
        help="Include slices with all-zero masks (default: skip them for clearer tumor viz).",
    )
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)

    with open(args.model_config, "r") as f:
        model_cfg = json.load(f)
    model = ModelFactory.load_from_dict(model_cfg)
    state = st_load(args.weights, device="cpu")
    model.load_state_dict(state)
    device = torch.device(args.device)
    model = model.to(device)
    model.eval()

    pairs = _collect_pairs(args.data_root, args.num_samples, skip_empty_mask=not args.no_skip_empty)
    if not pairs:
        print("No flair/seg pairs found under", args.data_root)
        sys.exit(1)

    print(f"Writing {len(pairs)} figures to {args.out}")

    def _to_pil_gray(arr: np.ndarray) -> Image.Image:
        a = np.clip(arr, 0.0, 1.0)
        u8 = (a * 255.0).astype(np.uint8)
        return Image.fromarray(u8, mode="L")

    with torch.no_grad():
        for idx, (flair_path, seg_path) in enumerate(pairs):
            x = _load_flair_tensor(flair_path).to(device)
            pred = model(x)
            binary = (pred.squeeze().cpu().numpy() > args.threshold).astype(np.float32)
            gt = _load_mask_display(seg_path)
            flair_np = x.squeeze().cpu().numpy()

            p_flair = _to_pil_gray(flair_np)
            p_gt = _to_pil_gray(gt)
            p_pred = _to_pil_gray(binary)
            w, h = p_flair.size
            panel = Image.new("L", (w * 3, h))
            panel.paste(p_flair, (0, 0))
            panel.paste(p_gt, (w, 0))
            panel.paste(p_pred, (2 * w, 0))

            case = os.path.basename(os.path.dirname(flair_path))
            safe = f"sample_{idx:02d}_{case}.png"
            panel.save(os.path.join(args.out, safe))

    print("Done.")


if __name__ == "__main__":
    main()
