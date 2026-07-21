#!/usr/bin/env python3
"""
Extract GigaPath features from SVS files for WSI-LLaVA inference.

Pipeline (matching WSI-LLaVA paper):
  SVS → 20x patches (256×256) → GigaPath tile encoder → [N, 1536]
  → modified slide encoder (adaptive_avg_pool1d, 576 tokens) → [576, 768]
  → zero-pad → [576, 1024] → .pt

Usage:
  python scripts/extract_gigapath_features.py --svs-dir <dir> --output-dir <dir>
  python scripts/extract_gigapath_features.py --svs-dir <dir> --output-dir <dir> --max-slides 5
"""

import os
import sys
import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import openslide
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

# ── Config ──────────────────────────────────────────
PATCH_SIZE = 256
TARGET_MAGNIFICATION = 20
BATCH_SIZE = 64
MAX_PATCHES = 5000  # max tiles per slide, will be uniformly sampled
OUTPUT_TOKENS = 576  # fixed token count for WSI-LLaVA

TILE_TRANSFORM = transforms.Compose([
    transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
])


# ── Tile Encoder ────────────────────────────────────
def load_models(device="cuda"):
    """Load GigaPath tile encoder + modified slide encoder."""
    import timm
    import gigapath.slide_encoder as slide_encoder

    # Tile encoder (ViT that processes individual 256x256 tiles)
    tile_encoder = timm.create_model(
        "hf_hub:prov-gigapath/prov-gigapath", pretrained=True
    )
    tile_encoder = tile_encoder.to(device).eval()
    print(f"Tile encoder loaded: {sum(p.numel() for p in tile_encoder.parameters()) / 1e6:.0f}M params")

    # Slide encoder (LongNet that aggregates tile embeddings)
    slide_enc = slide_encoder.create_model(
        "hf_hub:prov-gigapath/prov-gigapath",
        "gigapath_slide_enc12l768d",
        1536,
        global_pool=True,  # modified: adaptive_avg_pool1d → 576 tokens
    )
    slide_enc = slide_enc.to(device).eval()
    print(f"Slide encoder loaded: {sum(p.numel() for p in slide_enc.parameters()) / 1e6:.0f}M params")

    return tile_encoder, slide_enc


# ── Patch Extraction ────────────────────────────────
def extract_patches(slide, magnification=20, patch_size=256):
    """
    Extract tissue tiles from WSI at target magnification.
    Uses level 1 for speed (4x downsampled read, then resized).
    """
    obj_power = int(slide.properties.get(openslide.PROPERTY_NAME_OBJECTIVE_POWER, 40))
    ds_target = obj_power / magnification  # e.g. 40/20 = 2
    lv = 1  # level 1 ≈ 4x downsample
    lv_ds = float(slide.level_downsamples[lv])
    scale = lv_ds / ds_target

    read_size = int(patch_size / scale)
    lv_w, lv_h = slide.level_dimensions[lv]

    step = read_size
    patches = []

    for y in range(0, lv_h - read_size + 1, step):
        for x in range(0, lv_w - read_size + 1, step):
            patch = slide.read_region(
                (int(x * lv_ds), int(y * lv_ds)), 0, (patch_size, patch_size)
            ).convert('RGB')
            arr = np.array(patch, dtype=np.uint8)
            if arr.mean() > 220:
                continue
            # Keep (x, y) in level-0 coordinates for slide encoder
            l0_x = int(x * lv_ds)
            l0_y = int(y * lv_ds)
            patches.append(((l0_x, l0_y), patch))

    return patches


# ── Feature Extraction ──────────────────────────────
def process_slide(svs_path, tile_encoder, slide_enc, device, max_patches=MAX_PATCHES):
    """Process a single SVS → [576, 1024] tensor."""
    slide = openslide.OpenSlide(str(svs_path))

    patches = extract_patches(slide, TARGET_MAGNIFICATION, PATCH_SIZE)

    if len(patches) > max_patches:
        stride = max(len(patches) // max_patches, 1)
        patches = patches[::stride][:max_patches]

    if not patches:
        slide.close()
        return None

    coords_list = []
    tile_embeds_list = []

    for i in range(0, len(patches), BATCH_SIZE):
        batch = patches[i:i + BATCH_SIZE]
        coords = torch.tensor([[p[0][0], p[0][1]] for p in batch], dtype=torch.float32)
        imgs = torch.stack([TILE_TRANSFORM(p[1]) for p in batch]).to(device)

        with torch.no_grad():
            with torch.cuda.amp.autocast(dtype=torch.float16):
                embeds = tile_encoder(imgs)

        tile_embeds_list.append(embeds.cpu())
        coords_list.append(coords)

    slide.close()

    if not tile_embeds_list:
        return None

    tile_embeds = torch.cat(tile_embeds_list, dim=0)  # [N, 1536]
    coords = torch.cat(coords_list, dim=0)              # [N, 2]

    # Pass through slide encoder → [1, 576, 768]
    with torch.no_grad():
        with torch.cuda.amp.autocast(dtype=torch.float16):
            slide_embeds_list = slide_enc(
                tile_embeds.unsqueeze(0).to(device),
                coords.unsqueeze(0).to(device),
            )

    # slide_encoder returns list of outputs; last one is the main output
    slide_embeds = slide_embeds_list[-1].cpu()  # [1, 576, 768]

    # Zero-pad from [576, 768] to [576, 1024]
    padded = F.pad(slide_embeds.squeeze(0), (0, 1024 - 768))  # [576, 1024]

    return padded


# ── Main ────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Extract GigaPath features for WSI-LLaVA")
    parser.add_argument("--svs-dir", type=str, required=True,
                        help="Directory containing .svs files")
    parser.add_argument("--output-dir", type=str, required=True,
                        help="Directory to save .pt features")
    parser.add_argument("--max-slides", type=int, default=None)
    parser.add_argument("--max-patches", type=int, default=MAX_PATCHES)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print("=" * 60)
    print("GigaPath Feature Extraction for WSI-LLaVA")
    print(f"  SVS dir: {args.svs_dir}")
    print(f"  Output:  {args.output_dir}")
    print(f"  Output format: ({OUTPUT_TOKENS}, 1024) per slide")
    print("=" * 60)

    # Load models
    print("\n[1/3] Loading GigaPath models...")
    tile_encoder, slide_enc = load_models(args.device)

    # Find SVS files
    svs_files = sorted(Path(args.svs_dir).glob("*.svs"))

    # Skip already extracted
    todo = []
    for svs in svs_files:
        out_path = Path(args.output_dir) / f"{svs.stem}.pt"
        if not out_path.exists() or out_path.stat().st_size == 0:
            todo.append(svs)

    if args.max_slides:
        todo = todo[:args.max_slides]

    print(f"\n[2/3] Found {len(svs_files)} SVS files, {len(todo)} to process")
    est_min = len(todo) * 30 / 60
    print(f"  Estimated time: ~{est_min:.0f} min")

    # Process
    print(f"\n[3/3] Extracting features...")
    success, failed = 0, 0
    t0 = time.time()

    for i, svs_path in enumerate(tqdm(todo, desc="GigaPath feats")):
        try:
            features = process_slide(
                svs_path, tile_encoder, slide_enc, args.device, args.max_patches
            )
            if features is None or features.shape[0] == 0:
                tqdm.write(f"  WARN: no patches {svs_path.name}")
                failed += 1
                continue

            out_path = os.path.join(args.output_dir, f"{svs_path.stem}.pt")
            torch.save(features, out_path)
            tqdm.write(f"  [{i+1}/{len(todo)}] {svs_path.name}: {features.shape[0]} tokens → {svs_path.stem}.pt")
            success += 1
        except Exception as e:
            tqdm.write(f"  ERR {svs_path.name}: {e}")
            failed += 1

    elapsed = time.time() - t0
    print(f"\nDone in {elapsed/60:.1f} min. Success: {success}, Failed: {failed}")
    total_pt = len(list(Path(args.output_dir).glob("*.pt")))
    print(f"Total .pt files in output: {total_pt}")


if __name__ == "__main__":
    main()
