#!/usr/bin/env python3
"""
Extract CONCH features for WSI-VQA test set SVS files.
Output: dataset/WSI_features/conch/{slide_id}.pt
"""
import os, sys, argparse, json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import openslide
from tqdm import tqdm
from PIL import Image
from torchvision import transforms

# ═══════════════════════════════════════════════
# Config
# ═══════════════════════════════════════════════

SVS_DIR = "/workspace/yuyu/data/wsi-vqa/features/raw"
CONCH_PATH = "/workspace/zhuo/conchv1_5/pytorch_model_vision.bin"
OUTPUT_DIR = os.path.join(SVS_DIR, "conch")
ANNOTATION_DIR = os.path.join(os.path.dirname(SVS_DIR), "WSI_captions")

PATCH_SIZE = 256
BATCH_SIZE = 128
MAX_PATCHES = 2000

PREPROCESS = transforms.Compose([
    transforms.Resize(448),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# ═══════════════════════════════════════════════
# CONCH ViT (from zhuo checkpoint)
# ═══════════════════════════════════════════════

class PatchEmbed(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=1024):
        super().__init__()
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)

class Attention(nn.Module):
    def __init__(self, dim=1024, num_heads=16, qkv_bias=True):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return self.proj(x)

class Mlp(nn.Module):
    def __init__(self, in_features=1024, hidden_features=4096):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.fc2 = nn.Linear(hidden_features, in_features)
        self.act = nn.GELU()
    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))

class Block(nn.Module):
    def __init__(self, dim=1024, num_heads=16, mlp_ratio=4.0, layer_scale_init=1e-5):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, num_heads)
        self.ls1 = nn.Parameter(torch.ones(dim) * layer_scale_init)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, int(dim * mlp_ratio))
        self.ls2 = nn.Parameter(torch.ones(dim) * layer_scale_init)
    def forward(self, x):
        x = x + self.ls1 * self.attn(self.norm1(x))
        x = x + self.ls2 * self.mlp(self.norm2(x))
        return x

class CONCHVision(nn.Module):
    def __init__(self, img_size=224, patch_size=16, embed_dim=1024, depth=24, num_heads=16):
        super().__init__()
        self.patch_embed = PatchEmbed(img_size, patch_size, 3, embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        num_patches = (img_size // patch_size) ** 2
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.blocks = nn.ModuleList([Block(embed_dim, num_heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim)
    def forward(self, x):
        B = x.shape[0]
        x = self.patch_embed(x)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        x = x + self.pos_embed
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)

def load_conch(checkpoint_path, device="cuda"):
    model = CONCHVision(img_size=448, patch_size=16)
    state = torch.load(checkpoint_path, map_location="cpu")
    trunk_state = {}
    for k, v in state.items():
        if k.startswith("trunk."):
            new_k = k[6:].replace('.gamma', '')
            trunk_state[new_k] = v
    model.load_state_dict(trunk_state, strict=True)
    model = model.to(device).eval()
    print(f"CONCH loaded: {sum(p.numel() for p in model.parameters()) / 1e6:.0f}M params")
    return model

# ═══════════════════════════════════════════════
# SVS → patches → CONCH features
# ═══════════════════════════════════════════════

def extract_patches_fast(slide, patch_size=256, max_patches=2000):
    w, h = slide.dimensions
    step = 1024
    thumb = slide.get_thumbnail((w // 32, h // 32)).convert('L')
    thumb_arr = np.array(thumb)
    patches = []
    for y in range(0, h - patch_size + 1, step):
        for x in range(0, w - patch_size + 1, step):
            tx, ty = x // 32, y // 32
            ts = patch_size // 32
            if tx + ts < thumb_arr.shape[1] and ty + ts < thumb_arr.shape[0]:
                region = thumb_arr[ty:ty + ts, tx:tx + ts]
                if region.mean() > 200:
                    continue
            if len(patches) >= max_patches * 2:
                break
            try:
                patch = slide.read_region((x, y), 0, (patch_size, patch_size)).convert('RGB')
            except Exception:
                continue
            patches.append(patch)
        if len(patches) >= max_patches * 2:
            break
    if len(patches) > max_patches:
        stride = max(len(patches) // max_patches, 1)
        patches = patches[::stride][:max_patches]
    return patches

def process_slide(svs_path, conch, device, max_patches=2000):
    slide = openslide.OpenSlide(str(svs_path))
    patches = extract_patches_fast(slide, PATCH_SIZE, max_patches)
    slide.close()
    if not patches:
        return None
    all_features = []
    for i in range(0, len(patches), BATCH_SIZE):
        batch = patches[i:i + BATCH_SIZE]
        imgs = torch.stack([PREPROCESS(p) for p in batch]).to(device)
        with torch.no_grad():
            output = conch(imgs)
            cls_features = output[:, 0, :]
        all_features.append(cls_features.cpu())
    return torch.cat(all_features, dim=0)

# ═══════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-slides", type=int, default=None)
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test", "all"])
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    conch = load_conch(CONCH_PATH, device)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Build SVS index: {slide_prefix: full_svs_name}
    svs_files = sorted(Path(SVS_DIR).glob("*.svs"))
    svs_map = {}
    for svs in svs_files:
        # Extract TCGA-XX-XXXX prefix from filename
        name = svs.stem
        prefix = name.split('.')[0]  # TCGA-XX-XXXX-... before UUID
        # The slide ID in annotations is the first 3 segments: TCGA-XX-XXXX
        slide_id = '-'.join(prefix.split('-')[:3])
        svs_map[slide_id] = svs
    print(f"SVS files indexed: {len(svs_map)}")

    # Load target slides from annotation
    splits_to_load = ["WsiVQA_train.json", "WsiVQA_val.json", "WsiVQA_test.json"] if args.split == "all" else [f"WsiVQA_{args.split}.json"]
    target_ids = set()
    for fname in splits_to_load:
        fpath = os.path.join(ANNOTATION_DIR, fname)
        if os.path.exists(fpath):
            with open(fpath) as f:
                data = json.load(f)
            ids = set(item["Id"] for item in data)
            target_ids |= ids
            print(f"{fname}: {len(ids)} slides")

    # Filter to slides that have SVS
    todo = [(sid, svs_map[sid]) for sid in sorted(target_ids) if sid in svs_map]

    # Skip already extracted
    remaining = []
    for sid, svs_path in todo:
        out_path = os.path.join(OUTPUT_DIR, f"{sid}.pt")
        if not os.path.exists(out_path) or os.path.getsize(out_path) == 0:
            remaining.append((sid, svs_path))
    print(f"\nTotal target slides: {len(target_ids)}")
    print(f"With SVS available: {len(todo)}")
    print(f"Already extracted:  {len(todo) - len(remaining)}")
    print(f"Remaining to do:    {len(remaining)}")

    if args.max_slides:
        remaining = remaining[:args.max_slides]

    if not remaining:
        print("All done!")
        return

    est = len(remaining) * 30 / 60
    print(f"Estimated time: ~{est:.0f} min\n")

    for i, (slide_id, svs_path) in enumerate(tqdm(remaining, desc="CONCH feat")):
        try:
            feats = process_slide(svs_path, conch, device)
            if feats is None or feats.shape[0] == 0:
                tqdm.write(f"  WARN: no patches {slide_id}")
                continue
            out_path = os.path.join(OUTPUT_DIR, f"{slide_id}.pt")
            torch.save(feats, out_path)
            tqdm.write(f"  [{i+1}/{len(remaining)}] {slide_id}: {feats.shape[0]} patches")
        except Exception as e:
            tqdm.write(f"  ERR {slide_id}: {e}")

    total = len(list(Path(OUTPUT_DIR).glob("*.pt")))
    print(f"\nDone. {total} .pt files in {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
