#!/usr/bin/env python3
"""
Comprehensive data inventory analysis.

Covers:
  1. HistGen annotation & train/val/test split (both annotation.json & annotation712_update.json)
  2. TCGA slide ID → patient ID normalization
  3. WSI-Bench train / Test / Test_report all IDs
  4. Patient-level train–test overlap marking
  5. GigaPath feature library filename list (wsi-bench + wsi-vqa)
  6. HistGen ↔ GigaPath feature intersection
  7. Available counts by cancer type (via WSI-Bench directory structure)
  8. Random 3–5 GigaPath feature format check
  9. Verify / convert GigaPath → WSI-LLaVA [576, 1024]
 10. Final manifest + dinov2 dependency & cleanup assessment
"""

from __future__ import annotations

import json
import os
import random
import sys
from collections import defaultdict, Counter
from pathlib import Path
from typing import Dict, List, Set, Tuple

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent  # /workspace/yuyu

# ── Paths ────────────────────────────────────────────────────────
HISTGEN_ANNO        = ROOT / "data/histgen/annotations/annotation.json"
HISTGEN_ANNO_712    = ROOT / "data/histgen/annotations/annotation712_update.json"
HISTGEN_DINOV2_DIR  = ROOT / "data/histgen/features/dinov2"

WSIBENCH_TRAIN      = ROOT / "data/wsi-bench/annotations/WSI-Bench-train.json"
WSIBENCH_OPEN_Q     = ROOT / "data/wsi-bench/annotations/WSI-Bench-open-question.jsonl"
WSIBENCH_QUESTIONS  = ROOT / "data/wsi-bench/questions"
WSIBENCH_GIGAPATH   = ROOT / "data/wsi-bench/features/gigapath"

WSIVQA_GIGAPATH     = ROOT / "data/wsi-vqa/features/gigapath"


# ═══════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════

def extract_slide_id(raw: str, is_filepath: bool = False) -> str:
    """
    Normalize TCGA slide identifier.

    For annotation 'id' fields (raw TCGA barcode + UUID, no .pt):
      TCGA-A7-A6VW-01Z-00-DX1.1BC4790C-... → TCGA-A7-A6VW-01Z-00-DX1.1BC4790C-...

    For file paths (has .pt extension):
      /path/TCGA-XX-XXXX-01Z-00-DX1.UUID.pt → TCGA-XX-XXXX-01Z-00-DX1.UUID
      TCGA-BRCA/TCGA-XX-XXXX-01Z-00-DX1.UUID.pt → TCGA-XX-XXXX-01Z-00-DX1.UUID

    IMPORTANT: Path.stem would strip UUID (last `.` segment) from IDs without .pt.
    We must ONLY strip the .pt extension, not the UUID.
    """
    s = str(raw)
    # Strip leading path components (e.g., TCGA-BRCA/ prefix from WSI-Bench)
    if "/" in s:
        s = s.rsplit("/", 1)[-1]
    # Strip .pt extension ONLY
    if s.endswith(".pt"):
        s = s[:-3]
    return s


def extract_patient_id(slide_id: str) -> str:
    """
    TCGA-XX-XXXX-01Z-00-DX1.UUID → TCGA-XX-XXXX
    Patient = first 3 '-' separated components.
    """
    parts = slide_id.split("-")
    if len(parts) >= 3:
        return f"{parts[0]}-{parts[1]}-{parts[2]}"
    return slide_id  # fallback


def iter_jsonl(path: Path):
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


# ═══════════════════════════════════════════════════════════════════
# 1. HistGen annotation & splits
# ═══════════════════════════════════════════════════════════════════

def load_histgen_annotations() -> Tuple[Dict, Dict]:
    """Return (annotation, annotation712_update) raw dicts."""
    with open(HISTGEN_ANNO) as f:
        anno = json.load(f)
    with open(HISTGEN_ANNO_712) as f:
        anno712 = json.load(f)
    return anno, anno712


def summarize_histgen(anno: dict, label: str) -> dict:
    """Summarize one HistGen annotation dict."""
    summary = {}
    for split in ["train", "val", "test"]:
        items = anno[split]
        slide_ids = {extract_slide_id(it["id"]) for it in items}
        patient_ids = {extract_patient_id(sid) for sid in slide_ids}
        # Check for intra-split patient duplication
        slide_per_patient = defaultdict(set)
        for it in items:
            sid = extract_slide_id(it["id"])
            pid = extract_patient_id(sid)
            slide_per_patient[pid].add(sid)
        patients_multi_slide = {p: s for p, s in slide_per_patient.items() if len(s) > 1}

        summary[split] = {
            "items": len(items),
            "unique_slides": len(slide_ids),
            "unique_patients": len(patient_ids),
            "patients_with_multi_slides": len(patients_multi_slide),
        }
    return summary


# ═══════════════════════════════════════════════════════════════════
# 3. WSI-Bench IDs
# ═══════════════════════════════════════════════════════════════════

def load_wsibench_ids() -> Dict[str, Set[str]]:
    """
    Returns dict with keys: train_slides, train_patients,
      test_slides, test_patients, test_report_slides, test_report_patients
    """
    result = {}

    # Train JSON
    with open(WSIBENCH_TRAIN) as f:
        train_data = json.load(f)
    train_slides = set()
    for item in train_data:
        if "image" in item:
            train_slides.add(extract_slide_id(item["image"]))
    result["train_slides"] = train_slides
    result["train_patients"] = {extract_patient_id(s) for s in train_slides}

    # Test.jsonl
    test_slides = set()
    for item in iter_jsonl(WSIBENCH_QUESTIONS / "Test.jsonl"):
        if "image" in item:
            test_slides.add(extract_slide_id(item["image"]))
    result["test_slides"] = test_slides
    result["test_patients"] = {extract_patient_id(s) for s in test_slides}

    # Test_report.jsonl
    tr_slides = set()
    for item in iter_jsonl(WSIBENCH_QUESTIONS / "Test_report.jsonl"):
        if "image" in item:
            tr_slides.add(extract_slide_id(item["image"]))
    result["test_report_slides"] = tr_slides
    result["test_report_patients"] = {extract_patient_id(s) for s in tr_slides}

    # Eval.jsonl
    eval_slides = set()
    for item in iter_jsonl(WSIBENCH_QUESTIONS / "Eval.jsonl"):
        if "image" in item:
            eval_slides.add(extract_slide_id(item["image"]))
    result["eval_slides"] = eval_slides

    return result


# ═══════════════════════════════════════════════════════════════════
# 5. GigaPath feature filename list
# ═══════════════════════════════════════════════════════════════════

def load_gigapath_inventory() -> Dict[str, Set[str]]:
    """
    Returns:
      "by_cancer": {cancer_type: set of slide_ids}
      "all_slides": set of all slide_ids
      "all_patients": set of all patient_ids
    """
    by_cancer = {}
    all_slides = set()

    for cancer_dir in sorted(WSIBENCH_GIGAPATH.iterdir()):
        if not cancer_dir.is_dir():
            continue
        cancer = cancer_dir.name
        slides = set()
        for pt_file in cancer_dir.glob("*.pt"):
            sid = pt_file.stem
            slides.add(sid)
        if slides:
            by_cancer[cancer] = slides
            all_slides |= slides

    # wsi-vqa GigaPath
    wsi_vqa_slides = set()
    for pt_file in WSIVQA_GIGAPATH.glob("*.pt"):
        wsi_vqa_slides.add(pt_file.stem)
    by_cancer["WSI-VQA"] = wsi_vqa_slides
    all_slides |= wsi_vqa_slides

    all_patients = {extract_patient_id(s) for s in all_slides}

    return {
        "by_cancer": by_cancer,
        "all_slides": all_slides,
        "all_patients": all_patients,
        "total_files": sum(len(v) for v in by_cancer.values()),
    }


# ═══════════════════════════════════════════════════════════════════
# 6. HistGen ↔ GigaPath intersection
# ═══════════════════════════════════════════════════════════════════

def compute_intersections(
    histgen_anno: dict,
    histgen_anno712: dict,
    dinov2_slides: Set[str],
    gigapath_slides: Set[str],
) -> dict:
    """Compute overlap between HistGen slides and GigaPath features."""

    # All unique HistGen slides from annotation.json
    hg_slides = set()
    for split in ["train", "val", "test"]:
        for it in histgen_anno[split]:
            hg_slides.add(extract_slide_id(it["id"]))

    # All unique HistGen slides from annotation712_update.json
    hg712_slides = set()
    for split in ["train", "val", "test"]:
        for it in histgen_anno712[split]:
            hg712_slides.add(extract_slide_id(it["id"]))

    # Intersections
    hg_dinov2 = hg_slides & dinov2_slides
    hg712_dinov2 = hg712_slides & dinov2_slides
    hg_gigapath = hg_slides & gigapath_slides
    hg712_gigapath = hg712_slides & gigapath_slides
    dinov2_gigapath = dinov2_slides & gigapath_slides

    return {
        "histgen_annotation_slides": len(hg_slides),
        "histgen_annotation712_slides": len(hg712_slides),
        "dinov2_feature_files": len(dinov2_slides),
        "gigapath_feature_files": len(gigapath_slides),
        "hg_v1_has_dinov2": len(hg_dinov2),
        "hg_v1_missing_dinov2": len(hg_slides - dinov2_slides),
        "hg712_has_dinov2": len(hg712_dinov2),
        "hg712_missing_dinov2": len(hg712_slides - dinov2_slides),
        "hg_v1_has_gigapath": len(hg_gigapath),
        "hg712_has_gigapath": len(hg712_gigapath),
        "dinov2_also_gigapath": len(dinov2_gigapath),
        "dinov2_only": len(dinov2_slides - gigapath_slides),
        "gigapath_only": len(gigapath_slides - dinov2_slides),
        "hg_v1_slides": hg_slides,
        "hg712_slides": hg712_slides,
        "hg_gigapath_set": hg_gigapath,
        "hg712_gigapath_set": hg712_gigapath,
    }


# ═══════════════════════════════════════════════════════════════════
# 7. Available counts by cancer type
# ═══════════════════════════════════════════════════════════════════

def cancer_type_counts(
    gigapath_by_cancer: Dict[str, Set[str]],
    histgen_gigapath_set: Set[str],
) -> dict:
    """For each cancer type, how many HistGen slides have GigaPath features."""
    result = {}
    for cancer, slides in sorted(gigapath_by_cancer.items()):
        overlap = slides & histgen_gigapath_set
        result[cancer] = {
            "total_gigapath": len(slides),
            "in_histgen": len(overlap),
        }
    return result


# ═══════════════════════════════════════════════════════════════════
# 8. Format check
# ═══════════════════════════════════════════════════════════════════

def format_check(gigapath_by_cancer: Dict[str, Set[str]], n: int = 5) -> List[dict]:
    """Randomly load n GigaPath features and report format."""
    # Collect all (cancer, slide) pairs
    all_pairs = []
    for cancer, slides in gigapath_by_cancer.items():
        if cancer == "WSI-VQA":
            for s in slides:
                all_pairs.append((cancer, WSIVQA_GIGAPATH / f"{s}.pt"))
        else:
            for s in slides:
                all_pairs.append((cancer, WSIBENCH_GIGAPATH / cancer / f"{s}.pt"))

    random.seed(42)
    sample = random.sample(all_pairs, min(n, len(all_pairs)))

    results = []
    for cancer, path in sample:
        t = torch.load(path, map_location="cpu")
        info = {
            "file": str(path.relative_to(ROOT)),
            "cancer": cancer,
            "type": type(t).__name__,
        }
        if hasattr(t, "shape"):
            info["shape"] = list(t.shape)
            info["dtype"] = str(t.dtype)
            info["min"] = round(float(t.min()), 4)
            info["max"] = round(float(t.max()), 4)
            info["mean"] = round(float(t.mean()), 4)
            info["file_size_mb"] = round(path.stat().st_size / 1e6, 2)
        elif isinstance(t, dict):
            info["keys"] = list(t.keys())
            for k, v in t.items():
                if hasattr(v, "shape"):
                    info[f"{k}_shape"] = list(v.shape)
        results.append(info)
    return results


# ═══════════════════════════════════════════════════════════════════
# 9. Verify GigaPath → WSI-LLaVA [576, 1024]
# ═══════════════════════════════════════════════════════════════════

def verify_wsillava_format(gigapath_by_cancer: Dict[str, Set[str]]) -> dict:
    """Check all GigaPath features for [576, 1024] compatibility."""
    nonconforming = []
    total = 0
    shapes = Counter()

    for cancer, slides in gigapath_by_cancer.items():
        base_dir = WSIVQA_GIGAPATH if cancer == "WSI-VQA" else WSIBENCH_GIGAPATH / cancer
        for s in slides:
            path = base_dir / f"{s}.pt"
            try:
                t = torch.load(path, map_location="cpu")
                total += 1
                shp = tuple(t.shape) if hasattr(t, "shape") else None
                shapes[str(shp)] += 1
                if shp != (576, 1024):
                    nonconforming.append({
                        "file": str(path.relative_to(ROOT)),
                        "shape": str(shp),
                    })
            except Exception as e:
                nonconforming.append({
                    "file": str(path.relative_to(ROOT)),
                    "error": str(e),
                })

    return {
        "total_checked": total,
        "conforming_576_1024": shapes.get("(576, 1024)", 0),
        "nonconforming": nonconforming,
        "all_shapes": dict(shapes),
        "is_ready_for_wsillava": len(nonconforming) == 0,
    }


# ═══════════════════════════════════════════════════════════════════
# 4. Train–test overlap (patient-level)
# ═══════════════════════════════════════════════════════════════════

def check_train_test_overlap(
    histgen_anno712: dict,
    wsibench: dict,
    intersections: dict,
) -> dict:
    """
    Patient-level overlap between:
      - HistGen train patients vs HistGen test patients
      - HistGen train patients vs WSI-Bench test/test_report patients
    """
    # HistGen patient sets per split (annotation712)
    hg712_patients = {}
    for split in ["train", "val", "test"]:
        pids = set()
        for it in histgen_anno712[split]:
            sid = extract_slide_id(it["id"])
            pids.add(extract_patient_id(sid))
        hg712_patients[split] = pids

    results = {}

    # Internal overlap: HistGen train vs HistGen test
    internal_overlap = hg712_patients["train"] & hg712_patients["test"]
    results["hg712_train_vs_hg712_test"] = {
        "overlap_count": len(internal_overlap),
        "overlap_patients": sorted(internal_overlap)[:20],
        "clean": len(internal_overlap) == 0,
    }

    # HistGen train vs WSI-Bench Test slides
    hg_train_pids = hg712_patients["train"]
    wb_test_pids = wsibench["test_patients"]
    train_vs_wb_test = hg_train_pids & wb_test_pids
    results["hg712_train_vs_wsibench_test"] = {
        "hg_train_patients": len(hg_train_pids),
        "wb_test_patients": len(wb_test_pids),
        "overlap_count": len(train_vs_wb_test),
        "overlap_patients": sorted(train_vs_wb_test)[:30],
    }

    # HistGen train vs WSI-Bench Test_report patients
    wb_tr_pids = wsibench["test_report_patients"]
    train_vs_wb_tr = hg_train_pids & wb_tr_pids
    results["hg712_train_vs_wsibench_test_report"] = {
        "hg_train_patients": len(hg_train_pids),
        "wb_test_report_patients": len(wb_tr_pids),
        "overlap_count": len(train_vs_wb_tr),
        "overlap_patients": sorted(train_vs_wb_tr)[:30],
    }

    return results


# ═══════════════════════════════════════════════════════════════════
# 10. Final manifest
# ═══════════════════════════════════════════════════════════════════

def build_manifest(
    histgen_anno712: dict,
    gigapath_slides: Set[str],
    gigapath_by_cancer: Dict[str, Set[str]],
) -> List[dict]:
    """
    Build final manifest: HistGen slides with GigaPath features,
    annotated with split and cancer type.
    """
    # Build reverse index: slide → cancer
    slide_cancer = {}
    for cancer, slides in gigapath_by_cancer.items():
        for s in slides:
            slide_cancer[s] = cancer

    manifest = []
    for split in ["train", "val", "test"]:
        for it in histgen_anno712[split]:
            sid = extract_slide_id(it["id"])
            if sid in gigapath_slides:
                manifest.append({
                    "slide_id": sid,
                    "patient_id": extract_patient_id(sid),
                    "split": split,
                    "cancer_type": slide_cancer.get(sid, "unknown"),
                    "histgen_id": it["id"],
                })

    return manifest


# ═══════════════════════════════════════════════════════════════════
# dinov2 dependency analysis
# ═══════════════════════════════════════════════════════════════════

def analyze_dinov2_deps() -> dict:
    """Scan codebase for dinov2 references and assess."""
    import subprocess
    result = subprocess.run(
        ["grep", "-rn", "--include=*.py", "-E", r"\bdinov2\b|\bDINOv2\b|dino_v2",
         str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "external_projects")],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    lines = [l.strip() for l in result.stdout.splitlines() if l.strip()]

    # Filter to only dinov2-specific references (exclude this analysis script)
    dinov2_refs = [l for l in lines
                   if "dinov2" in l.lower()
                   and "analyze_data_inventory" not in l]

    # Check dinov2 feature directory size
    dinov2_dir = HISTGEN_DINOV2_DIR
    total_size = 0
    file_count = 0
    if dinov2_dir.exists():
        for f in dinov2_dir.iterdir():
            if f.is_file():
                total_size += f.stat().st_size
                file_count += 1

    # Check what uses dinov2 features
    dpo_scripts = []
    for l in dinov2_refs:
        if "generate_dpo_pairs" in l:
            dpo_scripts.append(l)

    return {
        "references": dinov2_refs,
        "only_in_dpo_scripts": len(dpo_scripts) == len(dinov2_refs),
        "feature_dir": str(dinov2_dir),
        "feature_count": file_count,
        "total_size_gb": round(total_size / 1e9, 2),
        "can_delete_if_gigapath_ready": len(dinov2_refs) <= 2 and all(
            "generate_dpo_pairs" in r for r in dinov2_refs
        ),
    }


# ═══════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════

def main():
    print("=" * 80)
    print("  Comprehensive Data Inventory Analysis")
    print("=" * 80)

    # ── 1. HistGen annotations ──
    print("\n" + "─" * 60)
    print("1. HistGen Annotation & Split Summary")
    print("─" * 60)

    anno, anno712 = load_histgen_annotations()

    for label, a in [("annotation.json", anno), ("annotation712_update.json", anno712)]:
        s = summarize_histgen(a, label)
        print(f"\n  [{label}]")
        for split, info in s.items():
            print(f"    {split}: {info['items']} items, {info['unique_slides']} slides, "
                  f"{info['unique_patients']} patients"
                  f"{f', {info['patients_with_multi_slides']} patients w/ multi slides' if info['patients_with_multi_slides'] else ''}")

    # ── 2. TCGA ID normalization examples ──
    print("\n" + "─" * 60)
    print("2. TCGA Slide ID → Patient ID Normalization")
    print("─" * 60)
    examples = [
        "TCGA-A7-A6VW-01Z-00-DX1.1BC4790C-DB45-4A3D-9C97-92C92C03FF60",
        "TCGA-05-4244-01Z-00-DX1.d4ff32cd-38cf-40ea-8213-45c2b100ac01",
        "TCGA-BRCA/TCGA-BH-A18U-01Z-00-DX1.63940315-59BC-462B-87A8-2BBB33C9503E.pt",
    ]
    for e in examples:
        sid = extract_slide_id(e)
        pid = extract_patient_id(sid)
        print(f"    {e[:60]}...")
        print(f"      → slide_id: {sid}")
        print(f"      → patient_id: {pid}")

    # ── 3. WSI-Bench IDs ──
    print("\n" + "─" * 60)
    print("3. WSI-Bench Train / Test / Test_report ID Summary")
    print("─" * 60)

    wsibench = load_wsibench_ids()
    for k in ["train_slides", "test_slides", "test_report_slides", "eval_slides"]:
        v = wsibench[k]
        pids = wsibench.get(k.replace("_slides", "_patients"), set())
        print(f"    {k}: {len(v)} slides, {len(pids)} patients")

    # ── 5. GigaPath inventory ──
    print("\n" + "─" * 60)
    print("5. GigaPath Feature Library Inventory")
    print("─" * 60)

    gigapath = load_gigapath_inventory()
    print(f"    Total files: {gigapath['total_files']}")
    print(f"    Total unique slides: {len(gigapath['all_slides'])}")
    print(f"    Total unique patients: {len(gigapath['all_patients'])}")
    print(f"\n    By cancer type:")
    for cancer, slides in gigapath["by_cancer"].items():
        print(f"      {cancer:20s}: {len(slides):5d} slides")

    # ── 6. Intersections ──
    print("\n" + "─" * 60)
    print("6. HistGen ↔ GigaPath Feature Intersection")
    print("─" * 60)

    # Load dinov2 slide list
    dinov2_slides = {pt.stem for pt in HISTGEN_DINOV2_DIR.glob("*.pt")}
    intersections = compute_intersections(
        anno, anno712, dinov2_slides, gigapath["all_slides"]
    )
    print(f"    HistGen (annotation.json): {intersections['histgen_annotation_slides']} slides")
    print(f"    HistGen (annotation712_update.json): {intersections['histgen_annotation712_slides']} slides")
    print(f"    DINOv2 features on disk: {intersections['dinov2_feature_files']}")
    print(f"    GigaPath features on disk: {intersections['gigapath_feature_files']}")
    print()
    print(f"    annotation.json slides with DINOv2:  {intersections['hg_v1_has_dinov2']}")
    print(f"    annotation712 slides with DINOv2:    {intersections['hg712_has_dinov2']}")
    print(f"    annotation.json slides with GigaPath: {intersections['hg_v1_has_gigapath']}")
    print(f"    annotation712 slides with GigaPath:   {intersections['hg712_has_gigapath']}")
    print()
    print(f"    DINOv2 ∩ GigaPath (features for same slide): {intersections['dinov2_also_gigapath']}")
    print(f"    DINOv2-only (no GigaPath counterpart):        {intersections['dinov2_only']}")
    print(f"    GigaPath-only (no DINOv2 counterpart):        {intersections['gigapath_only']}")

    # ── 4. Train–test overlap ──
    print("\n" + "─" * 60)
    print("4. Patient-Level Train–Test Overlap")
    print("─" * 60)

    overlap = check_train_test_overlap(anno712, wsibench, intersections)
    for check, info in overlap.items():
        print(f"\n    {check}:")
        print(f"      overlap: {info['overlap_count']} patients")
        clean = info.get("clean")
        if clean is not None:
            status = "✓ CLEAN" if clean else "✗ OVERLAP FOUND!"
            print(f"      status: {status}")
        if info["overlap_count"] > 0 and info["overlap_count"] <= 30:
            print(f"      patients: {info['overlap_patients']}")

    # ── 7. Cancer type counts ──
    print("\n" + "─" * 60)
    print("7. Available Counts by Cancer Type (HistGen ∩ GigaPath)")
    print("─" * 60)

    ct = cancer_type_counts(gigapath["by_cancer"], intersections["hg_gigapath_set"])
    ct712 = cancer_type_counts(gigapath["by_cancer"], intersections["hg712_gigapath_set"])

    total_avail = 0
    total_avail712 = 0
    for cancer in ct:
        info = ct[cancer]
        info712 = ct712[cancer]
        total_avail += info["in_histgen"]
        total_avail712 += info712["in_histgen"]
        bar = "█" * min(info["in_histgen"], 50)
        if info["in_histgen"] > 0:
            print(f"    {cancer:20s}: {info['in_histgen']:4d}/{info['total_gigapath']:4d} in HistGen v1 "
                  f"({info712['in_histgen']:4d} in v712) {bar}")
    print(f"    {'─' * 60}")
    print(f"    {'TOTAL':20s}: {total_avail:4d} (v1) / {total_avail712:4d} (v712)")

    # ── 8. Format check (random 5) ──
    print("\n" + "─" * 60)
    print("8. Random GigaPath Feature Format Check (5 samples)")
    print("─" * 60)

    format_results = format_check(gigapath["by_cancer"], n=5)
    for r in format_results:
        print(f"\n    {r['cancer']}: {Path(r['file']).name}")
        print(f"      shape={r.get('shape')}, dtype={r.get('dtype')}, "
              f"size={r.get('file_size_mb')} MB")
        print(f"      min={r.get('min')}, max={r.get('max')}, mean={r.get('mean')}")

    # ── 9. WSI-LLaVA format verification ──
    print("\n" + "─" * 60)
    print("9. GigaPath → WSI-LLaVA [576, 1024] Verification")
    print("─" * 60)

    verify = verify_wsillava_format(gigapath["by_cancer"])
    print(f"    Total checked: {verify['total_checked']}")
    print(f"    Shape = (576, 1024): {verify['conforming_576_1024']}")
    print(f"    All shapes seen: {verify['all_shapes']}")
    print(f"    Ready for WSI-LLaVA: {'✓ YES' if verify['is_ready_for_wsillava'] else '✗ NO'}")
    if verify["nonconforming"]:
        print(f"    Non-conforming files:")
        for nc in verify["nonconforming"]:
            print(f"      {nc}")

    # ── 10. Final manifest ──
    print("\n" + "─" * 60)
    print("10. Final Manifest")
    print("─" * 60)

    manifest = build_manifest(anno712, gigapath["all_slides"], gigapath["by_cancer"])
    manifest_by_split = defaultdict(list)
    for m in manifest:
        manifest_by_split[m["split"]].append(m)

    for split in ["train", "val", "test"]:
        items = manifest_by_split[split]
        cancer_breakdown = Counter(m["cancer_type"] for m in items)
        print(f"\n    {split}: {len(items)} slides with GigaPath features")
        for c, n in cancer_breakdown.most_common():
            print(f"      {c}: {n}")

    # Save manifest
    manifest_path = ROOT / "data" / "histgen_gigapath_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"\n    Manifest saved to: {manifest_path}")

    # ── dinov2 dependency ──
    print("\n" + "─" * 60)
    print("  DINOv2 Dependency & Cleanup Assessment")
    print("─" * 60)

    dinov2_info = analyze_dinov2_deps()
    print(f"    DINOv2 feature dir: {dinov2_info['feature_dir']}")
    print(f"    Files: {dinov2_info['feature_count']}")
    print(f"    Total size: {dinov2_info['total_size_gb']} GB")
    print(f"\n    Code references to 'dinov2':")
    for ref in dinov2_info["references"]:
        print(f"      {ref}")
    print(f"\n    Is dinov2 ONLY used in DPO scripts? {dinov2_info['only_in_dpo_scripts']}")
    print(f"    Can delete dinov2 if GigaPath migration is complete? {dinov2_info['can_delete_if_gigapath_ready']}")

    if dinov2_info['can_delete_if_gigapath_ready']:
        print(f"\n    ✓ DINOv2 features ({dinov2_info['total_size_gb']} GB) can be safely deleted.")
        print(f"      They are only referenced in DPO generation scripts which can be")
        print(f"      updated to use GigaPath features instead.")
        print(f"\n      To clean up:")
        print(f"        rm -rf {dinov2_info['feature_dir']}")
        print(f"        Update HISTGEN_FEAT in scripts/generate_dpo_pairs.py")
        print(f"        Update HISTGEN_FEAT in scripts/generate_dpo_pairs_auto.py")
    else:
        print(f"\n    ⚠ DINOv2 has dependencies beyond DPO scripts — review before deleting.")

    # ── Summary ──
    print("\n" + "=" * 80)
    print("  SUMMARY")
    print("=" * 80)
    train_test_status = '✗ FOUND' if overlap['hg712_train_vs_hg712_test']['overlap_count'] > 0 else '✓ CLEAN'
    wsillava_status = '✓ YES' if verify['is_ready_for_wsillava'] else '✗ NO'
    if dinov2_info['can_delete_if_gigapath_ready']:
        dinov2_status = '✓ YES ({:.1f} GB)'.format(dinov2_info['total_size_gb'])
    else:
        dinov2_status = '✗ Review needed'

    print(f"""
    HistGen v1 (annotation.json):          {intersections['histgen_annotation_slides']} slides
    HistGen v712 (annotation712_update):   {intersections['histgen_annotation712_slides']} slides
    DINOv2 features on disk:               {intersections['dinov2_feature_files']}
    GigaPath features on disk:             {intersections['gigapath_feature_files']}

    HistGen ∩ GigaPath (v1):               {intersections['hg_v1_has_gigapath']} slides
    HistGen ∩ GigaPath (v712):             {intersections['hg712_has_gigapath']} slides

    Train–Test patient overlap:            {train_test_status}
    GigaPath → [576, 1024] ready:          {wsillava_status}
    DINOv2 cleanup safe:                   {dinov2_status}

    Manifest: {manifest_path}
    """)

    return 0


if __name__ == "__main__":
    sys.exit(main())
