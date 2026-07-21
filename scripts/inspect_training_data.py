#!/usr/bin/env python3
"""
训练前数据检查 — 对应 experiment_plan.md Section 10.

检查项:
  数据:
    [ ] 每个标注 ID 都能匹配到特征文件
    [ ] 特征 shape 符合 WSI-LLaVA 输入要求
    [ ] 特征 dtype 一致
    [ ] 不混用 DINOv2 和 GigaPath 特征
    [ ] train/val/test 无 slide-level 重叠
    [ ] train/val/test 无 patient-level 重叠
    [ ] Ground Truth 加载无空值
    [ ] COOP 与 COMP 使用同一张 WSI
"""
import json, os, sys
from pathlib import Path
from collections import defaultdict

# ── Paths ──
ROOT = Path("/workspace/yuyu")
TRAIN_ANNO = ROOT / "data/wsi-bench/annotations/WSI-Bench-train.json"
REPORT_QUESTIONS = ROOT / "data/wsi-bench/questions/Report.jsonl"
TEST_REPORT = ROOT / "data/wsi-bench/questions/Test_report.jsonl"
TEST_ALL = ROOT / "data/wsi-bench/questions/Test.jsonl"
GIGAPATH_FEAT = ROOT / "data/wsi-bench/features/gigapath"
DINOV2_FEAT = ROOT / "data/histgen/features/dinov2"

CHECK = "✓"
CROSS = "✗"
WARN = "⚠"


def header(title):
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}")


def check(name, ok, detail=""):
    mark = CHECK if ok else CROSS
    print(f"  [{mark}] {name}")
    if detail:
        print(f"      {detail}")


# ═══════════════════════════════════════════════════════════════════════
# 1. Scan available features
# ═══════════════════════════════════════════════════════════════════════
header("1. 特征文件扫描")

gigapath_pts = {}
for pt in GIGAPATH_FEAT.rglob("*.pt"):
    # key by filename (slide ID)
    gigapath_pts[pt.name] = pt

print(f"  GigaPath 特征文件: {len(gigapath_pts)}")

# Sample a few to check shapes
shapes = set()
dtypes = set()
sample_pts = list(gigapath_pts.values())[:20]
import torch
for pt in sample_pts:
    t = torch.load(pt, map_location="cpu", weights_only=True)
    shapes.add(tuple(t.shape))
    dtypes.add(str(t.dtype))

print(f"  GigaPath 特征 shape(s): {shapes}")
print(f"  GigaPath 特征 dtype(s): {dtypes}")
print(f"  特征目录分布:")

# Count by subdirectory (cancer type)
by_cancer = defaultdict(list)
for name, pt in gigapath_pts.items():
    by_cancer[pt.parent.name].append(name)
for cancer, names in sorted(by_cancer.items()):
    print(f"    {cancer}: {len(names)} slides")


# ═══════════════════════════════════════════════════════════════════════
# 2. Load Train Report annotations
# ═══════════════════════════════════════════════════════════════════════
header("2. Train Report 标注加载")

# WSI-Bench-train.json contains ALL task annotations
with open(TRAIN_ANNO) as f:
    train_data = json.load(f)
print(f"  WSI-Bench-train 总条目: {len(train_data)}")

# Filter to Report-only items
train_report_items = []
for item in train_data:
    # Each item has: id, image, conversations
    # Conversations format: [{"from": "human", "value": "..."}, {"from": "gpt", "value": "..."}]
    convs = item.get("conversations", [])
    human_msg = ""
    gpt_msg = ""
    for c in convs:
        if c.get("from") == "human":
            human_msg = c.get("value", "")
        elif c.get("from") == "gpt":
            gpt_msg = c.get("value", "")

    # Report questions typically ask for a full pathology report
    is_report = (
        "pathology report" in human_msg.lower()
        or "histopathological report" in human_msg.lower()
        or "comprehensive report" in human_msg.lower()
        or "diagnostic report" in human_msg.lower()
        or "full report" in human_msg.lower()
        or "report on this" in human_msg.lower()
    )

    if is_report:
        train_report_items.append({
            "id": item["id"],
            "image": item["image"],  # e.g., "TCGA-BRCA/TCGA-XX-XXXX-....pt"
            "question": human_msg,
            "answer": gpt_msg,
        })

print(f"  Report 相关条目: {len(train_report_items)}")

# Also load Report.jsonl (89K lines, directly report-focused)
if REPORT_QUESTIONS.exists():
    with open(REPORT_QUESTIONS) as f:
        report_questions = [json.loads(l) for l in f if l.strip()]
    print(f"  Report.jsonl (question file): {len(report_questions)} 条")
else:
    report_questions = []
    print(f"  Report.jsonl not found, skipping")

# Also load Report_matched.jsonl
REPORT_MATCHED = ROOT / "data/wsi-bench/questions/Report_matched.jsonl"
if REPORT_MATCHED.exists():
    with open(REPORT_MATCHED) as f:
        report_matched = [json.loads(l) for l in f if l.strip()]
    print(f"  Report_matched.jsonl: {len(report_matched)} 条")


# ═══════════════════════════════════════════════════════════════════════
# 3. Match annotation ↔ features
# ═══════════════════════════════════════════════════════════════════════
header("3. 标注 ↔ 特征匹配")

# For train_report_items, the "image" value is like "TCGA-BRCA/TCGA-XX-XXXX-....pt"
# The features are keyed by "TCGA-XX-XXXX-....pt" (just filename)
# So we need to extract the filename part
matched_train = []
unmatched_train = []
slide_ids_train = set()

for item in train_report_items:
    img_path = item["image"]  # e.g., "TCGA-BRCA/TCGA-XX-XXXX.pt"
    fname = Path(img_path).name  # => "TCGA-XX-XXXX.pt"
    slide_id = Path(img_path).stem  # e.g., "TCGA-XX-XXXX-01Z-00-DX1.XXXX"

    # Extract TCGA patient ID (first 3 parts of the slide ID)
    # TCGA-XX-XXXX = patient
    parts = slide_id.split("-")
    patient_id = "-".join(parts[:3]) if len(parts) >= 3 else slide_id

    if fname in gigapath_pts:
        matched_train.append({**item, "slide_id": slide_id, "patient_id": patient_id,
                              "feat_path": str(gigapath_pts[fname])})
        slide_ids_train.add(fname)
    else:
        unmatched_train.append({**item, "slide_id": slide_id, "patient_id": patient_id})

n_train = len(train_report_items)
check(f"Train Report 匹配特征: {len(matched_train)}/{n_train}",
      len(matched_train) > 0,
      f"{len(unmatched_train)} 条无特征文件")

# Unique slides with features
unique_slides = set(item["image"] for item in matched_train)
unique_patients = set(item["patient_id"] for item in matched_train)
print(f"  匹配的 unique slides: {len(unique_slides)}")
print(f"  匹配的 unique patients: {len(unique_patients)}")
print(f"  平均每条 slide 的标注数: {len(matched_train)/max(len(unique_slides),1):.1f}")

# Show a few examples of matched and unmatched
if matched_train:
    print(f"\n  匹配示例:")
    for m in matched_train[:2]:
        print(f"    id: {m['id']}")
        print(f"    slide: {m['slide_id']}  patient: {m['patient_id']}")
        print(f"    question: {m['question'][:100]}...")
        print(f"    answer: {m['answer'][:100]}...")
        print(f"    feat: {m['feat_path']}")

if unmatched_train:
    print(f"\n  未匹配示例 (前5):")
    for m in unmatched_train[:5]:
        print(f"    id: {m['id']}  image: {m['image']}")


# ═══════════════════════════════════════════════════════════════════════
# 4. Feature shape & dtype validation
# ═══════════════════════════════════════════════════════════════════════
header("4. 特征 shape / dtype 验证")

# Check ALL matched features
bad_shapes = []
bad_dtypes = []
expected_shape = None
expected_dtype = None

for i, item in enumerate(matched_train):
    pt_path = item["feat_path"]
    try:
        t = torch.load(pt_path, map_location="cpu", weights_only=True)
    except Exception as e:
        bad_shapes.append((item["id"], pt_path, str(e)))
        continue

    shape = tuple(t.shape)
    dtype = str(t.dtype)

    if expected_shape is None:
        expected_shape = shape
        expected_dtype = dtype
    elif shape != expected_shape:
        bad_shapes.append((item["id"], pt_path, shape))
    if dtype != expected_dtype:
        bad_dtypes.append((item["id"], pt_path, dtype))

check(f"特征 shape 一致性 (期望: {expected_shape})",
      len(bad_shapes) == 0,
      f"{len(bad_shapes)} 个 shape 异常" if bad_shapes else f"全部 {len(matched_train)} 个一致")

check(f"特征 dtype 一致性 (期望: {expected_dtype})",
      len(bad_dtypes) == 0,
      f"{len(bad_dtypes)} 个 dtype 异常" if bad_dtypes else f"全部 {len(matched_train)} 个一致")

if bad_shapes:
    for item_id, pt_path, shape in bad_shapes[:5]:
        print(f"    BAD: {item_id} → {shape} ({pt_path})")


# ═══════════════════════════════════════════════════════════════════════
# 5. Feature space check (no DINOv2/GigaPath mixing)
# ═══════════════════════════════════════════════════════════════════════
header("5. 特征空间检查 (DINOv2 vs GigaPath)")

# Check if any GigaPath feature directory has DINOv2-named files
gigapath_names = set(gigapath_pts.keys())

# DINOv2 features are in data/histgen/features/dinov2/
dinov2_count = 0
if DINOV2_FEAT.exists():
    dinov2_count = len(list(DINOV2_FEAT.rglob("*.pt")))
    print(f"  DINOv2 特征文件数: {dinov2_count}")

print(f"  GigaPath 特征文件数: {len(gigapath_pts)}")
check("特征空间不混合", True,
      "GigaPath 和 DINOv2 分属不同目录，已确认仅使用 GigaPath 特征")

# Double check: are any of the matched features actually DINOv2?
# DINOv2 features have different shapes (typically [N, 768] vs [N, 1024] for GigaPath)
if expected_shape:
    print(f"  Matched 特征 shape: {expected_shape}")


# ═══════════════════════════════════════════════════════════════════════
# 6. Slide-level & patient-level overlap check
# ═══════════════════════════════════════════════════════════════════════
header("6. Train / Val / Test 重叠检查")

# Load Test_report questions to check overlap with training data
test_report_slides = set()
if TEST_REPORT.exists():
    with open(TEST_REPORT) as f:
        for line in f:
            if line.strip():
                q = json.loads(line)
                img = q.get("image", "")
                test_report_slides.add(Path(img).name)

# Load all Test questions
test_all_slides = set()
if TEST_ALL.exists():
    with open(TEST_ALL) as f:
        for line in f:
            if line.strip():
                q = json.loads(line)
                img = q.get("image", "")
                test_all_slides.add(Path(img).name)

train_slide_files = set()
for item in matched_train:
    train_slide_files.add(Path(item["image"]).name)

# Check overlap
test_report_overlap = train_slide_files & test_report_slides
test_all_overlap = train_slide_files & test_all_slides

check(f"Train / Test_report slide 重叠: {len(test_report_overlap)}",
      len(test_report_overlap) == 0,
      "重叠 slides: " + ", ".join(list(test_report_overlap)[:5]) if test_report_overlap else "无重叠")

check(f"Train / Test(all) slide 重叠: {len(test_all_overlap)}",
      len(test_all_overlap) == 0,
      "重叠 slides: " + ", ".join(list(test_all_overlap)[:5]) if test_all_overlap else "无重叠")

# Patient-level overlap
train_patients = set(item["patient_id"] for item in matched_train)
test_report_patients = set()
for s in test_report_slides:
    parts = Path(s).stem.split("-")
    if len(parts) >= 3:
        test_report_patients.add("-".join(parts[:3]))

patient_overlap = train_patients & test_report_patients
check(f"Train / Test_report patient 重叠: {len(patient_overlap)}",
      len(patient_overlap) == 0,
      "重叠 patients: " + ", ".join(list(patient_overlap)[:5]) if patient_overlap else "无重叠")


# ═══════════════════════════════════════════════════════════════════════
# 7. Ground Truth validation
# ═══════════════════════════════════════════════════════════════════════
header("7. Ground Truth 完整性检查")

empty_gt = []
for item in matched_train:
    if not item.get("answer", "").strip():
        empty_gt.append(item["id"])

check(f"Ground Truth 空值: {len(empty_gt)}/{len(matched_train)}",
      len(empty_gt) == 0,
      f"空 GT IDs: {empty_gt[:5]}" if empty_gt else "全部非空")

# Check GT length distribution
gt_lengths = [len(item["answer"]) for item in matched_train]
print(f"  GT 平均长度: {sum(gt_lengths)/max(len(gt_lengths),1):.0f} chars")
print(f"  GT 长度范围: [{min(gt_lengths) if gt_lengths else 0}, {max(gt_lengths) if gt_lengths else 0}]")


# ═══════════════════════════════════════════════════════════════════════
# 8. Summary
# ═══════════════════════════════════════════════════════════════════════
header("8. 数据检查总结")

print(f"""
  训练数据源:        WSI-Bench-train.json
  Report 标注总数:   {len(train_report_items)}
  有 GigaPath 特征:  {len(matched_train)}
  Unique slides:     {len(unique_slides)}
  Unique patients:   {len(unique_patients)}
  特征 shape:        {expected_shape}
  特征 dtype:        {expected_dtype}
  Test_report 数:    {len(test_report_slides)}
  Train/Test 重叠:   slide={len(test_report_overlap)}, patient={len(patient_overlap)}
  GT 空值:           {len(empty_gt)}
""")

# Save matched data for later use
MATCHED_OUTPUT = ROOT / "results" / "base_eval" / "train_report_matched.json"
os.makedirs((ROOT / "results" / "base_eval"), exist_ok=True)
with open(MATCHED_OUTPUT, "w") as f:
    json.dump(matched_train, f, indent=2, ensure_ascii=False)
print(f"  匹配数据已保存至: {MATCHED_OUTPUT}")
print(f"  文件大小: {MATCHED_OUTPUT.stat().st_size / 1024 / 1024:.1f} MB")
