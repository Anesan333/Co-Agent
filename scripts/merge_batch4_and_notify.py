#!/usr/bin/env python3
"""等待第四批完成，合并结果，通知用户。"""
import json, os, time, sys

ALL_PATH = "/workspace/yuyu/results/histgen_dpo_v2/dpo_train_all.json"
BATCH_PATH = "/workspace/yuyu/results/histgen_dpo_v2/dpo_train.json"
PID = 1887013

# 等待进程结束
print(f"Waiting for PID {PID} to finish...")
while True:
    try:
        os.kill(PID, 0)
        time.sleep(30)
    except OSError:
        print("Process finished!")
        break

# 合并
existing = []
if os.path.exists(ALL_PATH):
    with open(ALL_PATH) as f:
        existing = json.load(f)

with open(BATCH_PATH) as f:
    new_data = json.load(f)

seen_ids = set()
for item in existing:
    seen_ids.add(item.get("metadata", {}).get("question_id", ""))

merged = list(existing)
added = 0
for item in new_data:
    qid = item.get("metadata", {}).get("question_id", "")
    if qid not in seen_ids:
        merged.append(item)
        seen_ids.add(qid)
        added += 1

with open(ALL_PATH, "w") as f:
    json.dump(merged, f, ensure_ascii=False)

std_path = ALL_PATH.replace(".json", "_std.json")
with open(std_path, "w") as f:
    json.dump(merged, f, ensure_ascii=False)

print(f"Merge complete: {len(existing)} + {added} = {len(merged)} total")
print(f"Batch 4 produced: {len(new_data)} pairs (from {len(new_data)} samples)")
print(f"Total in dpo_train_all.json: {len(merged)}")

# 输出供通知使用
with open("/workspace/yuyu/results/histgen_dpo_v2/.batch4_summary.txt", "w") as f:
    f.write(f"第四批完成: {len(new_data)} 对\n")
    f.write(f"累计: {len(merged)} 对\n")
    f.write(f"距2000还差: {max(0, 2000 - len(merged))} 对\n")
