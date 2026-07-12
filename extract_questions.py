"""
extract_questions.py — 从 WSI-Bench 标注文件中提取问题，生成 questions/ JSONL 文件。
输出格式适配 WSI-Agents 的输入格式: {"question_id": ..., "prompt": ...}
按任务类型分文件：Morphology, Diagnosis, Treatment, Report, Stage, Subtype, Prognosis, etc.
"""

import json
import os
import ast
from collections import defaultdict

DATA_DIR = "."
OUT_DIR = "questions"
TRAIN_FILE = os.path.join(DATA_DIR, "WSI-Bench-train.json")
OPEN_FILE = os.path.join(DATA_DIR, "WSI-Bench-open-question.jsonl")

# 任务类型 → 输出文件名 映射
TASK_MAP = {
    "Morphology": "Morphology.jsonl",
    "MorDetail": "MorDetail.jsonl",
    "Diagnosis": "Diagnosis.jsonl",
    "Treatment": "Treatment.jsonl",
    "Report": "Report.jsonl",
    "Stage": "Stage.jsonl",
    "Subtype": "Subtype.jsonl",
    "Prognosis": "Prognosis.jsonl",
    "Conversation": "Report.jsonl",  # merge into Report
}


def extract_task_type(question_id: str) -> str:
    """从 question_id 提取任务类型."""
    if question_id.startswith("Conversation_"):
        return "Conversation"
    parts = question_id.split("_", 1)
    return parts[0]


def parse_conversations(conv):
    """解析 conversations 字段，提取 human prompt 和 gpt answer."""
    if isinstance(conv, str):
        try:
            conv = ast.literal_eval(conv)
        except Exception:
            return None, None
    if not isinstance(conv, list) or len(conv) < 2:
        return None, None
    human_val = None
    gpt_val = None
    for turn in conv:
        role = turn.get("from", "")
        if role == "human":
            human_val = turn.get("value", "").replace("<image>\n", "").replace("<image>", "")
        elif role == "gpt":
            gpt_val = turn.get("value", "")
    return human_val, gpt_val


def extract_train():
    """从 WSI-Bench-train.json 提取训练集问题."""
    print(f"Loading {TRAIN_FILE}...")
    with open(TRAIN_FILE, "r") as f:
        data = json.load(f)
    print(f"  {len(data)} items loaded")

    task_questions = defaultdict(list)

    for item in data:
        qid = item["id"]
        task = extract_task_type(qid)
        human_prompt, gpt_answer = parse_conversations(item.get("conversations", []))

        if human_prompt is None:
            continue

        task_questions[task].append({
            "question_id": qid,
            "prompt": human_prompt,
            "answer": gpt_answer,
            "image": item.get("image", ""),
        })

    return task_questions


def extract_open_test():
    """从 WSI-Bench-open-question.jsonl 提取开放测试集."""
    print(f"Loading {OPEN_FILE}...")
    test_items = []
    with open(OPEN_FILE, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            task = obj.get("metadata", "Unknown")
            test_items.append({
                "question_id": obj["question_id"],
                "prompt": obj["question"],
                "answer": obj.get("T-answer", ""),
                "image": obj.get("image", ""),
                "task": task,
            })
    print(f"  {len(test_items)} test items loaded")
    return test_items


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # 提取训练集问题
    train_data = extract_train()
    total_train = 0
    for task, items in sorted(train_data.items()):
        fname = TASK_MAP.get(task)
        if fname is None:
            fname = f"{task}.jsonl"
        fpath = os.path.join(OUT_DIR, fname)

        # append mode for shared files (e.g. Conversation → Report)
        mode = "a" if os.path.exists(fpath) else "w"
        with open(fpath, mode) as f:
            for item in items:
                # 保存完整 item (含 answer 用于后续评估)
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(f"  {task}: {len(items)} questions → {fname}")
        total_train += len(items)
    print(f"Total train questions: {total_train}")

    # 提取测试集
    test_data = extract_open_test()
    test_fpath = os.path.join(OUT_DIR, "Test.jsonl")
    with open(test_fpath, "w") as f:
        for item in test_data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"Test questions: {len(test_data)} → Test.jsonl")

    # 生成一个合并的评测集（测试集 + 训练集采样，用于 MLLM 生成）
    # 测试集全用 + 从训练集每类采样最多 200 条用于评测
    print("\nGenerating evaluation subset...")
    eval_items = list(test_data)

    # 从训练数据中采样
    for task, items in train_data.items():
        sample_n = min(200, len(items))
        sampled = items[-sample_n:]  # 取最后 sample_n 条
        eval_items.extend(sampled)

    eval_fpath = os.path.join(OUT_DIR, "Eval.jsonl")
    with open(eval_fpath, "w") as f:
        for item in eval_items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"Eval subset: {len(eval_items)} questions → Eval.jsonl")

    # 输出统计
    print("\n=== Summary ===")
    print(f"Files in {OUT_DIR}/:")
    for fname in sorted(os.listdir(OUT_DIR)):
        fpath = os.path.join(OUT_DIR, fname)
        with open(fpath) as f:
            count = sum(1 for _ in f)
        print(f"  {fname}: {count} questions")


if __name__ == "__main__":
    main()
