#!/usr/bin/env python3
"""
Multi-Agent Comparison on Report Task (208 questions)
Strictly follows base.py → coop_agents.py / comp_agent.py architecture.

Backends: WSI-LLaVA (primary)
Modes: COOP (4-agent) vs COMP (single agent)
Metric: ACC uses ROUGE-L >= 0.40 threshold
"""
import json, os, sys, time, argparse
from pathlib import Path
from collections import defaultdict

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# WSI-LLaVA imports
_llava_root = "/workspace/jhsheng/WSI-LLaVA-main/WSI_LLAVA"
sys.path.insert(0, _llava_root)

from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
from llava.conversation import conv_templates
from llava.model.builder import load_pretrained_model
from llava.utils import disable_torch_init
from llava.mm_utils import tokenizer_image_token, get_model_name_from_path
from llava.allocator import Allocator

from evaluate import (compute_bleu1, compute_bleu4, compute_rouge_l, compute_meteor, compute_accuracy)

# ===================================================================
# Config
# ===================================================================
MODEL_PATH = "/workspace/wph/WSI-Bench/wsi-llava-model"
FEATURE_DIR = "."
QUESTION_FILE = "questions/Test_report.jsonl"
TEMPERATURE = 0.2

# ===================================================================
# WSI-LLaVA Agent — follows base.py BaseAgent pattern
# ===================================================================
class WSILLaVABaseAgent:
    """WSI-LLaVA model wrapped as a multi-agent compatible base.
    Follows base.py BaseAgent.generate() interface:
        agent.generate(features, context, **kwargs) → str
    """

    def __init__(self, model, tokenizer, role_prompt: str, device="cuda"):
        self.model = model
        self.tokenizer = tokenizer
        self.role_prompt = role_prompt
        self.device = device

    def generate(self, features, context: str, **kwargs) -> str:
        max_tokens = kwargs.get("max_new_tokens", 300)
        temperature = kwargs.get("temperature", TEMPERATURE)

        if isinstance(features, str):
            image = torch.load(features, map_location="cpu", weights_only=True)
        else:
            image = features
        image = image.unsqueeze(0).half().cuda()

        prompt = f"{self.role_prompt}\n\n{context}"
        qs = DEFAULT_IMAGE_TOKEN + '\n' + prompt
        conv = conv_templates["llava_v1"].copy()
        conv.append_message(conv.roles[0], qs)
        conv.append_message(conv.roles[1], None)
        prompt_text = conv.get_prompt()

        input_ids = tokenizer_image_token(
            prompt_text, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt'
        ).unsqueeze(0).cuda()

        with torch.inference_mode():
            output_ids = self.model.generate(
                input_ids, images=image,
                image_sizes=[image.size()],
                do_sample=(temperature > 0),
                temperature=temperature,
                top_p=0.9, num_beams=1,
                no_repeat_ngram_size=3,
                max_new_tokens=max_tokens,
                use_cache=True,
            )
        return self.tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()


# ===================================================================
# Cooperative Pipeline — follows coop_agents.py pattern
# ===================================================================
class CooperativePipeline:
    """4-agent cooperative pipeline using WSILLaVABaseAgent.
    Structure: GeneralScanning → LesionAnalysis → DiffDiagnosis → Report
    Matches coop_agents.py CooperativePipeline architecture.
    """

    ROLE_PROMPTS = {
        "scan": (
            "You are a pathology screening specialist. Examine this H&E-stained slide and concisely describe: "
            "(1) tissue type and architecture, (2) cellularity and stromal pattern, "
            "(3) any pathological abnormalities. Be factual and specific."
        ),
        "analysis": (
            "You are a lesion analysis specialist. Provide detailed microscopic findings: "
            "nuclear features (size, pleomorphism, chromatin, nucleoli), cytoplasmic features, "
            "architectural pattern (solid, glandular, papillary, trabecular), "
            "mitotic activity, necrosis, desmoplasia, and tumor-infiltrating lymphocytes. "
            "Use standard pathology descriptors."
        ),
        "diagnosis": (
            "You are a differential diagnosis specialist. Synthesize into: "
            "(1) Most likely diagnosis with supporting features, "
            "(2) Differential diagnoses ranked by probability, "
            "(3) Key distinguishing features for each."
        ),
        "report": (
            "You are a senior attending pathologist. Write a comprehensive pathology report with: "
            "MICROSCOPIC DESCRIPTION (tissue architecture, cytologic features, stromal findings) and "
            "DIAGNOSIS (final impression with grade, subtype, and key prognostic indicators). "
            "Use CAP/ASCO standard terminology."
        ),
    }

    def __init__(self, model, tokenizer, device="cuda"):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device

    def run(self, features, initial_context: str) -> str:
        T = TEMPERATURE
        tok = dict(max_new_tokens=200, temperature=T)

        # Agent 1: General Scanning
        agent = WSILLaVABaseAgent(self.model, self.tokenizer, self.ROLE_PROMPTS["scan"], self.device)
        scan = agent.generate(features, initial_context, **tok)

        # Agent 2: Lesion Analysis
        agent.role_prompt = self.ROLE_PROMPTS["analysis"]
        analysis = agent.generate(features,
            f"Screening findings: {scan}\n\nProvide detailed microscopic analysis.",
            max_new_tokens=250, temperature=T)

        # Agent 3: Differential Diagnosis
        agent.role_prompt = self.ROLE_PROMPTS["diagnosis"]
        diag = agent.generate(features,
            f"Lesion analysis: {analysis}\n\nProvide differential diagnosis.",
            max_new_tokens=250, temperature=T)

        # Agent 4: Final Report (longer output)
        agent.role_prompt = self.ROLE_PROMPTS["report"]
        final = agent.generate(features,
            f"Diagnostic workup: {diag}\n\nOriginal question: {initial_context}\n\nWrite the final pathology report.",
            max_new_tokens=400, temperature=T)

        return final


# ===================================================================
# Competitive Agent — follows comp_agent.py OmniPathologistAgent pattern
# ===================================================================
class OmniPathologistAgent(WSILLaVABaseAgent):
    """Single agent end-to-end — follows comp_agent.py pattern."""

    def __init__(self, model, tokenizer, device="cuda"):
        super().__init__(model, tokenizer, (
            "You are a Senior Attending Pathologist with 30 years of experience. "
            "Provide a holistic, end-to-end diagnosis directly from the slide features. "
            "Produce a comprehensive pathology report with MICROSCOPIC DESCRIPTION "
            "(tissue architecture, cytologic features, stromal findings, mitotic activity, necrosis) and "
            "DIAGNOSIS (impression with grade, subtype, differential considerations). "
            "Use CAP/ASCO standard pathology terminology."
        ), device)


# ===================================================================
# Helpers
# ===================================================================
def load_questions(fp):
    with open(fp) as f:
        return [json.loads(l) for l in f if l.strip()]

def build_pt_index(d):
    idx = {}
    for pt in Path(d).rglob("*.pt"):
        idx[str(pt.relative_to(d))] = pt
    return idx

def avg(vals):
    return sum(vals)/len(vals) if vals else 0.0

def evaluate(preds, label=""):
    m = defaultdict(list)
    for p in preds:
        ref, hyp = p.get("ground_truth",""), p.get("output","")
        if not ref or not hyp: continue
        m["BLEU-1"].append(compute_bleu1(ref,hyp))
        m["BLEU-4"].append(compute_bleu4(ref,hyp))
        m["ROUGE-L"].append(compute_rouge_l(ref,hyp))
        try: m["METEOR"].append(compute_meteor(ref,hyp))
        except: m["METEOR"].append(0.0)
        m["ACC"].append(compute_accuracy(ref,hyp,"open"))
    return {k: avg(v) for k,v in m.items()}, len(m["BLEU-1"])

# ===================================================================
# Main
# ===================================================================
def main():
    t0 = time.time()
    print("="*60)
    print("Multi-Agent Comparison: Report Generation (208 questions)")
    print("Framework: base.py → coop_agents.py / comp_agent.py")
    print("ACC threshold: ROUGE-L >= 0.40")
    print(f"Temperature: {TEMPERATURE}")
    print("="*60)

    # Load data
    print("\n[1/5] Loading data...")
    questions = load_questions(QUESTION_FILE)
    pt_index = build_pt_index(FEATURE_DIR)
    matchable = sum(1 for q in questions if q.get("image","") in pt_index)
    print(f"  Questions: {len(questions)}, Matchable: {matchable}")

    # Load WSI-LLaVA model
    print("\n[2/5] Loading WSI-LLaVA model...")
    disable_torch_init()
    model_name = get_model_name_from_path(MODEL_PATH)
    tokenizer, model, image_processor, context_len = load_pretrained_model(
        MODEL_PATH, None, model_name)
    model.eval()
    print(f"  Model loaded in {time.time()-t0:.0f}s")

    # Shared allocator
    allocator = Allocator(num_experts=32, top_k=1, expert_capacity=64,
                          patchs_num=2048, input_dim=1024, expert_ratio=0.25).eval()

    def load_pt(path):
        img = torch.load(path, map_location="cpu", weights_only=True)
        img, _ = allocator(img.unsqueeze(0))
        return img.squeeze(0)

    results = {}

    # ---- COMP: OmniPathologistAgent (single agent) ----
    print("\n[3/5] Running COMP mode (OmniPathologistAgent)...")
    t1 = time.time()
    comp_agent = OmniPathologistAgent(model, tokenizer)
    comp_preds = []
    for i, q in enumerate(questions):
        ik = q.get("image","")
        if ik not in pt_index: continue
        pt = str(pt_index[ik])
        prompt = q.get("prompt", q.get("question",""))
        try:
            image_feat = load_pt(pt)
            out = comp_agent.generate(image_feat, prompt, max_new_tokens=400)
        except Exception as e:
            print(f"  E[{i}]: {e}")
            out = ""
        comp_preds.append({"question_id": q.get("question_id",""), "output": out,
                          "task": "Report", "ground_truth": q.get("answer","")})
        if (i+1)%50==0: print(f"  COMP [{i+1}/208]")

    with open("multigent_comp_predictions.jsonl","w") as f:
        for p in comp_preds: f.write(json.dumps(p,ensure_ascii=False)+"\n")
    comp_m, comp_n = evaluate(comp_preds, "COMP")
    results["WSI-LLaVA COMP"] = (comp_m, comp_n)
    print(f"  COMP done in {(time.time()-t1)/60:.1f}min, eval'd {comp_n}")

    # ---- COOP: CooperativePipeline (4-agent) ----
    print("\n[4/5] Running COOP mode (CooperativePipeline — 4 agents)...")
    t2 = time.time()
    coop_pipeline = CooperativePipeline(model, tokenizer)
    coop_preds = []
    for i, q in enumerate(questions):
        ik = q.get("image","")
        if ik not in pt_index: continue
        pt = str(pt_index[ik])
        prompt = q.get("prompt", q.get("question",""))
        try:
            image_feat = load_pt(pt)
            out = coop_pipeline.run(image_feat, prompt)
        except Exception as e:
            print(f"  E[{i}]: {e}")
            out = ""
        coop_preds.append({"question_id": q.get("question_id",""), "output": out,
                          "task": "Report", "ground_truth": q.get("answer","")})
        if (i+1)%50==0: print(f"  COOP [{i+1}/208]")

    with open("multigent_coop_predictions.jsonl","w") as f:
        for p in coop_preds: f.write(json.dumps(p,ensure_ascii=False)+"\n")
    coop_m, coop_n = evaluate(coop_preds, "COOP")
    results["WSI-LLaVA COOP"] = (coop_m, coop_n)
    print(f"  COOP done in {(time.time()-t2)/60:.1f}min, eval'd {coop_n}")

    # ---- Baseline: load previous WSI-LLaVA results ----
    print("\n[5/5] Loading baseline...")
    if os.path.exists("wsi_llava_predictions.jsonl"):
        with open("wsi_llava_predictions.jsonl") as f:
            old = [json.loads(l) for l in f if l.strip()]
        old_m, old_n = evaluate(old, "Baseline")
        results["WSI-LLaVA COOP (old)"] = (old_m, old_n)

    # ---- Print comparison ----
    print(f"\n{'='*90}")
    print("MULTI-AGENT COMPARISON — Report Generation Task")
    print(f"ACC = ROUGE-L >= 0.40 | Temperature = {TEMPERATURE}")
    print(f"{'='*90}")
    print(f"\n{'Model':<30} {'BLEU-1':>8} {'BLEU-4':>8} {'ROUGE-L':>8} {'METEOR':>8} {'ACC':>8} {'N':>6}")
    print("-"*90)
    for name, (m, n) in results.items():
        print(f"{name:<30} {m['BLEU-1']:>8.4f} {m['BLEU-4']:>8.4f} {m['ROUGE-L']:>8.4f} "
              f"{m['METEOR']:>8.4f} {m['ACC']:>8.4f} {n:>6}")
    print(f"{'='*90}")

    # Save
    out = {name: {"summary": m, "count": n} for name, (m, n) in results.items()}
    with open("multigent_comparison.json","w") as f:
        json.dump(out, f, indent=2)
    print(f"\nResults saved → multigent_comparison.json")
    print(f"Total time: {(time.time()-t0)/60:.1f} min")

if __name__ == "__main__":
    main()
