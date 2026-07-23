#!/bin/bash
# 自动消融实验 — 顺序执行 margin=0.10 + data scale (25/50/75%)
# 用法: bash scripts/auto_ablation.sh 2>&1 | tee results/auto_ablation_$(date +%m%d_%H%M).log
set -e

ROOT=/workspace/yuyu
PY=/workspace/home/miniconda3/envs/swift_env/bin/python
SWIFT=/workspace/home/miniconda3/envs/swift_env/bin/swift
DATA=$ROOT/results/phase3_preference_data
ABL=$ROOT/results/phase5_ablations
EVAL=$ROOT/scripts/eval_dpo.py

log() { echo "[$(date '+%m-%d %H:%M')] $*"; }

last_ckpt() { find "$1" -name "checkpoint-*" -type d 2>/dev/null | sort -t- -k2 -n | tail -1; }

train_dpo() {
    local dataset=$1 outdir=$2 label=$3
    log "TRAIN $label: $(wc -l < $dataset) pairs"
    CUDA_VISIBLE_DEVICES=0 $SWIFT rlhf \
        --rlhf_type dpo --model $ROOT/checkpoints/wsi-llava-model --model_type llava1_6_yi \
        --dataset "$dataset" --load_from_cache_file false --torch_dtype bfloat16 \
        --num_train_epochs 1 --per_device_train_batch_size 1 --per_device_eval_batch_size 1 \
        --learning_rate 1e-5 --lora_rank 8 --lora_alpha 32 \
        --target_modules q_proj v_proj k_proj o_proj gate_proj up_proj down_proj \
        --gradient_accumulation_steps 16 --eval_steps 200 --save_steps 200 --save_total_limit 3 \
        --logging_steps 10 --max_length 16384 --truncation_strategy delete \
        --output_dir "$outdir" --warmup_ratio 0.05 --dataloader_num_workers 8 \
        --rpo_alpha 0.1 --dataset_num_proc 8 --split_dataset_ratio 0.01
    log "TRAIN $label done: $(last_ckpt $outdir)"
}

eval_model() {
    local ckpt=$1 outdir=$2 label=$3 mode=${4:-comp}
    log "EVAL $label ($mode): $ckpt"
    $PY $EVAL --mode $mode --lora custom --lora-path "$ckpt" --output-dir "$outdir" 2>&1 | grep -E "Saved|BLEU|ROUGE|METEOR|ACC|Done"
    log "EVAL $label done"
}

build_pairs() {
    local margin=$1 outfile=$2
    log "BUILD margin=$margin pairs"
    $PY -c "
import json, sys; from pathlib import Path; from collections import defaultdict
ROOT=Path('$ROOT'); sys.path.insert(0, str(ROOT)); OUT=ROOT/'results/phase3_preference_data'
cd,mp=defaultdict(lambda:defaultdict(str)),defaultdict(lambda:defaultdict(str))
for fn,st in [('train_coop.jsonl',cd),('train_comp.jsonl',mp)]:
    with open(OUT/fn) as f:
        for l in f:
            if l.strip(): o=json.loads(l); st[o['question_id']][o['seed']]=o['output']
with open(OUT/'train_data.json') as f: gm={e['question_id']:(e['prompt'],e['answer']) for e in json.load(f)}
from src.data_process.dpo_builder import CoopCompAgent
COOP_S=[42,1,2]; COMP_S=[42,123,456]; all=[]
for cs in COOP_S:
    for ms in COMP_S:
        cl,ml=[],[]
        for qid in cd:
            if cs in cd[qid] and ms in mp[qid]:
                gp,ga=gm.get(qid,('',''))
                cl.append({'question_id':qid,'output':cd[qid][cs],'ground_truth':ga,'prompt':gp})
                ml.append({'question_id':qid,'output':mp[qid][ms],'ground_truth':ga,'prompt':gp})
        agent=CoopCompAgent(weights=None,margin_threshold=$margin)
        pairs=agent.run(cl,ml,output_path=str(OUT/f'margin${margin}_{cs}_{ms}.json'),save_intermediate=False)
        if pairs:
            for p in pairs: p.setdefault('metadata',{})['coop_seed']=cs; p['metadata']['comp_seed']=ms
            all.extend(pairs)
        print(f'  COOP_s{cs}xCOMP_s{ms}: {len(pairs) if pairs else 0} pairs',flush=True)
with open('$outfile','w') as f: json.dump(all,f,indent=2,ensure_ascii=False)
print(f'TOTAL: {len(all)} pairs',flush=True)
"
    log "BUILD done: $(wc -l < $outfile) pairs"
}

sample_scale() {
    local pct=$1 outfile=$2
    log "SAMPLE ${pct}% WSI"
    $PY -c "
import json, random; from collections import defaultdict
with open('$DATA/compo_dpo_train.json') as f: pairs=json.load(f)
def wsi_of(p): return p.get('metadata',{}).get('question_id','')[:50]
slides=sorted(set(wsi_of(p) for p in pairs))
random.seed(42); random.shuffle(slides)
n=int(len(slides)*$pct/100); keep=set(slides[:n])
subset=[p for p in pairs if wsi_of(p) in keep]
print(f'  {len(subset)} pairs from {len(keep)}/{len(slides)} slides ({$pct}%)')
with open('$outfile','w') as f: json.dump(subset,f,indent=2,ensure_ascii=False)
"
}

# ═══════════════════════════════════════════════════════════════
log "=== AUTO ABLATION START ==="

# ── Step 1: margin=0.10 ──
M10_PAIRS=$DATA/compo_dpo_train_margin010.json
M10_OUT=$DATA/checkpoints/compo_dpo_margin010
[ -f "$M10_PAIRS" ] || build_pairs 0.10 "$M10_PAIRS"
[ -f "$(last_ckpt $M10_OUT)/adapter_config.json" ] 2>/dev/null || train_dpo "$M10_PAIRS" "$M10_OUT" "margin0.10"
M10_CKPT=$(last_ckpt $M10_OUT)
[ -f "$ABL/margin010/compo_dpo_comp_metrics.json" ] || eval_model "$M10_CKPT" "$ABL/margin010" "margin0.10" comp

# ── Step 2: Data scale 25%, 50%, 75% ──
for pct in 25 50 75; do
    DSN=$DATA/compo_dpo_train_${pct}pct.json
    DSOUT=$DATA/checkpoints/compo_dpo_${pct}pct
    [ -f "$DSN" ] || sample_scale $pct "$DSN"
    [ -f "$(last_ckpt $DSOUT)/adapter_config.json" ] 2>/dev/null || train_dpo "$DSN" "$DSOUT" "${pct}pct"
    CKPT=$(last_ckpt $DSOUT)
    [ -f "$ABL/data_${pct}pct/compo_dpo_comp_metrics.json" ] || eval_model "$CKPT" "$ABL/data_${pct}pct" "${pct}pct" comp
done

# ── Step 3: Summary ──
log "=== SUMMARY ==="
$PY -c "
import json; from pathlib import Path
ABL=Path('$ABL')
# baseline from main results
base_comp={'BLEU-1':0.409,'BLEU-4':0.177,'ROUGE-L':0.356,'METEOR':0.401,'ACC':0.462}
# main ComPO (margin=0.05)
with open('$ROOT/results/phase4_eval/compo_dpo_comp_metrics.json') as f: d=json.load(f)
compo_005={k:sum(v)/len(v) for k,v in d.items() if k in ['BLEU-1','BLEU-4','ROUGE-L','METEOR','ACC']}
print(f\"{'Config':<20} {'BLEU-1':>8} {'BLEU-4':>8} {'ROUGE-L':>8} {'METEOR':>8} {'ACC':>8}\")
print('-'*65)
for n,m in [('Base+COMP',base_comp),('ComPO(m=0.05)',compo_005)]:
    print(f'{n:<20} {m[\"BLEU-1\"]:>8.4f} {m[\"BLEU-4\"]:>8.4f} {m[\"ROUGE-L\"]:>8.4f} {m[\"METEOR\"]:>8.4f} {m[\"ACC\"]:>8.4f}')
for cfg,label in [('margin0','ComPO(m=0.00)'),('margin010','ComPO(m=0.10)'),('data_25pct','Data 25%'),('data_50pct','Data 50%'),('data_75pct','Data 75%')]:
    mf=ABL/cfg/'compo_dpo_comp_metrics.json'
    if mf.exists():
        with open(mf) as f: d=json.load(f)
        m={k:sum(v)/len(v) for k,v in d.items() if k in ['BLEU-1','BLEU-4','ROUGE-L','METEOR','ACC']}
        print(f'{label:<20} {m[\"BLEU-1\"]:>8.4f} {m[\"BLEU-4\"]:>8.4f} {m[\"ROUGE-L\"]:>8.4f} {m[\"METEOR\"]:>8.4f} {m[\"ACC\"]:>8.4f}')
"
log "=== PIPELINE COMPLETE ==="
