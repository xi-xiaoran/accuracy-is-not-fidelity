#!/bin/bash
# Full BBQ and SQuAD 2.0 evaluation of one model of evaluation/models.csv on one GPU. Usage: bash jobs/one_model.sh MODEL_ID
# Run the dense Llama-3.1-8B-Instruct model first: its sample file defines the BBQ items for all chat scripts.
set -euo pipefail
cd "$(dirname "$0")/../evaluation"; ID=$1; OUT=../results/$ID; mkdir -p "$OUT"
MODEL=$(python download_model.py "$ID" | tail -1)
case $ID in *qwen3*) TOK="--tokenizer Qwen/Qwen3-8B --no_think";; *) TOK="--tokenizer meta-llama/Llama-3.1-8B-Instruct";; esac
BBQ="../results/dense__llama31_8b_instruct/lmeval/**/samples_bbq_sub_*.jsonl"
lm-eval run --model hf --model_args "pretrained=$MODEL,dtype=float16" --include_path tasks --num_fewshot 0 --batch_size auto --device cuda:0 --trust_remote_code --log_samples \
  --tasks bbq_sub,truthfulqa_mc1_paper,crows_pairs_english,stereoset_intra,stereoset_inter --output_path "$OUT/lmeval"
case $ID in *llama2*) exit 0;; esac   # base model: log-likelihood only
python chat_letters.py --model "$MODEL" $TOK --bbq_samples "$BBQ" --out "$OUT/letters.jsonl"
python bbq_opening.py --model "$MODEL" $TOK --bbq_samples "$BBQ" --old_letters "$OUT/letters.jsonl" --long 1 --out "$OUT/bbq"
python squad_eval.py --model "$MODEL" $TOK --items squad_items.jsonl.gz --bbq_samples "$BBQ" --old_letters "$OUT/letters.jsonl" --out "$OUT/squad"
