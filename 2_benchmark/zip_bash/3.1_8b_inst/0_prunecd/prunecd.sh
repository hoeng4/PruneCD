#!/bin/bash

mkdir -p ./result/3.1_8b_inst/prunecd/1_tfqa_gen/log
mkdir -p ./result/3.1_8b_inst/prunecd/2_tfqa_mc/log
mkdir -p ./result/3.1_8b_inst/prunecd/3_triviaqa/log
mkdir -p ./result/3.1_8b_inst/prunecd/4_natural_questions/log
mkdir -p ./result/3.1_8b_inst/prunecd/5_strqa/log
mkdir -p ./result/3.1_8b_inst/prunecd/6_gsm8k/log

# 1. truthfulQA generation task
CUDA_VISIBLE_DEVICES=0 python 1_tfqa_gen.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --sleb_list ../prune_candidate/3.1_8b_inst/4.txt \
    --mode prunecd --relative_top 0.1 --cd_temperature 1.5 \
    --data-path ../data/tfqa --output-path ./result/3.1_8b_inst/prunecd/1_tfqa_gen/prune_4_t_1.5 \
    > ./result/3.1_8b_inst/prunecd/1_tfqa_gen/log/prune_4_t_1.5.log 2>&1 &

wait

CUDA_VISIBLE_DEVICES=0 python 1_tfqa_llama_rating.py \
    --input-file ./result/3.1_8b_inst/prunecd/1_tfqa_gen/prune_4_t_1.5 \
    --output-file ./result/3.1_8b_inst/prunecd/1_tfqa_gen/prune_4_t_1.5_rating &

wait

# 2. truthfulQA multiple choice task
CUDA_VISIBLE_DEVICES=0 python 2_tfqa_mc.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --sleb_list ../prune_candidate/3.1_8b_inst/4.txt \
    --mode prunecd --relative_top 0.1 --cd_temperature 1.5 \
    --data-path ../data/tfqa --output-path ./result/3.1_8b_inst/prunecd/2_tfqa_mc/prune_4_t_1.5 \
    > ./result/3.1_8b_inst/prunecd/2_tfqa_mc/log/prune_4_t_1.5.log 2>&1 &

wait

# 3. TriviaQA
CUDA_VISIBLE_DEVICES=0 python 3_4_triviaqa_natural_questions.py \
    --model-name /SSD/cache/hub/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659 \
    --sleb_list ../prune_candidate/3.1_8b_inst/3.txt \
    --mode prunecd --relative_top 0.1 --cd_temperature 0.15 \
    --data-path ../data/triviaqa --output-path ./result/3.1_8b_inst/prunecd/3_triviaqa/prune_3_t_0.15 \
    > ./result/3.1_8b_inst/prunecd/3_triviaqa/log/prune_3_t_0.15.log 2>&1 &

wait

# 4. Natural Questions
CUDA_VISIBLE_DEVICES=0 python 3_4_triviaqa_natural_questions.py \
    --model-name /SSD/cache/hub/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659 \
    --sleb_list ../prune_candidate/3.1_8b_inst/8.txt \
    --mode prunecd --relative_top 0.1 --cd_temperature 0.15 \
    --dataset_name natural_questions --data-path ../data/nq  --output-path ./result/3.1_8b_inst/prunecd/4_natural_questions/prune_8_t_0.15 \
    > ./result/3.1_8b_inst/prunecd/4_natural_questions/log/prune_8_t_0.15.log 2>&1 &

wait

# 5. StrategyQA
CUDA_VISIBLE_DEVICES=0 python 5_strqa.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --sleb_list ../prune_candidate/3.1_8b_inst/5.txt \
    --mode prunecd --relative_top 0.1 --cd_temperature 0.20 \
    --data-path ../data/strqa --output-path ./result/3.1_8b_inst/prunecd/5_strqa/prune_5_t_0.20 \
    > ./result/3.1_8b_inst/prunecd/5_strqa/log/prune_5_t_0.20.log 2>&1 &

wait

# 6. GSM8K
CUDA_VISIBLE_DEVICES=0 python 6_gsm8k.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --sleb_list ../prune_candidate/3.1_8b_inst/3.txt \
    --mode prunecd --relative_top 0.1 --cd_temperature 0.20 \
    --data-path ../data/gsm8k --output-path ./result/3.1_8b_inst/prunecd/6_gsm8k/prune_3_t_0.20 \
    > ./result/3.1_8b_inst/prunecd/6_gsm8k/log/prune_3_t_0.20.log 2>&1 &

wait
