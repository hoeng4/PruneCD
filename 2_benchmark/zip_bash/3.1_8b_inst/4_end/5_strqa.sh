#!/bin/bash
CUDA_VISIBLE_DEVICES=0 python strqa.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode end --relative_top 0.1 --alpha 1.0 \
    --data-path ../data/strqa --output-path ./result/3.1_8b_inst/end/5_strqa/alpha_0.1_t_1.0 \
    > ./result/3.1_8b_inst/end/5_strqa/log/alpha_0.1_t_1.0.log 2>&1 &

CUDA_VISIBLE_DEVICES=1 python strqa.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode end --relative_top 0.1 --alpha 2.0 \
    --data-path ../data/strqa --output-path ./result/3.1_8b_inst/end/5_strqa/alpha_0.1_t_2.0 \
    > ./result/3.1_8b_inst/end/5_strqa/log/alpha_0.1_t_2.0.log 2>&1 &

CUDA_VISIBLE_DEVICES=2 python strqa.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode end --relative_top 0.1 --alpha 3.0 \
    --data-path ../data/strqa --output-path ./result/3.1_8b_inst/end/5_strqa/alpha_0.1_t_3.0 \
    > ./result/3.1_8b_inst/end/5_strqa/log/alpha_0.1_t_3.0.log 2>&1 &

wait

CUDA_VISIBLE_DEVICES=0 python strqa.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode end --relative_top 0.01 --alpha 1.0 \
    --data-path ../data/strqa --output-path ./result/3.1_8b_inst/end/5_strqa/alpha_0.01_t_1.0 \
    > ./result/3.1_8b_inst/end/5_strqa/log/alpha_0.01_t_1.0.log 2>&1 &

CUDA_VISIBLE_DEVICES=1 python strqa.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode end --relative_top 0.01 --alpha 2.0 \
    --data-path ../data/strqa --output-path ./result/3.1_8b_inst/end/5_strqa/alpha_0.01_t_2.0 \
    > ./result/3.1_8b_inst/end/5_strqa/log/alpha_0.01_t_2.0.log 2>&1 &

CUDA_VISIBLE_DEVICES=2 python strqa.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode end --relative_top 0.01 --alpha 3.0 \
    --data-path ../data/strqa --output-path ./result/3.1_8b_inst/end/5_strqa/alpha_0.01_t_3.0 \
    > ./result/3.1_8b_inst/end/5_strqa/log/alpha_0.01_t_3.0.log 2>&1 &

wait

CUDA_VISIBLE_DEVICES=0 python strqa.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode end --relative_top 0.001 --alpha 1.0 \
    --data-path ../data/strqa --output-path ./result/3.1_8b_inst/end/5_strqa/alpha_0.001_t_1.0 \
    > ./result/3.1_8b_inst/end/5_strqa/log/alpha_0.001_t_1.0.log 2>&1 &

CUDA_VISIBLE_DEVICES=1 python strqa.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode end --relative_top 0.001 --alpha 2.0 \
    --data-path ../data/strqa --output-path ./result/3.1_8b_inst/end/5_strqa/alpha_0.001_t_2.0 \
    > ./result/3.1_8b_inst/end/5_strqa/log/alpha_0.001_t_2.0.log 2>&1 &

CUDA_VISIBLE_DEVICES=2 python strqa.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode end --relative_top 0.001 --alpha 3.0 \
    --data-path ../data/strqa --output-path ./result/3.1_8b_inst/end/5_strqa/alpha_0.001_t_3.0 \
    > ./result/3.1_8b_inst/end/5_strqa/log/alpha_0.001_t_3.0.log 2>&1 &

wait

