#!/bin/bash
BASE_GPU=0

CUDA_VISIBLE_DEVICES=$((BASE_GPU+0)) python 6_gsm8k.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode end --relative_top 0.1 --alpha 1.0 \
    --data-path ../data/gsm8k --output-path ./gs08/result_3.1_8b_inst/gsm8k/baseline/output/end_alpha_0.1_t_1.0 \
    > ./gs08/result_3.1_8b_inst/gsm8k/baseline/log/end_alpha_0.1_t_1.0.log 2>&1 &

CUDA_VISIBLE_DEVICES=$((BASE_GPU+1)) python 6_gsm8k.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode end --relative_top 0.1 --alpha 2.0 \
    --data-path ../data/gsm8k --output-path ./gs08/result_3.1_8b_inst/gsm8k/baseline/output/end_alpha_0.1_t_2.0 \
    > ./gs08/result_3.1_8b_inst/gsm8k/baseline/log/end_alpha_0.1_t_2.0.log 2>&1 &

CUDA_VISIBLE_DEVICES=$((BASE_GPU+2)) python 6_gsm8k.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode end --relative_top 0.1 --alpha 3.0 \
    --data-path ../data/gsm8k --output-path ./gs08/result_3.1_8b_inst/gsm8k/baseline/output/end_alpha_0.1_t_3.0 \
    > ./gs08/result_3.1_8b_inst/gsm8k/baseline/log/end_alpha_0.1_t_3.0.log 2>&1 &

wait

CUDA_VISIBLE_DEVICES=$((BASE_GPU+0)) python 6_gsm8k.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode end --relative_top 0.01 --alpha 1.0 \
    --data-path ../data/gsm8k --output-path ./gs08/result_3.1_8b_inst/gsm8k/baseline/output/end_alpha_0.01_t_1.0 \
    > ./gs08/result_3.1_8b_inst/gsm8k/baseline/log/end_alpha_0.01_t_1.0.log 2>&1 &

CUDA_VISIBLE_DEVICES=$((BASE_GPU+1)) python 6_gsm8k.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode end --relative_top 0.01 --alpha 2.0 \
    --data-path ../data/gsm8k --output-path ./gs08/result_3.1_8b_inst/gsm8k/baseline/output/end_alpha_0.01_t_2.0 \
    > ./gs08/result_3.1_8b_inst/gsm8k/baseline/log/end_alpha_0.01_t_2.0.log 2>&1 &

CUDA_VISIBLE_DEVICES=$((BASE_GPU+2)) python 6_gsm8k.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode end --relative_top 0.01 --alpha 3.0 \
    --data-path ../data/gsm8k --output-path ./gs08/result_3.1_8b_inst/gsm8k/baseline/output/end_alpha_0.01_t_3.0 \
    > ./gs08/result_3.1_8b_inst/gsm8k/baseline/log/end_alpha_0.01_t_3.0.log 2>&1 &

wait

CUDA_VISIBLE_DEVICES=$((BASE_GPU+0)) python 6_gsm8k.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode end --relative_top 0.001 --alpha 1.0 \
    --data-path ../data/gsm8k --output-path ./gs08/result_3.1_8b_inst/gsm8k/baseline/output/end_alpha_0.001_t_1.0 \
    > ./gs08/result_3.1_8b_inst/gsm8k/baseline/log/end_alpha_0.001_t_1.0.log 2>&1 &

CUDA_VISIBLE_DEVICES=$((BASE_GPU+1)) python 6_gsm8k.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode end --relative_top 0.001 --alpha 2.0 \
    --data-path ../data/gsm8k --output-path ./gs08/result_3.1_8b_inst/gsm8k/baseline/output/end_alpha_0.001_t_2.0 \
    > ./gs08/result_3.1_8b_inst/gsm8k/baseline/log/end_alpha_0.001_t_2.0.log 2>&1 &

CUDA_VISIBLE_DEVICES=$((BASE_GPU+2)) python 6_gsm8k.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode end --relative_top 0.001 --alpha 3.0 \
    --data-path ../data/gsm8k --output-path ./gs08/result_3.1_8b_inst/gsm8k/baseline/output/end_alpha_0.001_t_3.0 \
    > ./gs08/result_3.1_8b_inst/gsm8k/baseline/log/end_alpha_0.001_t_3.0.log 2>&1 &

wait