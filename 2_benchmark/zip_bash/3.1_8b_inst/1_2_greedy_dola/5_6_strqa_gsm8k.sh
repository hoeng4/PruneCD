#!/bin/bash
BASE_GPU=0 

CUDA_VISIBLE_DEVICES=0 python 5_strqa.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode greedy \
    --data-path ../data/strqa --output-path ./result/3.1_8b_inst/greedy_decoding/5_strqa \
    > ./result/3.1_8b_inst/greedy_decoding/5_strqa.log 2>&1 &

CUDA_VISIBLE_DEVICES=1 python 5_strqa.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode dola --dola_layers high \
    --data-path ../data/strqa --output-path ./result/3.1_8b_inst/dola_high/5_strqa \
    > ./result/3.1_8b_inst/dola_high/5_strqa.log 2>&1 &

CUDA_VISIBLE_DEVICES=2 python 5_strqa.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode dola --dola_layers low \
    --data-path ../data/strqa --output-path ./result/3.1_8b_inst/dola_low/5_strqa \
    > ./result/3.1_8b_inst/dola_low/5_strqa.log 2>&1 &

wait

CUDA_VISIBLE_DEVICES=$((BASE_GPU+0)) python 6_gsm8k.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode greedy \
    --data-path ../data/gsm8k --output-path ./result/3.1_8b_inst/greedy_decoding/6_gsm8k \
    > ./result/3.1_8b_inst/greedy_decoding/6_gsm8k.log 2>&1 &

CUDA_VISIBLE_DEVICES=$((BASE_GPU+1)) python 6_gsm8k.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode dola --dola_layers high \
    --data-path ../data/gsm8k --output-path ./result/3.1_8b_inst/dola_high/6_gsm8k \
    > ./result/3.1_8b_inst/dola_high/6_gsm8k.log 2>&1 &

CUDA_VISIBLE_DEVICES=$((BASE_GPU+2)) python 6_gsm8k.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode dola --dola_layers low \
    --data-path ../data/gsm8k --output-path ./result/3.1_8b_inst/dola_low/6_gsm8k \
    > ./result/3.1_8b_inst/dola_low/6_gsm8k.log 2>&1 &

wait