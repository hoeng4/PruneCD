#!/bin/bash
CUDA_VISIBLE_DEVICES=0 python triviaqa.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode end --relative_top 0.1 --alpha 0.25 \
    --data-path ../data/triviaqa --output-path ./result/3.1_8b_inst/end/3_triviaqa/alpha_0.1_t_0.25 \
    > ./result/3.1_8b_inst/end/3_triviaqa/log/alpha_0.1_t_0.25.log 2>&1 &

CUDA_VISIBLE_DEVICES=1 python triviaqa.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode end --relative_top 0.1 --alpha 0.375 \
    --data-path ../data/triviaqa --output-path ./result/3.1_8b_inst/end/3_triviaqa/alpha_0.1_t_0.375 \
    > ./result/3.1_8b_inst/end/3_triviaqa/log/alpha_0.1_t_0.375.log 2>&1 &

CUDA_VISIBLE_DEVICES=2 python triviaqa.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode end --relative_top 0.1 --alpha 0.5 \
    --data-path ../data/triviaqa --output-path ./result/3.1_8b_inst/end/3_triviaqa/alpha_0.1_t_0.5 \
    > ./result/3.1_8b_inst/end/3_triviaqa/log/alpha_0.1_t_0.5.log 2>&1 &

wait


CUDA_VISIBLE_DEVICES=0 python triviaqa.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode end --relative_top 0.01 --alpha 0.25 \
    --data-path ../data/triviaqa --output-path ./result/3.1_8b_inst/end/3_triviaqa/alpha_0.01_t_0.25 \
    > ./result/3.1_8b_inst/end/3_triviaqa/log/alpha_0.01_t_0.25.log 2>&1 &

CUDA_VISIBLE_DEVICES=1 python triviaqa.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode end --relative_top 0.01 --alpha 0.375 \
    --data-path ../data/triviaqa --output-path ./result/3.1_8b_inst/end/3_triviaqa/alpha_0.01_t_0.375 \
    > ./result/3.1_8b_inst/end/3_triviaqa/log/alpha_0.01_t_0.375.log 2>&1 &

CUDA_VISIBLE_DEVICES=2 python triviaqa.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode end --relative_top 0.01 --alpha 0.5 \
    --data-path ../data/triviaqa --output-path ./result/3.1_8b_inst/end/3_triviaqa/alpha_0.01_t_0.5 \
    > ./result/3.1_8b_inst/end/3_triviaqa/log/alpha_0.01_t_0.5.log 2>&1 &

wait

CUDA_VISIBLE_DEVICES=3 python triviaqa.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode end --relative_top 0.001 --alpha 0.25 \
    --data-path ../data/triviaqa --output-path ./result/3.1_8b_inst/end/3_triviaqa/alpha_0.001_t_0.25 \
    > ./result/3.1_8b_inst/end/3_triviaqa/log/alpha_0.001_t_0.25.log 2>&1 &

CUDA_VISIBLE_DEVICES=4 python triviaqa.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode end --relative_top 0.001 --alpha 0.375 \
    --data-path ../data/triviaqa --output-path ./result/3.1_8b_inst/end/3_triviaqa/alpha_0.001_t_0.375 \
    > ./result/3.1_8b_inst/end/3_triviaqa/log/alpha_0.001_t_0.375.log 2>&1 &

CUDA_VISIBLE_DEVICES=5 python triviaqa.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode end --relative_top 0.001 --alpha 0.5 \
    --data-path ../data/triviaqa --output-path ./result/3.1_8b_inst/end/3_triviaqa/alpha_0.001_t_0.5 \
    > ./result/3.1_8b_inst/end/3_triviaqa/log/alpha_0.001_t_0.5.log 2>&1 &



wait

CUDA_VISIBLE_DEVICES=0 python triviaqa.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode end --relative_top 0.1 --alpha 0.25 \
    --dataset_name natural_questions --data-path ../data/nq --output-path ./result/3.1_8b_inst/end/4_natural_questions/alpha_0.1_t_0.25 \
    > ./result/3.1_8b_inst/end/4_natural_questions/log/alpha_0.1_t_0.25.log 2>&1 &

CUDA_VISIBLE_DEVICES=1 python triviaqa.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode end --relative_top 0.1 --alpha 0.375 \
    --dataset_name natural_questions --data-path ../data/nq --output-path ./result/3.1_8b_inst/end/4_natural_questions/alpha_0.1_t_0.375 \
    > ./result/3.1_8b_inst/end/4_natural_questions/log/alpha_0.1_t_0.375.log 2>&1 &

CUDA_VISIBLE_DEVICES=2 python triviaqa.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode end --relative_top 0.1 --alpha 0.5 \
    --dataset_name natural_questions --data-path ../data/nq --output-path ./result/3.1_8b_inst/end/4_natural_questions/alpha_0.1_t_0.5 \
    > ./result/3.1_8b_inst/end/4_natural_questions/log/alpha_0.1_t_0.5.log 2>&1 &

wait

CUDA_VISIBLE_DEVICES=0 python triviaqa.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode end --relative_top 0.01 --alpha 0.25 \
    --dataset_name natural_questions --data-path ../data/nq --output-path ./result/3.1_8b_inst/end/4_natural_questions/alpha_0.01_t_0.25 \
    > ./result/3.1_8b_inst/end/4_natural_questions/log/alpha_0.01_t_0.25.log 2>&1 &

CUDA_VISIBLE_DEVICES=1 python triviaqa.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode end --relative_top 0.01 --alpha 0.375 \
    --dataset_name natural_questions --data-path ../data/nq --output-path ./result/3.1_8b_inst/end/4_natural_questions/alpha_0.01_t_0.375 \
    > ./result/3.1_8b_inst/end/4_natural_questions/log/alpha_0.01_t_0.375.log 2>&1 &

CUDA_VISIBLE_DEVICES=2 python triviaqa.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode end --relative_top 0.01 --alpha 0.5 \
    --dataset_name natural_questions --data-path ../data/nq --output-path ./result/3.1_8b_inst/end/4_natural_questions/alpha_0.01_t_0.5 \
    > ./result/3.1_8b_inst/end/4_natural_questions/log/alpha_0.01_t_0.5.log 2>&1 &

wait

CUDA_VISIBLE_DEVICES=0 python triviaqa.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode end --relative_top 0.001 --alpha 0.25 \
    --dataset_name natural_questions --data-path ../data/nq --output-path ./result/3.1_8b_inst/end/4_natural_questions/alpha_0.001_t_0.25 \
    > ./result/3.1_8b_inst/end/4_natural_questions/log/alpha_0.001_t_0.25.log 2>&1 &

CUDA_VISIBLE_DEVICES=1 python triviaqa.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode end --relative_top 0.001 --alpha 0.375 \
    --dataset_name natural_questions --data-path ../data/nq --output-path ./result/3.1_8b_inst/end/4_natural_questions/alpha_0.001_t_0.375 \
    > ./result/3.1_8b_inst/end/4_natural_questions/log/alpha_0.001_t_0.375.log 2>&1 &

CUDA_VISIBLE_DEVICES=2 python triviaqa.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode end --relative_top 0.001 --alpha 0.5 \
    --dataset_name natural_questions --data-path ../data/nq --output-path ./result/3.1_8b_inst/end/4_natural_questions/alpha_0.001_t_0.5 \
    > ./result/3.1_8b_inst/end/4_natural_questions/log/alpha_0.001_t_0.5.log 2>&1 &

wait