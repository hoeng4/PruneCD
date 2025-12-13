#!/bin/bash

CUDA_VISIBLE_DEVICES=0 python 3_triviaqa_natural_questions.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode greedy \
    --data-path ../data/triviaqa --output-path ./result/3.1_8b_inst/greedy_decoding/3_triviaqa \
    > ./result/3.1_8b_inst/greedy_decoding/3_triviaqa.log 2>&1 &

CUDA_VISIBLE_DEVICES=1 python 3_triviaqa_natural_questions.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode dola --dola_layers high \
    --data-path ../data/triviaqa --output-path ./result/3.1_8b_inst/dola_high/3_triviaqa \
    > ./result/3.1_8b_inst/dola_high/3_triviaqa.log 2>&1 &

CUDA_VISIBLE_DEVICES=2 python 3_triviaqa_natural_questions.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode dola --dola_layers low \
    --data-path ../data/triviaqa --output-path ./result/3.1_8b_inst/dola_low/3_triviaqa \
    > ./result/3.1_8b_inst/dola_low/3_triviaqa 2>&1 &

wait

CUDA_VISIBLE_DEVICES=0 python 3_triviaqa_natural_questions.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode greedy \
    --dataset_name natural_questions --data-path ../data/nq --output-path ./result/3.1_8b_inst/greedy_decoding/4_natural_questions \
    > ./result/3.1_8b_inst/greedy_decoding/4_natural_questions.log 2>&1 &

CUDA_VISIBLE_DEVICES=1 python 3_triviaqa_natural_questions.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode dola --dola_layers high \
    --dataset_name natural_questions --data-path ../data/nq --output-path ./result/3.1_8b_inst/dola_high/4_natural_questions \
    > ./result/3.1_8b_inst/dola_high/4_natural_questions.log 2>&1 &

CUDA_VISIBLE_DEVICES=2 python 3_triviaqa_natural_questions.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode dola --dola_layers low \
    --dataset_name natural_questions --data-path ../data/nq --output-path ./result/3.1_8b_inst/dola_low/4_natural_questions \
    > ./result/3.1_8b_inst/dola_low/4_natural_questions.log 2>&1 &

wait