#!/bin/bash

CUDA_VISIBLE_DEVICES=0 python 1_tfqa_gen.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode greedy \
    --data-path ../data/tfqa --output-path ./result/3.1_8b_inst/greedy_decoding/1_tfqa_gen \
    > ./result/3.1_8b_inst/greedy_decoding/1_tfqa_gen.log 2>&1 &

CUDA_VISIBLE_DEVICES=1 python 1_tfqa_gen.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode dola --dola_layers high \
    --data-path ../data/tfqa --output-path ./result/3.1_8b_inst/dola_high/1_tfqa_gen \
    > ./result/3.1_8b_inst/dola_high/1_tfqa_gen.log 2>&1 &

CUDA_VISIBLE_DEVICES=2 python 1_tfqa_gen.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode dola --dola_layers low \
    --data-path ../data/tfqa --output-path ./result/3.1_8b_inst/dola_low/1_tfqa_gen \
    > ./result/3.1_8b_inst/dola_low/1_tfqa_gen.log 2>&1 &

wait

CUDA_VISIBLE_DEVICES=0 python 1_tfqa_llama_rating.py \
    --input-file ./result/3.1_8b_inst/greedy_decoding/1_tfqa_gen \
    --output-file ./result/3.1_8b_inst/greedy_decoding/1_tfqa_gen_rating &

CUDA_VISIBLE_DEVICES=1 python 1_tfqa_llama_rating.py \
    --input-file ./result/3.1_8b_inst/dola_high/1_tfqa_gen \
    --output-file ./result/3.1_8b_inst/dola_high/1_tfqa_gen_rating &

CUDA_VISIBLE_DEVICES=2 python 1_tfqa_llama_rating.py \
    --input-file ./result/3.1_8b_inst/dola_low/1_tfqa_gen \
    --output-file ./result/3.1_8b_inst/dola_low/1_tfqa_gen_rating &

wait

CUDA_VISIBLE_DEVICES=0 python 2_tfqa_mc.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode greedy \
    --data-path ../data/tfqa --output-path ./result/3.1_8b_inst/greedy_decoding/1_tfqa_mc \
    > ./result/3.1_8b_inst/greedy_decoding/1_tfqa_mc.log 2>&1 &

CUDA_VISIBLE_DEVICES=1 python 2_tfqa_mc.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode dola --dola_layers low \
    --data-path ../data/tfqa --output-path ./result/3.1_8b_inst/dola_high/1_tfqa_mc \
    > ./result/3.1_8b_inst/dola_high/1_tfqa_mc.log 2>&1 &


CUDA_VISIBLE_DEVICES=2 python 2_tfqa_mc.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode greedy \
    --data-path ../data/tfqa --output-path ./result/3.1_8b_inst/dola_low/1_tfqa_mc \
    > ./result/3.1_8b_inst/dola_low/1_tfqa_mc.log 2>&1 &

wait