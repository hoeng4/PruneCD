#!/bin/bash

CUDA_VISIBLE_DEVICES=0 python 3_4_triviaqa_natural_questions.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode actd --info_layer 32 --alpha 0.2 \
    --data-path ../data/triviaqa --output-path ./result/3.1_8b_inst/actd/3_triviaqa/info_32_t_0.2 \
    > ./result/3.1_8b_inst/actd/3_triviaqa/log/info_32_t_0.2.log 2>&1 &

CUDA_VISIBLE_DEVICES=1 python 3_4_triviaqa_natural_questions.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode actd --info_layer 32 --alpha 0.4 \
    --data-path ../data/triviaqa --output-path ./result/3.1_8b_inst/actd/3_triviaqa/info_32_t_0.4 \
    > ./result/3.1_8b_inst/actd/3_triviaqa/log/actd_info_32_t_0.4.log 2>&1 &

CUDA_VISIBLE_DEVICES=2 python 3_4_triviaqa_natural_questions.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode actd --info_layer 32 --alpha 0.6 \
    --data-path ../data/triviaqa --output-path ./result/3.1_8b_inst/actd/3_triviaqa/info_32_t_0.6 \
    > ./result/3.1_8b_inst/actd/3_triviaqa/log/actd_info_32_t_0.6.log 2>&1 &

CUDA_VISIBLE_DEVICES=3 python 3_4_triviaqa_natural_questions.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode actd --info_layer 32 --alpha 0.8 \
    --data-path ../data/triviaqa --output-path ./result/3.1_8b_inst/actd/3_triviaqa/info_32_t_0.8 \
    > ./result/3.1_8b_inst/actd/3_triviaqa/log/actd_info_32_t_0.8.log 2>&1 &

wait

CUDA_VISIBLE_DEVICES=0 python 3_4_triviaqa_natural_questions.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode actd --info_layer 30 --alpha 0.2 \
    --data-path ../data/triviaqa --output-path ./result/3.1_8b_inst/actd/3_triviaqa/info_30_t_0.2 \
    > ./result/3.1_8b_inst/actd/3_triviaqa/log/actd_info_30_t_0.2.log 2>&1 &

CUDA_VISIBLE_DEVICES=1 python 3_4_triviaqa_natural_questions.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode actd --info_layer 30 --alpha 0.4 \
    --data-path ../data/triviaqa --output-path ./result/3.1_8b_inst/actd/3_triviaqa/info_30_t_0.4 \
    > ./result/3.1_8b_inst/actd/3_triviaqa/log/actd_info_30_t_0.4.log 2>&1 &

CUDA_VISIBLE_DEVICES=2 python 3_4_triviaqa_natural_questions.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode actd --info_layer 30 --alpha 0.6 \
    --data-path ../data/triviaqa --output-path ./result/3.1_8b_inst/actd/3_triviaqa/info_30_t_0.6 \
    > ./result/3.1_8b_inst/actd/3_triviaqa/log/actd_info_30_t_0.6.log 2>&1 &

CUDA_VISIBLE_DEVICES=3 python 3_4_triviaqa_natural_questions.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode actd --info_layer 30 --alpha 0.8 \
    --data-path ../data/triviaqa --output-path ./result/3.1_8b_inst/actd/3_triviaqa/info_30_t_0.8 \
    > ./result/3.1_8b_inst/actd/3_triviaqa/log/actd_info_30_t_0.8.log 2>&1 &

wait

CUDA_VISIBLE_DEVICES=0 python 3_4_triviaqa_natural_questions.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode actd --info_layer 26 --alpha 0.2 \
    --data-path ../data/triviaqa --output-path ./result/3.1_8b_inst/actd/3_triviaqa/info_26_t_0.2 \
    > ./result/3.1_8b_inst/actd/3_triviaqa/log/actd_info_26_t_0.2.log 2>&1 &

CUDA_VISIBLE_DEVICES=1 python 3_4_triviaqa_natural_questions.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode actd --info_layer 26 --alpha 0.4 \
    --data-path ../data/triviaqa --output-path ./result/3.1_8b_inst/actd/3_triviaqa/info_26_t_0.4 \
    > ./result/3.1_8b_inst/actd/3_triviaqa/log/actd_info_26_t_0.4.log 2>&1 &

CUDA_VISIBLE_DEVICES=2 python 3_4_triviaqa_natural_questions.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode actd --info_layer 26 --alpha 0.6 \
    --data-path ../data/triviaqa --output-path ./result/3.1_8b_inst/actd/3_triviaqa/info_26_t_0.6 \
    > ./result/3.1_8b_inst/actd/3_triviaqa/log/actd_info_26_t_0.6.log 2>&1 &

CUDA_VISIBLE_DEVICES=3 python 3_4_triviaqa_natural_questions.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode actd --info_layer 26 --alpha 0.8 \
    --data-path ../data/triviaqa --output-path ./result/3.1_8b_inst/actd/3_triviaqa/info_26_t_0.8 \
    > ./result/3.1_8b_inst/actd/3_triviaqa/log/actd_info_26_t_0.8.log 2>&1 &

wait

CUDA_VISIBLE_DEVICES=0 python 3_4_triviaqa_natural_questions.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode actd --info_layer 28 --alpha 0.2 \
    --data-path ../data/triviaqa --output-path ./result/3.1_8b_inst/actd/3_triviaqa/info_28_t_0.2 \
    > ./result/3.1_8b_inst/actd/3_triviaqa/log/actd_info_28_t_0.2.log 2>&1 &

CUDA_VISIBLE_DEVICES=1 python 3_4_triviaqa_natural_questions.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode actd --info_layer 28 --alpha 0.4 \
    --data-path ../data/triviaqa --output-path ./result/3.1_8b_inst/actd/3_triviaqa/info_28_t_0.4 \
    > ./result/3.1_8b_inst/actd/3_triviaqa/log/actd_info_28_t_0.4.log 2>&1 &

CUDA_VISIBLE_DEVICES=2 python 3_4_triviaqa_natural_questions.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode actd --info_layer 28 --alpha 0.6 \
    --data-path ../data/triviaqa --output-path ./result/3.1_8b_inst/actd/3_triviaqa/info_28_t_0.6 \
    > ./result/3.1_8b_inst/actd/3_triviaqa/log/actd_info_28_t_0.6.log 2>&1 &

CUDA_VISIBLE_DEVICES=3 python 3_4_triviaqa_natural_questions.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode actd --info_layer 28 --alpha 0.8 \
    --data-path ../data/triviaqa --output-path ./result/3.1_8b_inst/actd/3_triviaqa/info_28_t_0.8 \
    > ./result/3.1_8b_inst/actd/3_triviaqa/log/actd_info_28_t_0.8.log 2>&1 &

wait


CUDA_VISIBLE_DEVICES=0 python 3_4_triviaqa_natural_questions.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode actd --info_layer 32 --alpha 0.2 \
    --dataset_name natural_questions --data-path ../data/nq --output-path ./result/3.1_8b_inst/actd/4_natural_questions/info_32_t_0.2 \
    > ./result/3.1_8b_inst/actd/4_natural_questions/log/info_32_t_0.2.log 2>&1 &

CUDA_VISIBLE_DEVICES=1 python 3_4_triviaqa_natural_questions.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode actd --info_layer 32 --alpha 0.4 \
    --dataset_name natural_questions --data-path ../data/nq --output-path ./result/3.1_8b_inst/actd/4_natural_questions/info_32_t_0.4 \
    > ./result/3.1_8b_inst/actd/4_natural_questions/log/info_32_t_0.4.log 2>&1 &

CUDA_VISIBLE_DEVICES=2 python 3_4_triviaqa_natural_questions.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode actd --info_layer 32 --alpha 0.6 \
    --dataset_name natural_questions --data-path ../data/nq --output-path ./result/3.1_8b_inst/actd/4_natural_questions/info_32_t_0.6 \
    > ./result/3.1_8b_inst/actd/4_natural_questions/log/info_32_t_0.6.log 2>&1 &

CUDA_VISIBLE_DEVICES=3 python 3_4_triviaqa_natural_questions.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode actd --info_layer 32 --alpha 0.8 \
    --dataset_name natural_questions --data-path ../data/nq --output-path ./result/3.1_8b_inst/actd/4_natural_questions/info_32_t_0.8 \
    > ./result/3.1_8b_inst/actd/4_natural_questions/log/info_32_t_0.8.log 2>&1 &

wait

CUDA_VISIBLE_DEVICES=0 python 3_4_triviaqa_natural_questions.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode actd --info_layer 30 --alpha 0.2 \
    --dataset_name natural_questions --data-path ../data/nq --output-path ./result/3.1_8b_inst/actd/4_natural_questions/info_30_t_0.2 \
    > ./result/3.1_8b_inst/actd/4_natural_questions/log/info_30_t_0.2.log 2>&1 &

CUDA_VISIBLE_DEVICES=1 python 3_4_triviaqa_natural_questions.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode actd --info_layer 30 --alpha 0.4 \
    --dataset_name natural_questions --data-path ../data/nq --output-path ./result/3.1_8b_inst/actd/4_natural_questions/info_30_t_0.4 \
    > ./result/3.1_8b_inst/actd/4_natural_questions/log/info_30_t_0.4.log 2>&1 &

CUDA_VISIBLE_DEVICES=2 python 3_4_triviaqa_natural_questions.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode actd --info_layer 30 --alpha 0.6 \
    --dataset_name natural_questions --data-path ../data/nq --output-path ./result/3.1_8b_inst/actd/4_natural_questions/info_30_t_0.6 \
    > ./result/3.1_8b_inst/actd/4_natural_questions/log/info_30_t_0.6.log 2>&1 &

CUDA_VISIBLE_DEVICES=3 python 3_4_triviaqa_natural_questions.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode actd --info_layer 30 --alpha 0.8 \
    --dataset_name natural_questions --data-path ../data/nq --output-path ./result/3.1_8b_inst/actd/4_natural_questions/info_30_t_0.8 \
    > ./result/3.1_8b_inst/actd/4_natural_questions/log/info_30_t_0.8.log 2>&1 &

wait

CUDA_VISIBLE_DEVICES=0 python 3_4_triviaqa_natural_questions.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode actd --info_layer 26 --alpha 0.2 \
    --dataset_name natural_questions --data-path ../data/nq --output-path ./result/3.1_8b_inst/actd/4_natural_questions/info_26_t_0.2 \
    > ./result/3.1_8b_inst/actd/4_natural_questions/log/info_26_t_0.2.log 2>&1 &

CUDA_VISIBLE_DEVICES=1 python 3_4_triviaqa_natural_questions.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode actd --info_layer 26 --alpha 0.4 \
    --dataset_name natural_questions --data-path ../data/nq --output-path ./result/3.1_8b_inst/actd/4_natural_questions/info_26_t_0.4 \
    > ./result/3.1_8b_inst/actd/4_natural_questions/log/info_26_t_0.4.log 2>&1 &

CUDA_VISIBLE_DEVICES=2 python 3_4_triviaqa_natural_questions.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode actd --info_layer 26 --alpha 0.6 \
    --dataset_name natural_questions --data-path ../data/nq --output-path ./result/3.1_8b_inst/actd/4_natural_questions/info_26_t_0.6 \
    > ./result/3.1_8b_inst/actd/4_natural_questions/log/info_26_t_0.6.log 2>&1 &

CUDA_VISIBLE_DEVICES=3 python 3_4_triviaqa_natural_questions.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode actd --info_layer 26 --alpha 0.8 \
    --dataset_name natural_questions --data-path ../data/nq --output-path ./result/3.1_8b_inst/actd/4_natural_questions/info_26_t_0.8 \
    > ./result/3.1_8b_inst/actd/4_natural_questions/log/info_26_t_0.8.log 2>&1 &

wait

CUDA_VISIBLE_DEVICES=0 python 3_4_triviaqa_natural_questions.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode actd --info_layer 28 --alpha 0.2 \
    --dataset_name natural_questions --data-path ../data/nq --output-path ./result/3.1_8b_inst/actd/4_natural_questions/info_28_t_0.2 \
    > ./result/3.1_8b_inst/actd/4_natural_questions/log/info_28_t_0.2.log 2>&1 &

CUDA_VISIBLE_DEVICES=1 python 3_4_triviaqa_natural_questions.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode actd --info_layer 28 --alpha 0.4 \
    --dataset_name natural_questions --data-path ../data/nq --output-path ./result/3.1_8b_inst/actd/4_natural_questions/info_28_t_0.4 \
    > ./result/3.1_8b_inst/actd/4_natural_questions/log/info_28_t_0.4.log 2>&1 &

CUDA_VISIBLE_DEVICES=2 python 3_4_triviaqa_natural_questions.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode actd --info_layer 28 --alpha 0.6 \
    --dataset_name natural_questions --data-path ../data/nq --output-path ./result/3.1_8b_inst/actd/4_natural_questions/info_28_t_0.6 \
    > ./result/3.1_8b_inst/actd/4_natural_questions/log/info_28_t_0.6.log 2>&1 &

CUDA_VISIBLE_DEVICES=3 python 3_4_triviaqa_natural_questions.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode actd --info_layer 28 --alpha 0.8 \
    --dataset_name natural_questions --data-path ../data/nq --output-path ./result/3.1_8b_inst/actd/4_natural_questions/info_28_t_0.8 \
    > ./result/3.1_8b_inst/actd/4_natural_questions/log/info_28_t_0.8.log 2>&1 &

wait