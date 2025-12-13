#!/bin/bash

CUDA_VISIBLE_DEVICES=0 python 1_tfqa_gen.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode end --relative_top 0.01 --alpha 1.0 \
    --data-path ../data/tfqa --output-path ./result/3.1_8b_inst/end/1_tfqa_gen/alpha_0.1_t_1.0 \
    > ./result/3.1_8b_inst/actd/1_tfqa_gen/log/alpha_0.1_t_1.0.log 2>&1 &

CUDA_VISIBLE_DEVICES=1 python 1_tfqa_gen.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode end --relative_top 0.01 --alpha 2.0 \
    --data-path ../data/tfqa --output-path ./result/3.1_8b_inst/end/1_tfqa_gen/alpha_0.1_t_2.0 \
    > ./result/3.1_8b_inst/actd/1_tfqa_gen/log/alpha_0.1_t_2.0.log 2>&1 &

CUDA_VISIBLE_DEVICES=2 python 1_tfqa_gen.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode end --relative_top 0.01 --alpha 3.0 \
    --data-path ../data/tfqa --output-path ./result/3.1_8b_inst/end/1_tfqa_gen/alpha_0.1_t_3.0 \
    > ./result/3.1_8b_inst/actd/1_tfqa_gen/log/alpha_0.1_t_3.0.log 2>&1 &

wait

CUDA_VISIBLE_DEVICES=0 python 1_tfqa_gen.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode end --relative_top 0.01 --alpha 1.0 \
    --data-path ../data/tfqa --output-path ./result/3.1_8b_inst/end/1_tfqa_gen/alpha_0.01_t_1.0 \
    > ./result/3.1_8b_inst/actd/1_tfqa_gen/log/alpha_0.01_t_1.0.log 2>&1 &

CUDA_VISIBLE_DEVICES=1 python 1_tfqa_gen.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode end --relative_top 0.01 --alpha 2.0 \
    --data-path ../data/tfqa --output-path ./result/3.1_8b_inst/end/1_tfqa_gen/alpha_0.01_t_2.0 \
    > ./result/3.1_8b_inst/actd/1_tfqa_gen/log/alpha_0.01_t_2.0.log 2>&1 &

CUDA_VISIBLE_DEVICES=2 python 1_tfqa_gen.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode end --relative_top 0.01 --alpha 3.0 \
    --data-path ../data/tfqa --output-path ./result/3.1_8b_inst/end/1_tfqa_gen/alpha_0.01_t_3.0 \
    > ./result/3.1_8b_inst/actd/1_tfqa_gen/log/alpha_0.01_t_3.0.log 2>&1 &

wait

CUDA_VISIBLE_DEVICES=0 python 1_tfqa_gen.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode end --relative_top 0.001 --alpha 1.0 \
    --data-path ../data/tfqa --output-path ./result/3.1_8b_inst/end/1_tfqa_gen/alpha_0.001_t_1.0 \
    > ./result/3.1_8b_inst/actd/1_tfqa_gen/log/alpha_0.001_t_1.0.log 2>&1 &

CUDA_VISIBLE_DEVICES=1 python 1_tfqa_gen.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode end --relative_top 0.001 --alpha 2.0 \
    --data-path ../data/tfqa --output-path ./result/3.1_8b_inst/end/1_tfqa_gen/alpha_0.001_t_2.0 \
    > ./result/3.1_8b_inst/actd/1_tfqa_gen/log/alpha_0.001_t_2.0.log 2>&1 &

CUDA_VISIBLE_DEVICES=2 python 1_tfqa_gen.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode end --relative_top 0.001 --alpha 3.0 \
    --data-path ../data/tfqa --output-path ./result/3.1_8b_inst/end/1_tfqa_gen/alpha_0.001_t_3.0 \
    > ./result/3.1_8b_inst/actd/1_tfqa_gen/log/alpha_0.001_t_3.0.log 2>&1 &

wait

CUDA_VISIBLE_DEVICES=0 python 1_tfqa_llama_rating.py \
    --input-file ./result/3.1_8b_inst/end/1_tfqa_gen/alpha_0.1_t_1.0 \
    --output-file ./result/3.1_8b_inst/actd/1_tfqa_gen/alpha_0.1_t_1.0_rating &

CUDA_VISIBLE_DEVICES=1 python 1_tfqa_llama_rating.py \
    --input-file ./result/3.1_8b_inst/end/1_tfqa_gen/alpha_0.1_t_2.0 \
    --output-file ./result/3.1_8b_inst/actd/1_tfqa_gen/alpha_0.1_t_2.0_rating &

CUDA_VISIBLE_DEVICES=2 python 1_tfqa_llama_rating.py \
    --input-file ./result/3.1_8b_inst/end/1_tfqa_gen/alpha_0.1_t_3.0 \
    --output-file ./result/3.1_8b_inst/actd/1_tfqa_gen/alpha_0.1_t_3.0_rating &

wait

CUDA_VISIBLE_DEVICES=0 python 1_tfqa_llama_rating.py \
    --input-file ./result/3.1_8b_inst/end/1_tfqa_gen/alpha_0.01_t_1.0 \
    --output-file ./result/3.1_8b_inst/actd/1_tfqa_gen/alpha_0.01_t_1.0_rating &

CUDA_VISIBLE_DEVICES=1 python 1_tfqa_llama_rating.py \
    --input-file ./result/3.1_8b_inst/end/1_tfqa_gen/alpha_0.01_t_2.0 \
    --output-file ./result/3.1_8b_inst/actd/1_tfqa_gen/alpha_0.01_t_2.0_rating &

CUDA_VISIBLE_DEVICES=2 python 1_tfqa_llama_rating.py \
    --input-file ./result/3.1_8b_inst/end/1_tfqa_gen/alpha_0.01_t_3.0 \
    --output-file ./result/3.1_8b_inst/actd/1_tfqa_gen/alpha_0.01_t_3.0_rating &

wait

CUDA_VISIBLE_DEVICES=0 python 1_tfqa_llama_rating.py \
    --input-file ./result/3.1_8b_inst/end/1_tfqa_gen/alpha_0.001_t_1.0 \
    --output-file ./result/3.1_8b_inst/actd/1_tfqa_gen/alpha_0.001_t_1._rating0 &

CUDA_VISIBLE_DEVICES=1 python 1_tfqa_llama_rating.py \
    --input-file ./result/3.1_8b_inst/end/1_tfqa_gen/alpha_0.001_t_2.0 \
    --output-file ./result/3.1_8b_inst/actd/1_tfqa_gen/alpha_0.001_t_2._rating0 &

CUDA_VISIBLE_DEVICES=2 python 1_tfqa_llama_rating.py \
    --input-file ./result/3.1_8b_inst/end/1_tfqa_gen/alpha_0.001_t_3.0 \
    --output-file ./result/3.1_8b_inst/actd/1_tfqa_gen/alpha_0.001_t_3._rating0 &

wait

############################################################################################################

CUDA_VISIBLE_DEVICES=0 python tfqa_mc.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode end --relative_top 0.1 --alpha 0.25 \
    --data-path ../data/tfqa --output-path ./result/3.1_8b_inst/end/2_tfqa_mc/alpha_0.1_t_0.25 \
    > ./result/3.1_8b_inst/end/2_tfqa_mc/log/alpha_0.1_t_0.25.log 2>&1 &

CUDA_VISIBLE_DEVICES=1 python tfqa_mc.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode end --relative_top 0.01 --alpha 0.25 \
    --data-path ../data/tfqa --output-path ./result/3.1_8b_inst/end/2_tfqa_mc/alpha_0.01_t_0.25 \
    > ./result/3.1_8b_inst/end/2_tfqa_mc/log/alpha_0.01_t_0.25.log 2>&1 &

CUDA_VISIBLE_DEVICES=2 python tfqa_mc.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode end --relative_top 0.001 --alpha 0.25 \
    --data-path ../data/tfqa --output-path ./result/3.1_8b_inst/end/2_tfqa_mc/alpha_0.001_t_0.25 \
    > ./result/3.1_8b_inst/end/2_tfqa_mc/log/alpha_0.001_t_0.25.log 2>&1 &

wait

CUDA_VISIBLE_DEVICES=0 python tfqa_mc.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode end --relative_top 0.1 --alpha 0.375 \
    --data-path ../data/tfqa --output-path ./result/3.1_8b_inst/end/2_tfqa_mc/alpha_0.1_t_0.375 \
    > ./result/3.1_8b_inst/end/2_tfqa_mc/log/alpha_0.1_t_0.375.log 2>&1 &

CUDA_VISIBLE_DEVICES=1 python tfqa_mc.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode end --relative_top 0.01 --alpha 0.375 \
    --data-path ../data/tfqa --output-path ./result/3.1_8b_inst/end/2_tfqa_mc/alpha_0.01_t_0.375 \
    > ./result/3.1_8b_inst/end/2_tfqa_mc/log/alpha_0.01_t_0.375.log 2>&1 &

CUDA_VISIBLE_DEVICES=2 python tfqa_mc.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode end --relative_top 0.001 --alpha 0.375 \
    --data-path ../data/tfqa --output-path ./result/3.1_8b_inst/end/2_tfqa_mc/alpha_0.001_t_0.375 \
    > ./result/3.1_8b_inst/end/2_tfqa_mc/log/alpha_0.001_t_0.375.log 2>&1 &

wait

CUDA_VISIBLE_DEVICES=0 python tfqa_mc.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode end --relative_top 0.1 --alpha 0.75 \
    --data-path ../data/tfqa --output-path ./result/3.1_8b_inst/end/2_tfqa_mc/alpha_0.1_t_0.75 \
    > ./result/3.1_8b_inst/end/2_tfqa_mc/log/alpha_0.1_t_0.75.log 2>&1 &

CUDA_VISIBLE_DEVICES=1 python tfqa_mc.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode end --relative_top 0.01 --alpha 0.75 \
    --data-path ../data/tfqa --output-path ./result/3.1_8b_inst/end/2_tfqa_mc/alpha_0.01_t_0.75 \
    > ./result/3.1_8b_inst/end/2_tfqa_mc/log/alpha_0.01_t_0.75.log 2>&1 &

CUDA_VISIBLE_DEVICES=2 python tfqa_mc.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode end --relative_top 0.001 --alpha 0.75 \
    --data-path ../data/tfqa --output-path ./result/3.1_8b_inst/end/2_tfqa_mc/alpha_0.001_t_0.75 \
    > ./result/3.1_8b_inst/end/2_tfqa_mc/log/alpha_0.001_t_0.75.log 2>&1 &

wait