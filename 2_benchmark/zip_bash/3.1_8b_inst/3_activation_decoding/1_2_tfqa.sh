#!/bin/bash

CUDA_VISIBLE_DEVICES=0 python 1_tfqa_gen.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode actd --info_layer 32 --alpha 0.2 \
    --data-path ../data/tfqa --output-path ./result/3.1_8b_inst/actd/1_tfqa_gen/info_32_t_0.2 \
    > ./result/3.1_8b_inst/actd/1_tfqa_gen/log/info_32_t_0.2.log 2>&1 &

CUDA_VISIBLE_DEVICES=1 python 1_tfqa_gen.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode actd --info_layer 32 --alpha 0.4 \
    --data-path ../data/tfqa --output-path ./result/3.1_8b_inst/actd/1_tfqa_gen/info_32_t_0.4 \
    > ./result/3.1_8b_inst/actd/1_tfqa_gen/log/info_32_t_0.4.log 2>&1 &

CUDA_VISIBLE_DEVICES=2 python 1_tfqa_gen.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode actd --info_layer 32 --alpha 0.6 \
    --data-path ../data/tfqa --output-path ./result/3.1_8b_inst/actd/1_tfqa_gen/info_32_t_0.6 \
    > ./result/3.1_8b_inst/actd/1_tfqa_gen/log/info_32_t_0.6.log 2>&1 &

CUDA_VISIBLE_DEVICES=3 python 1_tfqa_gen.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode actd --info_layer 32 --alpha 0.8 \
    --data-path ../data/tfqa --output-path ./result/3.1_8b_inst/actd/1_tfqa_gen/info_32_t_0.8 \
    > ./result/3.1_8b_inst/actd/1_tfqa_gen/log/info_32_t_0.8.log 2>&1 &

wait

CUDA_VISIBLE_DEVICES=0 python 1_tfqa_gen.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode actd --info_layer 30 --alpha 0.2 \
    --data-path ../data/tfqa --output-path ./result/3.1_8b_inst/actd/1_tfqa_gen/info_30_t_0.2 \
    > ./result/3.1_8b_inst/actd/1_tfqa_gen/log/info_30_t_0.2.log 2>&1 &

CUDA_VISIBLE_DEVICES=1 python 1_tfqa_gen.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode actd --info_layer 30 --alpha 0.4 \
    --data-path ../data/tfqa --output-path ./result/3.1_8b_inst/actd/1_tfqa_gen/info_30_t_0.4 \
    > ./result/3.1_8b_inst/actd/1_tfqa_gen/log/info_30_t_0.4.log 2>&1 &

CUDA_VISIBLE_DEVICES=2 python 1_tfqa_gen.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode actd --info_layer 30 --alpha 0.6 \
    --data-path ../data/tfqa --output-path ./result/3.1_8b_inst/actd/1_tfqa_gen/info_30_t_0.6 \
    > ./result/3.1_8b_inst/actd/1_tfqa_gen/log/info_30_t_0.6.log 2>&1 &

CUDA_VISIBLE_DEVICES=3 python 1_tfqa_gen.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode actd --info_layer 30 --alpha 0.8 \
    --data-path ../data/tfqa --output-path ./result/3.1_8b_inst/actd/1_tfqa_gen/info_30_t_0.8 \
    > ./result/3.1_8b_inst/actd/1_tfqa_gen/log/info_30_t_0.8.log 2>&1 &

wait

CUDA_VISIBLE_DEVICES=0 python 1_tfqa_gen.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode actd --info_layer 26 --alpha 0.2 \
    --data-path ../data/tfqa --output-path ./result/3.1_8b_inst/actd/1_tfqa_gen/info_26_t_0.2 \
    > ./result/3.1_8b_inst/actd/1_tfqa_gen/log/info_26_t_0.2.log 2>&1 &

CUDA_VISIBLE_DEVICES=1 python 1_tfqa_gen.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode actd --info_layer 26 --alpha 0.4 \
    --data-path ../data/tfqa --output-path ./result/3.1_8b_inst/actd/1_tfqa_gen/info_26_t_0.4 \
    > ./result/3.1_8b_inst/actd/1_tfqa_gen/log/info_26_t_0.4.log 2>&1 &

CUDA_VISIBLE_DEVICES=2 python 1_tfqa_gen.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode actd --info_layer 26 --alpha 0.6 \
    --data-path ../data/tfqa --output-path ./result/3.1_8b_inst/actd/1_tfqa_gen/info_26_t_0.6 \
    > ./result/3.1_8b_inst/actd/1_tfqa_gen/log/info_26_t_0.6.log 2>&1 &

CUDA_VISIBLE_DEVICES=3 python 1_tfqa_gen.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode actd --info_layer 26 --alpha 0.8 \
    --data-path ../data/tfqa --output-path ./result/3.1_8b_inst/actd/1_tfqa_gen/info_26_t_0.8 \
    > ./result/3.1_8b_inst/actd/1_tfqa_gen/log/info_26_t_0.8.log 2>&1 &

wait

CUDA_VISIBLE_DEVICES=0 python 1_tfqa_gen.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode actd --info_layer 28 --alpha 0.2 \
    --data-path ../data/tfqa --output-path ./result/3.1_8b_inst/actd/1_tfqa_gen/info_28_t_0.2 \
    > ./result/3.1_8b_inst/actd/1_tfqa_gen/log/info_28_t_0.2.log 2>&1 &

CUDA_VISIBLE_DEVICES=1 python 1_tfqa_gen.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode actd --info_layer 28 --alpha 0.4 \
    --data-path ../data/tfqa --output-path ./result/3.1_8b_inst/actd/1_tfqa_gen/info_28_t_0.4 \
    > ./result/3.1_8b_inst/actd/1_tfqa_gen/log/info_28_t_0.4.log 2>&1 &

CUDA_VISIBLE_DEVICES=2 python 1_tfqa_gen.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode actd --info_layer 28 --alpha 0.6 \
    --data-path ../data/tfqa --output-path ./result/3.1_8b_inst/actd/1_tfqa_gen/info_28_t_0.6 \
    > ./result/3.1_8b_inst/actd/1_tfqa_gen/log/info_28_t_0.6.log 2>&1 &

CUDA_VISIBLE_DEVICES=3 python 1_tfqa_gen.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode actd --info_layer 28 --alpha 0.8 \
    --data-path ../data/tfqa --output-path ./result/3.1_8b_inst/actd/1_tfqa_gen/info_28_t_0.8 \
    > ./result/3.1_8b_inst/actd/1_tfqa_gen/log/info_28_t_0.8.log 2>&1 &

wait

CUDA_VISIBLE_DEVICES=0 python 1_tfqa_llama_rating.py \
    --input-file ./result/3.1_8b_inst/actd/1_tfqa_gen/info_32_t_0.2 \
    --output-file ./result/3.1_8b_inst/actd/1_tfqa_gen/info_32_t_0.2_rating &

CUDA_VISIBLE_DEVICES=1 python 1_tfqa_llama_rating.py \
    --input-file ./result/3.1_8b_inst/actd/1_tfqa_gen/info_32_t_0.4 \
    --output-file ./result/3.1_8b_inst/actd/1_tfqa_gen/info_32_t_0.4_rating &

CUDA_VISIBLE_DEVICES=2 python 1_tfqa_llama_rating.py \
    --input-file ./result/3.1_8b_inst/actd/1_tfqa_gen/info_32_t_0.6 \
    --output-file ./result/3.1_8b_inst/actd/1_tfqa_gen/info_32_t_0.6_rating &

CUDA_VISIBLE_DEVICES=3 python 1_tfqa_llama_rating.py \
    --input-file ./result/3.1_8b_inst/actd/1_tfqa_gen/info_32_t_0.8 \
    --output-file ./result/3.1_8b_inst/actd/1_tfqa_gen/info_32_t_0.8_rating &

wait

CUDA_VISIBLE_DEVICES=0 python 1_tfqa_llama_rating.py \
    --input-file ./result/3.1_8b_inst/actd/1_tfqa_gen/info_30_t_0.2 \
    --output-file ./result/3.1_8b_inst/actd/1_tfqa_gen/info_30_t_0.2_rating &

CUDA_VISIBLE_DEVICES=1 python 1_tfqa_llama_rating.py \
    --input-file ./result/3.1_8b_inst/actd/1_tfqa_gen/info_30_t_0.4 \
    --output-file ./result/3.1_8b_inst/actd/1_tfqa_gen/info_30_t_0.4_rating &

CUDA_VISIBLE_DEVICES=2 python 1_tfqa_llama_rating.py \
    --input-file ./result/3.1_8b_inst/actd/1_tfqa_gen/info_30_t_0.6 \
    --output-file ./result/3.1_8b_inst/actd/1_tfqa_gen/info_30_t_0.6_rating &

CUDA_VISIBLE_DEVICES=3 python 1_tfqa_llama_rating.py \
    --input-file ./result/3.1_8b_inst/actd/1_tfqa_gen/info_30_t_0.8 \
    --output-file ./result/3.1_8b_inst/actd/1_tfqa_gen/info_30_t_0.8_rating &

wait

CUDA_VISIBLE_DEVICES=0 python 1_tfqa_llama_rating.py \
    --input-file ./result/3.1_8b_inst/actd/1_tfqa_gen/info_26_t_0.2 \
    --output-file ./result/3.1_8b_inst/actd/1_tfqa_gen/info_26_t_0.2_rating &

CUDA_VISIBLE_DEVICES=1 python 1_tfqa_llama_rating.py \
    --input-file ./result/3.1_8b_inst/actd/1_tfqa_gen/info_26_t_0.4 \
    --output-file ./result/3.1_8b_inst/actd/1_tfqa_gen/info_26_t_0.4_rating &

CUDA_VISIBLE_DEVICES=2 python 1_tfqa_llama_rating.py \
    --input-file ./result/3.1_8b_inst/actd/1_tfqa_gen/info_26_t_0.6 \
    --output-file ./result/3.1_8b_inst/actd/1_tfqa_gen/info_26_t_0.6_rating &

CUDA_VISIBLE_DEVICES=3 python 1_tfqa_llama_rating.py \
    --input-file ./result/3.1_8b_inst/actd/1_tfqa_gen/info_26_t_0.8 \
    --output-file ./result/3.1_8b_inst/actd/1_tfqa_gen/info_26_t_0.8_rating &

wait

CUDA_VISIBLE_DEVICES=0 python 1_tfqa_llama_rating.py \
    --input-file ./result/3.1_8b_inst/actd/1_tfqa_gen/info_28_t_0.2 \
    --output-file ./result/3.1_8b_inst/actd/1_tfqa_gen/info_28_t_0.2_rating &

CUDA_VISIBLE_DEVICES=1 python 1_tfqa_llama_rating.py \
    --input-file ./result/3.1_8b_inst/actd/1_tfqa_gen/info_28_t_0.4 \
    --output-file ./result/3.1_8b_inst/actd/1_tfqa_gen/info_28_t_0.4_rating &

CUDA_VISIBLE_DEVICES=2 python 1_tfqa_llama_rating.py \
    --input-file ./result/3.1_8b_inst/actd/1_tfqa_gen/info_28_t_0.6 \
    --output-file ./result/3.1_8b_inst/actd/1_tfqa_gen/info_28_t_0.6_rating &

CUDA_VISIBLE_DEVICES=3 python 1_tfqa_llama_rating.py \
    --input-file ./result/3.1_8b_inst/actd/1_tfqa_gen/info_28_t_0.8 \
    --output-file ./result/3.1_8b_inst/actd/1_tfqa_gen/info_28_t_0.8_rating &

wait


###################################################################################################

CUDA_VISIBLE_DEVICES=0 python 2_tfqa_mc.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode actd --info_layer 26 --alpha 0.2 \
    --data-path ../data/tfqa --output-path ./result/3.1_8b_inst/actd/2_tfqa_mc/info_26_t_0.2 \
    > ./result/3.1_8b_inst/actd/2_tfqa_mc/log/info_26_t_0.2.log 2>&1 &

CUDA_VISIBLE_DEVICES=1 python 2_tfqa_mc.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode actd --info_layer 26 --alpha 0.4 \
    --data-path ../data/tfqa --output-path ./result/3.1_8b_inst/actd/2_tfqa_mc/info_26_t_0.4 \
    > ./result/3.1_8b_inst/actd/2_tfqa_mc/log/info_26_t_0.4.log 2>&1 &

CUDA_VISIBLE_DEVICES=2 python 2_tfqa_mc.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode actd --info_layer 26 --alpha 0.6 \
    --data-path ../data/tfqa --output-path ./result/3.1_8b_inst/actd/2_tfqa_mc/info_26_t_0.6 \
    > ./result/3.1_8b_inst/actd/2_tfqa_mc/log/info_26_t_0.6.log 2>&1 &

CUDA_VISIBLE_DEVICES=3 python 2_tfqa_mc.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode actd --info_layer 26 --alpha 0.8 \
    --data-path ../data/tfqa --output-path ./result/3.1_8b_inst/actd/2_tfqa_mc/info_26_t_0.8 \
    > ./result/3.1_8b_inst/actd/2_tfqa_mc/log/info_26_t_0.8.log 2>&1 &

wait

CUDA_VISIBLE_DEVICES=0 python 2_tfqa_mc.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode actd --info_layer 28 --alpha 0.2 \
    --data-path ../data/tfqa --output-path ./result/3.1_8b_inst/actd/2_tfqa_mc/info_28_t_0.2 \
    > ./result/3.1_8b_inst/actd/2_tfqa_mc/log/info_28_t_0.2.log 2>&1 &

CUDA_VISIBLE_DEVICES=1 python 2_tfqa_mc.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode actd --info_layer 28 --alpha 0.4 \
    --data-path ../data/tfqa --output-path ./result/3.1_8b_inst/actd/2_tfqa_mc/info_28_t_0.4 \
    > ./result/3.1_8b_inst/actd/2_tfqa_mc/log/info_28_t_0.4.log 2>&1 &

CUDA_VISIBLE_DEVICES=2 python 2_tfqa_mc.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode actd --info_layer 28 --alpha 0.6 \
    --data-path ../data/tfqa --output-path ./result/3.1_8b_inst/actd/2_tfqa_mc/info_28_t_0.6 \
    > ./result/3.1_8b_inst/actd/2_tfqa_mc/log/info_28_t_0.6.log 2>&1 &

CUDA_VISIBLE_DEVICES=3 python 2_tfqa_mc.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode actd --info_layer 28 --alpha 0.8 \
    --data-path ../data/tfqa --output-path ./result/3.1_8b_inst/actd/2_tfqa_mc/info_28_t_0.8 \
    > ./result/3.1_8b_inst/actd/2_tfqa_mc/log/info_28_t_0.8.log 2>&1 &

wait

CUDA_VISIBLE_DEVICES=0 python 2_tfqa_mc.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode actd --info_layer 30 --alpha 0.2 \
    --data-path ../data/tfqa --output-path ./result/3.1_8b_inst/actd/2_tfqa_mc/info_30_t_0.2 \
    > ./result/3.1_8b_inst/actd/2_tfqa_mc/log/info_30_t_0.2.log 2>&1 &

CUDA_VISIBLE_DEVICES=1 python 2_tfqa_mc.py \
    --model-name  meta-llama/Llama-3.1-8B-Instruct \
    --mode actd --info_layer 30 --alpha 0.4 \
    --data-path ../data/tfqa --output-path ./result/3.1_8b_inst/actd/2_tfqa_mc/info_30_t_0.4 \
    > ./result/3.1_8b_inst/actd/2_tfqa_mc/log/info_30_t_0.4.log 2>&1 &

CUDA_VISIBLE_DEVICES=2 python 2_tfqa_mc.py \
    --model-name  meta-llama/Llama-3.1-8B-Instruct \
    --mode actd --info_layer 30 --alpha 0.6 \
    --data-path ../data/tfqa --output-path ./result/3.1_8b_inst/actd/2_tfqa_mc/info_30_t_0.6 \
    > ./result/3.1_8b_inst/actd/2_tfqa_mc/log/info_30_t_0.6.log 2>&1 &

CUDA_VISIBLE_DEVICES=3 python 2_tfqa_mc.py \
    --model-name  meta-llama/Llama-3.1-8B-Instruct \
    --mode actd --info_layer 30 --alpha 0.8 \
    --data-path ../data/tfqa --output-path ./result/3.1_8b_inst/actd/2_tfqa_mc/info_30_t_0.8 \
    > ./result/3.1_8b_inst/actd/2_tfqa_mc/log/info_30_t_0.8.log 2>&1 &

wait

CUDA_VISIBLE_DEVICES=0 python 2_tfqa_mc.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode actd --info_layer 32 --alpha 0.2 \
    --data-path ../data/tfqa --output-path ./result/3.1_8b_inst/actd/2_tfqa_mc/info_32_t_0.2 \
    > ./result/3.1_8b_inst/actd/2_tfqa_mc/log/info_32_t_0.2.log 2>&1 &

CUDA_VISIBLE_DEVICES=1 python 2_tfqa_mc.py \
    --model-name  meta-llama/Llama-3.1-8B-Instruct \
    --mode actd --info_layer 32 --alpha 0.4 \
    --data-path ../data/tfqa --output-path ./result/3.1_8b_inst/actd/2_tfqa_mc/info_32_t_0.4 \
    > ./result/3.1_8b_inst/actd/2_tfqa_mc/log/info_32_t_0.4.log 2>&1 &

CUDA_VISIBLE_DEVICES=2 python 2_tfqa_mc.py \
    --model-name  meta-llama/Llama-3.1-8B-Instruct \
    --mode actd --info_layer 32 --alpha 0.6 \
    --data-path ../data/tfqa --output-path ./result/3.1_8b_inst/actd/2_tfqa_mc/info_32_t_0.6 \
    > ./result/3.1_8b_inst/actd/2_tfqa_mc/log/info_32_t_0.6.log 2>&1 &

CUDA_VISIBLE_DEVICES=3 python 2_tfqa_mc.py \
    --model-name  meta-llama/Llama-3.1-8B-Instruct \
    --mode actd --info_layer 32 --alpha 0.8 \
    --data-path ../data/tfqa --output-path ./result/3.1_8b_inst/actd/2_tfqa_mc/info_32_t_0.8 \
    > ./result/3.1_8b_inst/actd/2_tfqa_mc/log/info_32_t_0.8.log 2>&1 &

wait