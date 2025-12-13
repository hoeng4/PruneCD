# [EMNLP 2025 Main] PruneCD: Contrasting Pruned Self Model to Improve Decoding Factuality
Official Implementation of **"[PruneCD: Contrasting Pruned Self Model to Improve Decoding Factuality](https://arxiv.org/pdf/2509.16598)"**
(https://arxiv.org/pdf/2509.16598 / https://aclanthology.org/2025.emnlp-main.1651/)

<p align="center">
  <img src="figures/figure1.png" width="600">
</p>

## Abstract
To mitigate the hallucination problem in large language models, DoLa exploits early exit logits from the same model as a contrastive prior. However, we found that these early exit logits tend to be flat, low in magnitude, and fail to reflect meaningful contrasts. 

To address this, we propose **PruneCD**, a novel contrastive decoding method that constructs the amateur model via layer pruning rather than early exit. This design leads to more informative and well-aligned logits, enabling more effective contrastive decoding. Through qualitative and quantitative analyses, we demonstrate that PruneCD consistently improves factuality with minimal inference overhead, offering a robust and practical approach to mitigating hallucinations in LLMs.



## Setup
You can use conda or docker for setting.

```bash
apt-get install git
git clone https://github.com/hoeng4/PruneCD
```

```bash
cd prunecd
pip install -e .
```

The version specified in pyproject.toml installs **transformers v4.49.0**.

## Motivation `0_motivation`
**SEE [0_motivation](0_motivation/README.md)**


## Usage

<p align="center">
  <img src="figures/figure2.png" width="1000">
</p>

### 1. Factual Layer Search via Ablation `1_factual_layer_search`
[See detailed instructions](1_factual_layer_search/README.md)

### 2. Benchmark `2_benchmark`
| Provided Methods | Benchmark Datasets |
|------------------|--------------------|
| PruneCD (Ours)   | TruthfulQA (Gen / MC) |
| Greedy Decoding | TriviaQA |
| [DoLa]             | Natural Questions |
| [Activation Decoding] | StrategyQA |
| [END]             | GSM8K |

We provide all commands required to reproduce the experiments in
`2_benchmark/zip_bash/{model_name}`.

We provide GPU settings to reproduce the results reported in the paper. 
We also provide the **best hyperparameter settings for each method used in the paper**, as reported in the tables.
The corresponding configuration files are available [here](GPU_Hyperparameter.md).

#### example
```bash
cd 2_benchmarks

# PruneCD
python 6_gsm8k.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --sleb_list ../prune_candidate/3.1_8b_inst/3.txt \
    --mode prunecd --relative_top 0.1 --cd_temperature 0.20 \
    --data-path ../data/gsm8k --output-path ./result/3.1_8b_inst/prunecd/6_gsm8k/prune_3_t_0.20

# Greedy decdoing
python 6_gsm8k.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode greedy \
    --data-path ../data/gsm8k --output-path ./result/3.1_8b_inst/greedy_decoding/6_gsm8k

# DoLa
 python 6_gsm8k.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode dola --dola_layers high \
    --data-path ../data/gsm8k --output-path ./result/3.1_8b_inst/dola_high/6_gsm8k

# Activation Decoding
python gsm8k.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode actd --info_layer 32 --alpha 0.2 \
    --data-path ../data/gsm8k --output-path ./result/3.1_8b_inst/actd/6_gsm8k/info_32_t_0.2

# END
python 6_gsm8k.py \
    --model-name meta-llama/Llama-3.1-8B-Instruct \
    --mode end --relative_top 0.1 --alpha 1.0 \
    --data-path ../data/gsm8k --output-path ./gs08/result_3.1_8b_inst/gsm8k/baseline/output/end_alpha_0.1_t_1.0

```

## References
1. DoLa: https://arxiv.org/abs/2309.03883  
2. Activation Decoding: https://arxiv.org/abs/2403.01548  
3. END : https://arxiv.org/abs/2502.03199


[DoLa]: https://arxiv.org/abs/2309.03883
[Activation Decoding]: https://arxiv.org/abs/2403.01548
[END]: https://arxiv.org/abs/2502.03199