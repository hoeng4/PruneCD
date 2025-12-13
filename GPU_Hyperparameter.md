# GPU & Hyperparameter Settings
- All methods were evaluated after hyperparameter tuning, and the reported results correspond to their best-performing configurations.
Below, we provide an explanation of the hyperparameters along with their selected settings.
For detailed descriptions of the hyperparameter choices and tuning procedures, please refer to the Appendix of the paper.

- Variations in performance may be observed across different GPU models and PyTorch versions. When the device changes, hyperparameter tuning should be performed again.

## Hyperparameter Explanaition
- **PruneCD**
    - prune_{k} : number of layers pruned (skipped) for amateur logits 
    - t : cd temperature
- DoLa
    - high : upper half bucket
    - low : lower half bucket
- Activation Decoding
    - info : info layer 
    - t : entropy scaler alpha
- END
    - a : relative top filter threshold 
    - l : entropy scaler


## GPU & Hyperparameter Setting
### meta-llama/Llama-3.1-8B-Instruct (NVIDIA A100-SXM4-80GB)
| Method | TFQA Gen | TFQA MC | TriviaQA | NQ | StrQA | GSM8K |
|-------|----------|---------|----------|----|-------|-------|
| Greedy | - | - | - | - | - | - |
| DoLa | high | high | high | high | high | high |
| ActD | info_28_t_0.8 | info_32_t_0.2 | info_30_t_0.2 | info_30_t_0.2 | info_28_t_0.2 | info_32_t_0.2 |
| END | a_0.01_l_3.0 | a_0.001_l_0.50 | a_0.1_l_0.25 | a_0.1_l_0.25 | a_0.1_l_1.0 | a_0.1_l_1.0 |
| PruneCD (ours) | prune_4_t_1.50 | prune_3_t_1.0 | prune_3_t_0.15 | prune_8_t_0.15 | prune_5_t_0.20 | prune_3_t_0.20 |

### meta-llama/Llama-3.2-3B-Instruct (NVIDIA RTX 6000 Ada Generation)
| Method | TFQA Gen | TFQA MC | TriviaQA | NQ | StrQA | GSM8K |
|-------|----------|---------|----------|----|-------|-------|
| Greedy | - | - | - | - | - | - |
| DoLa | low | low | low | high | low | high |
| ActD | info_22_t_0.8 | info_24_t_0.4 | info_28_t_0.6 | info_28_t_0.2 | info_24_t_0.2 | info_28_t_0.4 |
| END | a_0.001_l_1.0 | a_0.001_l_0.25 | a_0.1_l_0.25 | a_0.1_l_0.25 | a_0.1_l_1.0 | a_0.1_l_1.0 |
| PruneCD (ours) | prune_3_t_1.50 | prune_3_t_1.0 | prune_6_t_0.15 | prune_3_t_0.15 | prune_4_t_0.20 | prune_6_t_0.20 |

### meta-llama/Llama-3.2-1B-Instruct (NVIDIA RTX 6000 Ada Generation)
| Method | TFQA Gen | TFQA MC | TriviaQA | NQ | StrQA | GSM8K |
|-------|----------|---------|----------|----|-------|-------|
| Greedy | - | - | - | - | - | - |
| DoLa | low | low | high | low | high | low |
| ActD | info_16_t_0.6 | info_16_t_0.8 | info_16_t_0.6 | info_16_t_0.2 | info_16_t_0.6 | info_16_t_0.4 |
| END | a_0.1_l_3.0 | a_0.01_l_0.50 | a_0.1_l_0.50 | a_0.1_l_0.50 | a_0.1_l_1.0 | a_0.1_l_2.0 |
| PruneCD (ours) | prune_2_t_1.50 | prune_1_t_1.0 | prune_3_t_0.20 | prune_3_t_0.15 | prune_2_t_0.30 | prune_3_t_0.20 |