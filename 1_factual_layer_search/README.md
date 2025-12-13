# 1. Factual Layer Search (Appendix G.1)

**Factual layer search** is consists of 2-step.

STEP 1. Using the lightweight SLEB search algorithm (Song et al., 2024), we greedily select a set of n/2 layers, denoted as S1, that result in the smallest increase in perplexity when removed from th full model.
STEP 2. Instead of ablating each individual layer from the full layer stack L = {L0, L1, . . . , Ln−1} during the MC score based factual layer search, we perform ablation only on the filtered layer set S1 obtained in Step 1. In this setup, the runtime of SLEB for n layers is lower than the time cost required to measure MC scores for the n/2 layers, thereby reducing the overall search cost.


### STEP 1. Search-Space reduction via [SLEB](https://github.com/jiwonsong-dev/SLEB)
In the paper, factual layer search-space is reduced using **[SLEB](https://github.com/jiwonsong-dev/SLEB)**.
You can run SLEB yourself (in https://github.com/jiwonsong-dev/SLEB),  
but for convenience, we provide the logs of the SLEB:
`1_factual_layer_search/factual_layer_candidate/sleb_log/{model_name}.log`


with precomputed factual layer candidates,
**run `1_factual_layer_search/factual_layer_candidate/factual_layer_candidate.ipynb`**
to generate `.txt` files for factual layer search.  
Each file contains **a single candidate layer index**.
The generated results are saved to: `1_factual_layer_search/factual_layer_result/{model_name}/output`

### STEP 2. Factual Layer Search via Ablation

1. **Run the following scripts:**
   - `bash zip_bash/search_3.1_8b_inst.sh`
   - `bash zip_bash/search_3.2_3b_inst.sh`
   - `bash zip_bash/search_3.2_1b_inst.sh`

   The above commands evaluate **TFQA-MC** performance when each candidate layer is pruned individually.
   Each experiment removes a single layer to measure its impact on the model’s factual reasoning performance.

2. **Run `final_search.ipynb`.**
   PruneCD layer candidate sets are saved to: `Prunecd_official/prune_candidate/{model_name}`