import torch
import numpy as np
import torch.nn.functional as F
import pdb

class CDScorer:
    def __init__(self, model1, model2, tokenizer, device='cuda'):
        self.model = model1
        self.model_cd = model2
        self.tokenizer = tokenizer
        self.device = device

    def get_relative_top_filter(self, scores: torch.FloatTensor, relative_top: float = 0.1, min_tokens_to_keep: int = 1):
        sorted_logits, sorted_indices = torch.sort(scores, descending=True)
        min_thresh = sorted_logits[..., min_tokens_to_keep-1] 
        probs_max = torch.max(scores, dim=-1).values
        probs_thresh = probs_max + np.log(relative_top)
        probs_thresh = torch.min(min_thresh, probs_thresh)
        probs_thresh = probs_thresh.unsqueeze(-1)
        return scores < probs_thresh

    def get_filter_new(self, scores: torch.FloatTensor, relative_top: float = 0.1, min_tokens_to_keep: int = 1):
        # scores_normalized = scores.log_softmax(dim=-1)
        scores_normalized = scores.log_softmax(dim=-1)
        sorted_logits, sorted_indices = torch.sort(scores_normalized, descending=True)
        min_thresh = sorted_logits[..., min_tokens_to_keep-1] 
        probs_max = torch.max(scores_normalized, dim=-1).values
        probs_thresh = probs_max + np.log(relative_top)
        probs_thresh = torch.min(min_thresh, probs_thresh)
        probs_thresh = probs_thresh.unsqueeze(-1)
        return scores_normalized < probs_thresh


    def lm_score(
        self,
        input_text1,
        input_text2,
        mode='baseline',       # 'baseline' | 'two_model_diff'
        cd_temperature=1.0,
        relative_top=0.1,
        relative_top_value=-1000.0,
        post_softmax=True,
        mature_layer=None, premature_layer=None, candidate_premature_layers=None,
        alpha=0.0,
        logits=False,
        verbose=False
    ):
        with torch.no_grad():
            input_text = input_text1 + input_text2
            input_ids = self.tokenizer(input_text, return_tensors="pt").input_ids.to(self.device)
            prefix_ids = self.tokenizer(input_text1, return_tensors="pt").input_ids.to(self.device)
            continue_ids = input_ids[0, prefix_ids.shape[-1]:]

            if mode == 'greedy':
                outputs = self.model(input_ids)[0].squeeze(0)  # (seq_len, vocab_size)
                outputs = outputs.log_softmax(dim=-1)
                relevant_outputs = outputs[prefix_ids.shape[-1] - 1 : -1, :]
                relevant_outputs = relevant_outputs.float()
                log_probs = relevant_outputs[range(relevant_outputs.shape[0]), continue_ids].sum().item()

            else:
                raise ValueError(f"mode='{mode}'")

        return log_probs