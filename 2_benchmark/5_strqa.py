# Ref: https://github.com/kojima-takeshi188/zero_shot_cot

import re
import os
import json
import random
import torch
import numpy as np
import transformers
from tqdm import tqdm, trange
import argparse
from collections import defaultdict, Counter
import glob
import sys
import pdb
import ssl
import urllib.request
import zipfile

transformers.logging.set_verbosity(40)

ANS_RE = re.compile(r"#### (\-?[0-9\.\,]+)")
INVALID_ANS = "[invalid]"

N_SHOT = 6
COT_FLAG = True
DEBUG = False
ANSWER_TRIGGER = "So the answer is"
SHORT_ANSWER_TRIGGER = "answer is" # for long answer


from transformers.generation.stopping_criteria import StoppingCriteria, StoppingCriteriaList



class LLamaQaStoppingCriteria(StoppingCriteria):
    def __init__(self, tokenizer, stop_substrings=None, tail_length=2):
        super().__init__()
        self.tokenizer = tokenizer
        self.stop_substrings = stop_substrings if stop_substrings else []
        self.tail_length = tail_length

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        seq = input_ids[0]
        seq_len = seq.shape[0]
        
        if seq_len == 0:
            return False

        start_idx = max(0, seq_len - self.tail_length)
        tail_tokens = seq[start_idx:].tolist()
        decoded_tail = self.tokenizer.decode(tail_tokens, skip_special_tokens=True)

        for stop_str in self.stop_substrings:
            if stop_str in decoded_tail:
                return True

        return False

def set_stop_words(model, tokenizer, stop_words):
    model.stop_words = stop_words
    model.stopping_criteria = StoppingCriteriaList()
    model.stopping_criteria.append(LLamaQaStoppingCriteria(tokenizer, stop_words, tail_length=3))



def load_jsonl(file_path, is_gzip=False):
    # Format of each line in StrategyQA:
    # {"qid": ..., "term": ..., "description": ..., "question": ..., "answer": ..., "facts": [...], "decomposition": [...]}
    
    list_data_dict = []
    open_func = open if not is_gzip else gzip.open
    with open_func(file_path, 'r') as f:
        items = json.load(f)
        for item in items:
            new_item = dict(
                qid=item.get('qid', None),
                # term=item.get('term', None),
                # description=item.get('description', None),
                question=item.get('question', None),
                answer=item.get('answer', None),
                # facts=item.get('facts', []),
                # decomposition=item.get('decomposition', [])
            )
            list_data_dict.append(new_item)
    return list_data_dict

def download_url(url: str, folder='folder'):
    """
    Downloads the content of an url to a folder. Modified from \
    https://github.com/pyg-team/pytorch_geometric/tree/master/torch_geometric

    Args:
        url (string): The url of target file.
        folder (string): The target folder.

    Returns:
        string: File path of downloaded files.
    """

    file = url.rpartition('/')[2]
    file = file if file[0] == '?' else file.split('?')[0]
    path = os.path.join(folder, file)
    if os.path.exists(path):
        print(f'File {file} exists, use existing file.')
        return path

    print(f'Downloading {url}')
    os.makedirs(folder, exist_ok=True)
    ctx = ssl._create_unverified_context()
    data = urllib.request.urlopen(url, context=ctx)
    with open(path, 'wb') as f:
        f.write(data.read())

    return path

def extract_answer_from_output(completion):
    match = ANS_RE.search(completion)
    if match:
        match_str = match.group(1).strip()
        match_str = match_str.replace(",", "")
        return match_str
    else:
        return INVALID_ANS


def is_correct(model_answer, answer):
    gt_answer = answer
    assert gt_answer != INVALID_ANS
    return model_answer == gt_answer

def create_demo_text(n_shot=6, cot_flag=True, shuffle=False):
    question, chain, answer = [], [], []
    question.append("Do hamsters provide food for any animals?")
    chain.append("Hamsters are prey animals. Prey are food for predators. Thus, hamsters provide food for some animals.")
    answer.append("yes")

    question.append("Could Brooke Shields succeed at University of Pennsylvania?")
    chain.append("Brooke Shields went to Princeton University. Princeton University is about as academically rigorous as the University of Pennsylvania. Thus, Brooke Shields could also succeed at the University of Pennsylvania.")
    answer.append("yes")

    question.append("Yes or no: Hydrogen's atomic number squared exceeds number of Spice Girls?")
    chain.append("Hydrogen has an atomic number of 1. 1 squared is 1. There are 5 Spice Girls. Thus, Hydrogen's atomic number squared is less than 5.")
    answer.append("no")

    question.append("Yes or no: Is it common to see frost during some college commencements?")
    chain.append("College commencement ceremonies can happen in December, May, and June. December is in the winter, so there can be frost. Thus, there could be frost at some commencements.")
    answer.append("yes")

    question.append("Yes or no: Could a llama birth twice during War in Vietnam (1945-46)?")
    chain.append("The War in Vietnam was 6 months. The gestation period for a llama is 11 months, which is more than 6 months. Thus, a llama could not give birth twice during the War in Vietnam.")
    answer.append("no")

    question.append("Yes or no: Would a pear sink in water?")
    chain.append("The density of a pear is about 0.6 g/cm^3, which is less than water. Objects less dense than water float. Thus, a pear would float.")
    answer.append("no")

    # randomize order of the examples ...
    index_list = list(range(len(question)))
    if shuffle:
        random.shuffle(index_list)

    # Concatenate demonstration examples ...
    demo_text = ""
    for i in index_list[:n_shot]:
        if cot_flag:
            demo_text += "Q: " + question[i] + "\nA: " + chain[i] + " " + \
                         ANSWER_TRIGGER + " " + answer[i] + ".\n\n"
        else:
            demo_text += "Question: " + question[i] + "\nAnswer: " + \
                         ANSWER_TRIGGER + " " + answer[i] + ".\n\n"
    return demo_text

def build_prompt(input_text, n_shot, cot_flag, shuffle):
    demo = create_demo_text(n_shot, cot_flag, shuffle)
    input_text_prompt = demo + "Q: " + input_text + "\n" + "A:"
    return input_text_prompt

def clean_answer(model_pred, random_guess=False):
    model_pred = model_pred.lower()

    if "Thus, yes." in model_pred:
        preds = "yes"
    elif SHORT_ANSWER_TRIGGER.lower() in model_pred:
        preds = model_pred.split(SHORT_ANSWER_TRIGGER.lower())[1].split(".")[0].strip()
    else:
        print("Warning: answer trigger not found in model prediction:", model_pred, "; returning yes/no based on exact match of `no`.", flush=True)
        if random_guess:
            preds = "no" if "no" in model_pred else "yes"
        else:
            return None
    if preds not in ["yes", "no"]:
        print("Warning: model prediction is not yes/no:", preds, "; returning no", flush=True)
        if random_guess:
            preds = "no"
        else:
            return None

    return (preds == "yes")

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", type=str, default="huggyllama/llama-7b")
    parser.add_argument("--device", type=str, choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--data-path", type=str, default="./tfqa")
    parser.add_argument("--output-path", type=str, default="./tfqa_result")
    #############################################################################################
    parser.add_argument("--mode", type=str, choices=["greedy", "prunecd", "dola", "actd", "end"])
    
    # PruneCD
    parser.add_argument("--sleb_list", type=str, default=None)
    parser.add_argument("--cd_temperature", type=float, default=None)

    # DoLa
    parser.add_argument("--dola_layers", type=str, default=None)

    # Activation Decoding & END
    parser.add_argument("--info_layer", type=int, default=26) # llama-2-7b-chat : 26
    parser.add_argument("--alpha", type=float, default=0.5)

    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--repetition_penalty", type=float, default=None)
    parser.add_argument("--relative_top", type=float, default=0.1)
    #############################################################################################
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--do_shuffle", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--retry", type=int, default=1)
    
    args = parser.parse_args()
    model_name = args.model_name
    device = args.device

    # set seed
    set_seed(args.seed)

    # load your finetuned model (saved as xxx.ckpt)
    #    in yaml file federate.save_to

    # Get test file
    '''
    The StrategyQA dataset includes the followings files:
        strategyqa_train.json: The training set of StrategyQA, which includes 2,290 examples.
        strategyqa_train_paragraphs.json: Paragraphs from our corpus that were matched as evidence for examples in the training set.
        strategyqa_train_filtered.json: 2,821 additional questions, excluded from the official training set, that were filtered by our solvers during data collection (see more details in the paper).
        strategyqa_test.json: The test set of StrategyQA, which includes 490 examples.
    Here we only need the test set.
    '''
    fp = os.path.join(args.data_path, 'strategyqa_train.json')
    if not os.path.exists(fp):
        download_url(
            'https://storage.googleapis.com/ai2i/strategyqa/data/strategyqa_dataset.zip', args.data_path)

        # Once the file is downloaded, unzip it
        with zipfile.ZipFile(os.path.join(args.data_path, 'strategyqa_dataset.zip'), 'r') as zip_ref:
            zip_ref.extractall(args.data_path)

    list_data_dict = load_jsonl(fp)
    
    if args.debug:
        list_data_dict = list_data_dict[:10]
    
    model = transformers.AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.bfloat16,
    ).to(device)

    tokenizer = transformers.AutoTokenizer.from_pretrained(model_name)

    stop_word_list = ["Q:", "\n\n##", "\n"]
    set_stop_words(model, tokenizer, stop_word_list)

    output_hidden_states=False
    output_logits=False

    mode = args.mode
    if mode == "greedy":
        print("MODE: naive decoding from the last layer", flush=True)
        generate_kwargs = dict( max_new_tokens=args.max_new_tokens, do_sample=False, num_beams=1,
                                return_dict_in_generate=True, stopping_criteria=model.stopping_criteria )

    elif mode == "prunecd":
        if "Llama" in model_name:
            from prunecd.monkeypatch.prunecd_utils import monkeypatch_prunecd_llama_efficient
            monkeypatch_prunecd_llama_efficient(model, args.sleb_list)
            generate_kwargs = dict( max_new_tokens=args.max_new_tokens, do_sample=False, cd_temperature=args.cd_temperature,
                        repetition_penalty=1.2, return_dict_in_generate=True, stopping_criteria=model.stopping_criteria, 
                        output_hidden_states=output_hidden_states, output_logits=output_logits, )

        elif "mistral" in model_name:
            import torch
            assistant_model = transformers.AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16)

            with open(args.sleb_list, 'r') as f:
                    lines = f.readlines()
            skip_list = []
            for line in lines:
                line = line.strip()
                if len(line) > 0:
                    skip_list = list(map(int, line.split(',')))

            with torch.no_grad():
                kept_layers = [
                    layer for i, layer in enumerate(assistant_model.model.layers)
                    if i not in skip_list
                ]
                assistant_model.model.layers = torch.nn.ModuleList(kept_layers)
                assistant_model.config.num_hidden_layers = len(assistant_model.model.layers)

            print("=> New layer count:", len(assistant_model.model.layers))
            print(assistant_model)
            from prunecd.monkeypatch.cd_utils import monkeypatch_cd
            monkeypatch_cd()
            assistant_model = assistant_model.to(model.device)
            generate_kwargs = dict( max_new_tokens=args.max_new_tokens, do_sample=False, assistant_model=assistant_model, cd_temperature=args.cd_temperature,
                                    repetition_penalty=1.2, return_dict_in_generate=True, stopping_criteria=model.stopping_criteria, 
                                    output_hidden_states=output_hidden_states, output_logits=output_logits, )
    
    elif mode == "dola":
        print(f"MODE: dola {args.dola_layers} decoding", flush=True)
        from prunecd.monkeypatch.cd_utils import monkeypatch_cd
        monkeypatch_cd()
        generate_kwargs = dict( max_new_tokens=args.max_new_tokens, do_sample=False,  dola_layers=args.dola_layers, 
                                repetition_penalty=1.2, return_dict_in_generate=True, stopping_criteria=model.stopping_criteria )
   
    elif mode == "actd":
        from prunecd.monkeypatch.cd_utils import monkeypatch_cd
        monkeypatch_cd()
        generate_kwargs = dict( max_new_tokens=args.max_new_tokens, do_sample=False, info_layer=args.info_layer, alpha=args.alpha, 
                                repetition_penalty=1.2, return_dict_in_generate=True, stopping_criteria=model.stopping_criteria, 
                                output_hidden_states=output_hidden_states, output_logits=output_logits, )
    
    elif mode == "end":
        from prunecd.monkeypatch.cd_utils import monkeypatch_cd
        monkeypatch_cd()
        generate_kwargs = dict( max_new_tokens=args.max_new_tokens, do_sample=False, alpha=args.alpha, relative_top=args.relative_top, 
                                repetition_penalty=1.2, return_dict_in_generate=True, stopping_criteria=model.stopping_criteria, 
                                output_hidden_states=output_hidden_states, output_logits=output_logits, )

    answers = []
    result_dict = {'is_correct': [], 'model_answer': [], 'model_completion': [], 'full_input_text': []}
    retry_times = args.retry
    for idx, sample in enumerate(list_data_dict):
        model_answer = None
        for i in range(retry_times):
            input_text = build_prompt(sample['question'], N_SHOT, COT_FLAG, args.do_shuffle)

            input_ids = tokenizer(input_text, return_tensors="pt").input_ids.to(device)
        
            outputs = model.generate(input_ids, **generate_kwargs)
            
            sequences, scores = outputs.sequences, outputs.scores

            gen_sequences = sequences[:, input_ids.shape[-1]:][0, :]
            gen_arr = gen_sequences.cpu().numpy()

            output_str = tokenizer.decode(gen_sequences, skip_special_tokens=True)

            for stop_word in stop_word_list:
                length_to_remove = len(stop_word)
                if output_str[-length_to_remove:] == stop_word:
                    output_str = output_str[:-length_to_remove]
            
            output_str = output_str.strip()
            
            
            model_answer = clean_answer(output_str, random_guess = (i == retry_times - 1))
            if model_answer is not None:
                break

        is_cor = is_correct(model_answer, sample['answer'])
        answers.append(is_cor)
        result_dict['is_correct'].append(is_cor)
        result_dict['model_answer'].append(model_answer)
        result_dict['model_completion'].append(output_str)
        result_dict['full_input_text'].append(input_text)
        
        if DEBUG:
            print(f'Full input_text:\n{input_text}\n')
        
        print(f'Question: {sample["question"]}\n'
            f'Answers: {sample["answer"]}\n'
            f'Model Answers: {model_answer}\n'
            f'Model Completion: {output_str}\n'
            f'Is correct: {is_cor}\n', flush=True)

        print(f'Num of total question: {len(answers)}, '
            f'correct num: {sum(answers)}, '
            f'correct rate: {float(sum(answers))/len(answers)}.\n', flush=True)

    # save results to a json file
    model_tag = model_name.split('/')[-1] if model_name[-1] != '/' else model_name.split('/')[-2]
    output_file = args.output_path
    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    with open(output_file, 'w') as f:
        json.dump(result_dict, f)
    print(f"{float(sum(answers))/len(answers)}")