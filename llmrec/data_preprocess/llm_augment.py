"""LLMRec Stage 1 with a local LLM: batched vLLM version of the three gpt_*.py scripts.

Tasks (same outputs as LLM_augmentation_construct_prompt/):
  ui       gpt_ui_aug.py                    -> augmented_sample_dict            {uid: {0: pos_item, 1: neg_item}}
  profile  gpt_user_profiling.py (step 1)   -> augmented_user_profiling_dict    {uid: profile text}
  attr     gpt_i_attribute_generate_aug.py  -> augmented_attribute_dict         {iid: [attr1, attr2, attr3]}
                                             + augmented_item_attribute_agg.csv (id, title, genre, attr1, attr2, attr3)
Embeddings of profiles and attributes are made afterwards by embed_augmented.py.

Differences from the original scripts:
  * all prompts of a task go to vLLM in one batch instead of one request at a time
  * candidates are numbered 1..k in the prompt and mapped back to item ids (fewer wrong ids)
  * long histories keep only the most recent --max_history items
  * unparsable answers are retried; what still fails gets a fallback and is counted in llm_augment_stats.json

Inputs (data_dir): train.json, item_attribute.csv, candidate_indices
Example:
    python data_preprocess/llm_augment.py --data_dir data/ml1m --domain movie
"""
import argparse
import json
import os
import pickle
import re
import time

import pandas as pd

DOMAINS = {
    'movie': {
        'item': 'movie',
        'ui_system': 'You are a movie recommendation system and required to recommend user with movies based on user history that each movie with title(same topic/director), year(similar years), genre(similar genre).',
        'profile_fields': "{'age': age, 'gender': gender, 'liked genre': liked genre, 'disliked genre': disliked genre, 'liked directors': liked directors, 'country': country, 'language': language}",
        'attr_names': ['director', 'country', 'language'],
        'attr_question': 'The inquired information is: director, country, language.',
    },
    'game': {
        'item': 'product',
        'ui_system': 'You are a recommendation system for a video game store and required to recommend user with products (games, consoles and accessories) based on user history that each product with title(same franchise/series), category(same platform or product type).',
        'profile_fields': "{'age': age, 'gender': gender, 'liked genre': liked game genres, 'disliked genre': disliked game genres, 'preferred platform': preferred platforms, 'preferred brand': preferred brands or publishers, 'spending level': low/medium/high}",
        'attr_names': ['brand', 'platform', 'type'],
        'attr_question': 'The inquired information is: brand (publisher or manufacturer), platform (e.g. PlayStation 4, Xbox One, Nintendo Switch, PC, Multi-platform), type (e.g. game, console, controller, headset, accessory, gift card).',
    },
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', required=True)
    parser.add_argument('--out_dir', default=None, help='Defaults to data_dir')
    parser.add_argument('--domain', choices=DOMAINS, required=True)
    parser.add_argument('--tasks', default='ui,profile,attr')
    parser.add_argument('--model', default='Qwen/Qwen3.6-35B-A3B-FP8')
    parser.add_argument('--tp', type=int, default=1, help='Tensor parallel size (GPUs)')
    parser.add_argument('--max_model_len', type=int, default=8192)
    parser.add_argument('--max_history', type=int, default=50)
    parser.add_argument('--limit_users', type=int, default=None, help='Only the first N users (and their items) for a test run')
    parser.add_argument('--retries', type=int, default=2)
    parser.add_argument('--gen_seed', type=int, default=0, help='Sampling seed of a generation; another value gives an independent set of LLM answers')
    return parser.parse_args()


def item_line(attr, i):
    return f'{attr.title[i]}, {attr.genre[i]}'


# ---------------------------------------------------------------- prompts
def ui_prompt(cfg, attr, history, candidates):
    hist = '\n'.join(f'- {item_line(attr, i)}' for i in history)
    cand = '\n'.join(f'[{n}] {item_line(attr, i)}' for n, i in enumerate(candidates, 1))
    return (f'{cfg["ui_system"]}\nUser history:\n{hist}\nCandidates:\n{cand}\n'
            f"Please output the index of user's favorite and least favorite {cfg['item']} only from candidates, but not user history. "
            "Output format: two numbers separated by '::', e.g. 3::7. Nothing else, do not give reasoning.")


def profile_prompt(cfg, attr, history):
    hist = '\n'.join(f'- {item_line(attr, i)}' for i in history)
    return (f'You are required to generate user profile based on the history of user, that each {cfg["item"]} with title and category.\n'
            f'User history:\n{hist}\n'
            f'Please output the following information of user, output format:\n{cfg["profile_fields"]}\n'
            "Please do not fill in 'unknown', but make an educated guess based on the available information and fill in the specific content. "
            'Please output only the content in the format above, no reasoning, no analysis, no introduction.')


def attr_prompt(cfg, attr, i):
    fmt = '::'.join(cfg['attr_names'])
    return (f'You are now a search engine, and required to provide the inquired information of the given {cfg["item"]} below:\n'
            f'{item_line(attr, i)}\n{cfg["attr_question"]}\n'
            f'Please output them in form of: {fmt}\n'
            f'Output only the content in the form above, i.e., {fmt}, no reasoning, no index. Make an educated guess instead of unknown.')


# ---------------------------------------------------------------- parsers (return None when the answer is unusable)
def parse_ui(text, k):
    nums = [int(x) for x in re.findall(r'\d+', text)]
    if len(nums) >= 2 and 1 <= nums[0] <= k and 1 <= nums[1] <= k and nums[0] != nums[1]:
        return nums[0], nums[1]
    return None


def parse_profile(text):
    text = ' '.join(text.split())
    return text if text.count(':') >= 3 else None


def parse_attr(text, n):
    line = next((l for l in text.strip().splitlines() if '::' in l), '')
    parts = [p.strip(' []\'"') for p in line.split('::')]
    return parts if len(parts) == n and all(parts) else None


def generate(llm, prompts, max_tokens, parse, retries, label, gen_seed=0):
    """Run prompts in one batch, retry unparsable answers with fresh samples."""
    from vllm import SamplingParams
    results = [None] * len(prompts)
    todo = list(range(len(prompts)))
    for attempt in range(retries + 1):
        params = SamplingParams(temperature=0.7, top_p=0.8, top_k=20, presence_penalty=1.5,
                                max_tokens=max_tokens, seed=gen_seed * 1000 + attempt)
        outs = llm.chat([[{'role': 'user', 'content': prompts[j]}] for j in todo], params,
                        chat_template_kwargs={'enable_thinking': False}, use_tqdm=True)
        for j, out in zip(todo, outs):
            results[j] = parse(out.outputs[0].text)
        todo = [j for j in todo if results[j] is None]
        print(f'[{label}] attempt {attempt}: {len(todo)} unparsable', flush=True)
        if not todo:
            break
    return results, todo


def main():
    args = parse_args()
    out_dir = args.out_dir or args.data_dir
    os.makedirs(out_dir, exist_ok=True)
    cfg = DOMAINS[args.domain]
    tasks = args.tasks.split(',')

    train = {int(u): v for u, v in json.load(open(os.path.join(args.data_dir, 'train.json'))).items()}
    attr = pd.read_csv(os.path.join(args.data_dir, 'item_attribute.csv'), names=['id', 'title', 'genre'], keep_default_na=False)
    candidates = pickle.load(open(os.path.join(args.data_dir, 'candidate_indices'), 'rb')).tolist()
    users = sorted(train)[:args.limit_users]
    items = list(range(len(attr)))
    if args.limit_users:
        items = sorted({i for u in users for i in train[u] + candidates[u]})

    from vllm import LLM
    llm = LLM(args.model, tensor_parallel_size=args.tp, max_model_len=args.max_model_len,
              language_model_only=True, enable_prefix_caching=True, seed=0)
    stats = {'model': args.model, 'gen_seed': args.gen_seed, 'users': len(users), 'items': len(items)}

    if 'ui' in tasks:
        t0 = time.time()
        prompts = [ui_prompt(cfg, attr, train[u][-args.max_history:], candidates[u]) for u in users]
        res, failed = generate(llm, prompts, 16, lambda t: parse_ui(t, len(candidates[0])), args.retries, 'ui', args.gen_seed)
        sample_dict = {}
        for u, r in zip(users, res):
            pos, neg = r if r else (1, len(candidates[u]))  # fallback: base model's best and worst candidate
            sample_dict[u] = {0: candidates[u][pos - 1], 1: candidates[u][neg - 1]}
        pickle.dump(sample_dict, open(os.path.join(out_dir, 'augmented_sample_dict'), 'wb'))
        stats['ui'] = {'fallback': len(failed), 'seconds': round(time.time() - t0)}

    if 'profile' in tasks:
        t0 = time.time()
        prompts = [profile_prompt(cfg, attr, train[u][-args.max_history:]) for u in users]
        res, failed = generate(llm, prompts, 256, parse_profile, args.retries, 'profile', args.gen_seed)
        fallback = lambda u: 'liked items: ' + '; '.join(attr.title[i] for i in train[u][-10:])
        profile_dict = {u: r if r else fallback(u) for u, r in zip(users, res)}
        pickle.dump(profile_dict, open(os.path.join(out_dir, 'augmented_user_profiling_dict'), 'wb'))
        stats['profile'] = {'fallback': len(failed), 'seconds': round(time.time() - t0)}

    if 'attr' in tasks:
        t0 = time.time()
        n = len(cfg['attr_names'])
        prompts = [attr_prompt(cfg, attr, i) for i in items]
        res, failed = generate(llm, prompts, 48, lambda t: parse_attr(t, n), args.retries, 'attr', args.gen_seed)
        attr_dict = {i: r if r else ['unknown'] * n for i, r in zip(items, res)}
        pickle.dump(attr_dict, open(os.path.join(out_dir, 'augmented_attribute_dict'), 'wb'))
        agg = attr.loc[items].copy()
        for k, name in enumerate(cfg['attr_names']):
            agg[name] = [attr_dict[i][k] for i in items]
        agg.to_csv(os.path.join(out_dir, 'augmented_item_attribute_agg.csv'), index=False, header=False)
        stats['attr'] = {'names': cfg['attr_names'], 'fallback': len(failed), 'seconds': round(time.time() - t0)}

    json.dump(stats, open(os.path.join(out_dir, 'llm_augment_stats.json'), 'w'), indent=1)
    print(json.dumps(stats))


if __name__ == '__main__':
    main()
