import os
import json
import pandas
import torch
import random
import numpy as np
from tqdm import tqdm
from .chemistry_parse import clear_map_number
from .tokenlizer import DEFAULT_SP, Tokenizer


def should_early_stop_by_best_epoch(best_metric_ep, current_ep, history_len):
    return all(current_ep - x >= history_len for x in best_metric_ep.values())


def fix_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_moles(data_dir, part=None, verbose=False):
    if part is None:
        data_path = data_dir
    else:
        data_path = os.path.join(data_dir, f'canonicalized_raw_{part}.csv')
    df_train = pandas.read_csv(data_path)
    moles, reacts = set(), set()
    iter_x = tqdm(df_train['reactants>reagents>production'])\
        if verbose else df_train['reactants>reagents>production']
    for idx, resu in enumerate(iter_x):
        rea, prd = resu.strip().split('>>')
        rea = clear_map_number(rea)
        prd = clear_map_number(prd)
        moles.update(rea.split('.'))
        moles.add(prd)
        if '.' in rea:
            reacts.add(rea)
    return sorted(list(moles)), sorted(list(reacts))


def load_tokenizer_from_json(
    token_path, sp_token=DEFAULT_SP, require_token_to_atom=False
):
    with open(token_path) as fin:
        token_ctx = json.load(fin)
    if isinstance(token_ctx, dict):
        tokens = token_ctx["tokens"]
        token_to_atom = token_ctx.get("token_to_symbols", None)
        if require_token_to_atom and token_to_atom is None:
            raise ValueError(
                "token_to_symbols must be provided when "
                "require_token_to_atom=True"
            )
        return Tokenizer(tokens, sp_token=sp_token, token_to_atom=token_to_atom)
    if require_token_to_atom:
        raise TypeError(
            "token file must be a dict when require_token_to_atom=True"
        )
    if isinstance(token_ctx, list):
        return Tokenizer(token_ctx, sp_token=sp_token)
    raise TypeError("token file must be a dict or list")


def load_inference_data(
    data_dir, verbose=True, start_id=1,
    end_id=-1, return_range=False
):
    df_train = pandas.read_csv(data_dir)
    prods, rxns, cs = [], [], []
    if end_id < 0 or end_id > len(df_train):
        end_id = len(df_train)
    real_data = df_train.iloc[start_id - 1: end_id]
    iter_x = tqdm(real_data.iterrows(), total=len(real_data)) \
        if verbose else real_data.iterrows()
    for idx, resu in iter_x:
        rea, prd = resu['reactants>reagents>production'].strip().split('>>')
        cs.append(resu.get('class', None))
        resu['answer'] = clear_map_number(rea)
        prods.append(prd)
        rxns.append(resu)
    if not return_range:
        return prods, cs, rxns
    else:
        return prods, cs, rxns, start_id, end_id
