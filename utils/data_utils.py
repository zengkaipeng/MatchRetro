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


def parse_num_class(num_class):
    """Parse a non-negative reaction-class count for a command-line option."""
    num_class = int(num_class)
    if num_class < 0:
        raise ValueError("num_class must be non-negative")
    return num_class


def get_rxn_special_tokens(num_class):
    if num_class is None or num_class <= 0:
        return set()
    return {f"<RXN>_{i}" for i in range(num_class)}


def validate_tokenizer_compatibility(tokenizer, sp_token, *, context):
    required = set(sp_token or ())
    available = set(tokenizer.token2idx)
    missing = sorted(required - available)
    if missing:
        preview = ", ".join(missing[:5])
        if len(missing) > 5:
            preview += ", ..."
        raise ValueError(
            f"{context} is incompatible with --num_class: missing tokenizer "
            f"tokens {preview}. Stage I and Stage II/inference must use the "
            "same --num_class value."
        )
    expected_rxn = {token for token in required if token.startswith("<RXN>_")}
    actual_rxn = {token for token in available if token.startswith("<RXN>_")}
    if actual_rxn != expected_rxn:
        raise ValueError(
            f"{context} is incompatible with --num_class: tokenizer contains "
            f"{len(actual_rxn)} reaction-class tokens but {len(expected_rxn)} "
            "are expected. Stage I and Stage II/inference must use the same "
            "--num_class value."
        )


def validate_model_architecture(model_arch):
    if "n_class" in model_arch:
        raise ValueError(
            "model architecture JSON must not define n_class; pass "
            "--num_class to select class conditioning"
        )


def load_model_architecture(model_arch_path):
    with open(model_arch_path) as fin:
        model_arch = json.load(fin)
    validate_model_architecture(model_arch)
    return model_arch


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


def load_rxn_class_labels(df, context="dataset", num_class=None):
    if "class" not in df.columns:
        raise ValueError(
            f"{context} requires a 'class' column when class-conditioned "
            "training/inference is enabled"
        )
    if df["class"].isnull().any():
        raise ValueError(f"{context} contains empty reaction class values")

    rxn_class = df["class"].astype(int)
    bad_mask = rxn_class < 0
    if num_class is not None:
        bad_mask |= rxn_class >= num_class
    if bad_mask.any():
        bad_values = sorted(set(rxn_class[bad_mask].tolist()))
        if num_class is None:
            raise ValueError(
                f"{context} contains invalid reaction class ids: {bad_values}"
            )
        raise ValueError(
            f"{context} contains reaction class ids outside [0, {num_class - 1}]: "
            f"{bad_values}"
        )
    return rxn_class.tolist()


def load_inference_data(
    data_dir,
    verbose=True,
    start_id=1,
    end_id=-1,
    return_range=False,
    require_class=False,
    num_class=None,
):
    df_train = pandas.read_csv(data_dir)
    prods, rxns, cs = [], [], []
    if end_id < 0 or end_id > len(df_train):
        end_id = len(df_train)
    real_data = df_train.iloc[start_id - 1: end_id]
    if require_class:
        class_values = load_rxn_class_labels(
            real_data,
            context=f"inference data {data_dir}",
            num_class=num_class,
        )
    elif "class" in real_data.columns:
        class_values = real_data["class"].tolist()
    else:
        class_values = [None] * len(real_data)
    iter_x = tqdm(real_data.iterrows(), total=len(real_data)) \
        if verbose else real_data.iterrows()
    for row_idx, (idx, resu) in enumerate(iter_x):
        rea, prd = resu['reactants>reagents>production'].strip().split('>>')
        cs.append(class_values[row_idx])
        resu['answer'] = clear_map_number(rea)
        prods.append(prd)
        rxns.append(resu)
    if not return_range:
        return prods, cs, rxns
    else:
        return prods, cs, rxns, start_id, end_id
