import os
import pandas
import torch
import random
import numpy as np
from tqdm import tqdm
from .chemistry_parse import clear_map_number


def check_early_stop(*args):
    answer = True
    for x in args:
        answer &= all(t <= x[0] for t in x[1:])
    return answer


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
