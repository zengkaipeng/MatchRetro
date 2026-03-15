import numpy as np
import re
import random
from rdkit import Chem


def cano_mol(mol):
    canonical_smi = Chem.MolToSmiles(mol)
    # print('>>', canonical_smi)
    if '.' in canonical_smi:
        canonical_smi_list = canonical_smi.split('.')
        canonical_smi_list = sorted(
            canonical_smi_list, key=lambda x: (len(x), x)
        )
        canonical_smi = '.'.join(canonical_smi_list)
    return canonical_smi


def clear_map_number(smi):
    """Clear the atom mapping number of a SMILES sequence"""
    mol = Chem.MolFromSmiles(smi)
    for atom in mol.GetAtoms():
        if atom.HasProp('molAtomMapNumber'):
            atom.ClearProp('molAtomMapNumber')
    return canonical_smiles(Chem.MolToSmiles(mol))


def cano_readd(x):
    x = clear_map_number(x)
    mol = Chem.MolFromSmiles(x)
    for idx, atom in enumerate(mol.GetAtoms()):
        atom.SetAtomMapNum(idx + 1)
    return Chem.MolToSmiles(mol)


def canonical_smiles(smi):
    """Canonicalize a SMILES without atom mapping"""
    mol = Chem.MolFromSmiles(smi)
    return smi if mol is None else cano_mol(mol)


def UpdateRank(mol, idx, prod_am_rank, reac_idx_rank, vis):
    this_atom = mol.GetAtomWithIdx(idx)
    vis.add(idx)
    min_son = mol.GetNumAtoms() + 1000
    for x in this_atom.GetNeighbors():
        nei_idx = x.GetIdx()
        if nei_idx not in vis:
            UpdateRank(mol, nei_idx, prod_am_rank, reac_idx_rank, vis)
            min_son = min(min_son, reac_idx_rank[nei_idx])

    if not this_atom.HasProp('molAtomMapNumber') or \
            this_atom.GetAtomMapNum() not in prod_am_rank:
        reac_idx_rank[idx] = min_son
    else:
        reac_idx_rank[idx] = prod_am_rank[this_atom.GetAtomMapNum()]


def GenerateDfsOrder(reac_mol, idx, reac_idx_rank, dfsOrder, vis):
    this_atom = reac_mol.GetAtomWithIdx(idx)
    vis.add(idx)
    dfsOrder.append(idx)
    possible_sons = [x.GetIdx() for x in this_atom.GetNeighbors()]
    possible_sons.sort(key=lambda x: reac_idx_rank[x])
    for x in possible_sons:
        if x not in vis:
            GenerateDfsOrder(reac_mol, x, reac_idx_rank, dfsOrder, vis)


def get_aligned_r_from_p(reac, prod, remove_am=True, return_reac_am=False):
    reac_mol = Chem.MolFromSmiles(reac)
    prod_mol = Chem.MolFromSmiles(prod)
    assert all(x.GetAtomMapNum() != 0 for x in prod_mol.GetAtoms()), \
        "Invalid Atom Mapping Given, every prod atom should have amap"

    prod_amaps = find_all_amap(prod)
    assert len(set(prod_amaps)) == prod_mol.GetNumAtoms(), \
        "Dupliated Prod Amap Number Given"

    prod_amap_prior = {v: p for p, v in enumerate(prod_amaps)}
    reac_amap_idx = {
        x.GetAtomMapNum(): x.GetIdx() for x in reac_mol.GetAtoms()
        if x.GetAtomMapNum() != 0
    }

    assert all(x in reac_amap_idx for x in prod_amaps), \
        "Prod Atom Not in Reac Found, Invalid Amap Given"

    Order, reac_idx_rank, vis = [], {}, set()

    for pam in prod_amaps:
        this_idx = reac_amap_idx[pam]
        if this_idx not in vis:
            UpdateRank(reac_mol, this_idx, prod_amap_prior, reac_idx_rank, vis)

    vis = set()
    for pam in prod_amaps:
        this_idx = reac_amap_idx[pam]
        if this_idx not in vis:
            GenerateDfsOrder(reac_mol, this_idx, reac_idx_rank, Order, vis)

    if return_reac_am:
        reac_am_infos = []
        for atom in reac_mol.GetAtoms():
            have_am = atom.HasProp('molAtomMapNumber')
            am_number = atom.GetAtomMapNum() if have_am else 0
            reac_am_infos.append((am_number, have_am))
        ordered_reac_am_infos = [reac_am_infos[idx] for idx in Order]

    if remove_am:
        for atom in reac_mol.GetAtoms():
            if atom.HasProp('molAtomMapNumber'):
                atom.ClearProp('molAtomMapNumber')
    aligned = Chem.MolToSmilesGivenOrder(reac_mol, Order)
    if return_reac_am:
        return aligned, ordered_reac_am_infos
    return aligned


def remove_am_preserve_order(smi):
    mol = Chem.MolFromSmiles(smi)
    for x in mol.GetAtoms():
        if x.HasProp('molAtomMapNumber'):
            x.ClearProp('molAtomMapNumber')

    Order = list(range(mol.GetNumAtoms()))
    return Chem.MolToSmilesGivenOrder(mol, Order)


def find_all_amap(smi):
    return list(map(int, re.findall(r"(?<=:)\d+", smi)))


def make_multiple_randoms_single(x, random_times):
    mol = Chem.MolFromSmiles(x)
    if mol is None:
        raise ValueError(f'Invalid Smiles {x} Given')
    out_answer = [Chem.MolToSmiles(mol)]
    out_answer.extend([
        Chem.MolToSmiles(mol, doRandom=True)
        for x in range(random_times - 1)
    ])
    return out_answer


def make_multiple_randoms(x, random_times):
    xs, out_answer = x.split('.'), []
    xs_aug = [make_multiple_randoms_single(t, random_times) for t in xs]
    for p in range(random_times):
        this_line = [t[p] for t in xs_aug]
        random.shuffle(this_line)
        out_answer.append('.'.join(this_line))
    return out_answer
