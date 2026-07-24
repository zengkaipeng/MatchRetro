import torch

from .Dataset import col_fn_2dgraph, floyd
from .chemistry_parse import (
    canonicalize_reaction_with_lg_labels,
    clear_map_number,
)
from .graph_utils import smiles2graph
from .tokenlizer import smi_tokenizer


class CanonicalSeqDataset(torch.utils.data.Dataset):
    def __init__(self, smiles):
        super(CanonicalSeqDataset, self).__init__()
        self.smiles = [clear_map_number(smi) for smi in smiles]

    def __len__(self):
        return len(self.smiles)

    def __getitem__(self, idx):
        smiles = self.smiles[idx]
        ret = ['<CLS>'] + smi_tokenizer(smiles) + ['<END>']
        graph = smiles2graph(smiles, with_amap=False)
        sp, moles = floyd(graph['edge_index'], graph['num_nodes'])
        return graph, sp, moles, None, ret


class CanonicalRetroDataset2D(torch.utils.data.Dataset):
    def __init__(self, rxns, rxn_class=None):
        super(CanonicalRetroDataset2D, self).__init__()
        self.rxns = rxns
        self.rxn_cls = rxn_class

    def __len__(self):
        return len(self.rxns)

    def __getitem__(self, index):
        reactant, product = self.rxns[index].split('>>')
        product, reactant, lg_labels = canonicalize_reaction_with_lg_labels(
            reactant,
            product,
        )

        rxn = None if self.rxn_cls is None else self.rxn_cls[index]
        ret = ['<CLS>' if rxn is None else f'<RXN>_{rxn}']
        ret.extend(smi_tokenizer(reactant))
        ret.append('<END>')

        graph = smiles2graph(product, with_amap=False)
        sp, acs = floyd(graph['edge_index'], graph['num_nodes'])
        return graph, sp, acs, rxn, ret, lg_labels


def col_fn_retro_canonical_align(data_batch):
    graph_data = [x[:4] for x in data_batch]
    reactants = [x[4] for x in data_batch]
    lg_labels = [x[5] for x in data_batch]

    max_atoms = max(len(labels) for labels in lg_labels)
    lg_tensor = torch.full(
        (len(lg_labels), max_atoms),
        -100,
        dtype=torch.long,
    )
    for idx, labels in enumerate(lg_labels):
        lg_tensor[idx, :len(labels)] = torch.LongTensor(labels)

    return col_fn_2dgraph(graph_data), reactants, lg_tensor


def col_fn_retro_symbol_lg(data_batch):
    graph_data = [x[:4] for x in data_batch]
    reactants = [x[4] for x in data_batch]
    aligned_positions = [x[5] for x in data_batch]

    max_atoms = max(len(positions) for positions in aligned_positions)
    lg_tensor = torch.full(
        (len(aligned_positions), max_atoms),
        -100,
        dtype=torch.long,
    )
    for idx, positions in enumerate(aligned_positions):
        lg_tensor[idx, :len(positions)] = torch.LongTensor([
            int(position == -2) for position in positions
        ])

    return col_fn_2dgraph(graph_data), reactants, lg_tensor


def col_fn_retro_memory_symbol(data_batch):
    graph_data = [x[:4] for x in data_batch]
    reactants = [x[4] for x in data_batch]
    return col_fn_2dgraph(graph_data), reactants
