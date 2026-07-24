import torch
import numpy as np
from .tokenlizer import smi_tokenizer
from torch_geometric.data import Data as GData
import random
from numba import njit
from rdkit import Chem
from .graph_utils import smiles2graph
from .chemistry_parse import get_aligned_r_from_p, randomize_product_atom_maps


def floyd(edge_index, num_nodes):
    dist = np.ones((num_nodes, num_nodes)) * 511
    dist[edge_index[0], edge_index[1]] = 1
    np.fill_diagonal(dist, 0)
    achieve = np.eye(num_nodes, dtype=np.bool_)
    achieve[edge_index[0], edge_index[1]] = True
    return floyd_core(dist, achieve, num_nodes)


@njit
def floyd_core(dist, achieve, num_nodes):
    for k in range(num_nodes):
        for i in range(num_nodes):
            for j in range(num_nodes):
                dist[i, j] = min(dist[i, j], dist[i, k] + dist[k, j])
                achieve[i, j] |= (achieve[i, k] & achieve[k, j])
    return dist, achieve


def col_fn_2dgraph(data_batch):
    batch_size, max_node = len(data_batch), 0
    edge_idxes, edge_feats, node_feats = [], [], []
    isotopes = []
    batch, ptr, node_per_graph, locpe = [], [0], [], []
    node_rxn, edge_rxn, lstnode = [], [], 0
    access_mask, sps, oegs = [], [], []
    for idx, data in enumerate(data_batch):
        graph, sp, asmk, rxn = data
        num_nodes = graph['num_nodes']
        num_edges = graph['edge_index'].shape[1]

        edge_idxes.append(graph['edge_index'] + lstnode)
        edge_feats.append(graph['edge_feat'])
        node_feats.append(graph['node_feat'])
        isotopes.append(graph['atom_isotopes'])
        oegs.append(graph['edge_index'])

        lstnode += num_nodes
        max_node = max(max_node, num_nodes)
        node_per_graph.append(num_nodes)
        batch.append(np.ones(num_nodes, dtype=np.int64) * idx)
        ptr.append(lstnode)
        access_mask.append(asmk)
        sps.append(sp)

        if rxn is not None:
            node_rxn.append(np.ones(num_nodes, dtype=np.int64) * rxn)
            edge_rxn.append(np.ones(num_edges, dtype=np.int64) * rxn)

        if 'local_pe' in graph:
            locpe.append(graph['local_pe'])

    result = {
        'edge_index': np.concatenate(edge_idxes, axis=-1),
        'edge_attr': np.concatenate(edge_feats, axis=0),
        'batch': np.concatenate(batch, axis=0),
        'x': np.concatenate(node_feats, axis=0),
        'isotopes': np.concatenate(isotopes, axis=0),
        'ptr': np.array(ptr, dtype=np.int64),
        'org_edge_index': np.concatenate(oegs, axis=-1)
    }

    if len(locpe) > 0:
        assert len(locpe) == len(node_per_graph), "Missing local pe"
        result['local_pe'] = np.concatenate(locpe, axis=0)

    result = {k: torch.from_numpy(v) for k, v in result.items()}
    result['num_nodes'] = lstnode

    all_batch_mask = torch.zeros((batch_size, max_node))
    amo = torch.zeros((batch_size, max_node, max_node), dtype=torch.bool)
    spo = torch.ones((batch_size, max_node, max_node), dtype=torch.long) * 511
    for idx, mk in enumerate(node_per_graph):
        all_batch_mask[idx, :mk] = 1
        amo[idx, :mk, :mk] = torch.from_numpy(access_mask[idx])
        spo[idx, :mk, :mk] = torch.from_numpy(sps[idx])
    result['batch_mask'] = all_batch_mask.bool()
    result['short_path'] = spo
    result['access_mask'] = amo

    if len(node_rxn) > 0:
        assert len(node_rxn) == len(data_batch), \
            "Mix of none-value rxn and int rxn are given"
        node_rxn = np.concatenate(node_rxn, axis=0)
        edge_rxn = np.concatenate(edge_rxn, axis=0)
        result['node_rxn'] = torch.from_numpy(node_rxn)
        result['edge_rxn'] = torch.from_numpy(edge_rxn)

    return GData(**result)


class TransDataset(torch.utils.data.Dataset):
    def __init__(self, smiles, reacts, smiles_aug_prob=1.0):
        super(TransDataset, self).__init__()
        if not 0.0 <= smiles_aug_prob <= 1.0:
            raise ValueError("smiles_aug_prob must be between 0 and 1")
        self.smiles = smiles
        self.reacts = reacts
        self.offset = len(self.smiles)
        self.smiles_aug_prob = smiles_aug_prob

    def __len__(self):
        return len(self.smiles) + len(self.reacts)

    def _randomize_single_smiles(self, smi):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return smi
        return Chem.MolToSmiles(mol, doRandom=True)

    def _try_concat_smiles(
        self, smi, max_self_atoms=200, max_pair_atoms=100, max_trials=10
    ):
        smi_mol = Chem.MolFromSmiles(smi)
        if smi_mol is None or smi_mol.GetNumAtoms() >= max_self_atoms:
            return None

        for _ in range(max_trials):
            cand = random.choice(self.smiles)
            cand_mol = Chem.MolFromSmiles(cand)
            if cand_mol is not None and \
                    cand_mol.GetNumAtoms() <= max_pair_atoms:
                return f'{smi}.{cand}'
        return None

    def randomize_smiles(self, smi):
        if random.randint(0, 1) == 1:
            concat_smi = self._try_concat_smiles(smi)
            if concat_smi is not None:
                return concat_smi
        if self.smiles_aug_prob >= 1.0 or (
            self.smiles_aug_prob > 0.0
            and random.random() < self.smiles_aug_prob
        ):
            return self._randomize_single_smiles(smi)
        return smi

    def random_react(self, smi):
        y = []
        for x in smi.split('.'):
            if self.smiles_aug_prob >= 1.0 or (
                self.smiles_aug_prob > 0.0
                and random.random() < self.smiles_aug_prob
            ):
                mol = Chem.MolFromSmiles(x)
                y.append(Chem.MolToSmiles(mol, doRandom=True))
            else:
                y.append(x)
        random.shuffle(y)
        return '.'.join(y)

    def __getitem__(self, index):
        ret = ['<CLS>']

        if index < self.offset:
            out_smi = self.randomize_smiles(self.smiles[index])
        else:
            out_smi = self.random_react(self.reacts[index - self.offset])

        graph = smiles2graph(out_smi, with_amap=False)
        sp, moles = floyd(graph['edge_index'], graph['num_nodes'])

        ret.extend(smi_tokenizer(out_smi))
        ret.append('<END>')

        return graph, sp, moles, None, ret


class SimpleSeqEvalDataset(torch.utils.data.Dataset):
    def __init__(self, smiles):
        super(SimpleSeqEvalDataset, self).__init__()
        self.smiles = smiles

    def __len__(self):
        return len(self.smiles)

    def __getitem__(self, idx):
        ret = ['<CLS>'] + smi_tokenizer(self.smiles[idx]) + ['<END>']
        graph = smiles2graph(self.smiles[idx], with_amap=False)
        sp, moles = floyd(graph['edge_index'], graph['num_nodes'])
        return graph, sp, moles, None, ret


def col_fn_pretrain(data_batch):
    graph_data = [x[:4] for x in data_batch]
    reats = [x[4] for x in data_batch]
    return col_fn_2dgraph(graph_data), reats


def col_fn_pretrain_expalign(data_batch):
    graph_data = [x[:4] for x in data_batch]
    reats = [x[4] for x in data_batch]
    atom_syms = [
        list(zip(x[0]['atom_symbols'], x[0]['atom_isotopes']))
        for x in data_batch
    ]
    return col_fn_2dgraph(graph_data), reats, atom_syms


class RetroDataset2D(torch.utils.data.Dataset):
    def __init__(self, rxns, aug_prob=0, rxn_class=None):
        super(RetroDataset2D, self).__init__()
        self.rxns = rxns
        self.aug_prob = aug_prob
        self.rxn_cls = rxn_class

    def __len__(self):
        return len(self.rxns)

    def random_prod(self, prod):
        mol = Chem.MolFromSmiles(prod)
        if 0 < self.aug_prob <= 1 and random.random() < self.aug_prob:
            temp_x = Chem.MolToSmiles(mol, doRandom=True)
        else:
            temp_x = Chem.MolToSmiles(mol, ignoreAtomMapNumbers=True)

        return temp_x

    def get_random_aligned_r_p(self, reac, prod, return_reac_am=False):
        prod = self.random_prod(prod)
        reac_wo_am = get_aligned_r_from_p(
            reac, prod, remove_am=True, return_reac_am=return_reac_am
        )
        if return_reac_am:
            reac_wo_am, reac_am_info = reac_wo_am
            return prod, reac_wo_am, reac_am_info
        return prod, reac_wo_am

    def __getitem__(self, index):
        reac, prod = self.rxns[index].split('>>')
        this_prod, this_reac = self.get_random_aligned_r_p(reac, prod)
        rxn = None if self.rxn_cls is None else self.rxn_cls[index]
        ret = ['<CLS>' if rxn is None else f'<RXN>_{rxn}']
        ret.extend(smi_tokenizer(this_reac))
        ret.append('<END>')
        graph = smiles2graph(this_prod, with_amap=False)
        sp, acs = floyd(graph['edge_index'], graph['num_nodes'])
        return graph, sp, acs, rxn, ret


def col_fn_retro(data_batch):
    graph_data = [x[:4] for x in data_batch]
    reats = [x[4] for x in data_batch]
    return col_fn_2dgraph(graph_data), reats


class RetroDataset2DExpAlign(RetroDataset2D):
    def __init__(
        self,
        rxns,
        aug_prob=0,
        rxn_class=None,
        atom_mapping_noise_ratio=0.0,
        atom_mapping_swap_ratio=0.1,
        atom_mapping_noise_seed=0,
    ):
        super(RetroDataset2DExpAlign, self).__init__(
            rxns=rxns,
            aug_prob=aug_prob,
            rxn_class=rxn_class,
        )
        if not 0 <= atom_mapping_noise_ratio <= 1:
            raise ValueError(
                "atom_mapping_noise_ratio must be between 0 and 1"
            )
        if not 0 <= atom_mapping_swap_ratio <= 1:
            raise ValueError(
                "atom_mapping_swap_ratio must be between 0 and 1"
            )

        self.atom_mapping_noise_ratio = atom_mapping_noise_ratio
        self.atom_mapping_swap_ratio = atom_mapping_swap_ratio
        self._noisy_products = {}

        target_count = int(len(self.rxns) * atom_mapping_noise_ratio + 0.5)
        if target_count > 0:
            rng = random.Random(atom_mapping_noise_seed)
            candidate_indices = list(range(len(self.rxns)))
            rng.shuffle(candidate_indices)
            for index in candidate_indices:
                _, product = self.rxns[index].split('>>')
                noisy_product, changed_atoms = randomize_product_atom_maps(
                    product,
                    swap_ratio=atom_mapping_swap_ratio,
                    rng=rng,
                )
                if changed_atoms == 0:
                    continue
                self._noisy_products[index] = noisy_product
                if len(self._noisy_products) == target_count:
                    break

            if len(self._noisy_products) != target_count:
                raise ValueError(
                    "Could not construct the requested atom-mapping noise "
                    f"for {target_count}/{len(self.rxns)} reactions; only "
                    f"{len(self._noisy_products)} products contain a "
                    "same-element atom pair"
                )

        self.atom_mapping_noisy_indices = frozenset(self._noisy_products)

    @property
    def atom_mapping_noisy_count(self):
        return len(self._noisy_products)

    def __getitem__(self, index):
        reac, prod = self.rxns[index].split('>>')
        prod = self._noisy_products.get(index, prod)
        this_prod, this_reac, reac_am_info = \
            self.get_random_aligned_r_p(reac, prod, return_reac_am=True)
        graph, prod_am_idx = smiles2graph(this_prod, with_amap=True)
        reac_am_idx = [(
            prod_am_idx[am_number]
            if have_am and am_number in prod_am_idx else -2
        ) for am_number, have_am in reac_am_info]

        rxn = None if self.rxn_cls is None else self.rxn_cls[index]
        ret = ['<CLS>' if rxn is None else f'<RXN>_{rxn}']
        ret.extend(smi_tokenizer(this_reac))
        ret.append('<END>')
        sp, acs = floyd(graph['edge_index'], graph['num_nodes'])
        return graph, sp, acs, rxn, ret, reac_am_idx


def col_fn_retro_expalign(data_batch):
    graph_data = [x[:4] for x in data_batch]
    reats = [x[4] for x in data_batch]
    atom_syms = [
        list(zip(x[0]['atom_symbols'], x[0]['atom_isotopes']))
        for x in data_batch
    ]
    reac_am_infos = [x[5] for x in data_batch]

    batch_size = len(reac_am_infos)
    max_len = max(len(x) for x in reac_am_infos)
    reac_am_tensor = torch.ones(
        (batch_size, max_len), dtype=torch.long
    ) * -100
    for idx, line in enumerate(reac_am_infos):
        reac_am_tensor[idx, :len(line)] = torch.LongTensor(line)

    return col_fn_2dgraph(graph_data), reats, atom_syms, reac_am_tensor


class InferenceDataset2D(torch.utils.data.Dataset):
    def __init__(self, products, aug_time=1, rxn_class=None, raw_infos=None):
        super(InferenceDataset2D, self).__init__()
        self.products = products
        self.raw_infos = raw_infos
        self.rxn_class = rxn_class
        self.aug_time = aug_time
        assert aug_time > 0, "aug time should be positive"

    def __len__(self):
        return len(self.products)

    def get_random_prod_list(self, sm):
        pmol = Chem.MolFromSmiles(sm)
        plist = [Chem.MolToSmiles(pmol, ignoreAtomMapNumbers=True)]
        for x in range(self.aug_time - 1):
            plist.append(Chem.MolToSmiles(pmol, doRandom=True))
        return plist

    def __getitem__(self, idx):
        plist = self.get_random_prod_list(self.products[idx])
        assert len(plist) == self.aug_time, 'aug process error'
        rxn = None if self.rxn_class is None else self.rxn_class[idx]
        raw = None if self.raw_infos is None else self.raw_infos[idx]
        pgraph = [smiles2graph(x, with_amap=False) for x in plist]
        return pgraph, [rxn] * self.aug_time, raw


def col_fn_Inference(data_batch):
    gdata, rcls = [], []
    for x in data_batch:
        gdata.extend(x[0])
        rcls.extend(x[1])
    graph_data = []
    for idx, x in enumerate(gdata):
        sp, acs = floyd(x['edge_index'], x['num_nodes'])
        graph_data.append((x, sp, acs, rcls[idx]))
    st = ['<CLS>' if x is None else f'<RXN>_{x}' for x in rcls]
    reats = [x[2] for x in data_batch]

    return col_fn_2dgraph(graph_data), st, reats


def col_fn_Inference_expalign(data_batch):
    gdata, rcls = [], []
    for x in data_batch:
        gdata.extend(x[0])
        rcls.extend(x[1])

    graph_data = []
    for idx, x in enumerate(gdata):
        sp, acs = floyd(x['edge_index'], x['num_nodes'])
        graph_data.append((x, sp, acs, rcls[idx]))

    st = ['<CLS>' if x is None else f'<RXN>_{x}' for x in rcls]
    reats = [x[2] for x in data_batch]
    atom_syms = [
        list(zip(x['atom_symbols'], x['atom_isotopes']))
        for x in gdata
    ]
    return col_fn_2dgraph(graph_data), st, atom_syms, reats
