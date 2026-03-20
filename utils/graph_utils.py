from ogb.utils.features import atom_to_feature_vector, bond_to_feature_vector
from rdkit import Chem
from rdkit.Chem.rdchem import ChiralType
import numpy as np


def smiles2graph(smiles_string, with_amap=False):
    """
    Converts SMILES string to graph Data object
    :input: SMILES string (str)
    :return: graph object
    """

    mol = Chem.MolFromSmiles(smiles_string)
    if with_amap:
        if len(mol.GetAtoms()) > 0:
            max_amap = max([atom.GetAtomMapNum() for atom in mol.GetAtoms()])
            for atom in mol.GetAtoms():
                if atom.GetAtomMapNum() == 0:
                    atom.SetAtomMapNum(max_amap + 1)
                    max_amap = max_amap + 1

            amap_idx = {
                atom.GetAtomMapNum(): atom.GetIdx()
                for atom in mol.GetAtoms()
            }
        else:
            amap_idx = dict()

    # atoms
    atom_features_list, atom_idx_list = [], []
    atom_symbols, atom_isotopes = [], []
    local_pe_mapper = {}
    for atom in mol.GetAtoms():
        atom_features_list.append(atom_to_feature_vector(atom))
        atom_idx_list.append(atom.GetAtomicNum())
        atom_symbols.append(atom.GetSymbol())
        atom_isotopes.append(atom.GetIsotope())
        n_nei = len(atom.GetNeighbors())
        if atom.GetChiralTag() in [
            ChiralType.CHI_TETRAHEDRAL_CCW,
            ChiralType.CHI_TETRAHEDRAL_CW
        ]:
            for idx, x in enumerate(atom.GetNeighbors()):
                xpe = idx + (
                    1 if idx > 0 and n_nei == 3 and atom.GetNumImplicitHs() == 1
                    else 0
                )
                local_pe_mapper[(x.GetIdx(), atom.GetIdx())] = xpe

    num_atom_features = 9
    if len(atom_features_list) > 0:
        x = np.array(atom_features_list, dtype=np.int64)
    else:
        x = np.empty((0, num_atom_features), dtype=np.int64)

    # bonds
    num_bond_features = 3  # bond type, bond stereo, is_conjugated
    if len(mol.GetBonds()) > 0:  # mol has bonds
        edges_list = []
        edge_features_list = []
        local_pe = []
        for bond in mol.GetBonds():
            i = bond.GetBeginAtomIdx()
            j = bond.GetEndAtomIdx()

            edge_feature = bond_to_feature_vector(bond)

            # add edges in both directions
            edges_list.append((i, j))
            edge_features_list.append(edge_feature)
            local_pe.append(local_pe_mapper.get((i, j), 4))
            edges_list.append((j, i))
            edge_features_list.append(edge_feature)
            local_pe.append(local_pe_mapper.get((j, i), 4))

        # data.edge_index: Graph connectivity in COO format with shape [2, num_edges]
        edge_index = np.array(edges_list, dtype=np.int64).T

        # data.edge_attr: Edge feature matrix with shape [num_edges, num_edge_features]
        edge_attr = np.array(edge_features_list, dtype=np.int64)
        local_pe = np.array(local_pe, dtype=np.int64)

    else:   # mol has no bonds
        edge_index = np.empty((2, 0), dtype=np.int64)
        edge_attr = np.empty((0, num_bond_features), dtype=np.int64)
        local_pe = np.empty((0,), dtype=np.int64)

    graph = dict()
    graph['edge_index'] = edge_index
    graph['edge_feat'] = edge_attr
    graph['node_feat'] = x
    graph['num_nodes'] = len(x)
    graph['atom_idx'] = np.array(atom_idx_list, dtype=np.int64)
    graph['atom_isotopes'] = np.array(atom_isotopes, dtype=np.int64)
    graph['local_pe'] = local_pe
    graph['atom_symbols'] = atom_symbols

    if with_amap:
        return graph, amap_idx
    else:
        return graph
