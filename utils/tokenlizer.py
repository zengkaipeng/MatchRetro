import re
import json
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem import Draw

DEFAULT_SP = {'<CLS>', '<UNK>', '<PAD>', "<END>"}


SMI_REGEX_PATTERN = r"""(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|\/|:|~|@|\?|>>?|\*|\$|\%[0-9]{2}|[0-9])"""
SMI_REGEX_PATTERN_EXT = r"""(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|<-?|->?|-|\+|\\|\/|:|~|@|\?|>>?|\*|\$|\%[0-9]{2}|[0-9])"""


def _normalize_atom_entry(atom_info):
    if atom_info is None:
        return None
    if isinstance(atom_info, tuple):
        if len(atom_info) != 2:
            raise ValueError("atom info tuple must be (symbol, isotope)")
        sym, iso = atom_info
    elif isinstance(atom_info, list):
        if len(atom_info) != 2:
            raise ValueError("atom info list must be [symbol, isotope]")
        sym, iso = atom_info
    else:
        # backward compatibility: old format only had atom symbol
        if isinstance(atom_info, str):
            return (atom_info, 0)
        raise TypeError(
            "atom info should be None or (symbol, isotope), "
            f"got {type(atom_info).__name__}"
        )

    if sym is None:
        return None
    if not isinstance(sym, str):
        raise TypeError("atom symbol should be str")
    if iso is None:
        iso = 0
    if not isinstance(iso, int):
        iso = int(iso)
    return (sym, iso)


def _normalize_token_to_atom(token_to_atom):
    if token_to_atom is None:
        return None
    return {k: _normalize_atom_entry(v) for k, v in token_to_atom.items()}


class Tokenizer:
    def __init__(self, tokens, sp_token=DEFAULT_SP, token_to_atom=None):
        super(Tokenizer, self).__init__()
        tokens = sorted(list(set(tokens)))
        self.token2idx = {v: idx for idx, v in enumerate(tokens)}
        self.sp_tokens = sorted(list(set(sp_token))) if sp_token is not None else None
        self.token_to_atom = _normalize_token_to_atom(token_to_atom)
        if self.token_to_atom is None:
            self.atom_sym_to_idx = {None: 0}
        else:
            atom_symbols = sorted(
                list(set(x for x in self.token_to_atom.values() if x is not None))
            )
            self.atom_sym_to_idx = {None: 0}
            for idx, sym in enumerate(atom_symbols, start=1):
                self.atom_sym_to_idx[sym] = idx
        self.idx_to_atom_sym = {v: k for k, v in self.atom_sym_to_idx.items()}
        if self.sp_tokens is not None:
            for x in self.sp_tokens:
                if x not in self.token2idx:
                    self.token2idx[x] = len(self.token2idx)
        self.idx2token = {v: k for k, v in self.token2idx.items()}

    def encode1d(self, seq, unk_token='<UNK>', return_corr_atom=False):
        deft = self.token2idx[unk_token]
        eff_tokens = [x if x in self.token2idx else unk_token for x in seq]
        encoded = [self.token2idx.get(x, deft) for x in eff_tokens]
        if not return_corr_atom:
            return encoded
        if self.token_to_atom is None:
            raise ValueError("return_corr_atom=True requires token_to_atom")
        corr_atom = [
            self.atom_sym_to_idx[self.token_to_atom.get(x, None)] for x in eff_tokens
        ]
        return encoded, corr_atom

    def encode2d(
        self, batch, unk_token='<UNK>', pad_token='<PAD>',
        max_len=None, return_corr_atom=False
    ):
        if max_len is None:
            max_len = max(len(x) for x in batch)
        pd, answer = self.token2idx[pad_token], []
        corr_answer = []
        if return_corr_atom and self.token_to_atom is None:
            raise ValueError("return_corr_atom=True requires token_to_atom")
        for x in batch:
            res, t_len = [pd] * max_len, min(len(x), max_len)
            eff_tokens = [tok if tok in self.token2idx else unk_token for tok in x[:t_len]]
            res[:t_len] = [self.token2idx[tok] for tok in eff_tokens]
            answer.append(res)
            if return_corr_atom:
                corr = [self.atom_sym_to_idx[None]] * max_len
                corr[:t_len] = [
                    self.atom_sym_to_idx[self.token_to_atom.get(tok, None)]
                    for tok in eff_tokens
                ]
                corr_answer.append(corr)
        if return_corr_atom:
            return answer, corr_answer
        return answer

    def decode1d(self, seq):
        return ''.join(self.idx2token[x] for x in seq)

    def get_token_size(self):
        return len(self.token2idx)

    def decode2d(self, seq):
        return [self.decode1d(x) for x in seq]

    def encode_atom_1d(self, atom_seq):
        return [
            self.atom_sym_to_idx.get(_normalize_atom_entry(x), 0)
            for x in atom_seq
        ]

    def encode_atom_2d(self, batch, max_len=None):
        if max_len is None:
            max_len = max(len(x) for x in batch)
        answer = []
        for x in batch:
            res, t_len = [0] * max_len, min(len(x), max_len)
            res[:t_len] = self.encode_atom_1d(x[:t_len])
            answer.append(res)
        return answer

    def find_atom_sym_from_token_id_1d(self, token_ids):
        if self.token_to_atom is None:
            raise ValueError("find_atom_sym_from_token_id requires token_to_atom")
        answer = []
        for idx in token_ids:
            tok = self.idx2token.get(idx, None)
            atom_sym = None if tok is None else self.token_to_atom.get(tok, None)
            answer.append(self.atom_sym_to_idx.get(atom_sym, 0))
        return answer

    def find_atom_sym_from_token_id_2d(self, token_ids_2d):
        if self.token_to_atom is None:
            raise ValueError("find_atom_sym_from_token_id requires token_to_atom")
        answer = []
        for line in token_ids_2d:
            this_line = []
            for idx in line:
                if idx == 0:
                    this_line.append(0)
                    continue
                tok = self.idx2token.get(idx, None)
                atom_sym = None if tok is None else self.token_to_atom.get(tok, None)
                this_line.append(self.atom_sym_to_idx.get(atom_sym, 0))
            answer.append(this_line)
        return answer

    def find_atom_sym_from_token_id(self, token_ids):
        if len(token_ids) == 0:
            return []
        if isinstance(token_ids[0], (list, tuple)):
            return self.find_atom_sym_from_token_id_2d(token_ids)
        return self.find_atom_sym_from_token_id_1d(token_ids)

    def decode_atom_1d(self, atom_idx):
        return [self.idx_to_atom_sym.get(x, None) for x in atom_idx]

    def decode_atom_2d(self, atom_idx):
        return [self.decode_atom_1d(x) for x in atom_idx]


def smi_tokenizer(smi, use_ext=True, strict=False):
    """
    Tokenize a SMILES molecule or reaction
    """
    if use_ext:
        regex = re.compile(SMI_REGEX_PATTERN_EXT)
    else:
        regex = re.compile(SMI_REGEX_PATTERN)
    tokens = [token for token in regex.findall(smi)]
    tokenized_smi = ''.join(tokens)
    if smi != tokenized_smi and strict:
        raise ValueError(
            f"SMILES tokenization is lossy: {smi!r} -> {tokenized_smi!r}"
        )
    if smi != tokenized_smi:
        print('[WARNING] Unseen Tokens Found')
        print('[ORG SMILES]', smi)
        print('[NEW SMILES]', tokenized_smi)
    return tokens


if __name__ == '__main__':
    print(smi_tokenizer('CC(=O)OC%11=CC=CC=C%11C(=O)O'))
    print(smi_tokenizer('O=C1CCC(=O)N1Br.C/C=C/C(=O)O[Si](C)(C)C'))
    print(smi_tokenizer('[OH-]'))
    print(smi_tokenizer('[Ti++++]'))
