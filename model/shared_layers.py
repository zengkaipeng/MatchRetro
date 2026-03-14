import math
import torch


class PositionalEncoding(torch.nn.Module):
    def __init__(self, emb_size: int, dropout: float, maxlen: int = 2000):
        super(PositionalEncoding, self).__init__()
        self.emb_size = emb_size
        pos_embedding = self._build_pos_embedding(maxlen)

        self.dropout = torch.nn.Dropout(dropout)
        self.register_buffer('pos_embedding', pos_embedding)

    def _build_pos_embedding(self, maxlen: int):
        den = torch.exp(
            -torch.arange(0, self.emb_size, 2) * math.log(10000) / self.emb_size
        )
        pos = torch.arange(0, maxlen).reshape(maxlen, 1)
        pos_embedding = torch.zeros((maxlen, self.emb_size))
        pos_embedding[:, 0::2] = torch.sin(pos * den)
        pos_embedding[:, 1::2] = torch.cos(pos * den)
        return pos_embedding

    def from_position_idx(self, position_idx: torch.Tensor):
        if position_idx.dtype != torch.long:
            raise TypeError("position_idx must be a torch.long tensor")
        if position_idx.numel() == 0:
            return self.pos_embedding.new_empty((*position_idx.shape, self.emb_size))

        min_position = int(position_idx.min().item())
        if min_position < 0:
            raise ValueError("position_idx cannot contain negative values")

        max_position = int(position_idx.max().item())
        if max_position >= self.pos_embedding.shape[0]:
            raise ValueError(
                "position index exceeds positional encoding max length: "
                f"{max_position} >= {self.pos_embedding.shape[0]}"
            )
        return self.pos_embedding[position_idx]

    def get_from_position_idx(self, position_idx: torch.Tensor):
        return self.from_position_idx(position_idx)

    def forward(self, token_embedding: torch.Tensor):
        token_len = token_embedding.shape[1]
        if token_len > self.pos_embedding.shape[0]:
            raise ValueError(
                "token length exceeds positional encoding max length: "
                f"{token_len} > {self.pos_embedding.shape[0]}"
            )
        return self.dropout(token_embedding + self.pos_embedding[:token_len])
