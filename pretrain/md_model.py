import math
import mindspore
import mindspore.nn as nn
import mindspore.ops as ops
from mindspore.common.initializer import Normal, XavierNormal, Zero

from md_config import *

config = Config()

import math
import mindspore as mnp
from mindspore import nn, ops, Tensor, Parameter
import mindspore.numpy as np


class RelativePositionalEncoding(nn.Cell):
    def __init__(self, max_len, embedding_size):
        super(RelativePositionalEncoding, self).__init__()
        self.max_len = max_len
        self.embedding_size = embedding_size
        self.positional_encoding = self._create_positional_encoding()

    def _create_positional_encoding(self):
        pe = ops.Zeros()((self.max_len, self.embedding_size), mindspore.float32)
        position = ops.arange(0, self.max_len, dtype=mindspore.float32).reshape(-1, 1)

        div_term = ops.exp(
            ops.arange(0, self.embedding_size, 2, dtype=mindspore.float32) * (-np.log(10000.0) / self.embedding_size)
        )
        pe[:, 0::2] = Tensor.sin(position * div_term)
        pe[:, 1::2] = Tensor.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.pe = Parameter(pe, name="pe", requires_grad=False)
        return pe

    def construct(self, x):
        seq_len = x.shape[1]
        btz = x.shape[0]
        tile = ops.Tile()
        tile_shape = (btz, 1, 1)
        return tile(self.positional_encoding[:, :seq_len, :], tile_shape)


class Sequential(nn.Cell):
    def __init__(self, *cells):
        super(Sequential, self).__init__()
        self.seq_layers = nn.CellList(list(cells))

    def construct(self, x):
        for layer in self.seq_layers:
            x = layer(x)
        return x


class TripleEmbedding(nn.Cell):
    def __init__(self, vocab_size, prop_dim):
        super().__init__()
        self.content_embed = nn.Embedding(vocab_size, config.d_model, padding_idx=3)

        self.prop_encoder = Sequential(
            nn.Dense(prop_dim, config.d_model),
            nn.GELU(),
            nn.LayerNorm([config.d_model])
        )
        self.position_embeddings = RelativePositionalEncoding(config.maxlen, config.d_model)
        self.layer_norm = nn.LayerNorm([config.d_model])
        self.dropout = nn.Dropout(p=config.dropout)

    def construct(self, token_ids, properties):
        content_emb = self.content_embed(token_ids)

        prop_emb = self.prop_encoder(properties)
        prop_emb = ops.expand_dims(prop_emb, 1)
        size = Tensor(np.array([content_emb.shape[0], content_emb.shape[1], content_emb.shape[2]]), mindspore.int32)
        prop_emb = ops.broadcast_to(prop_emb, size)

        pos_emb = self.position_embeddings(content_emb)

        content_emb = self.dropout(self.layer_norm(content_emb))
        prop_emb = self.dropout(self.layer_norm(prop_emb))
        pos_emb = self.dropout(self.layer_norm(pos_emb))

        return content_emb, prop_emb, pos_emb


class DecoupledAttention(nn.Cell):
    def __init__(self):
        super().__init__()
        self.n_heads = config.n_heads
        self.d_head = config.d_model // self.n_heads
        self.W_Q_cont = nn.Dense(config.d_model, config.d_model)
        self.W_K_cont = nn.Dense(config.d_model, config.d_model)
        self.W_V_cont = nn.Dense(config.d_model, config.d_model)

        self.W_Q_prop = nn.Dense(config.d_model, config.d_model)
        self.W_K_prop = nn.Dense(config.d_model, config.d_model)
        self.W_V_prop = nn.Dense(config.d_model, config.d_model)

        self.W_Q_pos = nn.Dense(config.d_model, config.d_model)
        self.W_K_pos = nn.Dense(config.d_model, config.d_model)
        self.W_V_pos = nn.Dense(config.d_model, config.d_model)

    def construct(self, cont_emb, prop_emb, pos_emb, attention_mask=None):
        shape = ops.Shape()
        batch_size, seq_len, _ = shape(cont_emb)

        Q_cont = self.W_Q_cont(cont_emb).view(batch_size, seq_len, self.n_heads, self.d_head)
        K_cont = self.W_K_cont(cont_emb).view(batch_size, seq_len, self.n_heads, self.d_head)
        K_prop = self.W_K_prop(prop_emb).view(batch_size, seq_len, self.n_heads, self.d_head)
        K_pos = self.W_K_pos(pos_emb).view(batch_size, seq_len, self.n_heads, self.d_head)

        A_cont = ops.matmul(Q_cont, K_cont.transpose(0, 1, 3, 2))
        A_prop = ops.matmul(Q_cont, K_prop.transpose(0, 1, 3, 2))
        A_pos = ops.matmul(Q_cont, K_pos.transpose(0, 1, 3, 2))

        if attention_mask is not None:
            sizee = Tensor(np.array([config.batch_size, config.maxlen, self.n_heads, self.n_heads]), mindspore.int32)

            attention_mask = attention_mask.unsqueeze(2).unsqueeze(3)
            attention_mask = ops.broadcast_to(attention_mask, sizee)

            A_cont = A_cont + attention_mask
            A_prop = A_prop + attention_mask
            A_pos = A_pos + attention_mask

        attn_probs_cont = ops.softmax(A_cont / math.sqrt(self.d_head), axis=-1)
        attn_probs_prop = ops.softmax(A_prop / math.sqrt(self.d_head), axis=-1)
        attn_probs_pos = ops.softmax(A_pos / math.sqrt(self.d_head), axis=-1)

        V_cont = self.W_V_cont(cont_emb).view(batch_size, seq_len, self.n_heads, self.d_head)
        V_prop = self.W_V_prop(prop_emb).view(batch_size, seq_len, self.n_heads, self.d_head)
        V_pos = self.W_V_pos(pos_emb).view(batch_size, seq_len, self.n_heads, self.d_head)

        context_cont = ops.matmul(attn_probs_cont, V_cont)
        context_prop = ops.matmul(attn_probs_prop, V_prop)
        context_pos = ops.matmul(attn_probs_pos, V_pos)

        context = context_cont + context_prop + context_pos
        context = context.transpose(0, 2, 1, 3).reshape(batch_size, seq_len, config.d_model)
        return context


class TransformerLayer(nn.Cell):
    def __init__(self):
        super().__init__()
        self.attention = DecoupledAttention()
        self.ffn = Sequential(
            nn.Dense(config.d_model, config.intermediate_size),
            nn.GELU(),
            nn.Dense(config.intermediate_size, config.d_model)
        )
        self.norm1 = nn.LayerNorm([config.d_model])
        self.norm2 = nn.LayerNorm([config.d_model])
        self.dropout = nn.Dropout(p=config.dropout)

    def construct(self, cont_emb, prop_emb, pos_emb, attention_mask=None):
        attn_out = self.attention(
            self.norm1(cont_emb),
            self.norm1(prop_emb),
            self.norm1(pos_emb),
            attention_mask=attention_mask
        )

        ffn_out = self.ffn(self.norm2(attn_out))

        combined_emb = attn_out + cont_emb + prop_emb + pos_emb

        final_emb = combined_emb + ffn_out

        return final_emb


class PepDeBERTa(nn.Cell):
    def __init__(self, vocab_size, prop_dim, num_layers=config.num_layers):
        super().__init__()
        self.embedding = TripleEmbedding(vocab_size, prop_dim)
        self.layers = nn.CellList([
            TransformerLayer()
            for _ in range(num_layers)
        ])
        self.fc = nn.Dense(config.d_model, vocab_size)

    def construct(self, token_ids, properties, attention_mask=None):
        cont_emb, prop_emb, pos_emb = self.embedding(token_ids, properties)
        hidden_states = cont_emb + prop_emb
        for layer in self.layers:
            hidden_states = layer(cont_emb, prop_emb, pos_emb, attention_mask=attention_mask)
        output = self.fc(hidden_states)
        return output