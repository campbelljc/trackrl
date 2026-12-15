# trackrl

"""Sequence and action layers shared by track generation policies."""

import math

import torch
import numpy as np
from torch import nn
from torch.nn import functional as F

from openrct2 import BLOCK_PIECES, LAST_TRACK_PIECE_FEATURE_DIM, featurize_block_piece

embed_dim = 128
num_heads = 2
feed_forward_dim = 128
TRANSFORMER_LEARNING_RATE = 3e-4

GLOBAL_PROJECTION_DIM = 160
LOCAL_PROJECTION_DIM = 224
LAST_PIECE_PROJECTION_DIM = 160
FUSION_HIDDEN_DIM = 640
STATE_DIM = 320
EXACT_LAST_PIECE_EMBED_DIM = 64

def _build_initial_action_embeddings(vocab_size, state_dim):
    if vocab_size != len(BLOCK_PIECES):
        return np.random.normal(0.0, 0.02, size=(vocab_size, state_dim)).astype(np.float32)

    pieces = list(BLOCK_PIECES.values())
    action_features = np.stack([featurize_block_piece(piece) for piece in pieces], axis=0).astype(np.float32)
    init_w = np.random.normal(0.0, 0.02, size=(action_features.shape[1], state_dim)).astype(np.float32)
    init_b = np.zeros((state_dim,), dtype=np.float32)
    return action_features @ init_w + init_b

def _make_action_head(num_actions, state_dim, *, bias):
    head = nn.Linear(state_dim, num_actions, bias=bias)
    embeddings = _build_initial_action_embeddings(num_actions, state_dim)
    with torch.no_grad():
        head.weight.copy_(torch.as_tensor(embeddings))
    if bias:
        nn.init.zeros_(head.bias)
    return head

def _keras_glorot_uniform_(tensor, keras_shape):
    keras_shape = tuple(int(dimension) for dimension in keras_shape)
    assert len(keras_shape) >= 2, keras_shape
    assert math.prod(keras_shape) == tensor.numel(), (keras_shape, tuple(tensor.shape))
    receptive_field_size = math.prod(keras_shape[:-2])
    fan_in = keras_shape[-2] * receptive_field_size
    fan_out = keras_shape[-1] * receptive_field_size
    limit = math.sqrt(6.0 / float(fan_in + fan_out))
    with torch.no_grad():
        tensor.uniform_(-limit, limit)

def _initialize_tensorflow_style(module):
    for child in module.modules():
        if isinstance(child, nn.Embedding):
            nn.init.uniform_(child.weight, -0.05, 0.05)
        elif isinstance(child, nn.Linear):
            nn.init.xavier_uniform_(child.weight)
            if child.bias is not None:
                nn.init.zeros_(child.bias)

    for child in module.modules():
        if isinstance(child, nn.MultiheadAttention):
            projection_shape = (child.embed_dim, child.num_heads, child.head_dim)
            for projection_weight in child.in_proj_weight.chunk(3, dim=0):
                _keras_glorot_uniform_(projection_weight, projection_shape)
            if child.in_proj_bias is not None:
                nn.init.zeros_(child.in_proj_bias)
            _keras_glorot_uniform_(child.out_proj.weight, (child.num_heads, child.head_dim, child.embed_dim))
            if child.out_proj.bias is not None:
                nn.init.zeros_(child.out_proj.bias)

class TensorFlowStyleTransformerBlock(nn.Module):
    def __init__(self, dropout=0.1, last_piece_conditioning=False):
        super().__init__()
        self.query_projection = None
        if last_piece_conditioning:
            self.query_projection = nn.Linear(LAST_TRACK_PIECE_FEATURE_DIM, embed_dim)
            self.register_parameter("learned_query", None)
        else:
            self.learned_query = nn.Parameter(torch.empty(1, 1, embed_dim))
            nn.init.normal_(self.learned_query, mean=0.0, std=0.02)
        self.attention = nn.MultiheadAttention(embed_dim, num_heads, dropout=float(dropout), batch_first=True)
        self.attention_dropout = nn.Dropout(float(dropout))
        self.attention_norm = nn.LayerNorm(embed_dim, eps=1e-6)
        self.ffn_expand = nn.Linear(embed_dim, feed_forward_dim)
        self.ffn_project = nn.Linear(feed_forward_dim, embed_dim)
        self.ffn_dropout = nn.Dropout(float(dropout))
        self.ffn_norm = nn.LayerNorm(embed_dim, eps=1e-6)

    def forward(self, inputs, padding_mask=None, last_piece_inputs=None):
        if self.query_projection is None:
            query = self.learned_query.expand(inputs.shape[0], -1, -1)
        else:
            assert last_piece_inputs is not None
            query = self.query_projection(last_piece_inputs).unsqueeze(1)
        attention_output, _ = self.attention(query, inputs, inputs, key_padding_mask=padding_mask, need_weights=False)
        attention_output = self.attention_dropout(attention_output)
        normalized_attention = self.attention_norm(query + attention_output)
        ffn_output = self.ffn_project(F.relu(self.ffn_expand(normalized_attention)))
        ffn_output = self.ffn_dropout(ffn_output)
        return self.ffn_norm(normalized_attention + ffn_output)

class TrackSequenceEncoder(nn.Module):
    def _initialize_sequence_encoder(self, dropout):
        if self.sequence_self_attention_layers:
            assert self.sequence_encoder is None
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=embed_dim,
                nhead=num_heads,
                dim_feedforward=feed_forward_dim,
                dropout=float(dropout),
                activation="relu",
                layer_norm_eps=1e-6,
                batch_first=True,
                norm_first=False,
            )
            self.sequence_encoder = nn.TransformerEncoder(encoder_layer, num_layers=self.sequence_self_attention_layers, enable_nested_tensor=False)
            _initialize_tensorflow_style(self.sequence_encoder)

    def _sequence_features(self, track_pieces):
        positions = torch.arange(self.sequence_window_size, device=track_pieces.device).unsqueeze(0)
        padding_mask = track_pieces == 0
        empty_history = padding_mask.all(dim=1)
        # Keep attention defined for empty histories; their summaries are zeroed below.
        padding_mask[:, 0] &= ~empty_history
        sequence = self.token_embedding(track_pieces) + self.position_embedding(positions)
        sequence = self.context_projection(sequence)
        if self.sequence_encoder is not None:
            sequence = self.sequence_encoder(sequence, src_key_padding_mask=padding_mask)
        if self.sequence_final_token:
            last_index = torch.where(padding_mask, -1, positions).amax(dim=1)
            batch = torch.arange(track_pieces.shape[0], device=track_pieces.device)
            summary = sequence[batch, last_index]
        else:
            summary = self.transformer(sequence, padding_mask=padding_mask)[:, 0, :]
        return summary.masked_fill(empty_history[:, None], 0.0)
