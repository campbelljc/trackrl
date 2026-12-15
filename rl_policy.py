# trackrl

import copy

import torch
from torch import nn
from torch.nn import functional as F

from model_sparse_ops import (
    GRID_CHANNELS, MLAnisotropicSparseEncoder, SpatialAttentionPool,
    _append_endpoint_relative_coordinate_channels, _coords_to_sparse_tensor,
)
from model_track_layers import (
    EXACT_LAST_PIECE_EMBED_DIM, FUSION_HIDDEN_DIM, GLOBAL_PROJECTION_DIM, STATE_DIM,
    TrackSequenceEncoder, _initialize_tensorflow_style, _make_action_head, embed_dim,
)
from openrct2 import BLOCK_PIECES, LAST_TRACK_PIECE_FEATURE_DIM
from target_features import TARGET_FEATURE_DIM, TARGET_INTENSITY_FEATURE_INDEX

VALUE_HIDDEN_DIM = 256
RL_LAST_PIECE_PROJECTION_DIM = 256

def default_ml_model_config():
    return {
        "action_embedding_bias": True,
        "last_piece_attention_anisotropic": True,
        "exact_last_piece_embedding": True,
        "endpoint_marker_context": True,
        "endpoint_relative_coordinate_context": True,
        "dropout": 0.0,
        "sequence_self_attention_layers": TrackRLPolicy.sequence_self_attention_layers,
        "sequence_final_token": TrackRLPolicy.sequence_final_token,
        "occupancy_channel_only": False,
    }

class RLSpatialBranch(SpatialAttentionPool):
    def __init__(self, context_dim=0):
        super().__init__()
        self.sparse_backend = "torch_sparse"
        
        # eight occupied-voxel features, the endpoint marker, and three endpoint-relative coordinates.
        self.global_encoder = MLAnisotropicSparseEncoder(self.sparse_backend, GRID_CHANNELS + 4)
        self.encoded_channels = self.global_encoder.output_channels
        self._initialize_attention(1, context_dim=context_dim)
        self.global_projection = nn.Linear(self.encoded_channels, GLOBAL_PROJECTION_DIM)

    def forward(self, sparse_tensor, endpoint_coords, context=None):
        inputs = _append_endpoint_relative_coordinate_channels(sparse_tensor, self.sparse_backend, endpoint_coords, include_marker=True,)
        encoded = self.global_encoder(inputs)
        return F.relu(self.global_projection(self._attention_pool(encoded, context)))

class TrackRLPolicy(TrackSequenceEncoder):
    """Shared policy and value network for RL3 and closure track generation."""

    sequence_self_attention_layers = 4
    sequence_final_token = True

    def __init__(self, obs_space, action_space, num_outputs, model_config, name):
        super().__init__()
        custom = model_config.get("custom_model_config", {})
        self.obs_space = obs_space
        self.action_space = action_space
        self.num_outputs = int(num_outputs)
        self.model_config = model_config
        self.name = str(name)

        self.num_modes = int(custom["num_modes"])
        self.num_track_actions = int(custom["num_actions"])
        self.closure_feature_dim = int(custom.get("closure_feature_dim", 0))
        self.condition_spatial_query = custom.get("condition_spatial_query", False)
        self.use_station_action_mode = bool(custom.get("use_station_action_mode", False))
        self.num_piece_actions = int(custom.get("num_piece_actions", len(BLOCK_PIECES)))
        assert self.num_track_actions == self.num_piece_actions + 2, "RLTrackGen3 expects PAD and backtrack slots"
        self.grid_size = tuple(custom["grid_size"])
        assert len(self.grid_size) == 3, self.grid_size
        assert all(int(value) > 0 for value in self.grid_size), self.grid_size
        self.intensity_bucket_threshold = float(custom["intensity_bucket_threshold"])
        self.intensity_bucket_flat_index = int(custom.get("intensity_bucket_flat_index", TARGET_INTENSITY_FEATURE_INDEX))
        self.use_intensity_bucket_value_heads = bool(custom["use_intensity_bucket_value_heads"])
        self.use_intensity_bucket_policy_heads = bool(custom["use_intensity_bucket_policy_heads"])
        assert self.use_intensity_bucket_value_heads
        assert self.use_intensity_bucket_policy_heads
        if custom["ml_model_config"] != default_ml_model_config():
            raise ValueError("TrackRLPolicy requires the thesis RL encoder configuration")
        if custom["last_piece_projection_dim"] != RL_LAST_PIECE_PROJECTION_DIM:
            raise ValueError(f"TrackRLPolicy requires a {RL_LAST_PIECE_PROJECTION_DIM}-wide last-piece projection")
        self._initialize_encoder(int(custom["window_size"]))

        self.low_intensity_piece_head = _make_action_head(self.num_piece_actions, STATE_DIM, bias=True)
        self.high_intensity_piece_head = copy.deepcopy(self.low_intensity_piece_head)
        self.low_intensity_station_piece_head = copy.deepcopy(self.low_intensity_piece_head) if self.use_station_action_mode else None
        self.high_intensity_station_piece_head = copy.deepcopy(self.low_intensity_piece_head) if self.use_station_action_mode else None

        self.low_intensity_mode_head = nn.Linear(STATE_DIM, self.num_modes)
        _initialize_tensorflow_style(self.low_intensity_mode_head)
        self.high_intensity_mode_head = copy.deepcopy(self.low_intensity_mode_head)

        self.low_intensity_value_head = nn.Sequential(
            nn.Linear(STATE_DIM, VALUE_HIDDEN_DIM),
            nn.ReLU(),
            nn.Linear(VALUE_HIDDEN_DIM, 1),
        )
        self.high_intensity_value_head = nn.Sequential(
            nn.Linear(STATE_DIM, VALUE_HIDDEN_DIM),
            nn.ReLU(),
            nn.Linear(VALUE_HIDDEN_DIM, 1),
        )
        for value_head in (self.low_intensity_value_head, self.high_intensity_value_head):
            _initialize_tensorflow_style(value_head)
        self._value_out = None

    def _initialize_encoder(self, sequence_window_size):
        ride_context_dim = 2 * TARGET_FEATURE_DIM + self.closure_feature_dim
        self.global_branch = RLSpatialBranch(ride_context_dim if self.condition_spatial_query else 0)
        self.sequence_window_size = sequence_window_size
        self.token_embedding = nn.Embedding(self.num_piece_actions + 1, embed_dim)
        self.position_embedding = nn.Embedding(sequence_window_size, embed_dim)
        self.context_projection = nn.Linear(embed_dim, embed_dim)
        self.last_piece_projection = nn.Linear(LAST_TRACK_PIECE_FEATURE_DIM, RL_LAST_PIECE_PROJECTION_DIM)
        self.last_piece_identity_embedding = nn.Embedding(self.num_piece_actions + 1, EXACT_LAST_PIECE_EMBED_DIM)
        fusion_dim = (
            GLOBAL_PROJECTION_DIM + embed_dim + RL_LAST_PIECE_PROJECTION_DIM + EXACT_LAST_PIECE_EMBED_DIM
            + ride_context_dim
        )
        self.fusion_projection = nn.Linear(fusion_dim, FUSION_HIDDEN_DIM)
        self.latent_state = nn.Linear(FUSION_HIDDEN_DIM, STATE_DIM)
        self.latent_state_norm = nn.RMSNorm(STATE_DIM, eps=1e-6)
        _initialize_tensorflow_style(self)
        self.sequence_encoder = None
        self._initialize_sequence_encoder(dropout=0.0)

    def _default_ml_latent_state(self, global_inputs, last_piece_inputs, track_pieces, current_inputs, target_inputs, endpoint_coords, closure_inputs=None):
        ride_context = [current_inputs, target_inputs]
        if self.closure_feature_dim > 0:
            assert closure_inputs is not None, "RLClosureGen2 requires closure_inputs"
            assert closure_inputs.shape[-1] == self.closure_feature_dim, (closure_inputs.shape, self.closure_feature_dim)
            ride_context.append(closure_inputs)
        query_context = torch.cat(ride_context, dim=-1) if self.condition_spatial_query else None
        global_features = self.global_branch(global_inputs, endpoint_coords, query_context)
        sequence_features = self._sequence_features(track_pieces)
        last_piece_features = F.relu(self.last_piece_projection(last_piece_inputs))
        last_piece_ids = track_pieces[:, -1].long()
        assert torch.all(last_piece_ids >= 0), last_piece_ids
        assert torch.all(last_piece_ids < self.last_piece_identity_embedding.num_embeddings), last_piece_ids
        last_piece_identity = self.last_piece_identity_embedding(last_piece_ids)
        fusion_inputs = [
            global_features,
            sequence_features,
            last_piece_features,
            last_piece_identity,
            *ride_context,
        ]
        hidden = F.relu(self.fusion_projection(torch.cat(fusion_inputs, dim=-1)))
        latent_state = self.latent_state_norm(self.latent_state(hidden))
        assert target_inputs.shape[-1] > self.intensity_bucket_flat_index, (target_inputs.shape, self.intensity_bucket_flat_index,)
        target_intensity = target_inputs[:, self.intensity_bucket_flat_index]
        high_intensity = target_intensity >= self.intensity_bucket_threshold
        return latent_state, high_intensity

    def _padded_piece_logits(self, real_piece_logits, action_mask):
        assert real_piece_logits.shape[-1] == self.num_piece_actions
        invalid_logit = torch.finfo(real_piece_logits.dtype).min
        piece_logits = real_piece_logits.new_full((real_piece_logits.shape[0], self.num_track_actions), invalid_logit)
        piece_logits[:, 1 : self.num_piece_actions + 1] = real_piece_logits
        return piece_logits.masked_fill(torch.logical_not(action_mask.bool()), invalid_logit)

    def _padded_station_piece_logits(self, real_station_logits, action_mask):
        return self._padded_piece_logits(real_station_logits, action_mask)

    def forward(self, input_dict, state, seq_lens):
        assert "observations" in input_dict["obs"]
        obs = input_dict["obs"]["observations"]
        action_masks = input_dict["obs"]["action_mask"]
        for required_name in (
            "occupied_coords",
            "occupied_count",
            "occupied_features",
            "last_piece_inputs",
            "sequence",
            "current_inputs",
            "target_inputs",
            "endpoint_coord",
        ):
            assert required_name in obs, f"TrackRLPolicy observation is missing {required_name}"
        if self.closure_feature_dim > 0:
            assert "closure_inputs" in obs, "RLClosureGen2 observation is missing closure_inputs"
        if self.use_station_action_mode:
            assert "track_piece_towards_station" in action_masks, "RLClosureGen2 action mask is missing the station piece mask"

        sparse_grid = _coords_to_sparse_tensor(
            obs["occupied_coords"],
            obs["occupied_count"],
            self.grid_size,
            features=obs["occupied_features"],
        )
        track_pieces = obs["sequence"].long()
        latent_state, high_intensity = self._default_ml_latent_state(
            sparse_grid,
            obs["last_piece_inputs"].float(),
            track_pieces,
            obs["current_inputs"].float(),
            obs["target_inputs"].float(),
            obs["endpoint_coord"].long(),
            obs["closure_inputs"].float() if self.closure_feature_dim > 0 else None,
        )

        high_intensity_column = high_intensity.unsqueeze(-1)
        low_piece_logits = self.low_intensity_piece_head(latent_state)
        high_piece_logits = self.high_intensity_piece_head(latent_state)
        real_piece_logits = torch.where(high_intensity_column, high_piece_logits, low_piece_logits)
        piece_logits = self._padded_piece_logits(real_piece_logits, action_masks["track_type"])

        station_piece_logits = None
        if self.use_station_action_mode:
            assert self.low_intensity_station_piece_head is not None
            assert self.high_intensity_station_piece_head is not None
            low_station_logits = self.low_intensity_station_piece_head(latent_state)
            high_station_logits = self.high_intensity_station_piece_head(latent_state)
            real_station_logits = torch.where(
                high_intensity_column,
                high_station_logits,
                low_station_logits,
            )
            station_piece_logits = self._padded_station_piece_logits(
                real_station_logits,
                action_masks["track_piece_towards_station"],
            )

        low_mode_logits = self.low_intensity_mode_head(latent_state)
        high_mode_logits = self.high_intensity_mode_head(latent_state)
        mode_logits = torch.where(high_intensity_column, high_mode_logits, low_mode_logits)
        mode_logits = mode_logits.masked_fill(
            torch.logical_not(action_masks["mode"].bool()),
            torch.finfo(mode_logits.dtype).min,
        )
        if self.use_station_action_mode:
            assert station_piece_logits is not None
            logits = torch.cat([mode_logits, piece_logits, station_piece_logits], dim=-1)
        else:
            logits = torch.cat([mode_logits, piece_logits], dim=-1)
        assert logits.shape[-1] == self.num_outputs, (logits.shape, self.num_outputs)
        low_value = self.low_intensity_value_head(latent_state).squeeze(-1)
        high_value = self.high_intensity_value_head(latent_state).squeeze(-1)
        self._value_out = torch.where(high_intensity, high_value, low_value)
        return logits, state

    def value_function(self):
        assert self._value_out is not None
        return self._value_out
