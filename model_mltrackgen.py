# trackrl

"""Supervised MLTrackGen network and model builder."""

import os
import math
import platform
from types import SimpleNamespace

import torch
import numpy as np
from torch import nn
from torch.nn import functional as F

from model_sparse_ops import (
    GRID_CHANNELS,
    MLAnisotropicSparseEncoder,
    MLSparseEncoder,
    SpatialAttentionPool,
    _append_endpoint_relative_coordinate_channels,
    _convert_ml_sparse_backend_state_dict,
    _coord_feature_lists_to_sparse,
    _coord_feature_lists_to_spconv,
    _coord_list_to_sparse,
    _coord_list_to_spconv,
    _select_ml_grid_feature_channels,
    _select_torch_device,
    _sparse_mean_pool,
    spconv,
)
from model_track_layers import *
from model_track_layers import _initialize_tensorflow_style
from model_supervised_training import *
from openrct2 import LAST_TRACK_PIECE_FEATURE_DIM

def _class_weight_tensor(class_weights, device):
    # Generation-only callers pass None, historically stored as a scalar NaN.
    if class_weights is None:
        class_weights = math.nan
    try:
        return torch.as_tensor(class_weights, dtype=torch.float32, device=device)
    except (TypeError, ValueError):
        # NumPy also accepts non-native byte orders and reversed numeric arrays.
        weights = np.asarray(class_weights, dtype=np.float32, order="C")
        return torch.as_tensor(weights, device=device)

def _select_cuda_device():
    requested = str(os.environ.get("TRACKRL_TORCH_DEVICE", "") or "").strip().lower()
    if requested and not requested.startswith("cuda"):
        raise RuntimeError(
            "MLTrackGen requires a CUDA device; set TRACKRL_TORCH_DEVICE=cuda "
            f"or unset it, not {requested!r}"
        )
    if not torch.cuda.is_available():
        raise RuntimeError("MLTrackGen requires torch.cuda.is_available()")
    return torch.device(requested or "cuda")

def _select_ml_sparse_backend():
    if platform.system() == "Darwin":
        backend = "torch_sparse"
        device = _select_torch_device()
    else:
        assert spconv is not None, "MLTrackGen requires spconv on non-macOS systems"
        backend = "spconv"
        device = _select_cuda_device()
    assert platform.system() == "Darwin" or backend == "spconv", (platform.system(), backend)
    return backend, device

class MLSpatialBranch(SpatialAttentionPool):
    def __init__(self, sparse_backend, input_channels, spatial, context_dim=0):
        super().__init__()
        self.sparse_backend = sparse_backend
        if spatial:
            # Occupancy/rich grid, endpoint marker, and three endpoint-relative coordinates.
            self.global_encoder = MLAnisotropicSparseEncoder(sparse_backend, input_channels + 4)
        else:
            # Non-spatial checkpoints still contain the original dormant encoder.
            self.global_encoder = MLSparseEncoder(sparse_backend, input_channels, 24, 48)
        self.encoded_channels = self.global_encoder.output_channels
        self.output_dim = GLOBAL_PROJECTION_DIM
        self.global_projection = nn.Linear(self.encoded_channels, self.output_dim)
        self.attention_query = self.attention_key = self.attention_value = None
        if spatial:
            self._initialize_attention(1, context_dim=context_dim)

    def forward(self, sparse_tensor, last_piece_inputs, endpoint_coords=None, context=None):
        inputs = _append_endpoint_relative_coordinate_channels(
            sparse_tensor, self.sparse_backend, endpoint_coords, include_marker=True,
        )
        encoded = self.global_encoder(inputs)
        if self.attention_query is None:
            pooled = _sparse_mean_pool(encoded, self.sparse_backend)
        else:
            pooled = self._attention_pool(encoded, context=context)
        return F.relu(self.global_projection(pooled))

class MLTrackGenNet(TrackSequenceEncoder):
    def __init__(self, num_elmts, window_size, sequence_window_size, sparse_backend, architecture="all_components",
                 occupancy_channel_only=False, dropout=0.1, sequence_final_token=True, spatial_mean_pooling=False,
                 condition_spatial_query=False):
        super().__init__()
        fusion_dims = {
            "all_components": GLOBAL_PROJECTION_DIM + embed_dim + LAST_PIECE_PROJECTION_DIM + EXACT_LAST_PIECE_EMBED_DIM,
            "global_only": GLOBAL_PROJECTION_DIM,
            "sequence_only": embed_dim,
            "last_piece_identity_only": EXACT_LAST_PIECE_EMBED_DIM,
        }
        if architecture not in fusion_dims:
            raise ValueError(f"Unknown MLTrackGen architecture: {architecture}")
        self.architecture = architecture
        self.uses_spatial = architecture in ("all_components", "global_only")
        uses_sequence = architecture in ("all_components", "sequence_only")
        self.sparse_backend = sparse_backend
        self.grid_bound = tuple(window_size)
        self.sequence_window_size = sequence_window_size
        self.sequence_self_attention_layers = 4 if uses_sequence else 0
        self.sequence_final_token = uses_sequence and sequence_final_token
        if spatial_mean_pooling and not self.uses_spatial:
            raise ValueError("spatial_mean_pooling requires a spatial branch")
        if condition_spatial_query and (architecture != "all_components" or spatial_mean_pooling):
            raise ValueError("condition_spatial_query requires both the sequence and spatial attention branches")
        self.global_feature_channels = 1 if occupancy_channel_only else GRID_CHANNELS
        self.global_branch = MLSpatialBranch(
            sparse_backend, self.global_feature_channels, self.uses_spatial, embed_dim if condition_spatial_query else 0,
        )
        self.token_embedding = nn.Embedding(num_elmts + 1, embed_dim)
        self.position_embedding = nn.Embedding(sequence_window_size, embed_dim)
        self.context_projection = nn.Linear(embed_dim, embed_dim)
        self.transformer = TensorFlowStyleTransformerBlock(dropout)
        self.last_piece_projection = nn.Linear(LAST_TRACK_PIECE_FEATURE_DIM, LAST_PIECE_PROJECTION_DIM)
        self.last_piece_identity_embedding = None
        if architecture in ("all_components", "last_piece_identity_only"):
            self.last_piece_identity_embedding = nn.Embedding(num_elmts + 1, EXACT_LAST_PIECE_EMBED_DIM)
        self.fusion_projection = nn.Linear(fusion_dims[architecture], FUSION_HIDDEN_DIM)
        self.latent_state = nn.Linear(FUSION_HIDDEN_DIM, STATE_DIM)
        self.latent_state_norm = nn.RMSNorm(STATE_DIM, eps=1e-6)
        self.piece_head = nn.Linear(STATE_DIM, num_elmts)
        _initialize_tensorflow_style(self)
        self.sequence_encoder = None
        self._initialize_sequence_encoder(dropout)
        # Preserve the original random initialization of shared parameters.
        if self.sequence_final_token:
            self.transformer = None
        if spatial_mean_pooling:
            self.global_branch.attention_query = None
            self.global_branch.attention_key = None
            self.global_branch.attention_value = None

    def forward(self, global_inputs, last_piece_inputs, track_pieces):
        features = []
        sequence = self._sequence_features(track_pieces) if self.sequence_encoder is not None else None
        if self.uses_spatial:
            features.append(self.global_branch(global_inputs, last_piece_inputs, context=sequence))
        if sequence is not None:
            features.append(sequence)
        if self.architecture == "all_components":
            features.append(F.relu(self.last_piece_projection(last_piece_inputs)))
        if self.last_piece_identity_embedding is not None:
            features.append(self.last_piece_identity_embedding(track_pieces[:, -1].long()))
        fusion_input = features[0] if len(features) == 1 else torch.cat(features, dim=-1)
        hidden = F.relu(self.fusion_projection(fusion_input))
        state = self.latent_state_norm(self.latent_state(hidden))
        return {"piece_logits": self.piece_head(state)}

class MLTrackGenModel(SupervisedTrackTrainer):
    model_label = "MLTrackGen"
    report_continuation_metrics = True

    def __init__(self, num_elmts, window_size, class_weights, sequence_window_size=None,
                 architecture="all_components", occupancy_channel_only=False, dropout=0.1, piece_based=True,
                 sequence_final_token=True, spatial_mean_pooling=False, condition_spatial_query=False):
        if sequence_window_size is None:
            raise ValueError("MLTrackGen requires sequence_window_size")
        self.sparse_backend, self.device = _select_ml_sparse_backend()
        if platform.system() != "Darwin":
            assert self.sparse_backend == "spconv", self.sparse_backend
        self.module = MLTrackGenNet(
            num_elmts=num_elmts,
            window_size=window_size,
            sequence_window_size=sequence_window_size,
            sparse_backend=self.sparse_backend,
            architecture=architecture,
            occupancy_channel_only=occupancy_channel_only,
            dropout=dropout,
            sequence_final_token=sequence_final_token,
            spatial_mean_pooling=spatial_mean_pooling,
            condition_spatial_query=condition_spatial_query,
        )
        self.module.to(self.device)
        print(f"MLTrackGen sparse backend: {self.sparse_backend}; torch device: {self.device}")
        self.class_weights = _class_weight_tensor(class_weights, self.device)
        self.piece_based = bool(piece_based)
        self.occupancy_channel_only = occupancy_channel_only

        self.output_names = ["piece_logits"]
        self.input_names = ["global_coords"]
        if not self.occupancy_channel_only:
            self.input_names.append("global_features")
        self.input_names.extend(["last_piece_inputs", "track_pieces"])
        # Keep all public input slots, even for branches that do not consume them.
        self._unused_input_names = set()
        if not self.module.uses_spatial:
            self._unused_input_names.update(("global_coords", "global_features"))
        if self.module.architecture != "all_components":
            self._unused_input_names.add("last_piece_inputs")
        if self.module.architecture == "global_only":
            self._unused_input_names.add("track_pieces")
        self.inputs = [
            SimpleNamespace(name="global_coords", shape=(None, None, 3)),
        ]
        if not self.occupancy_channel_only:
            self.inputs.append(
                SimpleNamespace(name="global_features", shape=(None, None, self.module.global_feature_channels))
            )
        self.inputs.extend([
            SimpleNamespace(name="last_piece_inputs", shape=(None, LAST_TRACK_PIECE_FEATURE_DIM)),
            SimpleNamespace(name="track_pieces", shape=(None, sequence_window_size)),
        ])
        self.optimizer = torch.optim.Adam(self.module.parameters(), lr=TRANSFORMER_LEARNING_RATE, eps=1e-7)
        self.lr_plateau_enabled = True
        self.restore_best_by_val_loss = True
        self.metrics_names = [
            "loss",
            "piece_logits_sparse_categorical_accuracy",
            "piece_logits_top1_acc",
            "piece_logits_top3_acc",
            "piece_logits_top5_acc",
            CLASS_WEIGHTED_ACCURACY_METRIC,
            CONTINUATION_WEIGHTED_ACCURACY_METRIC,
            CONTINUATION_CLASS_WEIGHTED_ACCURACY_METRIC,
        ]

    def _piece_loss_class_weights(self):
        return None

    def _metric_aggregation_denominators(self, metrics, sample_weight, batch_size):
        denominators = super()._metric_aggregation_denominators(metrics, sample_weight, batch_size)
        if isinstance(sample_weight, dict):
            mask = sample_weight.get("piece_logits_metric_mask")
            if mask is not None and mask is not sample_weight.get("piece_logits"):
                mask_total = float(np.asarray(mask).sum())
                for name in ("piece_logits_sparse_categorical_accuracy", "piece_logits_top1_acc",
                             "piece_logits_top3_acc", "piece_logits_top5_acc"):
                    denominators[name] = mask_total
        return denominators

    def set_class_weights(self, class_weights):
        weights = _class_weight_tensor(class_weights, self.device)
        assert weights.shape == self.class_weights.shape, (weights.shape, self.class_weights.shape)
        self.class_weights = weights

    def load_weights(self, path):
        payload = torch.load(path, map_location=self.device)
        if isinstance(payload, dict) and "state_dict" in payload:
            state_dict = payload["state_dict"]
        else:
            state_dict = payload
        target_state_dict = self.module.state_dict()
        state_dict, converted_names = _convert_ml_sparse_backend_state_dict(state_dict, target_state_dict)
        if converted_names:
            print(f"Converted sparse-convolution checkpoint layout for {len(converted_names)} tensors: ", ", ".join(converted_names))
        self.module.load_state_dict(state_dict)

    def _to_tensor_inputs(self, inputs):
        tensor_inputs = []
        global_feature_index = None
        if "global_features" in self.input_names:
            global_feature_index = self.input_names.index("global_features")
        for name, array in zip(self.input_names, inputs):
            if name == "global_features":
                continue  # Packed alongside global_coords into a single forward argument.
            if name in self._unused_input_names:
                tensor_inputs.append(None)
            elif name == "global_coords":
                if self.occupancy_channel_only:
                    if self.sparse_backend == "spconv":
                        tensor_inputs.append(_coord_list_to_spconv(array, self.module.grid_bound, self.device))
                    else:
                        tensor_inputs.append(_coord_list_to_sparse(array, self.module.grid_bound, self.device))
                else:
                    assert global_feature_index is not None
                    selected_global_features = _select_ml_grid_feature_channels(inputs[global_feature_index])
                    if self.sparse_backend == "spconv":
                        tensor_inputs.append(_coord_feature_lists_to_spconv(array, selected_global_features, self.module.grid_bound, self.device, self.module.global_feature_channels))
                    else:
                        tensor_inputs.append(_coord_feature_lists_to_sparse(array, selected_global_features, self.module.grid_bound, self.device, self.module.global_feature_channels))
            elif name == "track_pieces":
                tensor_inputs.append(torch.as_tensor(array, dtype=torch.long, device=self.device))
            else:
                tensor_inputs.append(torch.as_tensor(array, dtype=torch.float32, device=self.device))
        return tensor_inputs

build_model = MLTrackGenModel
