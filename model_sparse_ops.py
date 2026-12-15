# trackrl

"""Sparse grid inputs, encoders, pooling, and checkpoint conversion for PyTorch and spconv."""

import os
import math
import warnings
from dataclasses import dataclass

import torch
import numpy as np
from torch import nn
from torch.nn import functional as F

try:
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"`torch\.cuda\.amp\.custom_(fwd|bwd)\(args\.\.\.\)` is deprecated\.",
            category=FutureWarning,
            module=r"spconv\.pytorch\.functional$",
        )
        import spconv.pytorch as spconv
except ImportError:
    spconv = None

GRID_CHANNELS = 8
ML_SHARED_GRID_FEATURE_CHANNELS = GRID_CHANNELS + 2
RL_LOCAL_CROP_SIZE = (11, 11, 11)

def _select_torch_device():
    requested = str(os.environ.get("TRACKRL_TORCH_DEVICE", "") or "").strip().lower()
    if requested:
        if requested == "mps":
            if torch.backends.mps.is_available():
                return torch.device("mps")
            raise RuntimeError("TRACKRL_TORCH_DEVICE=mps was requested, but MPS is unavailable")
        if requested == "cpu":
            return torch.device("cpu")
        raise ValueError(f"Unsupported TRACKRL_TORCH_DEVICE value: {requested}")
    return torch.device("cpu")

@dataclass
class SparseTensor:
    coords: torch.Tensor
    feats: torch.Tensor
    spatial_shape: tuple[int, int, int]
    batch_size: int

def _coalesce_sparse_linear_ids(linear_ids, num_output_positions):
    if (
        linear_ids.device.type != "cpu"
        or linear_ids.dtype != torch.long
        or linear_ids.numel() < 4096
        or num_output_positions > 2_000_000
        or num_output_positions > 2 * linear_ids.numel()
    ):
        return torch.unique(linear_ids, sorted=True, return_inverse=True)

    occupied = torch.zeros(num_output_positions, dtype=torch.bool, device=linear_ids.device)
    occupied[linear_ids] = True
    unique_ids = torch.nonzero(occupied, as_tuple=True)[0]
    lookup = torch.empty(num_output_positions, dtype=torch.long, device=linear_ids.device)
    lookup[unique_ids] = torch.arange(unique_ids.numel(), device=linear_ids.device)
    return unique_ids, lookup[linear_ids]

class TorchSparseConv3D(nn.Module):
    """Linear, stride-one sparse convolution with same padding."""

    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.kernel_size = tuple(kernel_size)
        if len(self.kernel_size) != 3:
            raise ValueError(f"Expected a 3D kernel, got {self.kernel_size}")

        offsets = [
            (ox, oy, oz)
            for ox in range(self.kernel_size[0])
            for oy in range(self.kernel_size[1])
            for oz in range(self.kernel_size[2])
        ]
        self.register_buffer("offsets", torch.tensor(offsets, dtype=torch.long), persistent=False)
        self.weight = nn.Parameter(torch.empty(len(offsets), self.in_channels, self.out_channels))
        self.bias = nn.Parameter(torch.zeros(self.out_channels))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, sparse_tensor):
        padding = tuple(size // 2 for size in self.kernel_size)
        return self._convolve(sparse_tensor, sparse_tensor.spatial_shape, padding)

    def _output_sites(self, xyz, out_shape):
        return xyz, ((xyz >= 0) & (xyz < out_shape)).all(dim=1)

    def _convolve(self, sparse_tensor, out_shape, padding):
        xyz = sparse_tensor.coords[:, 1:]
        padded_xyz = xyz + xyz.new_tensor(padding)
        batch = sparse_tensor.coords[:, 0]
        feats = sparse_tensor.feats
        out_shape_t = xyz.new_tensor(out_shape)
        batch_stride = out_shape[0] * out_shape[1] * out_shape[2]
        yz_stride = out_shape[1] * out_shape[2]
        z_stride = out_shape[2]

        linear_ids = []
        contribs = []
        for offset_index, offset in enumerate(self.offsets):
            out_xyz, valid = self._output_sites(padded_xyz - offset, out_shape_t)
            input_indices = torch.nonzero(valid, as_tuple=True)[0]
            if input_indices.numel() == 0:
                continue

            out_xyz = out_xyz.index_select(0, input_indices)
            out_batch = batch.index_select(0, input_indices)
            out_linear = (
                out_batch * batch_stride
                + out_xyz[:, 0] * yz_stride
                + out_xyz[:, 1] * z_stride
                + out_xyz[:, 2]
            )
            linear_ids.append(out_linear)
            contribs.append(feats.index_select(0, input_indices) @ self.weight[offset_index])

        if not linear_ids:
            empty_coords = sparse_tensor.coords.new_zeros((0, 4))
            empty_feats = sparse_tensor.feats.new_zeros((0, self.out_channels))
            return SparseTensor(empty_coords, empty_feats, out_shape, sparse_tensor.batch_size)

        linear_ids = torch.cat(linear_ids, dim=0)
        contribs = torch.cat(contribs, dim=0)
        unique_ids, inverse = _coalesce_sparse_linear_ids(linear_ids, sparse_tensor.batch_size * batch_stride)
        out_feats = contribs.new_zeros((unique_ids.shape[0], self.out_channels))
        out_feats.index_add_(0, inverse, contribs)
        out_feats = out_feats + self.bias

        indices = torch.unravel_index(unique_ids, (sparse_tensor.batch_size, *out_shape))
        out_coords = torch.stack(indices, dim=1).to(unique_ids.dtype)
        return SparseTensor(out_coords, out_feats, out_shape, sparse_tensor.batch_size)

class TorchSparseMaxPool3D(nn.Module):
    """Max pooling over complete, nonoverlapping 2 × 2 × 2 cells."""

    def forward(self, sparse_tensor):
        out_shape = tuple(size // 2 for size in sparse_tensor.spatial_shape)
        xyz = sparse_tensor.coords[:, 1:]
        out_xyz = torch.div(xyz, 2, rounding_mode="floor")
        out_shape_t = xyz.new_tensor(out_shape)
        valid = ((out_xyz >= 0) & (out_xyz < out_shape_t)).all(dim=1)
        if not torch.any(valid):
            empty_coords = sparse_tensor.coords.new_zeros((0, 4))
            empty_feats = sparse_tensor.feats.new_zeros((0, sparse_tensor.feats.shape[-1]))
            return SparseTensor(empty_coords, empty_feats, out_shape, sparse_tensor.batch_size)

        out_xyz = out_xyz[valid]
        out_batch = sparse_tensor.coords[valid, 0]
        feats = sparse_tensor.feats[valid]
        batch_stride = out_shape[0] * out_shape[1] * out_shape[2]
        yz_stride = out_shape[1] * out_shape[2]
        z_stride = out_shape[2]
        linear_ids = out_batch * batch_stride + out_xyz[:, 0] * yz_stride + out_xyz[:, 1] * z_stride + out_xyz[:, 2]
        unique_ids, inverse = _coalesce_sparse_linear_ids(linear_ids, sparse_tensor.batch_size * batch_stride)
        out_feats = feats.new_zeros((unique_ids.shape[0], feats.shape[-1]))
        out_feats.scatter_reduce_(0, inverse[:, None].expand_as(feats), feats, reduce="amax", include_self=True)

        indices = torch.unravel_index(unique_ids, (sparse_tensor.batch_size, *out_shape))
        out_coords = torch.stack(indices, dim=1).to(unique_ids.dtype)
        return SparseTensor(out_coords, out_feats, out_shape, sparse_tensor.batch_size)

def _require_spconv():
    if spconv is None:
        raise ImportError("MLTrackGen requires a CUDA spconv installation, such as spconv-cu120")

def _pack_sparse_inputs(coord_arrays, device, coord_dtype, feature_arrays=None, feature_dim=1):
    numpy_dtype = np.int32 if coord_dtype == torch.int32 else np.int64
    coord_arrays = [
        np.asarray(coords, dtype=numpy_dtype).reshape((-1, 3))
        for coords in coord_arrays
    ]
    coord_counts = [coords.shape[0] for coords in coord_arrays]
    total_coords = sum(coord_counts)
    coord_tensor = torch.empty((total_coords, 4), dtype=coord_dtype, device=device)
    if feature_arrays is None:
        feature_tensor = torch.ones((total_coords, 1), dtype=torch.float32, device=device)
    else:
        feature_arrays = [
            np.asarray(features, dtype=np.float32).reshape((-1, feature_dim))
            for features in feature_arrays
        ]
        assert coord_counts == [features.shape[0] for features in feature_arrays]
        feature_tensor = torch.empty((total_coords, feature_dim), dtype=torch.float32, device=device)

    offset = 0
    for batch_index, coords in enumerate(coord_arrays):
        coord_count = coords.shape[0]
        if coord_count == 0:
            continue
        next_offset = offset + coord_count
        coord_tensor[offset:next_offset, 0] = batch_index
        coord_tensor[offset:next_offset, 1:] = torch.as_tensor(coords, device=device)
        if feature_arrays is not None:
            feature_tensor[offset:next_offset] = torch.as_tensor(feature_arrays[batch_index], device=device)
        offset = next_offset
    return coord_tensor, feature_tensor, len(coord_arrays)

def _coord_list_to_sparse(coord_arrays, spatial_shape, device):
    coords, features, batch_size = _pack_sparse_inputs(coord_arrays, device, torch.long)
    return SparseTensor(coords, features, tuple(spatial_shape), batch_size)

def _coord_list_to_spconv(coord_arrays, spatial_shape, device):
    _require_spconv()
    coords, features, batch_size = _pack_sparse_inputs(coord_arrays, device, torch.int32)
    return spconv.SparseConvTensor(features, coords, list(spatial_shape), batch_size)

def _coord_feature_lists_to_spconv(coord_arrays, feature_arrays, spatial_shape, device, feature_dim=GRID_CHANNELS):
    _require_spconv()
    coords, features, batch_size = _pack_sparse_inputs(coord_arrays, device, torch.int32, feature_arrays, feature_dim)
    return spconv.SparseConvTensor(features, coords, list(spatial_shape), batch_size)

def _coord_feature_lists_to_sparse(coord_arrays, feature_arrays, spatial_shape, device, feature_dim=GRID_CHANNELS):
    coords, features, batch_size = _pack_sparse_inputs(coord_arrays, device, torch.long, feature_arrays, feature_dim)
    return SparseTensor(coords, features, tuple(int(value) for value in spatial_shape), batch_size)

def _coords_to_sparse_tensor(coords, counts, spatial_shape, features):
    coords = coords.long()
    counts = counts.long().reshape((-1,))
    batch_size, max_coords = coords.shape[:2]
    assert features.shape == (batch_size, max_coords, GRID_CHANNELS), features.shape
    positions = torch.arange(max_coords, device=coords.device).unsqueeze(0)
    valid = positions < counts.unsqueeze(1)
    batch_ids = torch.arange(batch_size, device=coords.device).unsqueeze(1).expand_as(valid)
    sparse_coords = torch.cat([batch_ids[valid].unsqueeze(1), coords[valid]], dim=1)
    return SparseTensor(sparse_coords, features[valid].float(), tuple(spatial_shape), batch_size)

def _select_ml_grid_feature_channels(feature_arrays):
    selected = []
    for features in feature_arrays:
        features = np.asarray(features)
        assert features.ndim == 2 and features.shape[1] in (GRID_CHANNELS, ML_SHARED_GRID_FEATURE_CHANNELS), features.shape
        selected.append(features[:, :GRID_CHANNELS])
    return selected

def _sparse_components(sparse_tensor, sparse_backend):
    if sparse_backend == "spconv":
        return (
            sparse_tensor.indices.long(),
            sparse_tensor.features,
            tuple(int(value) for value in sparse_tensor.spatial_shape),
            int(sparse_tensor.batch_size),
        )
    assert sparse_backend == "torch_sparse", sparse_backend
    return (
        sparse_tensor.coords,
        sparse_tensor.feats,
        tuple(int(value) for value in sparse_tensor.spatial_shape),
        int(sparse_tensor.batch_size),
    )

def _replace_sparse_features(sparse_tensor, features, sparse_backend):
    if sparse_backend == "spconv":
        return sparse_tensor.replace_feature(features)
    assert sparse_backend == "torch_sparse", sparse_backend
    return SparseTensor(sparse_tensor.coords, features, sparse_tensor.spatial_shape, sparse_tensor.batch_size)

def _activate_sparse(sparse_tensor, sparse_backend):
    _, features, _, _ = _sparse_components(sparse_tensor, sparse_backend)
    return _replace_sparse_features(sparse_tensor, F.relu(features), sparse_backend)

def _sparse_mean_pool(sparse_tensor, sparse_backend):
    coords, features, _, batch_size = _sparse_components(sparse_tensor, sparse_backend)
    pooled = features.new_zeros((batch_size, features.shape[-1]))
    if features.numel() == 0:
        return pooled
    batch_indices = coords[:, :1].long().expand_as(features)
    return pooled.scatter_reduce_(0, batch_indices, features, reduce="mean", include_self=False)

def _endpoints_at_sparse_sites(coords, spatial_shape, batch_size, endpoint_coords):
    # Supervised grids are centered on the endpoint. RL can supply it explicitly.
    if endpoint_coords is None:
        endpoint_coords = coords.new_tensor(
            tuple(int(value) // 2 for value in spatial_shape)
        ).unsqueeze(0).expand(batch_size, -1)
    else:
        endpoint_coords = endpoint_coords.to(device=coords.device, dtype=coords.dtype)
        assert endpoint_coords.shape == (batch_size, 3), (endpoint_coords.shape, batch_size)
    return endpoint_coords[coords[:, 0].long()]

def _append_endpoint_relative_coordinate_channels(sparse_tensor, sparse_backend, endpoint_coords=None, *, include_marker=False):
    coords, features, spatial_shape, batch_size = _sparse_components(sparse_tensor, sparse_backend)
    endpoints = _endpoints_at_sparse_sites(coords, spatial_shape, batch_size, endpoint_coords)
    xyz = coords[:, 1:]
    scale = features.new_tensor(tuple(max(int(value) - 1, 1) for value in spatial_shape))
    relative_coords = (xyz.to(features.dtype) - endpoints.to(features.dtype)) / scale
    channels = [features]
    if include_marker:
        channels.append((xyz == endpoints).all(dim=1, keepdim=True).to(features.dtype))
    channels.append(relative_coords)
    return _replace_sparse_features(sparse_tensor, torch.cat(channels, dim=-1), sparse_backend)

class MLSparseEncoder(nn.Module):
    def __init__(self, sparse_backend, in_channels, first_channels, second_channels):
        super().__init__()
        self.sparse_backend = str(sparse_backend)
        self.output_channels = int(second_channels)
        if self.sparse_backend == "spconv":
            _require_spconv()
            self.conv1 = spconv.SparseConv3d(in_channels, first_channels, kernel_size=3, stride=1, padding=1, bias=True)
            self.pool = spconv.SparseMaxPool3d(kernel_size=2, stride=2)
            self.conv2 = spconv.SparseConv3d(first_channels, second_channels, kernel_size=3, stride=1, padding=1, bias=True)
        else:
            assert self.sparse_backend == "torch_sparse", self.sparse_backend
            self.conv1 = TorchSparseConv3D(in_channels, first_channels, (3, 3, 3))
            self.pool = TorchSparseMaxPool3D()
            self.conv2 = TorchSparseConv3D(first_channels, second_channels, (3, 3, 3))
    def forward(self, sparse_tensor):
        sparse_tensor = self.conv1(sparse_tensor)
        sparse_tensor = _activate_sparse(sparse_tensor, self.sparse_backend)
        sparse_tensor = self.pool(sparse_tensor)
        sparse_tensor = self.conv2(sparse_tensor)
        return _activate_sparse(sparse_tensor, self.sparse_backend)

class MLAnisotropicSparseEncoder(nn.Module):
    def __init__(self, sparse_backend, in_channels):
        super().__init__()
        self.sparse_backend = str(sparse_backend)
        self.output_channels = 48
        if self.sparse_backend == "spconv":
            _require_spconv()
            self.conv_xy1 = spconv.SparseConv3d(in_channels, 24, (3, 3, 1), padding=(1, 1, 0), bias=True)
            self.conv_z1 = spconv.SparseConv3d(24, 24, (1, 1, 3), padding=(0, 0, 1), bias=True)
            self.pool = spconv.SparseMaxPool3d(kernel_size=2, stride=2)
            self.conv_xy2 = spconv.SparseConv3d(24, 48, (3, 3, 1), padding=(1, 1, 0), bias=True)
            self.conv_z2 = spconv.SparseConv3d(48, 48, (1, 1, 3), padding=(0, 0, 1), bias=True)
        else:
            assert self.sparse_backend == "torch_sparse", self.sparse_backend
            self.conv_xy1 = TorchSparseConv3D(in_channels, 24, (3, 3, 1))
            self.conv_z1 = TorchSparseConv3D(24, 24, (1, 1, 3))
            self.pool = TorchSparseMaxPool3D()
            self.conv_xy2 = TorchSparseConv3D(24, 48, (3, 3, 1))
            self.conv_z2 = TorchSparseConv3D(48, 48, (1, 1, 3))

    def forward(self, sparse_tensor):
        sparse_tensor = _activate_sparse(self.conv_xy1(sparse_tensor), self.sparse_backend)
        sparse_tensor = _activate_sparse(self.conv_z1(sparse_tensor), self.sparse_backend)
        sparse_tensor = self.pool(sparse_tensor)
        sparse_tensor = _activate_sparse(self.conv_xy2(sparse_tensor), self.sparse_backend)
        return _activate_sparse(self.conv_z2(sparse_tensor), self.sparse_backend)

class SpatialAttentionPool(nn.Module):
    def _initialize_attention(self, query_count, context_dim=0):
        self.attention_query = nn.Parameter(torch.empty(query_count, 64))
        nn.init.normal_(self.attention_query, mean=0.0, std=0.02)
        self.attention_key = nn.Linear(self.encoded_channels + 3, 64)
        self.attention_value = nn.Linear(self.encoded_channels, self.encoded_channels)
        # A zero residual matches the fixed-query baseline without consuming its random draws.
        self.attention_context_weight = (
            nn.Parameter(torch.zeros(query_count * 64, context_dim)) if context_dim else None
        )

    def _attention_pool(self, sparse_tensor, context=None):
        assert self.attention_query is not None
        assert self.attention_key is not None
        assert self.attention_value is not None
        coords, features, spatial_shape, batch_size = _sparse_components(sparse_tensor, self.sparse_backend)
        query_count = self.attention_query.shape[0]
        pooled = features.new_zeros((batch_size, query_count, self.encoded_channels))
        if features.numel() == 0:
            return pooled.flatten(start_dim=1)
        batch_indices = coords[:, 0].long()
        center = features.new_tensor(tuple(int(value) // 2 for value in spatial_shape))
        scale = features.new_tensor(tuple(max(int(value) // 2, 1) for value in spatial_shape))
        relative_coords = (coords[:, 1:].to(dtype=features.dtype) - center) / scale
        queries = self.attention_query.unsqueeze(0).expand(batch_size, -1, -1)
        if self.attention_context_weight is not None:
            assert context is not None and context.shape == (batch_size, self.attention_context_weight.shape[1])
            queries = queries + F.linear(context, self.attention_context_weight).reshape_as(queries)
        keys = self.attention_key(torch.cat([features, relative_coords], dim=-1))
        values = self.attention_value(features)
        logits = torch.sum(keys.unsqueeze(1) * queries[batch_indices], dim=-1)
        logits = logits / math.sqrt(float(keys.shape[-1]))
        max_logits = logits.new_full((batch_size, query_count), -torch.inf)
        max_logits.scatter_reduce_(0, batch_indices.unsqueeze(1).expand(-1, query_count), logits, reduce="amax", include_self=True)
        exp_logits = torch.exp(logits - max_logits[batch_indices])
        denominators = logits.new_zeros((batch_size, query_count))
        denominators.index_add_(0, batch_indices, exp_logits)
        weights = exp_logits / denominators[batch_indices].clamp_min_(1e-8)
        pooled.index_add_(0, batch_indices, values.unsqueeze(1) * weights.unsqueeze(-1))
        return pooled.flatten(start_dim=1)

def _matching_sparse_backend_state_name(name, target_state_dict):
    if name in target_state_dict:
        return name
    module_name, parameter_name = name.rsplit(".", 1)
    wrapped_name = f"{module_name}.conv.{parameter_name}"
    if wrapped_name in target_state_dict:
        return wrapped_name
    wrapper_suffix = ".conv"
    if module_name.endswith(wrapper_suffix):
        unwrapped_name = f"{module_name[:-len(wrapper_suffix)]}.{parameter_name}"
        if unwrapped_name in target_state_dict:
            return unwrapped_name
    return name

def _convert_sparse_convolution_weight(weight, target_shape):
    target_shape = tuple(int(value) for value in target_shape)
    if tuple(weight.shape) == target_shape:
        return weight
    if weight.ndim == 5 and len(target_shape) == 3:
        output_channels = int(weight.shape[0])
        input_channels = int(weight.shape[-1])
        kernel_shape = tuple(int(value) for value in weight.shape[1:4])
        if (
            math.prod(kernel_shape) == target_shape[0]
            and input_channels == target_shape[1]
            and output_channels == target_shape[2]
        ):
            return weight.permute(1, 2, 3, 4, 0).reshape(target_shape)
    if weight.ndim == 3 and len(target_shape) == 5:
        kernel_shape = target_shape[1:4]
        input_channels = target_shape[-1]
        output_channels = target_shape[0]
        if (
            int(weight.shape[0]) == math.prod(kernel_shape)
            and int(weight.shape[1]) == input_channels
            and int(weight.shape[2]) == output_channels
        ):
            return weight.reshape(*kernel_shape, input_channels, output_channels).permute(4, 0, 1, 2, 3).contiguous()
    return weight

def _convert_ml_sparse_backend_state_dict(state_dict, target_state_dict):
    converted_state_dict = state_dict.copy()
    converted_names = []
    for source_name in list(converted_state_dict):
        target_name = _matching_sparse_backend_state_name(source_name, target_state_dict)
        value = converted_state_dict[source_name]
        if target_name not in target_state_dict:
            continue
        converted_value = _convert_sparse_convolution_weight(value, target_state_dict[target_name].shape)
        if target_name != source_name:
            del converted_state_dict[source_name]
            converted_state_dict[target_name] = converted_value
            converted_names.append(f"{source_name} -> {target_name}")
        elif tuple(converted_value.shape) != tuple(value.shape):
            converted_state_dict[source_name] = converted_value
            converted_names.append(source_name)
    return converted_state_dict, converted_names
