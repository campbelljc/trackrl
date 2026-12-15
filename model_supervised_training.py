# trackrl

"""Training, evaluation, and piece-prediction metrics for supervised track models."""

import os
import gc
import json
import time
import copy
import math
from types import SimpleNamespace

import tree
import torch
import numpy as np
from tqdm import tqdm
from torch.nn import functional as F

from model_checkpoints import training_report_artifact_name
from utils import to_jsonable

CLASS_WEIGHTED_ACCURACY_METRIC = "piece_logits_class_weighted_sparse_categorical_accuracy"
CONTINUATION_CLASS_WEIGHTED_ACCURACY_METRIC = "piece_logits_continuation_class_weighted_sparse_categorical_accuracy"
CONTINUATION_WEIGHTED_ACCURACY_METRIC = "piece_logits_continuation_weighted_sparse_categorical_accuracy"

ESTIMATED_UNFILTERED_CLASS_WEIGHTED_ACCURACY_METRIC = "piece_logits_estimated_unfiltered_class_weighted_sparse_categorical_accuracy"
ESTIMATED_UNFILTERED_CONTINUATION_CLASS_WEIGHTED_ACCURACY_METRIC = "piece_logits_estimated_unfiltered_continuation_class_weighted_sparse_categorical_accuracy"

def _estimate_unfiltered_accuracy(filtered_accuracy, retained_weight, excluded_weight):
    filtered_accuracy = float(filtered_accuracy)
    retained_weight = float(retained_weight)
    excluded_weight = float(excluded_weight)
    assert math.isfinite(filtered_accuracy), filtered_accuracy
    assert math.isfinite(retained_weight), retained_weight
    assert math.isfinite(excluded_weight), excluded_weight
    assert 0.0 <= filtered_accuracy <= 1.0, filtered_accuracy
    assert retained_weight > 0.0, retained_weight
    assert excluded_weight >= 0.0, excluded_weight
    return float(
        (
            retained_weight * filtered_accuracy
            + excluded_weight
        )
        / (retained_weight + excluded_weight)
    )


def add_estimated_unfiltered_test_metrics(eval_results, metric_weight_totals):
    results = dict(eval_results)
    metric_pairs = (
        (
            CLASS_WEIGHTED_ACCURACY_METRIC,
            ESTIMATED_UNFILTERED_CLASS_WEIGHTED_ACCURACY_METRIC,
            "class_weighted",
        ),
        (
            CONTINUATION_CLASS_WEIGHTED_ACCURACY_METRIC,
            ESTIMATED_UNFILTERED_CONTINUATION_CLASS_WEIGHTED_ACCURACY_METRIC,
            "continuation_class_weighted",
        ),
    )
    for filtered_name, estimated_name, weight_name in metric_pairs:
        if filtered_name not in results:
            raise KeyError(f"Cannot estimate unfiltered test metric; missing {filtered_name}")
        if weight_name not in metric_weight_totals:
            raise KeyError(f"Cannot estimate unfiltered test metric; missing weights for {weight_name}")
        weights = metric_weight_totals[weight_name]
        results[estimated_name] = _estimate_unfiltered_accuracy(
            results[filtered_name],
            weights["retained"],
            weights["excluded"],
        )
    return results

def _slice_batch(values, indices):
    return tree.map_structure(lambda value: None if value is None else value[indices], values)

def _weighted_mean(values, sample_weight=None):
    if sample_weight is None:
        return values.mean()
    weighted = values * sample_weight
    denom = sample_weight.sum().clamp_min(1e-8)
    return weighted.sum() / denom

def _accuracy_totals(matches, weights):
    matches = matches.float()
    if weights is None:
        return matches.sum(), matches.new_tensor(matches.numel())
    return (matches * weights).sum(), weights.sum()

def _accuracy_from_totals(totals, *, weighted=True):
    numerator, denominator = totals
    if weighted:
        denominator = denominator.clamp_min(1e-8)
    return numerator / denominator

def _weighted_accuracy(matches, sample_weight=None):
    if sample_weight is None:
        return matches.float().mean()
    return _accuracy_from_totals(_accuracy_totals(matches, sample_weight))

def _weighted_class_accuracy_totals(matches, target, class_weights, sample_weight=None):
    weights = class_weights[target]
    if sample_weight is not None:
        weights = weights * sample_weight
    return _accuracy_totals(matches, weights)

def _top_k_matches(logits, target, k):
    k = min(int(k), int(logits.shape[-1]))
    topk = torch.topk(logits, k=k, dim=-1).indices
    return torch.any(topk == target.unsqueeze(-1), dim=-1)

def _piece_accuracy_metrics(piece_logits, piece_target, class_weights, metric_weights):
    matches = (piece_logits.argmax(dim=-1) == piece_target).float()
    accuracy = _weighted_accuracy(matches, metric_weights)
    class_totals = _weighted_class_accuracy_totals(matches, piece_target, class_weights, metric_weights)
    metrics = {
        "piece_logits_sparse_categorical_accuracy": accuracy,
        "piece_logits_top1_acc": accuracy,
        "piece_logits_top3_acc": _weighted_accuracy(_top_k_matches(piece_logits, piece_target, 3), metric_weights),
        "piece_logits_top5_acc": _weighted_accuracy(_top_k_matches(piece_logits, piece_target, 5), metric_weights),
        CLASS_WEIGHTED_ACCURACY_METRIC: _accuracy_from_totals(class_totals),
    }
    return metrics, matches, class_totals

class SupervisedTrackTrainer:
    framework = "torch"
    report_continuation_metrics = False
    _unused_input_names = frozenset()

    def make_training_callbacks(self):
        return []

    def _normalize_inputs(self, inputs):
        if isinstance(inputs, (list, tuple)):
            return list(inputs)
        return [inputs]

    def _slice_inputs(self, inputs, indices):
        sliced_inputs = []
        for name, inp in zip(self.input_names, inputs):
            if name in self._unused_input_names:
                sliced_inputs.append(None)
            elif name in {"global_coords", "global_features", "local_coords"}:
                sliced_inputs.append([inp[int(index)] for index in indices])
            else:
                sliced_inputs.append(inp[indices])
        return sliced_inputs

    def _compute_losses_and_metrics(self, outputs, targets, sample_weight=None, *, epoch_totals=None):
        labels = targets["piece_logits"] if isinstance(targets, dict) else targets
        piece_target = torch.as_tensor(labels, dtype=torch.long, device=self.device).reshape(-1)
        piece_weights = sample_weight.get("piece_logits") if isinstance(sample_weight, dict) else sample_weight

        piece_logits = outputs["piece_logits"]
        piece_loss = F.cross_entropy(
            piece_logits,
            piece_target,
            weight=self._piece_loss_class_weights(),
            reduction="none",
        )
        if piece_weights is not None:
            piece_weights = torch.as_tensor(piece_weights, dtype=torch.float32, device=self.device).reshape(-1)
        losses = {
            "piece_logits_loss": _weighted_mean(piece_loss, piece_weights),
        }
        metric_weights = piece_weights
        if self.report_continuation_metrics:
            metric_weights = sample_weight.get("piece_logits_metric_mask") if isinstance(sample_weight, dict) else None
            if metric_weights is not None:
                metric_weights = torch.as_tensor(metric_weights, dtype=torch.float32, device=self.device).reshape(-1)
        metrics, matches, class_totals = _piece_accuracy_metrics(
            piece_logits, piece_target, self.class_weights, metric_weights,
        )
        total_loss = losses["piece_logits_loss"]
        metrics["loss"] = total_loss
        if epoch_totals is not None:
            epoch_totals[CLASS_WEIGHTED_ACCURACY_METRIC] = class_totals
        if self.report_continuation_metrics:
            continuation_totals = _accuracy_totals(matches, piece_weights)
            continuation_class_totals = class_totals
            if piece_weights is not None or metric_weights is not None:
                continuation_class_totals = _weighted_class_accuracy_totals(
                    matches, piece_target, self.class_weights, piece_weights,
                )
            metrics[CONTINUATION_WEIGHTED_ACCURACY_METRIC] = _accuracy_from_totals(
                continuation_totals, weighted=piece_weights is not None,
            )
            metrics[CONTINUATION_CLASS_WEIGHTED_ACCURACY_METRIC] = _accuracy_from_totals(continuation_class_totals)
            if epoch_totals is not None:
                # Only the ordinary continuation epoch metric combines both masks.
                if metric_weights is not None:
                    epoch_weights = metric_weights if piece_weights is None else piece_weights * metric_weights
                    continuation_totals = _accuracy_totals(matches, epoch_weights)
                epoch_totals[CONTINUATION_WEIGHTED_ACCURACY_METRIC] = continuation_totals
                epoch_totals[CONTINUATION_CLASS_WEIGHTED_ACCURACY_METRIC] = continuation_class_totals
        return total_loss, losses, metrics

    def _metric_aggregation_denominators(self, metrics, sample_weight, batch_size):
        piece_weights = sample_weight.get("piece_logits") if isinstance(sample_weight, dict) else sample_weight
        piece_total = float(batch_size) if piece_weights is None else float(np.asarray(piece_weights).sum())
        return {
            name: piece_total if name == "loss" or name.startswith("piece_logits_") else float(batch_size)
            for name in metrics
        }

    def _finalize_metric_means(self, metric_sums, metric_denominators, metric_totals):
        finalized = {}
        for key, value in metric_sums.items():
            finalized[key] = float(value / max(1e-8, metric_denominators[key]))
            if key == "piece_logits_sparse_categorical_accuracy":
                finalized["piece_logits_top1_acc"] = finalized[key]
        for metric_name, totals in metric_totals.items():
            numerator, denominator = totals
            if denominator > 0.0:
                finalized[metric_name] = float(numerator / denominator)
        return finalized

    def _run_epoch(self, inputs, targets, batch_size, sample_weight=None, training=False, desc="epoch"):
        assert len(inputs) == len(self.input_names), (len(inputs), len(self.input_names), self.input_names)
        num_examples = len(inputs[0])
        for name, inp in zip(self.input_names, inputs):
            assert len(inp) == num_examples, ("Model input lengths are not aligned", name, len(inp), num_examples)
        if isinstance(targets, dict):
            for name, target in targets.items():
                assert len(target) == num_examples, ("Model target lengths are not aligned", name, len(target), num_examples)
        else:
            assert len(targets) == num_examples, ("Model target lengths are not aligned", len(targets), num_examples)
        indices = np.arange(num_examples)
        if training:
            np.random.shuffle(indices)
            self.module.train()
        else:
            self.module.eval()
        num_batches = math.ceil(num_examples / batch_size)
        metric_sums = {}
        metric_denominators = {}
        metric_totals = {}
        iterator = range(0, num_examples, batch_size)
        progress = tqdm(iterator, total=num_batches, desc=desc, leave=False)
        for start in progress:
            batch_number = start // batch_size + 1
            batch_indices = indices[start:start + batch_size]
            batch_inputs = self._slice_inputs(inputs, batch_indices)
            batch_targets = _slice_batch(targets, batch_indices)
            batch_sample_weight = _slice_batch(sample_weight, batch_indices)
            batch_totals = {}
            tensor_inputs = self._to_tensor_inputs(batch_inputs)
            if training:
                self.optimizer.zero_grad(set_to_none=True)
                outputs = self.module(*tensor_inputs)
                total_loss, _, metrics = self._compute_losses_and_metrics(
                    outputs, batch_targets, batch_sample_weight, epoch_totals=batch_totals,
                )
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.module.parameters(), 1.0)
                self.optimizer.step()
            else:
                with torch.inference_mode():
                    outputs = self.module(*tensor_inputs)
                    total_loss, _, metrics = self._compute_losses_and_metrics(
                        outputs,
                        batch_targets,
                        batch_sample_weight,
                        epoch_totals=batch_totals,
                    )

            for name, (numerator, denominator) in batch_totals.items():
                totals = metric_totals.setdefault(name, [0.0, 0.0])
                totals[0] += float(numerator.detach().cpu())
                totals[1] += float(denominator.detach().cpu())
            denominators = self._metric_aggregation_denominators(metrics, batch_sample_weight, len(batch_indices))
            for key, value in metrics.items():
                if key == "piece_logits_top1_acc":
                    continue  # Reported from the identical sparse categorical accuracy.
                denominator = denominators[key]
                metric_sums[key] = metric_sums.get(key, 0.0) + float(value.detach().cpu()) * denominator
                metric_denominators[key] = (metric_denominators.get(key, 0.0) + denominator)
            progress.set_postfix(loss=(f"{metric_sums['loss'] / max(1e-8, metric_denominators['loss']):.4f}"))

            del (
                batch_indices,
                batch_inputs,
                batch_targets,
                batch_sample_weight,
                tensor_inputs,
                outputs,
                total_loss,
                metrics,
                batch_totals,
            )
            if batch_number % 25 == 0:
                gc.collect()

        return self._finalize_metric_means(metric_sums, metric_denominators, metric_totals)

    def fit(self, model_input, fit_y, epochs, batch_size, validation_data=None, verbose=1, shuffle=True, callbacks=None, sample_weight=None):
        del verbose, shuffle, callbacks
        train_inputs = self._normalize_inputs(model_input)
        val_inputs = None
        val_y = None
        val_sample_weight = None
        if validation_data is not None:
            if len(validation_data) == 3:
                val_inputs, val_y, val_sample_weight = validation_data
            else:
                val_inputs, val_y = validation_data
            val_inputs = self._normalize_inputs(val_inputs)

        history = {}
        best_state = copy.deepcopy(self.module.state_dict()) if val_inputs is not None else None
        best_val_loss = math.inf
        best_val_class_weighted_accuracy = -math.inf
        patience = 3
        epochs_without_improvement = 0
        scheduler = None
        if val_inputs is not None and self.lr_plateau_enabled:
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode="min", factor=0.5, patience=0, threshold=0.0,
                threshold_mode="abs", min_lr=1e-5, eps=0.0,
            )

        for epoch in tqdm(range(epochs), desc="Training epochs", unit="epoch"):
            train_metrics = self._run_epoch(
                train_inputs,
                fit_y,
                batch_size,
                sample_weight=sample_weight,
                training=True,
                desc=f"Torch Train {epoch + 1}/{epochs}",
            )
            for key, value in train_metrics.items():
                history.setdefault(key, []).append(value)

            if val_inputs is not None:
                val_metrics = self._run_epoch(
                    val_inputs,
                    val_y,
                    batch_size,
                    sample_weight=val_sample_weight,
                    training=False,
                    desc=f"Torch Val {epoch + 1}/{epochs}",
                )
                for key, value in val_metrics.items():
                    history.setdefault(f"val_{key}", []).append(value)
                val_loss = val_metrics["loss"]
                val_class_weighted_accuracy = val_metrics[
                    "piece_logits_class_weighted_sparse_categorical_accuracy"
                ]
                if scheduler is not None:
                    scheduler.step(val_loss)
                if self.restore_best_by_val_loss:
                    if val_loss < best_val_loss:
                        best_state = copy.deepcopy(self.module.state_dict())
                elif val_class_weighted_accuracy > best_val_class_weighted_accuracy:
                    best_val_class_weighted_accuracy = val_class_weighted_accuracy
                    best_state = copy.deepcopy(self.module.state_dict())
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    epochs_without_improvement = 0
                else:
                    epochs_without_improvement += 1
                    if epochs_without_improvement >= patience:
                        break

        if best_state is not None:
            self.module.load_state_dict(best_state)
        return SimpleNamespace(history=history, timing=None)

    def evaluate(self, model_inputs, eval_y, verbose=1, return_dict=True, sample_weight=None, batch_size=None):
        del verbose
        inputs = self._normalize_inputs(model_inputs)
        if batch_size is None:
            batch_size = min(128, len(inputs[0]))
        metrics = self._run_epoch(
            inputs,
            eval_y,
            batch_size=batch_size,
            sample_weight=sample_weight,
            training=False,
            desc="Torch Eval",
        )
        if return_dict:
            return metrics
        self.metrics_names = list(metrics.keys())
        return [metrics[name] for name in self.metrics_names]

    def predict_on_batch(self, model_inputs):
        inputs = self._normalize_inputs(model_inputs)
        tensor_inputs = self._to_tensor_inputs(inputs)
        self.module.eval()
        with torch.inference_mode():
            outputs = self.module(*tensor_inputs)
        return {
            key: value.detach().cpu().numpy()
            for key, value in outputs.items()
        }

    def predict(self, model_inputs):
        return self.predict_on_batch(model_inputs)

    def save_weights(self, path):
        torch.save({"state_dict": self.module.state_dict()}, path)

def save_training_report(save_dir, history, eval_results, prefix, eval_error=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(save_dir, exist_ok=True)
    artifact_name = training_report_artifact_name(prefix)
    history_dict = {k: [float(v) for v in values] for k, values in history.history.items()}
    eval_dict = {} if eval_results is None else {k: float(v) for k, v in eval_results.items()}
    timing_dict = None
    if hasattr(history, "timing") and history.timing is not None:
        timing_dict = to_jsonable(history.timing)

    with open(os.path.join(save_dir, f"{artifact_name}_history.json"), "w") as f:
        payload = {"history": history_dict, "test": eval_dict}
        if timing_dict is not None:
            payload["timing"] = timing_dict
        if eval_error is not None:
            payload["test_error"] = str(eval_error)
        json.dump(payload, f, indent=2)

    metric_roots = []
    for key in history_dict:
        if key.startswith("val_"):
            root = key[4:]
        else:
            root = key
        if root not in metric_roots:
            metric_roots.append(root)

    n_metrics = max(1, len(metric_roots))
    ncols = 2
    nrows = math.ceil(n_metrics / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(7 * ncols, 4 * nrows))
    axes = np.array(axes).reshape(-1)
    epochs = np.arange(1, len(next(iter(history_dict.values()))) + 1)

    for ax, metric_name in zip(axes, metric_roots):
        train_vals = history_dict.get(metric_name)
        val_vals = history_dict.get(f"val_{metric_name}")
        if train_vals is not None:
            ax.plot(epochs, train_vals, label="train", linewidth=2)
        if val_vals is not None:
            ax.plot(epochs, val_vals, label="val", linewidth=2)
        if metric_name in eval_dict:
            ax.axhline(eval_dict[metric_name], color="tab:red", linestyle="--", linewidth=1.5, label="test")
        ax.set_title(metric_name)
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.25)
        ax.legend()

    for ax in axes[n_metrics:]:
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, f"{artifact_name}_training_curves.pdf"), dpi=180)
    plt.close(fig)

def ml_training_split(inputs, labels, continuation_weights, occupancy_channel_only):
    # The occupancy cache stores local coordinates in the global-features slot.
    global_coords, _, last_piece, sequence = inputs
    model_inputs = [global_coords, last_piece, sequence] if occupancy_channel_only else inputs
    weights = {
        "piece_logits": continuation_weights,
        "piece_logits_metric_mask": np.ones_like(labels, dtype=np.float32),
    }
    return model_inputs, labels, weights

def train_ml_model(model, weights_prefix, model_dir, num_epochs, batch_size,
                    train_split, val_split, test_split, unfiltered_metric_weight_totals):
    train_xs, train_ys, train_weights = train_split
    test_xs, test_ys, test_weights = test_split
    batch_size = min(int(batch_size), 128)
    fit_start_time = time.time()
    history = model.fit(
        train_xs, train_ys, epochs=num_epochs, batch_size=batch_size,
        validation_data=val_split, sample_weight=train_weights,
    )
    history.timing = {"total_seconds": time.time() - fit_start_time, "epoch_seconds": []}
    model.save_weights(f'{weights_prefix}_TEST')
    save_training_report(model_dir, history, None, prefix=weights_prefix)
    try:
        eval_results = model.evaluate(
            test_xs, test_ys, sample_weight=test_weights, batch_size=min(batch_size, 32),
        )
    except Exception as exc:
        save_training_report(model_dir, history, None, prefix=weights_prefix, eval_error=exc)
        raise
    if unfiltered_metric_weight_totals is not None:
        eval_results = add_estimated_unfiltered_test_metrics(
            eval_results,
            unfiltered_metric_weight_totals,
        )
        class_weights = unfiltered_metric_weight_totals["class_weighted"]
        excluded_class_weight_fraction = (
            class_weights["excluded"]
            / (class_weights["retained"] + class_weights["excluded"])
        )
        print(
            "Estimated unfiltered test metrics, assuming every excluded "
            "deterministic example is correct "
            f"({excluded_class_weight_fraction:.2%} of class weight excluded):"
        )
        print(f"  class-weighted accuracy: {eval_results[ESTIMATED_UNFILTERED_CLASS_WEIGHTED_ACCURACY_METRIC]:.6f}")
        print(f"  continuation-weighted class-weighted accuracy: {eval_results[ESTIMATED_UNFILTERED_CONTINUATION_CLASS_WEIGHTED_ACCURACY_METRIC]:.6f}")
    save_training_report(model_dir, history, eval_results, prefix=weights_prefix)
    return eval_results
