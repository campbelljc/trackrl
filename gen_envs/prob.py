# trackrl

import hashlib
import json
import math
import os
import time

import dill
import numpy as np
from scipy.special import expit, softmax
from tqdm import tqdm

from openrct2 import *
from track.grid_track_cache import *
from gen_envs.base import BaseCoasterEnv
from gen_envs.utils import _TqdmWriter, _metric_ratio, speed_input_window
from paths import PREDICTION_DUMP_DIR, TRACKS_TRAINING_DIR
from collisions import append_block_piece_spatial_point, form_grids
from target_features import compute_normalized_target_feature_vector
from track.track_encoding import TRAIN_VAL_TEST_SPLIT_SEED, _build_grid_training_example_metadata, _build_segment_compatibility_indices, balanced_class_weights_from_training_labels, split_tracks_for_fit

MARKOV_MIN_BACKOFF_SUPPORT = 50

class ProbabilityCoasterEnv(BaseCoasterEnv):
    def __init__(self, config, window_size, constraint_dict):
        config['prefer_no_chain_lift'] = False
        super().__init__(config)
        self.window_size = window_size
        self.constraint_dict = constraint_dict
        self.target_feature_ranges = config.get("target_feature_ranges")

    def reset(self, seed=None, options=None):
        self.prev_probs = {}
        self.prev_end_probs = {}
        self.end_prob = 0.0
        return super().reset(seed=seed, options=options)

    def _get_obs(self):
        return {}

    def _get_info(self):
        return {}

    def _target_inputs(self, col_data):
        return compute_normalized_target_feature_vector(
            col_data, size=self.size, max_track_coords=self.max_track_coords,
            start_point=getattr(self, "start_point", None), feature_ranges=self.target_feature_ranges).reshape((1, -1))

    def _last_piece_inputs(self, col_data):
        if self.piece_based:
            piece = self.block_pieces[-1]
        else:
            piece = self.track_elements_inv[-1]
        return featurize_last_track_piece(piece, col_data.v.direction).reshape((1, -1))

    def _last_col_data(self):
        return self.col_datas[-1]

    def update_probs(self):
        window_state, window_state_tuple = self.get_window_state()
        self.probs = self.get_probs(window_state, col_data=self._last_col_data())

    def _fix_action_mask(self):
        super()._fix_action_mask()

        window_state, window_state_tuple = self.get_window_state()
        if window_state_tuple in self.prev_probs:
            self.probs = self.prev_probs[window_state_tuple]
            self.end_prob = self.prev_end_probs.get(window_state_tuple, 0.0)
        else:
            self.probs = self.get_probs(window_state, col_data=self._last_col_data())
            self.prev_probs[window_state_tuple] = self.probs
            self.prev_end_probs[window_state_tuple] = self.end_prob

        state = self._state_key()
        self.valid_actions = np.where(self.probs == 0, 0, self.valid_actions)
        self.prev_valid_actions[state] = self.valid_actions.copy()

class MarkovCoasterEnv(ProbabilityCoasterEnv):
    def __init__(self, config, tracks, window_size, constraint_dict, chains=None):
        super().__init__(config, window_size, constraint_dict)
        self.learned_end = config.get("learned_end", False)
        if chains is None:
            chains = self.load_or_build_chains(tracks, self.window_size, self.piece_based, self.elmt_mapping)
        self.chains = chains
    
    def get_window_state(self):
        if self.piece_based:
            pieces = [BLOCK_PIECE_TO_INDEX[piece] for piece in self.block_pieces]
            pieces[:6] = ['___BEGIN__'] * 6
        else:
            pieces = self.track_elements
        window_state = pieces[-self.window_size:]
        window_state_tuple = tuple(window_state)
        
        return window_state, window_state_tuple

    def _get_structural_piece_probs(self):
        if not self.piece_based:
            return None

        partial_sequence = tuple(self.get_current_partial_block_sequence())
        if partial_sequence:
            candidate_pieces = NEXT_PIECES_FOR_SEQUENCE[partial_sequence]
            candidate_units = set(SEGMENTS_BY_STARTING_PIECES.get(partial_sequence, ()))
        else:
            candidate_pieces = BLOCK_PIECE_CONSTRAINTS[self.block_pieces[-1]]
            candidate_units = {
                int(segment_number)
                for candidate_piece in candidate_pieces
                for segment_number, _segment_name in candidate_piece.associated_segments
            }

        candidate_piece_tuples = {candidate_piece.to_tuple() for candidate_piece in candidate_pieces}
        if len(candidate_piece_tuples) != 1 and len(candidate_units) != 1:
            return None

        probs = np.zeros(self.num_actions)
        for candidate_piece_tuple in candidate_piece_tuples:
            probs[BLOCK_PIECE_TO_INDEX[candidate_piece_tuple]] = 1.0
        if self.explicit_backtrack_action:
            probs[self.backtrack_action_index] = 1.0
        assert np.sum(probs) > 0
        return probs
    
    def get_probs(self, state=None, speeds=None, col_data=None):
        #print("\nGetting probs for state", state)
        self.end_prob = 0.0
        structural_probs = self._get_structural_piece_probs()
        if structural_probs is not None:
            return structural_probs

        if state is None:
            if self.piece_based:
                state = self.block_pieces[-self.window_size]
            else:
                state = self.track_elements[-self.window_size:]
        state = state[:]
        
        if len(state) < self.window_size:
            state = ['___BEGIN__'] * (self.window_size - len(state)) + state 
        
        if not self.piece_based:
            for i, x in enumerate(state):
                if x in [0, self.elmt_mapping[(2, 0)], self.elmt_mapping[(3, 0)]]:
                    state[i] = '___BEGIN__'
                
        for i in range(self.window_size, 0, -1):
            #print(i, len(state))
            if i != len(state):
                # cut one off
                assert len(state) == i+1
                state = state[1:]

            state = tuple(state)
            try: # try to get the occurrences of the current state
                counts = dict(self.chains[i][state])
            except KeyError:
                #print("state not present for", i, state)
                continue
            sum_cts = sum(counts.values())
            #print(f"Num. {i}-grams: {sum_cts} for state {state}")
            if sum_cts < MARKOV_MIN_BACKOFF_SUPPORT and i != 1:
                #print("less than 50 for state", i, state)
                continue
            #print(f"N-gram n={i}")
            #self.hits[sum_cts] += 1
            #self.n_hits[i] += 1

            probs = np.zeros(self.num_actions) #len(self.elmt_mapping_inv)+1)
            end_ct = counts.pop('___END__', 0)
            if self.learned_end:
                self.end_prob = end_ct / sum_cts
            action_total = sum_cts - end_ct
            if action_total <= 0:
                if self.learned_end and end_ct > 0:
                    return probs
                self.end_prob = 0.0
                continue
            for c, ct in counts.items():
                try:
                    probs[c] = ct / action_total
                except:
                    print(c, ct)
                    assert False
            
            assert np.sum(probs) > 0
            return probs

        # reached order 1
        return np.ones(self.num_actions)

    @staticmethod
    def _dataset_signature(corpus):
        digest = hashlib.sha256()
        digest.update(f"tracks={len(corpus)}\n".encode("utf-8"))
        for sequence in tqdm(corpus, desc="Signing Markov corpus"):
            digest.update(len(sequence).to_bytes(8, "little", signed=False))
            for token in sequence:
                digest.update(int(token).to_bytes(8, "little", signed=True))
        return digest.hexdigest()[:16]

    @staticmethod
    def _cache_paths(piece_based, window_size, dataset_signature):
        stem = (f"hierarchical_markov_pieces{piece_based}_window{window_size}_seed{TRAIN_VAL_TEST_SPLIT_SEED}"
                f"_train70_valunused_deterministicfiltered_{dataset_signature}")
        return os.path.join(TRACKS_TRAINING_DIR, stem + ".dl"), os.path.join(TRACKS_TRAINING_DIR, stem + "_stats.json")

    @staticmethod
    def _corpus_from_tracks(tracks, piece_based, elmt_mapping):
        corpus = []
        for track in tqdm(tracks, desc="Preparing Markov corpus"):
            if hasattr(track, "elements"):
                if piece_based:
                    assert hasattr(track, "block_pieces"), "piece-based Markov tracks require block_pieces"
                    sequence = [int(token) for token in track.block_pieces]
                else:
                    sequence = [elmt_mapping[piece] for piece in track.elements]
            else:
                assert hasattr(track, "encoded_elements"), "Markov tracks must provide elements or encoded_elements"
                sequence = [int(token) for token in track.encoded_elements]
            if sequence:
                corpus.append(sequence)
        if not corpus:
            raise ValueError("No non-empty sequences were produced for Markov fitting")
        return corpus

    @staticmethod
    def _sequence_length_stats(lengths):
        if not lengths:
            return {
                "min": 0,
                "max": 0,
                "mean": 0.0,
                "median": 0.0,
            }
        sorted_lengths = sorted(lengths)
        mid = len(sorted_lengths) // 2
        if len(sorted_lengths) % 2:
            median = float(sorted_lengths[mid])
        else:
            median = float((sorted_lengths[mid - 1] + sorted_lengths[mid]) / 2)
        return {
            "min": int(sorted_lengths[0]),
            "max": int(sorted_lengths[-1]),
            "mean": float(sum(sorted_lengths) / len(sorted_lengths)),
            "median": median,
        }

    @classmethod
    def _corpus_stats(cls, corpus):
        lengths = [len(sequence) for sequence in corpus]
        vocab = set()
        for sequence in tqdm(corpus, desc="Summarizing Markov corpus"):
            vocab.update(sequence)
        return {
            "num_train_tracks": int(len(corpus)),
            "total_tokens": int(sum(lengths)),
            "vocab_size": int(len(vocab)),
            "lengths": cls._sequence_length_stats(lengths),
        }

    @staticmethod
    def _chain_stats(chains):
        per_order = {}
        for order in tqdm(sorted(chains), desc="Summarizing Markov chains"):
            model = chains[order]
            transitions = 0
            observations = 0
            for next_counts in model.values():
                transitions += len(next_counts)
                observations += sum(next_counts.values())
            per_order[str(order)] = {
                "contexts": int(len(model)),
                "transitions": int(transitions),
                "observations": int(observations),
            }

        orders = sorted(chains)
        return {
            "num_chain_orders": int(len(orders)),
            "min_order": int(orders[0]) if orders else None,
            "max_order": int(orders[-1]) if orders else None,
            "orders": [int(order) for order in orders],
            "per_order": per_order,
        }

    @staticmethod
    def _split_corpus_for_fit(corpus):
        if len(corpus) < 3:
            raise ValueError("At least three non-empty tracks are required for Markov fitting")
        train_corpus, validation_corpus, test_corpus = split_tracks_for_fit(corpus)
        split_stats = {
            "strategy": "seeded_small_corpus_nonempty_splits" if len(corpus) < 7 else "track_io_seeded_70_15_15",
            "seed": int(TRAIN_VAL_TEST_SPLIT_SEED),
            "train_fraction": 0.7,
            "validation_fraction": 0.15,
            "test_fraction": 0.15,
            "num_split_train_tracks": int(len(train_corpus)),
            "num_split_validation_tracks": int(len(validation_corpus)),
            "num_split_test_tracks": int(len(test_corpus)),
            "fit_source": "train_only",
            "validation_usage": "unused",
            "evaluation_source": "test",
        }
        return train_corpus, validation_corpus, test_corpus, split_stats

    @staticmethod
    def _training_examples_for_corpus(corpus, piece_based, elmt_mapping):
        segment_continuations = None
        if not piece_based:
            segment_continuations = _build_segment_compatibility_indices(elmt_mapping)

        examples = []
        for sequence in tqdm(corpus, desc="Finding deterministic Markov targets"):
            mask, continuation_weights = _build_grid_training_example_metadata(
                sequence, max(0, len(sequence) - 1), piece_based, True, segment_continuations)
            examples.append({
                "sequence": sequence,
                "training_example_mask": mask,
                "continuation_weights": continuation_weights,
            })
        return examples

    @staticmethod
    def _example_filter_stats(examples):
        candidates = sum(max(0, len(item["sequence"]) - 1) for item in examples)
        retained = sum(int(np.asarray(item["training_example_mask"])[1:].sum()) for item in examples)
        excluded = candidates - retained
        return {
            "num_candidate_examples": int(candidates),
            "num_retained_examples": int(retained),
            "num_excluded_deterministic_examples": int(excluded),
            "excluded_percentage": float(100.0 * excluded / candidates) if candidates else 0.0,
        }

    @classmethod
    def _build_filtered_chain(cls, examples, order, piece_based, elmt_mapping):
        model = {}
        end = "___END__"
        for item in examples:
            sequence = item["sequence"]
            training_example_mask = item["training_example_mask"]
            for position in range(1, len(sequence)):
                if not bool(training_example_mask[position]):
                    continue
                state = tuple(cls._normalized_eval_state(sequence[:position], order, piece_based, elmt_mapping))
                follow = int(sequence[position])
                if state not in model:
                    model[state] = {}
                if follow not in model[state]:
                    model[state][follow] = 0
                model[state][follow] += 1
            state = tuple(cls._normalized_eval_state(sequence, order, piece_based, elmt_mapping))
            if state not in model:
                model[state] = {}
            if end not in model[state]:
                model[state][end] = 0
            model[state][end] += 1
        return model

    @classmethod
    def _build_filtered_chains(cls, train_examples, window_size, piece_based, elmt_mapping):
        chains = {}
        for order in tqdm(range(1, window_size + 1), desc="Building filtered training-only Markov chains"):
            chains[order] = cls._build_filtered_chain(train_examples, order, piece_based, elmt_mapping)
        return chains

    @staticmethod
    def _normalized_eval_state(context, window_size, piece_based, elmt_mapping):
        context = list(context)
        if piece_based:
            context[:6] = ['___BEGIN__'] * min(6, len(context))

        state = context[-window_size:]
        if len(state) < window_size:
            state = ['___BEGIN__'] * (window_size - len(state)) + state

        if not piece_based:
            station_tokens = {0, elmt_mapping[(2, 0)], elmt_mapping[(3, 0)]}
            state = ['___BEGIN__' if x in station_tokens else x for x in state]

        return state

    @staticmethod
    def _lookup_eval_probs(chains, state, window_size):
        working_state = list(state)
        full_context_present = window_size in chains and tuple(working_state) in chains[window_size]
        skipped_low_support = False

        for order in range(window_size, 0, -1):
            if order != len(working_state):
                assert len(working_state) == order + 1
                working_state = working_state[1:]

            chain = chains.get(order)
            if chain is None:
                continue
            state_tuple = tuple(working_state)
            if state_tuple not in chain:
                continue

            counts = dict(chain[state_tuple])
            support = sum(counts.values())
            if support < MARKOV_MIN_BACKOFF_SUPPORT and order != 1:
                skipped_low_support = True
                continue

            end_count = counts.pop('___END__', 0)
            action_total = support - end_count
            if action_total <= 0:
                continue

            probs = {token: count / action_total for token, count in counts.items()}
            return probs, order, support, skipped_low_support, full_context_present

        return {}, None, 0, skipped_low_support, full_context_present

    @classmethod
    def _evaluate_fit(cls, chains, train_examples, validation_examples, test_examples, window_size, piece_based, elmt_mapping, split_stats, evaluation_split="test"):
        evaluation_examples = {"train": train_examples, "test": test_examples}[evaluation_split]
        split_stats = {**split_stats, "evaluation_source": evaluation_split}
        if not train_examples or not evaluation_examples:
            return {
                "split": split_stats,
                "filtering": {
                    "train": cls._example_filter_stats(train_examples),
                    "validation": cls._example_filter_stats(validation_examples),
                    "test": cls._example_filter_stats(test_examples),
                },
                "metrics": None,
            }

        train_labels = []
        train_continuation_weights = []
        for item in train_examples:
            sequence = item["sequence"]
            mask = item["training_example_mask"]
            weights = item["continuation_weights"]
            for position in range(1, len(sequence)):
                if bool(mask[position]):
                    train_labels.append(int(sequence[position]) - 1)
                    train_continuation_weights.append(float(weights[position]))
        if not train_labels:
            raise ValueError("No retained Markov training examples were produced")
        num_classes = len(BLOCK_PIECES) if piece_based else max(int(index) for index in elmt_mapping.values())
        class_weights = balanced_class_weights_from_training_labels(train_labels, num_classes)
        continuation_weight_mean = float(np.mean(train_continuation_weights))
        assert continuation_weight_mean > 0.0, continuation_weight_mean

        total = 0
        top1 = 0
        top3 = 0
        top5 = 0
        nll_sum = 0.0
        class_weight_total = 0.0
        class_weight_correct = 0.0
        continuation_weight_total = 0.0
        continuation_weight_correct = 0.0
        continuation_class_weight_total = 0.0
        continuation_class_weight_correct = 0.0
        piece_loss_numerator = 0.0
        piece_loss_denominator = 0.0
        excluded_class_weight_total = 0.0
        excluded_continuation_class_weight_total = 0.0
        zero_probability = 0
        unseen_full_context = 0
        low_support_backoff = 0
        no_context = 0
        selected_order_sum = 0
        selected_order_count = 0
        backoff_order_histogram = {str(order): 0 for order in range(1, window_size + 1)}
        epsilon = 1e-12

        for item in tqdm(evaluation_examples, desc=f"Evaluating filtered Markov {evaluation_split} split"):
            sequence = item["sequence"]
            mask = item["training_example_mask"]
            continuation_weights = item["continuation_weights"]
            for position in range(1, len(sequence)):
                true_token = int(sequence[position])
                target_class = true_token - 1
                assert 0 <= target_class < len(class_weights), (target_class, len(class_weights))
                class_weight = float(class_weights[target_class])
                continuation_weight = float(continuation_weights[position]) / continuation_weight_mean
                if not bool(mask[position]):
                    excluded_class_weight_total += class_weight
                    excluded_continuation_class_weight_total += class_weight * continuation_weight
                    continue

                context = sequence[:position]
                state = cls._normalized_eval_state(context, window_size, piece_based, elmt_mapping)
                probs, selected_order, _support, skipped_low_support, full_context_present = cls._lookup_eval_probs(
                    chains, state, window_size)

                total += 1
                if not full_context_present:
                    unseen_full_context += 1
                if skipped_low_support:
                    low_support_backoff += 1
                if selected_order is None:
                    no_context += 1
                else:
                    selected_order_sum += selected_order
                    selected_order_count += 1
                    backoff_order_histogram[str(selected_order)] += 1

                ranked_tokens = [
                    token for token, _prob in sorted(probs.items(), key=lambda pair: (-pair[1], int(pair[0])))
                ]
                correct = bool(ranked_tokens and ranked_tokens[0] == true_token)
                top1 += int(correct)
                top3 += int(true_token in ranked_tokens[:3])
                top5 += int(true_token in ranked_tokens[:5])

                prob = probs.get(true_token, 0.0)
                if prob <= 0.0:
                    zero_probability += 1
                    prob = epsilon
                example_nll = -math.log(prob)
                nll_sum += example_nll
                class_weight_total += class_weight
                class_weight_correct += class_weight * int(correct)
                continuation_weight_total += continuation_weight
                continuation_weight_correct += continuation_weight * int(correct)
                continuation_class_weight = class_weight * continuation_weight
                continuation_class_weight_total += continuation_class_weight
                continuation_class_weight_correct += continuation_class_weight * int(correct)
                piece_loss_numerator += continuation_weight * example_nll
                piece_loss_denominator += continuation_weight

        if total == 0:
            metrics = None
        else:
            mean_nll = nll_sum / total
            estimated_unfiltered_class_weighted = _metric_ratio(
                class_weight_correct + excluded_class_weight_total,
                class_weight_total + excluded_class_weight_total)
            estimated_unfiltered_continuation_class_weighted = _metric_ratio(
                continuation_class_weight_correct + excluded_continuation_class_weight_total,
                continuation_class_weight_total + excluded_continuation_class_weight_total)
            metrics = {
                "num_predictions": int(total),
                "piece_logits_sparse_categorical_accuracy": float(top1 / total),
                "piece_logits_top1_acc": float(top1 / total),
                "piece_logits_top3_acc": float(top3 / total),
                "piece_logits_top5_acc": float(top5 / total),
                "top1_acc": float(top1 / total),
                "top3_acc": float(top3 / total),
                "top5_acc": float(top5 / total),
                "piece_logits_class_weighted_sparse_categorical_accuracy": _metric_ratio(
                    class_weight_correct, class_weight_total),
                "piece_logits_continuation_weighted_sparse_categorical_accuracy": _metric_ratio(
                    continuation_weight_correct, continuation_weight_total),
                "piece_logits_continuation_class_weighted_sparse_categorical_accuracy": _metric_ratio(
                    continuation_class_weight_correct, continuation_class_weight_total),
                "piece_logits_estimated_unfiltered_class_weighted_sparse_categorical_accuracy":
                    estimated_unfiltered_class_weighted,
                "piece_logits_estimated_unfiltered_continuation_class_weighted_sparse_categorical_accuracy":
                    estimated_unfiltered_continuation_class_weighted,
                "piece_logits_loss": _metric_ratio(piece_loss_numerator, piece_loss_denominator),
                "nll": float(mean_nll),
                "perplexity": None if mean_nll > 700 else float(math.exp(mean_nll)),
                "unseen_context_rate": float(unseen_full_context / total),
                "avg_backoff_order": float(selected_order_sum / selected_order_count) if selected_order_count else None,
                "backoff_order_histogram": backoff_order_histogram,
                "low_support_backoff_rate": float(low_support_backoff / total),
                "zero_probability_rate": float(zero_probability / total),
                "no_context_rate": float(no_context / total),
                "zero_probability_epsilon": epsilon,
            }
            metrics["loss"] = metrics["piece_logits_loss"]

        return {
            "split": split_stats,
            "filtering": {
                "train": cls._example_filter_stats(train_examples),
                "validation": cls._example_filter_stats(validation_examples),
                "test": cls._example_filter_stats(test_examples),
            },
            "continuation_weights": {
                "formula": "1 + log2(number_of_compatible_continuations)",
                "training_mean_before_normalization": continuation_weight_mean,
                "fit_counts": "raw_retained_observation_counts",
            },
            "class_weights": {
                "source": "retained_training_labels_only",
                "num_classes": int(len(class_weights)),
                "num_observed_classes": int(np.count_nonzero(class_weights)),
            },
            "metrics": metrics,
        }

    @classmethod
    def _write_training_stats(cls, stats_path, chains_path, chains, corpus, window_size, piece_based, dataset_signature, fit_stats, chain_build_time_sec=None, chain_load_time_sec=None):
        t0 = time.time()
        stats = {
            "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "piece_based": bool(piece_based),
            "window_size": int(window_size),
            "dataset_signature": dataset_signature,
            "deterministic_targets_excluded": True,
            "minimum_higher_order_support": MARKOV_MIN_BACKOFF_SUPPORT,
            "chain_cache_path": chains_path,
            "chain_cache_size_mb": float(os.path.getsize(chains_path) / (1024 ** 2)) if os.path.exists(chains_path) else None,
            "chain_build_time_sec": float(chain_build_time_sec) if chain_build_time_sec is not None else None,
            "chain_load_time_sec": float(chain_load_time_sec) if chain_load_time_sec is not None else None,
            "corpus": cls._corpus_stats(corpus),
            "chains": cls._chain_stats(chains),
            "fit": fit_stats,
        }
        stats["stats_elapsed_sec"] = float(time.time() - t0)

        os.makedirs(os.path.dirname(stats_path), exist_ok=True)
        with open(stats_path, "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2, sort_keys=True, allow_nan=False)
        print(f"Saved Markov training stats to {stats_path}")
        cls._print_training_stats(stats)

    @staticmethod
    def _print_training_stats(stats):
        fit = stats["fit"]
        split = fit["split"]
        print(f"Markov split: train={split['num_split_train_tracks']} tracks (fit), "
              f"validation={split['num_split_validation_tracks']} tracks (unused), "
              f"test={split['num_split_test_tracks']} tracks (evaluation)")
        for split_name in ("train", "validation", "test"):
            filtering = fit["filtering"][split_name]
            print(f"{split_name.capitalize()} deterministic exclusions: "
                  f"{filtering['num_excluded_deterministic_examples']}/{filtering['num_candidate_examples']} "
                  f"({filtering['excluded_percentage']:.2f}%)")
        metrics = fit["metrics"]
        if metrics is None:
            print("No Markov test metrics were produced")
            return
        print("Markov test metrics:")
        metric_labels = (
            ("piece_logits_top1_acc", "top-1 accuracy"),
            ("piece_logits_top3_acc", "top-3 accuracy"),
            ("piece_logits_top5_acc", "top-5 accuracy"),
            ("piece_logits_continuation_weighted_sparse_categorical_accuracy", "continuation-weighted accuracy"),
            ("piece_logits_class_weighted_sparse_categorical_accuracy", "class-weighted accuracy"),
            ("piece_logits_continuation_class_weighted_sparse_categorical_accuracy", "continuation class-weighted accuracy"),
            ("piece_logits_estimated_unfiltered_class_weighted_sparse_categorical_accuracy",
             "estimated unfiltered class-weighted accuracy"),
            ("piece_logits_estimated_unfiltered_continuation_class_weighted_sparse_categorical_accuracy",
             "estimated unfiltered continuation class-weighted accuracy"),
        )
        for metric_name, label in metric_labels:
            value = metrics[metric_name]
            if value is None:
                print(f"  {label}: n/a")
            else:
                print(f"  {label}: {100.0 * value:.4f}%")
        print(f"  piece loss: {metrics['piece_logits_loss']:.6f}")
        print(f"  NLL: {metrics['nll']:.6f}")

    @classmethod
    def load_chains_cache(cls, chains_path, window_size, piece_based):
        chains_path = os.path.abspath(os.path.expanduser(str(chains_path)))
        if not os.path.isfile(chains_path):
            raise FileNotFoundError(f"Hierarchical Markov chain cache does not exist: {chains_path}")

        window_size = int(window_size)
        assert window_size >= 1, window_size
        size_bytes = os.path.getsize(chains_path)
        print(f"Loading fitted Markov chains directly from {chains_path}")
        print(f"Chain cache size: {size_bytes / (1024 ** 2):.1f} MiB")
        load_started = time.time()
        with open(chains_path, "rb") as cache_file:
            payload = dill.load(cache_file)

        if not isinstance(payload, dict):
            raise ValueError(f"Invalid Hierarchical Markov cache payload: {chains_path}")
        expected_values = {
            "piece_based": bool(piece_based),
            "window_size": window_size,
        }
        for name, expected_value in expected_values.items():
            if payload.get(name) != expected_value:
                raise ValueError(f"Incompatible Hierarchical Markov cache {name}: "
                                 f"expected {expected_value!r}, got {payload.get(name)!r}")
        if "chains" not in payload:
            raise ValueError(f"Hierarchical Markov cache has no chains: {chains_path}")
        chains = payload["chains"]
        missing_orders = [order for order in range(1, window_size + 1) if order not in chains]
        if missing_orders:
            raise ValueError(f"Hierarchical Markov cache is missing chain orders: {missing_orders}")

        print(f"Loaded fitted Markov chains in {time.time() - load_started:.1f}s; "
              f"dataset_signature={payload.get('dataset_signature', '<unknown>')}")
        stats_path = os.path.splitext(chains_path)[0] + "_stats.json"
        if os.path.isfile(stats_path):
            with open(stats_path, "r", encoding="utf-8") as stats_file:
                cls._print_training_stats(json.load(stats_file))
            print(f"Markov statistics file: {stats_path}")
        return chains

    @classmethod
    def load_or_build_chains(cls, tracks, window_size, piece_based, elmt_mapping, force_rebuild=False):
        if window_size is None:
            raise ValueError("window_size is required for fair Markov fitting")
        window_size = int(window_size)
        assert window_size >= 1, window_size

        corpus = cls._corpus_from_tracks(tracks, piece_based, elmt_mapping)
        dataset_signature = cls._dataset_signature(corpus)
        chains_path, stats_path = cls._cache_paths(piece_based, window_size, dataset_signature)
        chains = None
        chain_load_time_sec = None
        if os.path.exists(chains_path) and not force_rebuild:
            size_bytes = os.path.getsize(chains_path)
            print(f"Loading chains from {chains_path}")
            print(f"Chain cache size: {size_bytes / (1024 ** 2):.1f} MiB")
            t0 = time.time()
            with open(chains_path, "rb") as cache_file:
                payload = dill.load(cache_file)
            chain_load_time_sec = time.time() - t0
            cache_ok = (
                isinstance(payload, dict)
                and payload.get("dataset_signature") == dataset_signature
                and payload.get("piece_based") == bool(piece_based)
                and payload.get("window_size") == window_size
                and "chains" in payload
            )
            if cache_ok:
                candidate_chains = payload["chains"]
                cache_ok = all(order in candidate_chains for order in range(1, window_size + 1))
                if cache_ok:
                    chains = candidate_chains
            print(f"Loaded chain cache in {chain_load_time_sec:.1f}s; cache_ok={cache_ok}")
            if not cache_ok:
                print("Cached chains are incompatible; rebuilding")

        if chains is not None and os.path.exists(stats_path):
            with open(stats_path, "r", encoding="utf-8") as stats_file:
                stats = json.load(stats_file)
            cls._print_training_stats(stats)
            print(f"Markov statistics file: {stats_path}")
            return chains

        train_corpus, validation_corpus, test_corpus, split_stats = cls._split_corpus_for_fit(corpus)
        train_examples = cls._training_examples_for_corpus(train_corpus, piece_based, elmt_mapping)
        validation_examples = cls._training_examples_for_corpus(validation_corpus, piece_based, elmt_mapping)
        test_examples = cls._training_examples_for_corpus(test_corpus, piece_based, elmt_mapping)

        chain_build_time_sec = None
        if chains is None:
            t0 = time.time()
            chains = cls._build_filtered_chains(train_examples, window_size, piece_based, elmt_mapping)
            chain_build_time_sec = time.time() - t0
            payload = {
                "dataset_signature": dataset_signature,
                "piece_based": bool(piece_based),
                "window_size": window_size,
                "split_seed": int(TRAIN_VAL_TEST_SPLIT_SEED),
                "fit_source": "train_70_percent_only",
                "validation_usage": "unused",
                "deterministic_targets_excluded": True,
                "chains": chains,
            }
            os.makedirs(os.path.dirname(chains_path), exist_ok=True)
            with open(chains_path, "wb") as cache_file:
                writer = _TqdmWriter(cache_file, "Saving filtered Markov chain cache")
                try:
                    dill.dump(payload, writer)
                finally:
                    writer.close()

        fit_stats = cls._evaluate_fit(chains, train_examples, validation_examples, test_examples, window_size,
                                      piece_based, elmt_mapping, split_stats)
        cls._write_training_stats(stats_path, chains_path, chains, corpus, window_size, piece_based, dataset_signature,
                                  fit_stats, chain_build_time_sec=chain_build_time_sec,
                                  chain_load_time_sec=chain_load_time_sec)
        return chains

class RandomCoasterEnv(ProbabilityCoasterEnv):
    def get_probs(self, state=None, speeds=None, col_data=None):
        # Keep every action eligible when the sparse Dirichlet draw underflows.
        probs = np.random.dirichlet(np.full(self.num_actions, 0.001))
        return np.maximum(probs, np.finfo(probs.dtype).tiny)

class CNNTransformerCoasterEnv(ProbabilityCoasterEnv):
    def __init__(self, config, window_size, constraint_dict, model, grid_bound, speed=False):
        config['prefer_no_chain_lift'] = False
        self.block_piece_spatial_history = []
        super().__init__(config, window_size, constraint_dict)
        self.model = model
        self.grid_bound = grid_bound
        self.speed = speed
        self.learned_end = config.get("learned_end", False)
        self.extra_grid_channel = config.get("extra_grid_channel", None)
        assert self.extra_grid_channel in {None, "piece_identity", "track_order", "piece_identity_track_order"}, self.extra_grid_channel

    def reset(self, seed=None, options=None):
        self.work_mats = None
        self.block_piece_spatial_history = []
        result = super().reset(seed=seed, options=options)
        if self.piece_based and not self.block_piece_spatial_history:
            self.block_piece_spatial_history.append(self.col_datas[-1])
        return result

    def update_physics(self, seg_num=None, seg_flags=None, block_piece=None, from_scratch=False):
        result = super().update_physics(seg_num, seg_flags, block_piece, from_scratch=from_scratch)
        if not self.piece_based or from_scratch or block_piece is None:
            return result

        if block_piece.ending_piece:
            spatial_col_data = self.col_datas[-1]
        else:
            points, _ = result
            assert len(points) == 1, len(points)
            if self.block_piece_spatial_history:
                previous_spatial_col_data = self.block_piece_spatial_history[-1]
            else:
                previous_spatial_col_data = self.col_datas[-1]
            spatial_col_data = append_block_piece_spatial_point(previous_spatial_col_data, points[0])
        self.block_piece_spatial_history.append(spatial_col_data)
        return result

    def remove_block_piece(self):
        removed_piece = super().remove_block_piece()
        assert self.block_piece_spatial_history
        self.block_piece_spatial_history.pop()
        self.work_mats = None
        return removed_piece

    def _last_col_data(self):
        if self.piece_based and self.block_piece_spatial_history:
            return self.block_piece_spatial_history[-1]
        return self.col_datas[-1]

    def remove_track_element(self):
        self.work_mats = None
        return super().remove_track_element()

    def get_window_state(self):
        if self.piece_based:
            pieces = [BLOCK_PIECE_TO_INDEX[piece] for piece in self.block_pieces]
        else:
            pieces = self.track_elements
        return pieces[-self.window_size:], tuple(pieces[-self.window_size:])

    def _predict_model_outputs(self, inputs):
        expected_inputs = len(self.model.inputs)
        if len(inputs) != expected_inputs:
            raise ValueError(f"Expected {expected_inputs} model inputs, got {len(inputs)}")
        model_inputs = inputs if len(inputs) > 1 else inputs[0]
        try:
            return self.model.predict_on_batch(model_inputs)
        except Exception as exc:
            dump_path = os.path.join(PREDICTION_DUMP_DIR,
                                     f"tracknn_hybrid_predict_fail_pid{os.getpid()}_{int(time.time() * 1000)}.npz")
            np.savez(dump_path, **{f"input_{index}": arr for index, arr in enumerate(inputs)})
            raise RuntimeError(f"Hybrid predict_on_batch failed; dumped failing inputs to {dump_path}") from exc

    def get_probs(self, state=None, speeds=None, col_data=None):
        self.end_prob = 0.0
        if col_data is None:
            col_data = self._last_col_data()
        if state is None:
            state, _ = self.get_window_state()

        state = list(state)
        if len(state) < self.window_size:
            state = [0] * (self.window_size - len(state)) + state

        state_arr = np.asarray(state, dtype=np.int32).reshape((1, self.window_size))

        arrs, self.work_mats = form_grids(col_data, self.grid_bound, self.work_mats,
                                          extra_grid_channel=self.extra_grid_channel)
        if hasattr(self.model, "input_names") and self.model.input_names:
            input_names = self.model.input_names
        else:
            input_names = [tensor.name.split(":")[0] for tensor in self.model.inputs]
        if not input_names:
            raise ValueError("Hybrid model declares no inputs")

        grid = arrs["grid_obs"]
        values_by_name = {
            "grids": grid[None, ...],
            "last_piece_inputs": self._last_piece_inputs(col_data),
            "track_pieces": state_arr,
        }
        if "speed_inputs" in input_names:
            values_by_name["speed_inputs"] = speed_input_window(self, self.window_size, speeds)
        if "local_coords" in input_names or ("global_coords" in input_names and "global_features" not in input_names):
            module = self.model.module
            local_crop_size = module.local_crop_size if "local_coords" in input_names else (1, 1, 1)
            coords, local_coords = sparse_occupancy_coords_from_grid(grid, module.grid_bound, local_crop_size)
            values_by_name["global_coords"] = [coords]
            values_by_name["local_coords"] = [local_coords]
        if "global_features" in input_names:
            coords, features = sparse_feature_coords_from_grid(grid)
            values_by_name["global_coords"] = [coords]
            values_by_name["global_features"] = [features]
        if "target_inputs" in input_names:
            values_by_name["target_inputs"] = self._target_inputs(col_data)

        unknown_names = set(input_names).difference(values_by_name)
        if unknown_names:
            raise ValueError(f"Unknown hybrid model inputs: {', '.join(sorted(unknown_names))}")
        model_outputs = self._predict_model_outputs([values_by_name[name] for name in input_names])

        stop_logit = None
        if isinstance(model_outputs, dict):
            piece_logits = model_outputs["piece_logits"]
            stop_logit = model_outputs.get("stop_logit")
        elif isinstance(model_outputs, (list, tuple)):
            piece_logits = model_outputs[0]
            if len(model_outputs) > 1:
                stop_logit = model_outputs[1]
        else:
            piece_logits = model_outputs

        piece_probs = softmax(np.asarray(piece_logits, dtype=np.float64), axis=-1).reshape(-1)
        next_state = np.zeros(self.num_actions, dtype=piece_probs.dtype)
        next_state[1:len(piece_probs) + 1] = piece_probs
        if self.learned_end:
            assert stop_logit is not None
            self.end_prob = float(expit(np.asarray(stop_logit, dtype=np.float64)).reshape(-1)[0])
        return next_state
