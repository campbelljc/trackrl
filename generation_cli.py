# trackrl

"""Shared command-line arguments and output paths for RL track generation."""

import os
import re
from pathlib import Path
from dataclasses import dataclass

from mltrackgen_config import mltrackgen_feature_suffix
from model_checkpoints import checkpoint_id, training_report_artifact_name

DEFAULT_NUM_WORKERS = 4
DEFAULT_RANDOM_ATTEMPTS_PER_PRESET = 500

def random_attempt_budget(num_attempts_per_preset):
    return num_attempts_per_preset or DEFAULT_RANDOM_ATTEMPTS_PER_PRESET

def validate_generation_args(args):
    if args.num_workers < 1:
        raise ValueError("--num-workers must be at least 1")
    if args.bridge_workers is not None and args.bridge_workers < 1:
        raise ValueError("--bridge-workers must be at least 1")
    if args.chunk_size < 1:
        raise ValueError("--chunk-size must be at least 1")
    if args.seed < 0:
        raise ValueError("--seed must be nonnegative")
    if args.num_attempts_per_preset is not None:
        if args.num_attempts_per_preset < 1:
            raise ValueError("--num-attempts-per-preset must be at least 1")
        if not args.random_actions:
            raise ValueError("--num-attempts-per-preset requires --random-actions")
    if args.random_actions and args.checkpoint:
        raise ValueError("--random-actions does not use a checkpoint")

def parse_size_from_path(path):
    size_pattern = re.compile(r"(?<!\d)(\d+)x(\d+)x(\d+)(?!\d)")
    output_dir_pattern = re.compile(r"(?:^|_)l\(\s*(\d+)\s*,\s*(\d+)\s*\)_h(\d+)(?:_|$)")
    for part in reversed(Path(path).expanduser().parts):
        for pattern in (size_pattern, output_dir_pattern):
            match = pattern.search(part)
            if match is None:
                continue
            size = tuple(int(value) for value in match.groups())
            assert len(size) == 3
            assert all(value > 0 for value in size), f"Model folder size must be positive: {size}"
            return size
    return None

def safe_path_part(value):
    return "".join(char if char.isalnum() or char in "._=-" else "_" for char in value)

def output_config_label(env_config):
    assert "max_track_coords" in env_config
    assert "size" in env_config
    size = tuple(env_config["size"])
    assert len(size) == 3
    return f"n{env_config['max_track_coords']}_l{size[:2]}_h{size[2]}"

def checkpoint_output_dir(shots_dir, checkpoint_path, env_config, model_name, *, max_targets=False, correlate_targets=False):
    label = output_config_label(env_config)
    if max_targets:
        label += "_max_targets"
    if correlate_targets:
        label += "_correlate_targets"
    return shots_dir / f"{model_name}_{safe_path_part(checkpoint_id(checkpoint_path))}_{label}"

def format_config_value_for_path(value):
    if isinstance(value, float):
        text = f"{value:.6g}"
    else:
        text = str(value)
    return text.replace("/", "-")


def format_grid_window_for_path(grid_window):
    return "x".join(str(value) for value in grid_window)


def tracknn_output_dir(model_name, training_args, generation_args, *, test_mode, predict_targets=False):
    is_ml = model_name == "MLTrackGen"
    window = training_args["window_size"] if is_ml or model_name == "HierarchicalMarkovTrackGen" else None
    size = generation_args["size"]
    name = (f"{model_name}_n{generation_args['max_track_coords']}_l{size[:2]}_h{size[2]}"
            f"_w{window}_bounded={generation_args.get('bounded', False)}")
    if is_ml:
        name += f"_cw={format_grid_window_for_path(training_args['crop_window'])}"
    name += f"_learnedend={training_args.get('learned_end', False)}"
    if is_ml:
        name += "_speed=False"
        if "dropout" in training_args:
            name += f"_dropout={float(training_args['dropout']):g}"
    name += f"_predicttargets={predict_targets}"
    if is_ml:
        name += f"_occupancychannelonly={training_args.get('occupancy_channel_only', False)}"
        name += mltrackgen_feature_suffix(training_args)
    if generation_args["limit_intensity"]:
        name += "_limitintensity"
    sampling = generation_args.get("sampling_config")
    if is_ml and sampling:
        name += f"_temp={format_config_value_for_path(sampling['temperature'])}"
        name += f"_topk={format_config_value_for_path(sampling['top_k'])}"
    if generation_args.get("random_invalid_pieces", False):
        name += "_randinv"
    if test_mode:
        name += "_test"
    if is_ml and len(os.fsencode(name)) > 255:
        name = training_report_artifact_name(name)
    return os.path.join("shots", name)

def resolve_output_path(path_value, track_dir):
    return Path(track_dir) / Path(path_value).expanduser()

@dataclass(frozen=True)
class GenerationPaths:
    attempts_csv: Path
    summary_csv: Path
    measured_summary_csv: Path
    failure_stats_csv: Path
    bridge_stats_csv: Path
    bridge_stats_jsonl: Path
    astar_stats_csv: Path | None

    @classmethod
    def from_args(cls, args, track_dir, *, astar_stats_csv=None):
        summary = resolve_output_path(args.summary_csv, track_dir)
        measured = resolve_output_path(args.measured_summary_csv, track_dir)
        if summary.resolve() == measured.resolve():
            raise ValueError("Generation and bridge measurement summaries require distinct paths "
                             "(--summary-csv and --measured-summary-csv)")
        return cls(
            attempts_csv=resolve_output_path(args.attempts_csv, track_dir),
            summary_csv=summary,
            measured_summary_csv=measured,
            failure_stats_csv=resolve_output_path(args.failure_stats_csv, track_dir),
            bridge_stats_csv=resolve_output_path(args.bridge_stats_csv, track_dir),
            bridge_stats_jsonl=resolve_output_path(args.bridge_stats_jsonl, track_dir),
            astar_stats_csv=resolve_output_path(astar_stats_csv, track_dir) if astar_stats_csv is not None else None,
        )

def add_generation_arguments(parser, *, num_tracks, num_tracks_help, num_workers):
    parser.add_argument("--num-tracks", type=int, default=num_tracks, help=num_tracks_help)
    parser.add_argument("--random-actions", action="store_true", help="Sample uniformly among valid modes and their valid pieces without a checkpoint.")
    parser.add_argument("--num-attempts-per-preset", type=int, default=None, help=f"Fixed attempt budget for --random-actions (default: {DEFAULT_RANDOM_ATTEMPTS_PER_PRESET}), including failures.")
    parser.add_argument("--seed", type=int, default=0, help="Nonnegative random-action generation seed.")
    parser.add_argument("--num-workers", type=int, default=num_workers, help="Number of parallel generation processes.")
    parser.add_argument("--chunk-size", type=int, default=1, help="Number of track IDs assigned to each worker task.")
    parser.add_argument("--no-explore", action="store_true", help="Disable stochastic exploration while computing actions.")

    target_group = parser.add_mutually_exclusive_group()
    target_group.add_argument("--sample-targets", action="store_true", help="Sample targets from the environment's configured ranges.")
    target_group.add_argument("--max-targets", action="store_true", help="Generate only the configured max target bucket preset.")
    parser.add_argument("--correlate-targets", action="store_true", help="For explicit intense/gentler presets, sample non-excitement and non-intensity targets from the inferred low/high intensity bucket.")
    parser.add_argument("--count-existing-dir", default=None, help="Directory to scan for already-saved TD9 files. Defaults to the output track directory. Pass an empty string to disable subtraction.")
    parser.add_argument("--max-attempts-per-preset", type=int, default=0, help="Attempt limit per preset after counting existing tracks. Use 0 for unlimited attempts.")
    parser.add_argument("--max-in-flight", type=int, default=None, help="Maximum queued generation chunks per preset when using multiple workers.")

def add_output_arguments(parser, *, runs_dir, csv_prefix):
    parser.add_argument("--runs-dir", default=str(runs_dir), help="Root used when auto-selecting the latest checkpoint.")
    parser.add_argument("--track-dir", default=None, help="Output directory for generated TD9 files and logs.")
    parser.add_argument("--attempts-csv", default=f"{csv_prefix}_gen_attempts.csv", help="Per-attempt CSV path, relative to the output directory unless absolute.")
    parser.add_argument("--summary-csv", default=f"{csv_prefix}_gen_summary.csv", help="Generation summary CSV path, relative to the output directory unless absolute.")
    parser.add_argument("--measured-summary-csv", default=f"{csv_prefix}_measured_summary.csv", help="Measured bridge summary CSV path, relative to the output directory unless absolute. Must differ from --summary-csv.")
    parser.add_argument("--failure-stats-csv", default="generation_failure_stats.csv", help="Generation failure statistics CSV path, relative to the output directory unless absolute.")

def add_bridge_arguments(parser, *, park_path, enabled_by_default):
    bridge_options = parser.add_mutually_exclusive_group() if enabled_by_default else parser
    bridge_options.add_argument("--bridge", action="store_true", default=enabled_by_default, help=("Measure generated tracks with the RCT bridge after generation (default: %(default)s)."))
    if enabled_by_default:
        bridge_options.add_argument("--no-bridge", action="store_false", dest="bridge", help="Skip the default post-generation RCT bridge measurement pass.")
    parser.add_argument("--bridge-only", action="store_true", help="Skip generation and measure existing generated tracks.")
    parser.add_argument("--park", default=str(park_path), help="Park/scenario path to load for bridge measurement.")
    parser.add_argument("--bridge-port", default="5550", help="OpenRCT2 bridge port.")
    parser.add_argument("--bridge-workers", type=int, default=None, help=("Number of parallel OpenRCT2 bridge processes. Defaults to --num-workers. " "Workers use --bridge-port plus 2 per worker."))
    parser.add_argument("--bridge-headless", action="store_true", help="Start OpenRCT2 in headless mode.")
    parser.add_argument("--bridge-screenshots", action="store_true", help="Capture a screenshot for each measured track. Ignored with --bridge-headless.")
    parser.add_argument("--bridge-stats-csv", default="measured_stats.csv", help="Measured stats CSV path, relative to the output directory unless absolute.")
    parser.add_argument("--bridge-stats-jsonl", default="measured_stats.jsonl", help="Measured stats JSONL path, relative to the output directory unless absolute.")
    retry_group = parser.add_mutually_exclusive_group()
    retry_group.add_argument("--bridge-retest", action="store_true", help="Retest tracks already present in the measured stats CSV.")
    retry_group.add_argument("--bridge-skip-failed", action="store_true", help="Skip tracks with a recorded bridge error.")
    parser.add_argument("--bridge-use-colors", action="store_true", help="Preserve per-piece TD9 colour schemes while testing tracks in RCT.")
