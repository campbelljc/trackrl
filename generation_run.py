# trackrl

"""Run and report a generation job after the generator has resolved its configuration."""

from functools import partial

from generation_rollout import target_presets
from generation_log import load_existing_attempts
from generation_reports import report_random_attempts
from generation_bridge import find_generated_td9_tracks, measure_generation_output


def run_generation(args, model_name, checkpoint, track_dir, paths, env_config, *, max_targets,
                   num_tracks, generate_random, generate_quotas, measure_tracks,
                   summary_fields, failure_counts_func, track_label):
    measure = partial(
        measure_generation_output, measure_tracks, args, track_dir, paths.bridge_stats_csv,
        paths.bridge_stats_jsonl, paths.measured_summary_csv, model_name
    )
    if args.bridge_only:
        measure()
        return

    if args.random_actions:
        print(f"Using uniform valid random actions in {model_name}; seed={args.seed}")
    else:
        from model_checkpoints import validate_checkpoint_python_version
        validate_checkpoint_python_version(str(checkpoint))
        print(f"Loading {model_name} checkpoint: {checkpoint}")
    print(f"Saving {track_label} generated tracks and logs to: {track_dir}")
    if max_targets and not args.max_targets:
        print(f"{model_name} generation env config uses target_intensity_bucket_sampling='max_only'; generating max-target tracks.")
    if args.correlate_targets:
        print("Correlating non-excitement and non-intensity targets by inferred intensity bucket.")
    presets = target_presets(sample_targets=args.sample_targets, max_targets=max_targets, env_config=env_config)
    print("Target presets:")
    for preset_name, targets in presets:
        print(f"  {preset_name}: {targets if targets is not None else '<env sampled>'}")

    existing_rows = load_existing_attempts(paths, track_dir, checkpoint)
    if args.random_actions:
        new_rows = generate_random(args, presets, track_dir, paths.attempts_csv, existing_rows=existing_rows)
        report_random_attempts(
            paths, presets, existing_rows, new_rows, args.num_attempts_per_preset,
            summary_fields=summary_fields, failure_counts_func=failure_counts_func, track_label=track_label)
        if args.bridge and find_generated_td9_tracks(track_dir):
            measure()
        return

    generate_quotas(
        args, presets, num_tracks, track_dir, paths, existing_rows,
        summary_fields=summary_fields, failure_counts_func=failure_counts_func, track_label=track_label)
    if args.bridge:
        print(f"Measuring generated tracks with bridge. Stats: {paths.bridge_stats_csv}")
        measure()
