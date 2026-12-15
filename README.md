## trackrl

An OpenAI Gym environment to conduct RL experiments for RCT2 rollercoaster track construction, as well as train a Markov or supervised learning model for same.

The environment.yml file specifies the Python and library requirements. You can install using miniconda by running:
```
conda env create -f environment.yml
conda activate ray256
```

To train an RL model:
```
python trackrl.py
python trackrl.py --closure # for integrated closure model
```

To generate tracks using the checkpoint of highest reward of the latest training run:
```
python trackrl_gen.py --num-tracks 10 --no-bridge
python trackrl_closure_gen.py --num-tracks 10
```

OpenRCT2 is not needed for training or generation, but it is required to calculate the final ride ratings of a track. In particular, you must build our [modified version](https://github.com/campbelljc/OpenRCT2/tree/final_changes) which also necessitates building the [ZMQ library](https://zeromq.org). Once built, to measure tracks, you can run:
```
export TRACKRL_RCT_EXECUTABLE=/path/to/OpenRCT2
python trackrl_gen.py --num-tracks 10
```

The ratings bridge saves `X_completed_*.td9` exports in `tracks_export/` at the repository root. To use a different directory, set `TRACKRL_RCT2_TRACKS_DIR` before running the command.

To train the Markov and/or supervised learning models, you must first procure dataset tracks. See DATASET.md for a list of sources for these tracks, then set:
```
export TRACKRL_DEFAULT_TRACK_DIR=/path/to/tracks
```

Then, to train the Markov model and generate tracks, run in Python:
```
from tracknn import build_run_config, run_tracknn

config = build_run_config("HierarchicalMarkovTrackGen", "generate")
config["generation_args"].update(
    num_tracks_to_generate=10,
    num_generation_threads=1,
)
run_tracknn(config)
```

Or for supervised learning:
```
from tracknn import build_run_config, run_tracknn

config = build_run_config("MLTrackGen", "train")
run_tracknn(config)

config = build_run_config("MLTrackGen", "generate")
config["generation_args"].update(
    num_tracks_to_generate=10,
    num_generation_threads=1,
)
run_tracknn(config)

```