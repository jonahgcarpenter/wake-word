# Wake Word Training

Train and iterate a custom [openWakeWord](https://github.com/dscripka/openWakeWord)
model for the phrase **"hey oswald"** using synthetic TTS clips plus real
activations collected from the kiosk satellites.

The pipeline is:

```text
fetch -> label -> train -> evaluate
```

- **fetch** downloads newly recorded satellite debug clips (activations and
  near-misses) into `data/raw/`.
- **label** plays each clip and records whether it truly contains the wake word
  (`T`) or not (`F`), writing ground truth to `data/classified/`.
- **train** augments the real clips with the cached 120k-clip Piper TTS base,
  computes openWakeWord audio features, and trains the model on the GPU in
  Docker.
- **evaluate** scores a model against the frozen holdout split of real clips
  and reports recall/false-positive curves at deployable satellite cutoffs.

## Requirements

- Host: Python + [uv](https://docs.astral.sh/uv/), for `fetch` and `label`.
- Docker with the NVIDIA runtime, for `train` and `evaluate`.
- A `.env` file with satellite connection details:

```dotenv
KIOSK_HOSTS=192.168.1.1,192.168.1.2,192.168.1.3
KIOSK_PORT=2324
KIOSK_PASSWORD=changeme
```

Copy `.env.example` to `.env` and fill in your values.

## Quick start

### 1. Fetch new clips (host)

```bash
uv run python main.py fetch
```

Fetching is idempotent and deduplicates identical audio. New clips appear in
`data/raw/<device>/activations/` and `data/raw/<device>/near_misses/`.

### 2. Label new clips (host)

```bash
uv run python main.py label
```

Controls:

- `T` — wake word was spoken (or the activation is a true positive)
- `F` — false activation / background noise
- `S` — skip
- `R` — replay
- `Q` — save progress and quit

Useful flags: `--no-play` (no audio device), `--limit N` (smoke test). Already
labeled clips are skipped; unlabeled clips in `data/raw/` are left untouched
until you choose to label them.

### 3. Train (GPU container)

Start the container once, then run training in the background:

```bash
docker compose up -d train
docker exec oww-train python -u main.py train --config configs/custom_model.yaml
```

Training writes everything to a new timestamped directory under
`data/models/hey_oswald_<UTC-stamp>/`:

- `hey_oswald.onnx` — the model to deploy
- `split_record.json` — frozen train/holdout assignment used for this run
- `history.json` — training metrics
- feature caches and a copy of the config

Real clips are mixed in repeatedly with random augmentation so the small real
dataset is not drowned out by the synthetic base. Satellite clips contain the
trigger phrase at the end of the recording; the trainer automatically keeps
that tail before augmentation.

### 4. Evaluate on held-out real clips (container)

```bash
docker exec oww-train python -u main.py evaluate \
  --model data/models/hey_oswald_<stamp>/hey_oswald.onnx \
  --holdout-only \
  --split-record data/models/hey_oswald_<stamp>/split_record.json \
  --output data/models/hey_oswald_<stamp>/metrics_holdout.json
```

Evaluate the previous best model against the same split to compare fairly:

```bash
docker exec oww-train python -u main.py evaluate \
  --model data/models/<previous-best>/hey_oswald.onnx \
  --holdout-only \
  --split-record data/models/hey_oswald_<stamp>/split_record.json \
  --output data/models/hey_oswald_<stamp>/metrics_prev_on_holdout.json
```

Compare models at the satellite presets rather than the unconstrained
recommended threshold:

| Satellite setting | Raw cutoff |
| --- | --- |
| Slightly sensitive | 0.6 |
| Moderately sensitive | 0.5 |
| Very sensitive | 0.4 |

The JSON reports `satellite_presets`, `recommended_preset`, and
`deployable_band_best` (with a fine-tune hint). `false_positives_per_hour` is
computed over a small adversarial sample, so prefer relative FP counts when
comparing runs. Holdout true clips are few, so each one moves recall by a large
amount.

## Everyday loop

```bash
uv run python main.py fetch
uv run python main.py label
# check counts / label any wanted clips, then train and evaluate as above
```

Promote a new model only when it matches or improves recall while reducing
false positives at matched thresholds on the same frozen holdout.

If the model still false-triggers on ambient noise or misses your voice, the
need is usually **real training data**: record clean examples of the wake word
and add them to the labeled set, and make sure every satellite/room you use has
positive examples. The satellite only reports activations/near-misses, so a
model that never fires for you produces no new positive clips on its own.

## Repo layout

- `main.py` — CLI entry point for all commands.
- `src/` — pipeline stages (`fetch_clips.py`, `label_clips.py`,
  `synthesize_clips.py`, `train_model.py`, `evaluate_model.py`, `export_model.py`).
- `configs/custom_model.yaml` — all training/evaluation knobs (phrases,
  synthetic counts, hyperparameters, holdout rule, real-clip repeat count).
- `configs/voices.yaml` — Piper voices used by the one-time synthetic base.
- `data/` — local, gitignored: raw/classified audio, synthetic base,
  background assets, trained models and logs.

`synthesize` is only needed when the synthetic base or negative phrases change;
normal revisions reuse the cached 120k synthetic clips. `export` is currently a
stub; models are used as the exported `.onnx` files.

> Never commit `data/`, `.env`, models, manifests, or audio. Only source,
> configs, and documentation belong in git.
