# AGENTS.md — wake-word ("hey oswald" openWakeWord model)

## Overview

Trains and iterates a custom openWakeWord model for the phrase **"hey oswald"**
used by the kiosk satellites.

Pipeline:

```text
fetch -> label -> train -> evaluate
```

Real satellite activations/near-misses are fetched, manually labeled, mixed with
a cached 120k-clip Piper TTS synthetic base, featurized, and trained on GPU.
Models are scored on a frozen holdout of real clips before promotion.

Model history:
- **V1** — synthetic-only baseline (`data/models/hey_oswald_v1.onnx`)
- **V2+** — synthetic + labeled real clips with a frozen real holdout

All commands go through **`main.py`**. `src/*.py` are library modules exposing
`run_*()` functions; they do not have their own CLIs.

## Repo layout

- `main.py` — CLI entrypoint: `fetch`, `label`, `synthesize`, `train`, `evaluate`, `export`
- `src/fetch_clips.py` — download satellite clips + content-hash dedupe
- `src/label_clips.py` — interactive triage into ground truth
- `src/synthesize_clips.py` — one-time Piper TTS base generation
- `src/train_model.py` — GPU training + ONNX export
- `src/evaluate_model.py` — scoring, threshold sweep, satellite preset analysis
- `src/export_model.py` — stub (`NotImplementedError`)
- `configs/custom_model.yaml` — all training/eval knobs (phrases, synthetic
  counts, hyperparameters, real repeat, holdout rule)
- `configs/voices.yaml` — Piper voice definitions
- `data/` — gitignored; never commit audio, models, manifests, or logs

## Data layout

- `data/raw/<device>/{activations,near_misses}/` — immutable fetch output
  (`.wav` + `.json` sidecars)
- `data/classified/{true,false}/` + `data/classified/manifest.csv` — labeled
  ground truth (one row per clip)
- `data/synthetic/{train,val}/{pos,neg}/` — cached TTS base
  (50k train pos/neg, 10k val pos/neg)
- `data/background/` — cached ACAV features, MUSAN, RIRs, Piper voices, OWW
  feature models
- `data/models/<model_name>_<UTC-stamp>/` — training run outputs
- `.env` — gitignored; provides `KIOSK_HOSTS`, `KIOSK_PORT`, `KIOSK_PASSWORD`

## Environments

Do not mix up host and container commands:

- **Host** (`uv run python main.py ...`): `fetch`, `label`
- **Container `oww-train`** (`docker compose up -d train`): `train` (CUDA) and
  `evaluate` (host `.venv` lacks `openwakeword`)
- **Container `oww-synth`**: `synthesize` (rare; cached base)
- `src/`, `configs/`, `data/`, `main.py` are bind-mounted, so host edits are
  live in containers. Rebuild only after `requirements.txt` changes.

Setup:

```bash
cp .env.example .env  # fill in satellite hosts/password
uv venv && uv pip install -r requirements.txt
docker compose up -d train
docker exec oww-train python -c "import torch; print(torch.cuda.is_available())"  # True
```

## Commands

All commands accept `--help`.

### Fetch (host)

```bash
uv run python main.py fetch
uv run python main.py fetch --hosts 192.168.1.1,192.168.1.2 --port 2324 --force
```

Idempotent per clip ID and content-hash deduped. Duplicate audio under a
different ID is still saved but gets a `duplicate_of` sidecar; training and
evaluation skip those clips. Expect `TOTAL: N new, M deduped, 0 failed`.

### Label (host)

```bash
uv run python main.py label
uv run python main.py label --no-play --limit 5
```

Keys: `T` true, `F` false, `S` skip, `R` replay, `Q` quit (saves progress).
Already-labeled source clips are skipped. Appends to `manifest.csv` and copies
clips into `data/classified/{true,false}/`.

Leave unclassified raw clips alone unless deliberately labeling them.

### Synthesize (container; rare)

```bash
docker compose up -d synth
docker exec oww-synth python -u main.py synthesize --config configs/custom_model.yaml
```

Only needed when `target_phrase`, `custom_negative_phrases`, voices, or synthetic
counts change. Normal revisions reuse the cached 120k synthetic clips.

### Train (container, GPU)

```bash
docker compose up -d train
docker exec oww-train python -u main.py train --config configs/custom_model.yaml
```

For long runs, background it with a log file:

```bash
docker exec -d oww-train bash -c "cd /work && nohup python -u main.py train \
  --config configs/custom_model.yaml \
  > /work/data/models/train_v<N>_$(date -u +%Y%m%dT%H%M%SZ).log 2>&1 &"
tail -f data/models/train_v<N>_*.log
```

`--force` re-downloads assets and re-featurizes; do not use for a normal
revision (assets are cached, and each new run uses a fresh run directory).

A completed run directory contains:

- `hey_oswald.onnx` — deployable model
- `history.json` — training/validation history
- `split_record.json` — exact train/holdout lists and split metadata
- `custom_model.yaml` — config snapshot
- `positive_features_train.npy`, `negative_features_train.npy`,
  `positive_features_test.npy`, `negative_features_test.npy`
- `real_crops/{true,false}/` — tail-cropped real training clips

### Evaluate (container)

Holdout-only evaluation (the primary real-world metric):

```bash
docker exec oww-train python -u main.py evaluate \
  --model data/models/hey_oswald_<new-stamp>/hey_oswald.onnx \
  --holdout-only \
  --split-record data/models/hey_oswald_<new-stamp>/split_record.json \
  --output data/models/hey_oswald_<new-stamp>/metrics_holdout.json
```

Compare the previous model on the same frozen holdout:

```bash
docker exec oww-train python -u main.py evaluate \
  --model data/models/<previous-best>/hey_oswald.onnx \
  --holdout-only \
  --split-record data/models/hey_oswald_<new-stamp>/split_record.json \
  --output data/models/hey_oswald_<new-stamp>/metrics_prev_on_holdout.json
```

Omitting `--holdout-only` scores all labeled real clips, including training
clips; use that only as a reference/overfit check, never as the promotion gate.

### Export

`export` is currently a stub. The `.onnx` file is the deployable artifact.

## Splits & holdout rules

### Real clips

Configured in `configs/custom_model.yaml`:

```yaml
holdout_salt: "v1"
holdout_modulo: 5
real_repeat: 200
```

Rule: a labeled real clip is holdout iff
`sha256(salt|device|basename) % modulo == 0`.

- Expected holdout rate is **20%** per clip; hash-stable across revisions so old
  clips never flip as the manifest grows.
- This applies ONLY to real labeled clips, not synthetic clips.
- Because sample counts are small, realized percentages vary by label/revision:
  - V2: 6/18 true (33.3%) + 31/124 false (25.0%) = 26.1% overall
  - V3: 7/25 true (28.0%) + 39/167 false (23.4%) = 24.0% overall
- Real training uses the remaining ~72–80%; holdout is never featurized, only
  scored.
- Splits are computed in memory at train time and persisted only in that run's
  `split_record.json` (rule, salt, manifest sha256, exact lists, repeat/crop
  metadata). Do not add per-revision split columns to `manifest.csv` or write
  split files elsewhere.
- To inspect per-device counts, derive them from the paths in
  `split_record.json` or `manifest.csv`.

### Synthetic clips

Fixed cached split: 50k train / 10k val per class (16.7% validation per class).
Synthetic `val/` is used inside training/model selection only, not as the
real-world holdout.

## Training details & gotchas

- **Real clips are tail-aligned (critical).** Satellite clips are 3s windows
  ending at the trigger/event; the wake word is in the final ~1s, and the first
  2s is pre-trigger background. Synthetic positives are ~1s clips padded/mixed
  into a 2.0s window with 0–200ms end jitter.
  - `_materialize_tail_crops` copies each real training clip's last
    `total_length - 3200` samples (currently 1.8s) into
    `<run_dir>/real_crops/{true,false}/`; originals are never modified.
  - Never feed raw 3s real clips directly to `augment_clips`: it keeps only
    `clip[0:total_length]`, which drops the wake word (or false-trigger sound)
    and turns real positives into background-noise positives.
  - Do not raise `total_length` to 3s as a workaround: the OWW model input is
    `(16, 96)` for a 2s window; 3s becomes `(29, 96)` and breaks the standard
    satellite input shape.
  - `_featurize_set` logs a note when any clips longer than `total_length` will
    be truncated.

- **Real repeat.** Real clips are few (~dozens) vs 50k synthetic per class, so
  each real clip is repeated `real_repeat` times (default 200) BEFORE
  augmentation; each repeat gets a different background/RIR/gain. Keep
  hyperparameters identical between revisions unless that is the experiment.
  Tune `real_repeat` only on holdout signal (too high memorizes the few real
  voices: training loss drops, holdout FPs rise).

- **Augmentation rounds.** `augmentation_rounds: 2` multiplies featurized
  samples: `n_total = len(wav_paths) * rounds`. Feature `.npy` files are ~2x
  larger for train and test sets.

- **Duplicate clips.** Classified `.json` sidecars with `duplicate_of` are
  skipped by `_resolve_real_split` and `evaluate_model`.

- **Evaluation reset.** `evaluate_model` calls `oww.reset()` before each clip so
  feature/prediction buffers do not leak across clips. Keep
  `predict_clip(padding=1)` so the end of the phrase enters the feature window.

- **Assets/caches.** `data/background/acav_features.npy` (ACAV negatives),
  `validation_features.npy` (false-positive validation), MUSAN, and RIRs are
  downloaded once by training and reused. Featurization runs fresh into each new
  run directory.

- **Healthy training log order:** `GPU: ...`,
  `clips: 50000 train pos, ...`,
  `clip total_length: 32000 samples (2.00s)`,
  `real clips: N train true/false, M holdout ...`,
  `real clips tail-cropped to 1.80s: K/K files ...`,
  `asset: ... cached` (no downloads),
  `featurizing ... x 2 round(s) = N feature samples` progress bars, then
  `auto_train`. Done = `model saved: .../hey_oswald.onnx`.

## Evaluating & reading output

`metrics_*.json` includes:

- `thresholds` — per-threshold table (recall, false positives, FP rate/hr)
- `recommended_threshold`, `recommended_recall` — best Youden point
- `satellite_presets` — raw cutoffs matching kiosk presets:
  - slightly = 0.6
  - moderately = 0.5
  - very sensitive = 0.4
- `recommended_preset` — highest recall, tie-break fewest FPs
- `deployable_band_best` — strictest 0.30–0.70 cutoff keeping the band's best
  recall, with nearest preset + fine-tune hint

Promotion rule: promote only if the new model has equal-or-better recall with
fewer false positives at matched thresholds on the same frozen holdout.

Caveats:
- False clips are adversarially selected activations/near-misses, so FP/hr is
  pessimistic and sky-high over minutes of audio. Compare relative FP counts.
- Holdout true clips are very few (~7), so each clip swings recall ~14pp; judge
  primarily on FP reduction at fixed recall and treat small deltas as noise.

## Data collection caveats

- `fetch` only retrieves satellite activations and near-misses. If the current
  model never fires on your voice, no new positive clips are captured and the
  loop cannot learn them. Collect/import direct positive recordings (or lower
  the satellite near-miss threshold) and label them.
- Ensure every device/room in use has positive examples (check per-device true
  counts in `manifest.csv`; one device currently has zero).
- Holdout hashes `salt|device|basename`, so simultaneous captures of the same
  utterance on two satellites can split across train/holdout (e.g. `19__...` vs
  `216__...` from the same event). If the split becomes unrepresentative, start
  a new salt/modulo rather than editing old assignments in place.

## Training a new revision (V(n+1))

0. **Preflight (host).** Check counts:
   ```bash
   wc -l data/classified/manifest.csv
   find data/raw -name '*.wav' | wc -l
   ls data/classified/true/*.wav | wc -l
   ls data/classified/false/*.wav | wc -l
   ```
   Manifest rows (ex-header) MUST equal true+false classified wavs, with 0
   orphans. `data/raw/` may have extra unlabeled clips (currently 29); leave
   them alone. Confirm `data/synthetic/{train,val}/{pos,neg}` are populated
   (50k/50k/10k/10k) and `data/background/acav_features.npy` exists.

1. **Fetch (host).**
   ```bash
   uv run python main.py fetch
   ```
   Verify raw count grew by the reported new count.

2. **Label (host).**
   ```bash
   uv run python main.py label
   ```
   Label only new clips. If it re-prompts old clips, path normalization
   regressed — stop and fix.

3. **Confirm counts** from step 0 again.

4. **Train (container).** Use the background command above, watch the log, and
   confirm it ends with `model saved: data/models/hey_oswald_<stamp>/hey_oswald.onnx`.

5. **Evaluate on the frozen holdout (container).** Run both the new model and
   previous-best on the new run's `split_record.json` as shown in Commands.
   Decide promote-or-hold using the same holdout.

6. **Commit code/config/docs only.**
   ```bash
   git add main.py src/ configs/ AGENTS.md README.md
   git commit -m "..."
   git push
   ```
   Never commit models, logs, manifests, or audio.

## Weekly loop

```text
fetch -> label -> counts check -> train -> holdout gate vs prior best
      -> promote-or-hold -> push code
```

New clips auto-partition by the hash rule; old assignments never flip. Revisit
holdout salt/modulo only if a new device/room makes the holdout unrepresentative.

## Current local data snapshot

As of V3 (`data/models/hey_oswald_20261204T130303Z`):
- Labeled: **25 true, 167 false** (192 total); 29 unlabeled raw clips left alone
- V3 split: 18 train true / 7 holdout true; 128 train false / 39 holdout false
- Labeled devices: `192_168_2_179`, `192_168_2_19`, `192_168_2_216`,
  `192_168_2_68`, `192_168_2_94` (device 94 has 0 true clips)
- Latest V3 holdout metrics: recall 1.0 at moderately/0.5, 10 false positives
  out of 39 adversarial holdout false clips
