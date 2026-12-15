# AGENTS.md — wake-word ("hey oswald" openWakeWord model)

## What this is

Trains and iterates an openWakeWord wake-word model for the phrase "hey oswald".
Pipeline: `fetch -> label -> train -> evaluate`. (`synthesize` built the
one-time 120k-clip TTS base; it is cached and NOT re-run per revision.)

Sole entrypoint: `uv run python main.py <command>` (host) — `src/*.py` expose
`run_*()` library functions, never CLI code of their own. Model history:
V1 = synthetic-only baseline (`data/models/hey_oswald_v1.onnx`);
V2+ = synthetic + real classified clips with a frozen verification holdout.

## Layout

- `main.py` — argparse only, dispatches to `src/`.
- `src/fetch_clips.py` — satellite download+dedupe. `src/label_clips.py` — triage.
- `src/synthesize_clips.py` — Piper TTS base (cached, skip unless negatives change).
- `src/train_model.py` — GPU training. `src/evaluate_model.py` — holdout/full eval.
- `src/export_model.py` — STUB (`NotImplementedError`); pipeline ends at `.onnx` + metrics.
- `configs/custom_model.yaml` — ALL training/eval knobs (hyperparams + holdout rule).
- `data/` — GITIGNORED, never commit. `data/raw/<device>/{activations,near_misses}/`
  (immutable fetch output), `data/classified/{true,false}/` + `manifest.csv`
  (ground truth), `data/synthetic/{train,val}/{pos,neg}/` (120k cached TTS),
  `data/background/` (17G ACAV, MUSAN, RIRs, piper voices, OWW feature models —
  all cached), `data/models/<model_name>_<UTC-stamp>/` (run outputs).
- `.env` (gitignored) provides `KIOSK_HOSTS, KIOSK_PORT, KIOSK_PASSWORD`.

## Environments (do not mix up)

- Host `uv run ...`: `fetch`, `label` only.
- Container `oww-train` (`docker compose up -d train`): `train` (needs CUDA) and
  `evaluate` (host `.venv` lacks `openwakeword` — eval FAILS on host, always
  `docker exec oww-train python ...` it). `oww-synth` exists for `synthesize`.
- `src/`, `configs/`, `data/`, `main.py` are bind-mounted — host edits are live
  in the container, no rebuild needed (rebuild only for `requirements.txt` changes).

## Conventions / gotchas

- Manifest paths are canonical `data/`-prefixed (`data/raw/...`,
  `data/classified/...`). A past cwd drift created `raw/...`-style duplicate rows;
  if counts disagree, dedupe to the `data/`-prefixed rows (same basename = same clip).
- `manifest.csv` is ground truth (one row per clip). NEVER add per-revision
  columns (`train_v2`, ...). Splits are derived, not stored (see below).
- Holdout rule (in `custom_model.yaml`: `holdout_salt: "v1"`, `holdout_modulo: 5`):
  holdout iff `sha256(salt|device|basename) % modulo == 0` (~20%, hash-stable so
  old clips never flip as the manifest grows). Resolved IN MEMORY at train time;
  persisted as exactly one record per run:
  `data/models/<stamp>/split_record.json` (rule, salt, manifest sha, exact
  train/holdout ID lists, repeat factors, per-device counts). No split files elsewhere.
- Real clips are few (~dozens) vs 50k synthetic per class, so train repeats each
  real clip `real_repeat` times (default 200) BEFORE augmentation — each repeat gets
  different background/RIR/gain via `augment_clips`. Without this, real data is
  statistically invisible. Synthetic `val/` is untouched; holdout is never
  featurized, only scored.
- **Real clips are tail-aligned (critical).** Satellite debug clips are 3s
  (`durationMs: 3000`) and end at the trigger/event: the wake word is in the
  final ~1s; the first 2s is only pre-trigger background. Synthetic positives are
  ~1s clips padded/mixed into a 2.0s window with 0–200ms end jitter.
  `train_model._materialize_tail_crops` copies each real *train* clip's last
  `total_length - 3200` samples (currently 1.8s) into
  `data/models/<stamp>/real_crops/{true,false}/` and trains on those copies
  (originals in `data/classified/` are never modified). This keeps the phrase in
  the 2s window and leaves room for `augment_clips`'s end jitter. **Never feed raw
  3s real clips straight to `augment_clips`** — it silently keeps
  `clip[0:total_length]`, which drops the wake word (or the false-trigger sound)
  and turns real positives into background-noise positives. Do not raise
  `total_length` to 3s to work around it: the OWW model input is `(16, 96)` for
  2.0s and becomes `(29, 96)` for 3s, breaking the stock satellite input shape.
  `_featurize_set` logs a note for any clips longer than `total_length` it will
  truncate; `split_record.json` records `real_tail_crop_samples` and
  `real_clip_alignment`.
- `augmentation_rounds` (default 2) multiplies featurized samples:
  `_featurize_set` runs `augment_clips(wav_paths * rounds)` with
  `n_total = len(wav_paths) * rounds`. Previously `n_total=len(wav_paths)` made
  the second round dead (feature files had only one round). Feature `.npy` files
  are now ~2x larger for all four sets (train and test).
- `duplicate_of` sidecars (same audio bytes under a different ID) are dropped by
  both `_resolve_real_split` and `evaluate_model` when the classified `.json`
  sidecar carries `duplicate_of`. `fetch` still writes them; labeling preserves
  the sidecar.
- `evaluate_model` calls `oww.reset()` before each clip so feature/prediction
  buffers cannot leak across clips. `predict_clip(padding=1)` is still needed so
  the end of the phrase enters the feature window; do not remove the padding.
- **Data-collection blind spot / feedback loop.** `fetch` only downloads a
  satellite's activations and near-misses. If the current deployed model never
  fires on your voice, no new true positives are captured and the weekly loop
  cannot learn them. When recall is the problem, collect/import direct positive
  recordings (or lower/disable the near-miss threshold on the satellite so
  utterances are captured), label them, and ensure every device/room in use has
  positives (check per-device true counts in `manifest.csv`; e.g. one device
  currently has zero). Do not auto-label, delete, or alter unlabeled files in
  `data/raw/`; leave them alone unless explicitly labeling them.
- **Holdout caveat.** Holdout hashes `salt|device|basename`, so the same
  utterance captured simultaneously on two satellites can land one copy in train
  and the other in holdout (e.g. `19__...` vs `216__...` at the same timestamp).
  With only ~7 holdout true clips, each clip swings recall ~14pp; treat small
  deltas as noise and weight FP reductions at fixed recall. If the split becomes
  clearly unrepresentative, start a new holdout salt/modulo rather than editing
  old assignments in place.
- Keep hyperparameters identical between revisions unless the change IS the
  experiment — the data delta is the variable. Tune `real_repeat` only on holdout
  signal (too high = memorizing the few real voices: train loss drops, holdout FPs rise).
- `train --force` re-downloads assets and re-featurizes; never use it for a normal
  revision (caches are the point). Each new run gets its own timestamped dir, so
  featurization normally runs fresh into that dir.

## How to train a new revision (V(n+1))

0. Preflight (host):
   `wc -l data/classified/manifest.csv`, `find data/raw -name '*.wav' | wc -l`,
   `ls data/classified/true/*.wav | wc -l`, `ls data/classified/false/*.wav | wc -l`.
   Manifest rows (ex-header) MUST equal true+false classified wavs, with 0
   orphans either way. `data/raw/` may contain unlabeled clips (currently 29);
   raw count >= manifest rows is fine — **leave unclassified raw entries alone**,
   only label them deliberately via `label`. Also confirm
   `data/synthetic/{train,val}/{pos,neg}` are populated (50k/50k/10k/10k) and
   `data/background/acav_features.npy` exists.
1. Fetch newest debug clips (host):
   `uv run python main.py fetch` — idempotent per-ID, content-hash deduped
   (`duplicate_of` sidecars mark same-audio/different-ID). Expect
   `TOTAL: N new, M deduped, 0 failed`. Verify raw count grew by N.
2. Label only the new ones (host):
   `uv run python main.py label` (`--no-play`, `--limit N` for smoke tests).
   Keys: T/F/S/R/Q. Skips manifest-listed sources; appends rows + copies wavs.
   If it re-prompts old clips, path normalization regressed — stop and fix.
3. Confirm the counts from step 0 again (should now include the N new clips).
4. Train (container, backgrounded with a log file):
   ```
   docker compose up -d train
   docker exec oww-train python -c "import torch; print(torch.cuda.is_available())"  # must be True
   docker exec -d oww-train bash -c "cd /work && nohup python -u main.py train --config configs/custom_model.yaml > /work/data/models/train_v<N>_$(date -u +%Y%m%dT%H%M%SZ).log 2>&1 &"
   ```
   Watch: `tail -f data/models/train_v<N>_*.log`. Healthy signs in order: `GPU: ...`,
   `clips: 50000 train pos, ...`, `clip total_length: 32000 samples (2.00s)`,
   `real clips: N train true/false, M holdout ...`,
   `real clips tail-cropped to 1.80s: K/K files ...` (both true and false),
   `asset: ... cached` lines (no downloads), `featurizing ... x 2 round(s) = ...`
   progress bars, then `auto_train`. Done =
   `model saved: data/models/hey_oswald_<stamp>/hey_oswald.onnx`.
   New run dir contains the `.onnx`, `history.json`, feature `.npy`s, config copy,
   `split_record.json`, and `real_crops/` (tail-cropped train copies).
5. Evaluate on the SAME frozen holdout (container — host eval is broken):
   ```
   docker exec oww-train python -u main.py evaluate --model data/models/hey_oswald_<new-stamp>/hey_oswald.onnx --holdout-only --split-record data/models/hey_oswald_<new-stamp>/split_record.json --output data/models/hey_oswald_<new-stamp>/metrics_holdout.json
   docker exec oww-train python -u main.py evaluate --model <previous-best.onnx> --holdout-only --split-record data/models/hey_oswald_<new-stamp>/split_record.json --output data/models/hey_oswald_<new-stamp>/metrics_prev_on_holdout.json
   ```
   Promote iff the new model has equal-or-better recall with fewer FPs at matched
   thresholds (see below). Optional: rerun without `--holdout-only` for a full-set reference.
6. Commit code/config ONLY (`data/` and `.env` are ignored):
   `git add main.py src/ configs/ && git commit -m "..." && git push`.
   Never commit models, logs, manifests, or audio.

## Reading eval output

`metrics_*.json`: `recommended_threshold` (best Youden; a zero-FP threshold
essentially never exists on this adversarial set), `recommended_recall`,
`recommended_false_positives_per_hour`, plus a per-threshold table. The evaluator
also scores the satellite-deployable cutoffs (kiosk openWakeWord engine:
slightly=0.6, moderately=0.5, very=0.4 — our sweep thresholds are the same raw
cutoffs): `satellite_presets`, `recommended_preset` (highest recall, tie-break
fewest FPs), and `deployable_band_best` (strictest 0.30–0.70 cutoff keeping the
band's best recall, with nearest preset + fine-tune hint). Compare models
preset-by-preset (especially moderately/0.5) rather than by their unconstrained
recommended thresholds, which may not be deployable. Caveats: holdout trues are
few, so each true clip swings recall ~15-17pp — judge primarily on FP reduction
at fixed recall. FP/hr is computed over minutes of adversarial false audio, so it
reads sky-high; compare relatively, and weight raw FP counts over the rate.

## Weekly loop

`fetch` -> `label` -> counts check -> `train` (same command; new clips
auto-partition by the hash rule, old assignments never flip) -> holdout gate vs
prior best -> promote-or-hold -> push code. Revisit salt/modulo only if a new
device/room makes the holdout unrepresentative.
