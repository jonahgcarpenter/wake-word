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
- Keep hyperparameters identical between revisions unless the change IS the
  experiment — the data delta is the variable. Tune `real_repeat` only on holdout
  signal (too high = memorizing the few real voices: train loss drops, holdout FPs rise).
- `train --force` re-downloads assets and re-featurizes; never use it for a normal
  revision (caches are the point).

## How to train a new revision (V(n+1))

0. Preflight (host):
   `wc -l data/classified/manifest.csv`, `find data/raw -name '*.wav' | wc -l`,
   `ls data/classified/true/*.wav | wc -l`, `ls data/classified/false/*.wav | wc -l`.
   Manifest rows (ex-header) MUST equal raw wavs MUST equal true+false wavs, with
   0 orphans either way. Also confirm `data/synthetic/{train,val}/{pos,neg}` are
   populated (50k/50k/10k/10k) and `data/background/acav_features.npy` exists.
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
   `clips: 50000 train pos, ...`, `real clips: N train true/false, M holdout ...`,
   `asset: ... cached` lines (no downloads), `featurizing ...` progress bars, then
   `auto_train`. Done = `model saved: data/models/hey_oswald_<stamp>/hey_oswald.onnx`.
   New run dir contains the `.onnx`, `history.json`, feature `.npy`s, config copy, `split_record.json`.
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
