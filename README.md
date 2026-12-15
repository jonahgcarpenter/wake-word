# Wake Word Training

Tools for training and iterating a custom
[openWakeWord](https://github.com/dscripka/openWakeWord) model for the phrase
**"hey oswald"** on the kiosk satellites.

The pipeline combines a cached synthetic Piper TTS base with real clips
collected from the satellites:

1. **Fetch** new activation and near-miss clips from the satellites into `data/raw/`.
2. **Label** each clip as a true wake-word detection or a false activation.
3. **Train** the model on GPU inside Docker using synthetic clips plus the labeled real clips.
4. **Evaluate** the model on a frozen holdout of real clips at the satellites' deployable thresholds.

## Commands

```bash
# On the host: collect and label new satellite clips
uv run python main.py fetch
uv run python main.py label

# In the GPU container: train and evaluate
docker compose up -d train
docker exec oww-train python -u main.py train --config configs/custom_model.yaml
docker exec oww-train python -u main.py evaluate \
  --model data/models/hey_oswald_<stamp>/hey_oswald.onnx \
  --holdout-only \
  --split-record data/models/hey_oswald_<stamp>/split_record.json \
  --output data/models/hey_oswald_<stamp>/metrics_holdout.json
```

Training creates a timestamped run directory under `data/models/` containing the
exported `.onnx` model, metrics history, feature caches, and the split record.

## Repo layout

- `main.py` — CLI entry point (`fetch`, `label`, `synthesize`, `train`, `evaluate`, `export`).
- `src/` — pipeline stages; each exposes a `run_*` library function.
- `configs/` — model/training configuration and Piper voice list.
- `data/` — local, gitignored audio, background assets, synthetic clips, and trained models.
- `AGENTS.md` — technical contributor notes and the full training/evaluation runbook.

## Notes

- `synthesize` is rare: the 120k synthetic clip base is cached and reused unless phrases or negative examples change.
- `export` is a stub; the `.onnx` file is the deployable artifact.
- Copy `.env.example` to `.env` and add satellite hosts/password before running `fetch`.
- Never commit `data/`, `.env`, models, manifests, or audio.
