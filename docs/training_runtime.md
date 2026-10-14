# Training state and sessions

Streaming training checkpoints retain each rank's loader cursor, worker shuffle
buffer, augmentation RNGs, and process RNGs. Resumption requires the same input
files, filtering, batch size, gradient accumulation, rank topology, and worker
count. The restored model, optimizer, and scheduler are verified before training
continues.

This state handling applies to ordinary distributed streaming runs as well as
bounded sessions. At a completed epoch boundary, resumption starts the next
epoch's traversal; within an epoch, it replays unconsumed lookahead before reading
new samples. A last-batch checkpoint finishes pending validation and epoch hooks
before starting its successor, without repeating validation already completed.
Evaluation uses a separate loader generator so restarting its workers cannot
change later training seeds. Checkpoint discovery selects the furthest completed optimizer step
and excludes saves made during gradient accumulation.

Enable bounded streaming sessions through `training.session`:

```bash
uv run python scripts/train.py \
  training.session.enabled=true \
  training.session.session_seconds=3600 \
  training.resume_from_checkpoint=auto
```

Use `training.session.session_steps` for a bounded number of optimizer updates.
Session limits and scheduler signals stop training at an optimizer boundary and
save a resumable checkpoint. Set `training.session.require_resume=true` when a
continuation must load a checkpoint. Source fingerprints are provenance;
restoration checks compare training state and scientific settings.
