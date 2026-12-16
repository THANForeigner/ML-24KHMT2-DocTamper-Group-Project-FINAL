# Resume the paused CAT-Net v2 run locally

The user chose to resume the existing Colab run `run_02_full_learning_curves`
on the local RTX 4060. Do not initialize this run from the pretrained weights
or use a new run ID. The smoke run under
`results/vietnam/catnet/smoke_catnet_local_resume_20261211_1948/` is separate and
is not reportable.

## Checkpoint restore

After the parent agent has authenticated Colab CLI and confirms
`results/retraining_logs/catnet_colab_20261211/auth_ready.json` contains
`{"state":"ready"}`, download the paused run's two checkpoints and its
configuration, environment, status, history, and curve metadata. Do not start a
remote worker or resume the cloud process:

```text
<staging>/drive_export/results/vietnam/catnet/run_02_full_learning_curves/
<staging>/drive_export/checkpoints/catnet/run_02_full_learning_curves/
```

The downloader refuses to run before that marker and verifies checkpoint hash
sidecars:

```bash
.venv/bin/python scripts/download_catnet_drive_checkpoint.py
```

Verify only, then install without overwriting an existing local run:

```bash
.venv/bin/python scripts/restore_catnet_checkpoint.py --source-root results/retraining_logs/catnet_local_resume_20261211/staging/drive_export
.venv/bin/python scripts/restore_catnet_checkpoint.py --source-root results/retraining_logs/catnet_local_resume_20261211/staging/drive_export --install
```

The helper checks the checkpoint sidecar SHA-256, saved optimizer/scheduler/
scaler/RNG state, epoch and full history agreement, training config, manifest,
pretrained hash, trainer hash, and CAT-Net source hashes. It writes source
verification under `results/retraining_logs/catnet_local_resume_20261211/`,
preserves the original Colab environment in `environment_sessions/`, and records
the T4-to-RTX 4060 hardware transition. If any identity or history check fails,
it refuses installation and the checkpoint must not be resumed.

## Local resume

Once the restore has passed verification, run:

```bash
.venv/bin/python scripts/resume_catnet_local.py --source-root results/retraining_logs/catnet_local_resume_20261211/staging/drive_export
```

This restores the exact RUN_ID, then invokes the immutable generic trainer with
batch 4, effective batch 8, workers 2, and the existing 30-epoch/patience-6
configuration. The trainer loads `last.pth` from the run's checkpoint folder
and resumes at the following epoch. The launcher records its state in
`results/retraining_logs/catnet_local_resume_20261211/launcher_status.json` and
streams the actual training output to `training_catnet.log`. Do not report the
resume as underway until the first new-epoch progress line appears.

After the trainer finishes, verify the final status, continuous train history,
best/last checkpoint hashes, full test CSVs and JPEG robustness metrics before
calling the run complete. The test set remains evaluation-only; never use it to
select a checkpoint.
