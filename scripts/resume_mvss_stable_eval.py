#!/usr/bin/env python3
"""Resume MVSS without changing the trainer; retry nonfinite eval batches in FP32.

Training remains AMP. Every fallback is recorded with sample IDs and epoch.
Historical metrics are preserved; this policy is additional run provenance.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))


def install_eval_fallback(training, output):
    import torch
    from torch.nn import functional as F
    original = training.forward_loss
    policy = {'mode': 'AMP normally; only nonfinite eval batches retried with FP32 forward',
              'training_forward': 'unchanged AMP', 'trainer_modified': False,
              'wrapper_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'activated_utc': datetime.now(timezone.utc).isoformat(),
              'fallback_log': 'numerical_fallbacks.jsonl'}
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    policy_path = output/'numerical_policy.json'
    if not policy_path.exists():training.write_json(policy_path, policy)

    def forward(model, batch, name):
        try:
            return original(model, batch, name)
        except FloatingPointError as exc:
            if name != 'mvss_net' or model.training:
                raise
            # The original autocast context has exited on exception. Recompute
            # the same batch with unchanged weights/GT/objective in FP32.
            with torch.autocast(batch['image'].device.type, enabled=False):
                edge, logits = model(batch['image'].float())
                edge, logits = edge.float(), logits.float()
                target = batch['mask'].float()
                edge_target = F.interpolate(batch['edge'].float(), size=edge.shape[-2:], mode='nearest')
                loss = (.8 * training.dice(logits.sigmoid(), target[:, None])
                        + .2 * training.dice(edge.sigmoid(), edge_target)
                        + .5 * F.binary_cross_entropy_with_logits(logits[:, 0], target))
                prob = logits[:, 0].sigmoid()
            if not torch.isfinite(loss) or not torch.isfinite(prob).all():
                raise FloatingPointError('MVSS eval still nonfinite in FP32') from exc
            status_path = output/'status.json'
            status = json.loads(status_path.read_text()) if status_path.exists() else {}
            event = {'utc': datetime.now(timezone.utc).isoformat(), 'epoch': status.get('epoch'),
                     'sample_keys': batch.get('sample_key', []), 'reason': str(exc),
                     'recomputed_precision': 'FP32', 'model_training': False}
            with (output/'numerical_fallbacks.jsonl').open('a') as log:
                log.write(json.dumps(event)+'\n')
            print('MVSS_FP32_EVAL_FALLBACK', json.dumps(event), flush=True)
            return loss, prob
    training.forward_loss = forward
    original_save = training.save_torch

    def save(path, value):
        original_save(path, {**value, 'numerical_policy': policy})
    training.save_torch = save
    return forward


def main():
    import doctamper.training.retrain as training
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', default='run_02_full_learning_curves')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    output = ROOT/'results/vietnam/mvss_net'/args.run_id
    install_eval_fallback(training, output)
    training.run(argparse.Namespace(model='mvss_net', run_id=args.run_id, epochs=30,
                                    batch=2, workers=2, smoke=args.smoke))


if __name__ == '__main__':
    main()
