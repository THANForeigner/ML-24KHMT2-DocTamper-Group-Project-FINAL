#!/usr/bin/env python3
"""Verify all training/test image and mask files against the committed manifest."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    cfg = json.loads((ROOT/'configs/retrain_sources.local.json').read_text())
    data = Path(cfg['data_root'])
    manifest = ROOT/'data/vietnam_v02_manifest.csv'
    rows = list(csv.DictReader(manifest.open()))
    errors = []
    totals = {s: 0 for s in ['train','val','test']}
    for row in rows:
        totals[row['split']] += 1
        for component in ['tampered','mask']:
            path = data/row[component+'_path']
            if not path.is_file() or digest(path) != row[component+'_sha256']:
                errors.append(str(path))
    assert totals == {'train':2973,'val':819,'test':815}, totals
    assert len({r['sample_key'] for r in rows}) == 4607
    result = {'manifest_sha256':digest(manifest),'samples':totals,'files_verified':2*len(rows),
              'mismatches':len(errors),'examples':errors[:10]}
    output = ROOT/'results/retraining_logs/input_audit.json'
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
    if errors:
        raise SystemExit('Input audit failed')


if __name__=='__main__':
    main()
