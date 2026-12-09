"""Vietnam V02 audit gates and model inputs."""

from pathlib import Path
import re
from shutil import copy2

import numpy as np
import pandas as pd
from PIL import Image
import torch

from ...eval.dataset_audit import audit_dataset
from .bootstrap import write_json
from .preprocessing import extract_features, reencode_jpeg

EXPECTED_CATEGORIES = {"Generation": 1784, "CopyMove": 1706, "Splicing": 1117}


def discover_dataset(input_root, source=None):
    if source:
        candidates = [Path(source)]
    else:
        root = Path(input_root)
        candidates = sorted(p.parent for p in root.rglob("train") if p.is_dir())
    matches = [
        path for path in candidates
        if all((path / split / "Generation" / "tampered").is_dir()
               for split in ("train", "val", "test"))
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one mounted Vietnam V02 root. Found {matches}; set dataset_path.")
    return matches[0]


def checked_manifest(root, output, shared_assets=None, source_metadata=None):
    root, output = Path(root), Path(output)
    paths = audit_dataset(root, output)
    audit = pd.read_csv(paths["audit"]).set_index("Split")
    if paths["manifest"].stat().st_size <= 2:
        raise ValueError(f"No valid V02 samples. See {paths['audit']}")
    frame = pd.read_csv(paths["manifest"], keep_default_na=False)
    for name in ("original_path", "tampered_path", "mask_path"):
        frame[name] = frame[name].str.replace("\\", "/", regex=False)
    totals = frame["tamper_type"].value_counts().to_dict()
    if totals != EXPECTED_CATEGORIES:
        raise ValueError(f"Unexpected tamper categories or totals: {totals}")
    problems = []
    for row in frame.itertuples(index=False):
        try:
            with Image.open(root / row.tampered_path) as image:
                if image.format != "JPEG" or image.mode not in {"RGB", "L"}:
                    problems.append(row.sample_key)
                image.verify()
        except (OSError, ValueError):
            problems.append(row.sample_key)
    duplicate_keys = frame.loc[frame["sample_key"].duplicated(keep=False), "sample_key"].tolist()
    # The dataset does not ship confirmed source IDs in the shared manifest.
    # A numeric prefix before _cut is recorded as a heuristic only.
    derived = frame["sample_id"].map(lambda name: re.sub(r"_cut_\d+.*$", "", name, flags=re.I))
    heuristic_overlap = (
        frame.assign(source_hint=derived).groupby("source_hint")["split"].nunique().gt(1)
    )
    frame["source_document_id"] = ""
    confirmed_overlap = []
    if source_metadata:
        metadata = pd.read_csv(source_metadata, dtype=str, keep_default_na=False)
        columns = ["sample_key", "source_document_id", "donor_document_id"]
        if not set(columns).issubset(metadata.columns) or metadata["sample_key"].duplicated().any():
            raise ValueError("Source metadata requires unique keys plus source and donor document IDs.")
        if not set(metadata["sample_key"]).issubset(frame["sample_key"]):
            raise ValueError("Source metadata does not match the audited sample keys.")
        frame = frame.drop(columns="source_document_id").merge(
            metadata[columns], on="sample_key", how="left", validate="one_to_one"
        ).fillna({"source_document_id": "", "donor_document_id": ""})
        documents = frame.melt(id_vars="split", value_vars=columns[1:], value_name="document")
        groups = documents[documents["document"] != ""].groupby("document")["split"].nunique()
        confirmed_overlap = groups[groups > 1].index.tolist()
    combined = pd.concat([
        frame[["split", "sample_key", "original_sha256"]].rename(columns={"original_sha256": "hash"}),
        frame[["split", "sample_key", "tampered_sha256"]].rename(columns={"tampered_sha256": "hash"}),
    ])
    overlap = combined.groupby("hash")["split"].nunique().gt(1)
    cross_split_samples = sorted(set(combined.loc[combined["hash"].isin(overlap[overlap].index), "sample_key"]))
    repeated_tampered = frame.loc[frame["tampered_sha256"].duplicated(keep=False), "sample_key"].tolist()
    report = {
        "invalid_jpeg": problems,
        "duplicate_keys": duplicate_keys,
        "cross_split_hash_samples": cross_split_samples,
        "repeated_tampered_hash_samples": repeated_tampered,
        "cross_split_source_hints": heuristic_overlap[heuristic_overlap].index.tolist(),
        "confirmed_cross_split_source_or_donor_ids": confirmed_overlap,
        "donor_metadata": str(source_metadata) if source_metadata else "unavailable",
    }
    write_json(output / "dataset_integrity.json", report)
    if (not audit["Valid"].eq(audit["Expected"]).all()
            or audit[["Missing/corrupt", "Invalid size", "Empty masks"]].to_numpy().any()
            or problems or duplicate_keys or cross_split_samples or confirmed_overlap):
        raise ValueError(f"V02 integrity gate failed. See {paths['audit']} and dataset_integrity.json.")
    if shared_assets:
        shared = Path(shared_assets)
        comparison_columns = ["original_sha256", "tampered_sha256", "mask_sha256"]
        template = pd.read_csv(shared / paths["manifest"].name).set_index("sample_key")
        audited = frame.set_index("sample_key")
        if not template[comparison_columns].sort_index().equals(audited[comparison_columns].sort_index()):
            raise ValueError("Shared manifest hashes differ from the mounted dataset.")
        test_keys = set(frame.loc[frame["split"] == "test", "sample_key"])
        for name, count in (("representative_ids", None), ("benchmark_ids", 100)):
            src = shared / paths[name].name
            selected = pd.read_csv(src)
            if (selected["sample_key"].duplicated().any()
                    or not set(selected["sample_key"]).issubset(test_keys)
                    or (count is not None and len(selected) != count)):
                raise ValueError(f"Invalid shared selected IDs: {src}")
            if count is None:
                categories = frame.set_index("sample_key").loc[selected["sample_key"], "tamper_type"]
                sizes = categories.value_counts()
                if set(sizes.index) != set(EXPECTED_CATEGORIES) or not sizes.between(3, 5).all():
                    raise ValueError("Expected 3–5 shared representative IDs per tampering category.")
            copy2(src, paths[name])
    frame.to_csv(paths["manifest"], index=False)
    return frame, paths


def read_mask(path):
    with Image.open(path) as image:
        return (np.array(image.convert("L")) > 127).astype(np.int64)


class TamperedDataset(torch.utils.data.Dataset):
    def __init__(self, root, frame, split):
        if split not in {"train", "val"}:
            raise ValueError("Training dataset only supports train or val.")
        self.root = Path(root)
        self.rows = list(frame.loc[frame["split"] == split].itertuples(index=False))
        self._raw_cache = {}
        self._base_cache = {}

    def __len__(self):
        return len(self.rows)

    def _raw_item(self, index):
        cached = self._raw_cache.get(index)
        if cached is not None:
            return cached
        row = self.rows[index]
        data = (self.root / row.tampered_path).read_bytes()
        mask = read_mask(self.root / row.mask_path).astype(np.uint8)
        cached = (data, mask)
        self._raw_cache[index] = cached
        return cached

    def __getitem__(self, index):
        data, mask = self._raw_item(index)
        return data, mask.astype(np.int64)

    def decode(self, index, quality=None):
        data, mask = self._raw_item(index)
        if quality is None:
            cached = self._base_cache.get(index)
            if cached is None:
                features = extract_features(data)
                if features.rgb.shape[:2] != (512, 512) or mask.shape != (512, 512):
                    raise ValueError("Vietnam V02 model inputs must be 512×512.")
                cached = (features.rgb, features.bins, features.qtable[None])
                self._base_cache[index] = cached
            rgb, bins, qtable = cached
            return rgb, bins, qtable, mask.astype(np.int64)
        return decode_sample((data, mask.astype(np.int64)), quality)


def decode_sample(item, quality=None):
    data, mask = item
    if quality is not None:
        data = reencode_jpeg(data, quality)
    features = extract_features(data)
    if features.rgb.shape[:2] != (512, 512) or mask.shape != (512, 512):
        raise ValueError("Vietnam V02 model inputs must be 512×512.")
    return features.rgb, features.bins[:512, :512], features.qtable[None], mask
