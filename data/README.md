# Datasets

Keep dataset files outside Git. Record the actual downloaded version and its
checksums before publishing experiment results; a dataset name alone is not a
version identifier.

## DocTamper

Source: https://www.kaggle.com/datasets/dinmkeljiame/doctamper/data

The reproduction notebook downloads the version 1 evaluation LMDB files into
`MyDrive/DocTamper/data/`, then copies them to the Colab local disk:

```text
DocTamperV1-TestingSet/data.mdb
DocTamperV1-FCD/data.mdb
DocTamperV1-SCD/data.mdb
```

TrainingSet is not needed by the current reproduction notebook.

## Vietnamese documents

Source: https://www.kaggle.com/datasets/thaihon39/vietnam-document-forgery-v02

The Vietnamese notebook expects a ZIP in
`MyDrive/DTD_VN_Project/data/`. Provide only the intended dataset ZIP there:
the current notebook selects the first matching ZIP. It searches the extracted
directory for this existing structure:

```text
<dataset-root>/
  <train|val|test>/
    <Generation|CopyMove|Splicing>/
      originals/<name>.jpg
      tampered/<name>.jpg
      roi_mask/<name>.jpg
```

## Verified local manifest

`vietnam_v02_manifest.csv` records 4,607 samples in the existing fixed splits:
2,973 Train, 819 Validation and 815 Test. Do not re-split them.
The dataset audit, distribution and representative/benchmark sample IDs are
stored alongside the manifest. Keep actual image and mask files outside Git.

Manifest SHA-256:
`9ee03b7ab70657ee20170a1d998bb314a82d48ef8292cd24aca9d6a021fe5f4f`.

The Vietnamese Kaggle URL above returned HTTP 404 during retraining preparation.
A verified local copy was used; arrange access to that dataset copy before a new
run rather than assuming the public download still works. Configure local roots
in `configs/retrain_sources.local.json` following the example file; machine paths
and credentials stay outside Git.

Original images are reserved for visual reference and leakage audits under the
main protocol. Source-document identifiers alone do not establish donor-level
leakage safety where donor metadata is unavailable. See the
[experiment protocol](../docs/experiment_protocol.md).
