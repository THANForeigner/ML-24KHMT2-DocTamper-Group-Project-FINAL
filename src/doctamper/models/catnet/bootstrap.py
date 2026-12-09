"""Kaggle assets, environment diagnostics and provenance."""

from hashlib import file_digest
from importlib.metadata import version
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from urllib.parse import quote
from urllib.request import urlopen, urlretrieve

from .model import UPSTREAM_COMMIT

UPSTREAM = "https://github.com/mjkwon2021/CAT-Net"
OFFICIAL_CHECKPOINT_ID = "1anexqI_JlkO41wx7MgkRLf34VnpIzPw"
OFFICIAL_URL = f"https://drive.google.com/uc?id={OFFICIAL_CHECKPOINT_ID}"
CHECKPOINT_NAME = "CAT_full_v2.pth.tar"
CHECKPOINT_MIRROR = (
    "https://huggingface.co/jtz18/CAT-NET/resolve/"
    "2ced5df408b6e74ee83aa7f95c0792045fae4efc/CAT_full_v2.pth.tar"
)
MIRROR_SHA256 = "f82aaafdd1142775231feedcea0bb7027f7370561d9e8d107465454001865989"
OFFICIAL_BAIDU_MD5 = "9dc26ce76ec37bcb4ab47faaad3f3b85"
OFFICIAL_BAIDU_SIZE = 915503873
SOURCE_HASHES = {
    "lib/models/network_CAT.py": "7177d18a814d6eb55f43eee77aa652f5c9983ecbfc1d392f55a7261339ffc00f",
    "experiments/CAT_full.yaml": "81210f5f283504549d4e15a162bda453caea8b1692022d816a46bcc5427ed95d",
}


def sha256(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def prepare_source(work, source=None, online=True):
    root = Path(source) if source else Path(work) / "upstream"
    for name, expected in SOURCE_HASHES.items():
        path = root / name
        if not path.is_file() and online and source is None:
            path.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://raw.githubusercontent.com/mjkwon2021/CAT-Net/{UPSTREAM_COMMIT}/{quote(name)}"
            tmp = path.with_suffix(path.suffix + ".part")
            urlretrieve(url, tmp)
            if sha256(tmp) != expected:
                raise RuntimeError(f"Hash mismatch for upstream {name}")
            tmp.replace(path)
        if not path.is_file() or sha256(path) != expected:
            raise RuntimeError(f"Missing or mismatched pinned source: {path}")
    return root


def prepare_checkpoint(work, source=None, expected_hash=None, online=True):
    if source:
        path = Path(source)
        if not expected_hash:
            raise ValueError("Supply the independently recorded official checkpoint SHA-256.")
        origin = str(path)
    elif online:
        import gdown

        path = Path(work) / CHECKPOINT_NAME
        origin = OFFICIAL_URL
        if not path.exists():
            tmp = path.with_suffix(".part")
            if not gdown.download(id=OFFICIAL_CHECKPOINT_ID, output=str(tmp), quiet=False):
                raise RuntimeError("Download from the official Drive folder failed.")
            if expected_hash and sha256(tmp) != expected_hash.lower():
                raise RuntimeError("Official checkpoint did not match the expected SHA-256.")
            tmp.replace(path)
    else:
        raise ValueError("Attach the official checkpoint and provide its SHA-256 for offline use.")
    actual_hash = sha256(path)
    if expected_hash and actual_hash != expected_hash.lower():
        raise RuntimeError("Official checkpoint did not match the expected SHA-256.")
    return path, {"source": origin, "sha256": actual_hash, "size_bytes": path.stat().st_size}


def verify_public_mirror(work):
    """Cross-check a pinned mirror against the publisher's independently listed Baidu asset."""
    destination = Path(work) / CHECKPOINT_NAME
    tmp = destination.with_suffix(".mirror.part")
    try:
        with urlopen(CHECKPOINT_MIRROR, timeout=60) as response, tmp.open("wb") as stream:
            shutil.copyfileobj(response, stream, length=4 << 20)
        if tmp.stat().st_size != OFFICIAL_BAIDU_SIZE or sha256(tmp) != MIRROR_SHA256:
            raise ValueError("Candidate has a size or SHA-256 mismatch.")
        with tmp.open("rb") as stream:
            actual_md5 = file_digest(stream, "md5").hexdigest()
        if actual_md5 != OFFICIAL_BAIDU_MD5:
            raise ValueError("Candidate MD5 does not match the publisher's Baidu asset. Refusing to load.")
        tmp.replace(destination)
    finally:
        tmp.unlink(missing_ok=True)
    record = {"source": CHECKPOINT_MIRROR, "sha256": MIRROR_SHA256, "size_bytes": OFFICIAL_BAIDU_SIZE,
              "official_baidu_md5": actual_md5}
    write_json(Path(work) / "checkpoint_provenance.json", record)
    return destination, record


def environment(work):
    import psutil
    import torch

    work = Path(work)
    available = torch.cuda.is_available()
    return {
        "platform": platform.platform(),
        "python": sys.version,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu_count": torch.cuda.device_count(),
        "gpus": [
            {"name": p.name, "vram_bytes": p.total_memory}
            for p in (torch.cuda.get_device_properties(i) for i in range(torch.cuda.device_count()))
        ] if available else [],
        "ram_bytes": psutil.virtual_memory().total,
        "disk_free_bytes": shutil.disk_usage(work).free,
        "packages": {name: version(name) for name in ("numpy", "Pillow", "PyYAML", "jpegio", "pandas")},
    }


def save_environment(work):
    data = environment(work)
    write_json(Path(work) / "environment.json", data)
    with (Path(work) / "dependency-lock.txt").open("w", encoding="utf-8") as stream:
        subprocess.run([sys.executable, "-m", "pip", "freeze"], check=True, stdout=stream)
    return data
