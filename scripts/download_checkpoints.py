#!/usr/bin/env python3
"""Download and verify DocTamper (DTD) and multi-model checkpoints from Google Drive."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import re
import sys
import urllib.request

DEFAULT_GDRIVE_FOLDER_URL = (
    "https://drive.google.com/drive/folders/1W7VlK9L3gSCdBUc6j-KPJPDrw5293ahe?usp=drive_link"
)

# Official SHA-256-verified DTD artifacts
DTD_ARTIFACTS: tuple[dict[str, str], ...] = (
    {
        "name": "vph_imagenet.pt",
        "relpath": "vph_imagenet.pt",
        "gdrive_id": "1t1dzZvIZSHk9lQo0pEl87CZk7gdOfSXN",
        "sha256": "f4e99cbcbd5f17a0004278a57e3ff199a0de7189345d7e6924e104710d602898",
    },
    {
        "name": "swin_imagenet.pt",
        "relpath": "swin_imagenet.pt",
        "gdrive_id": "11RFruGlabokfgqteNleKotNLwopnt-GE",
        "sha256": "1436a2d793dbbb74c9578a68e52d0e7deaa3f305560a34d287a8e4edc866b245",
    },
    {
        "name": "dtd_doctamper.pth",
        "relpath": "dtd_doctamper.pth",
        "gdrive_id": "1xfnkjdxtUwP_tpfALcLSIVqXNaLjwX3m",
        "sha256": "81291d19e0c92fd56a8e76f422114a9c6bc6f67f4ac03a0facc18a045894a8c1",
    },
    {
        "name": "run_01_dtd_cltd_weighted/best.pth",
        "relpath": "dtd/run_01_dtd_cltd_weighted/best.pth",
        "gdrive_id": "1TEUe20j_ks3hkPndOOK_1NM7UZVofjcQ",
        "sha256": "e431e5711eead01cc95032912882746d93a886fe033a27d774ea0e8bb67f7c25",
    },
)

# Backwards-compatible alias for any external callers importing ARTIFACTS
ARTIFACTS = DTD_ARTIFACTS

# Optional known SHA-256 checksums for multi-model Drive checkpoints (verified when matched)
KNOWN_FOLDER_SHA256: dict[str, str] = {
    "swin_uper/run_01_swin_uper_tuned/best.pth": (
        "7bf0390a1a4c216f7dd0dd8bc6e69728f76b637fc4fcbd310a3304964b5ec608"
    ),
    "mvss_net/best.pth": (
        "3b62699d132cd8bc3612cd174449ed870ca322546f4ba3897b31d38b7a73c26d"
    ),
    "pscc_net/run_01_pscc_finetune/best.pth": (
        "f5e7387d8f3365dc4b3648b6b0126f69e36d9adcdfaff143b9456ba30aae0eb8"
    ),
}

# Normalize top-level Drive directory names to canonical model_id folder names
FOLDER_NAME_MAP: dict[str, str] = {
    "swin-uper": "swin_uper",
    "swin_uper": "swin_uper",
    "catnet": "catnet",
    "cat-net": "catnet",
    "mvss_net": "mvss_net",
    "mvss-net": "mvss_net",
    "pscc_net": "pscc_net",
    "pscc-net": "pscc_net",
    "dtd": "dtd",
}

ALLOWED_CHECKPOINT_EXTS = {".pth", ".pt", ".ckpt", ".safetensors", ".json"}


def sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def extract_gdrive_folder_id(folder_url_or_id: str) -> str:
    raw = folder_url_or_id.strip()
    m = re.search(r"/folders/([A-Za-z0-9_-]+)", raw)
    if m:
        return m.group(1)
    m = re.search(r"[?&]id=([A-Za-z0-9_-]+)", raw)
    if m:
        return m.group(1)
    if re.fullmatch(r"[A-Za-z0-9_-]{15,}", raw):
        return raw
    raise ValueError(f"Cannot extract Google Drive folder ID from: {folder_url_or_id!r}")


def _normalize_drive_relpath(parts: list[str]) -> Path:
    """Normalize Drive folder paths to repo checkpoint conventions."""
    if not parts:
        return Path()
    top = FOLDER_NAME_MAP.get(parts[0].strip().lower(), parts[0].strip())
    rest = [p.strip() for p in parts[1:]]
    # Map Swin-Uper/best.pth -> swin_uper/run_01_swin_uper_tuned/best.pth
    if top == "swin_uper" and len(rest) == 1 and rest[0] == "best.pth":
        return Path("swin_uper") / "run_01_swin_uper_tuned" / "best.pth"
    return Path(top, *rest)


def _list_gdrive_folder_recursive(
    folder_id: str,
    prefix_parts: list[str] | None = None,
    timeout: int = 20,
) -> list[dict[str, str]]:
    """List files recursively inside a public Google Drive folder via embeddedfolderview."""
    prefix = list(prefix_parts or [])
    url = f"https://drive.google.com/embeddedfolderview?id={folder_id}#list"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        html = resp.read().decode("utf-8", errors="ignore")

    entries = re.findall(
        r'id="entry-([^"]+)".*?href="([^"]+)".*?class="flip-entry-title">([^<]+)<',
        html,
        flags=re.S,
    )
    discovered: list[dict[str, str]] = []
    for entry_id, href, title in entries:
        clean_title = title.strip()
        if "/folders/" in href:
            sub_items = _list_gdrive_folder_recursive(entry_id, prefix + [clean_title], timeout=timeout)
            if not sub_items:
                print(f"[INFO] Google Drive subfolder '{'/'.join(prefix + [clean_title])}' is empty; skipping.")
            discovered.extend(sub_items)
        else:
            relpath = _normalize_drive_relpath(prefix + [clean_title])
            discovered.append(
                {
                    "gdrive_id": entry_id,
                    "drive_path": "/".join(prefix + [clean_title]),
                    "relpath": relpath.as_posix(),
                    "filename": clean_title,
                }
            )
    return discovered


def _download_with_gdown(gdrive_id: str, dest: Path, expected_sha256: str | None = None) -> bool:
    import gdown  # type: ignore

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_dest = dest.with_suffix(dest.suffix + ".part")
    if tmp_dest.exists():
        tmp_dest.unlink()

    print(f"[DOWNLOAD] {dest} (Google Drive ID: {gdrive_id})...")
    out = gdown.download(id=gdrive_id, output=str(tmp_dest), quiet=False)
    if not out or not tmp_dest.is_file() or tmp_dest.stat().st_size == 0:
        tmp_dest.unlink(missing_ok=True)
        print(f"[ERROR] Failed to download {dest} (id={gdrive_id})", file=sys.stderr)
        return False

    actual = sha256_file(tmp_dest)
    if expected_sha256 is not None and actual != expected_sha256:
        tmp_dest.unlink(missing_ok=True)
        print(
            f"[ERROR] {dest} failed SHA-256 check "
            f"(got {actual}, expected {expected_sha256})",
            file=sys.stderr,
        )
        return False

    os.chmod(tmp_dest, 0o644)
    tmp_dest.replace(dest)
    print(f"[OK] Saved {dest} (SHA-256: {actual[:12]}...)")
    return True


def ensure_dtd_checkpoints(
    checkpoints_dir: Path,
    force: bool = False,
    dry_run: bool = False,
) -> int:
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    missing_or_bad: list[dict[str, str]] = []

    for item in DTD_ARTIFACTS:
        dest = checkpoints_dir / item["relpath"]
        if not force and dest.is_file():
            actual = sha256_file(dest)
            if actual == item["sha256"]:
                print(f"[OK] {item['relpath']} (SHA-256 verified: {actual[:12]}...)")
                continue
            print(
                f"[WARN] {item['relpath']} SHA-256 mismatch "
                f"(got {actual[:12]}..., expected {item['sha256'][:12]}...); re-downloading."
            )
        missing_or_bad.append(item)

    if not missing_or_bad:
        print("[READY] All 4 DTD weight files are present and verified.")
        return 0

    if dry_run:
        for item in missing_or_bad:
            print(f"[DRY-RUN] Would download DTD artifact: {item['relpath']} (id={item['gdrive_id']})")
        return 0

    try:
        import gdown  # type: ignore  # noqa: F401
    except ImportError:
        print("[ERROR] gdown is required to download checkpoints (pip install gdown).", file=sys.stderr)
        return 1

    for item in missing_or_bad:
        dest = checkpoints_dir / item["relpath"]
        ok = _download_with_gdown(item["gdrive_id"], dest, expected_sha256=item["sha256"])
        if not ok:
            return 1

    print("[READY] All 4 DTD weight files are present and verified.")
    return 0


def sync_gdrive_folder(
    folder_url: str,
    checkpoints_dir: Path,
    force: bool = False,
    include_last: bool = False,
    dry_run: bool = False,
) -> int:
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    folder_id = extract_gdrive_folder_id(folder_url)
    print(f"[INFO] Scanning Google Drive checkpoints folder (id={folder_id})...")

    try:
        items = _list_gdrive_folder_recursive(folder_id)
    except Exception as err:
        print(f"[WARN] Direct Drive folder listing failed ({err}); attempting gdown fallback...")
        if dry_run:
            return 1
        try:
            import gdown  # type: ignore

            gdown.download_folder(
                id=folder_id,
                output=str(checkpoints_dir),
                quiet=False,
                remaining_ok=True,
                skip_existing=not force,
            )
            return 0
        except Exception as fallback_err:
            print(f"[ERROR] Google Drive folder download failed: {fallback_err}", file=sys.stderr)
            return 1

    selected: list[dict[str, str]] = []
    for item in items:
        fname = item["filename"]
        ext = Path(fname).suffix.lower()
        if ext not in ALLOWED_CHECKPOINT_EXTS:
            continue
        if not include_last and (fname == "last.pth" or fname.startswith("epoch_")):
            print(f"[SKIP] Training-resume checkpoint skipped by default: {item['drive_path']}")
            continue
        selected.append(item)

    if not selected:
        print("[INFO] No eligible checkpoint files found in Google Drive folder.")
        return 0

    to_download: list[dict[str, str]] = []
    for item in selected:
        dest = checkpoints_dir / item["relpath"]
        expected_sha = KNOWN_FOLDER_SHA256.get(item["relpath"])
        if not force and dest.is_file() and dest.stat().st_size > 0:
            if expected_sha is not None:
                actual = sha256_file(dest)
                if actual == expected_sha:
                    print(f"[OK] {item['relpath']} (SHA-256 verified: {actual[:12]}...)")
                    continue
                print(f"[WARN] {item['relpath']} SHA-256 mismatch; re-downloading.")
            else:
                print(f"[OK] {item['relpath']} (already present, {dest.stat().st_size / 1024**2:.1f} MB)")
                continue
        to_download.append(item)

    if not to_download:
        print("[READY] All Google Drive folder checkpoints are already present.")
        return 0

    if dry_run:
        for item in to_download:
            print(
                f"[DRY-RUN] Would download Drive file: {item['drive_path']} -> "
                f"{item['relpath']} (id={item['gdrive_id']})"
            )
        return 0

    try:
        import gdown  # type: ignore  # noqa: F401
    except ImportError:
        print("[ERROR] gdown is required to download checkpoints (pip install gdown).", file=sys.stderr)
        return 1

    for item in to_download:
        dest = checkpoints_dir / item["relpath"]
        expected_sha = KNOWN_FOLDER_SHA256.get(item["relpath"])
        ok = _download_with_gdown(item["gdrive_id"], dest, expected_sha256=expected_sha)
        if not ok:
            return 1

    print(f"[READY] Synced {len(to_download)} checkpoint file(s) from Google Drive folder.")
    return 0


def ensure_checkpoints(
    checkpoints_dir: Path,
    force: bool = False,
    gdrive_folder_url: str | None = DEFAULT_GDRIVE_FOLDER_URL,
    include_dtd: bool = True,
    include_last: bool = False,
    dry_run: bool = False,
) -> int:
    if include_dtd:
        rc = ensure_dtd_checkpoints(checkpoints_dir, force=force, dry_run=dry_run)
        if rc != 0:
            return rc

    if gdrive_folder_url:
        rc = sync_gdrive_folder(
            folder_url=gdrive_folder_url,
            checkpoints_dir=checkpoints_dir,
            force=force,
            include_last=include_last,
            dry_run=dry_run,
        )
        if rc != 0:
            return rc

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download and verify DocTamper (DTD) and shared Google Drive checkpoints."
    )
    parser.add_argument(
        "--checkpoints-dir",
        type=Path,
        default=Path(os.environ.get("DOCTAMPER_CHECKPOINTS_DIR", "checkpoints")),
        help="Target checkpoints directory (default: $DOCTAMPER_CHECKPOINTS_DIR or ./checkpoints)",
    )
    parser.add_argument(
        "--gdrive-folder-url",
        default=os.environ.get("CHECKPOINTS_GDRIVE_FOLDER_URL", DEFAULT_GDRIVE_FOLDER_URL),
        help="Shared Google Drive folder URL/ID containing multi-model checkpoints (empty to disable).",
    )
    parser.add_argument(
        "--skip-dtd",
        action="store_true",
        default=os.environ.get("DOWNLOAD_DTD_CHECKPOINTS", "true").lower() in ("false", "0", "no"),
        help="Skip downloading the 4 official DTD checkpoints.",
    )
    parser.add_argument(
        "--include-last",
        action="store_true",
        default=os.environ.get("DOWNLOAD_INCLUDE_LAST", "false").lower() in ("true", "1", "yes"),
        help="Also download training-resume last.pth / epoch_*.pth files from Drive folder.",
    )
    parser.add_argument("--force", action="store_true", help="Re-download all files even if present.")
    parser.add_argument("--dry-run", action="store_true", help="List files that would be downloaded without writing.")
    args = parser.parse_args()

    return ensure_checkpoints(
        checkpoints_dir=args.checkpoints_dir,
        force=args.force,
        gdrive_folder_url=args.gdrive_folder_url or None,
        include_dtd=not args.skip_dtd,
        include_last=args.include_last,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    raise SystemExit(main())
