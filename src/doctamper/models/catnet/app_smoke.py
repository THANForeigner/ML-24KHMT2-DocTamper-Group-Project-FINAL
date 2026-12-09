"""Standalone integration smoke tests backed by a real checkpoint."""

from io import BytesIO

import numpy as np
import pandas as pd
from PIL import Image

from .adapter import CATNetAdapter
from ..base import validate_probability_map


def run_application_smoke(upstream, checkpoint, image_bytes, device, output):
    adapter = CATNetAdapter(upstream).load(checkpoint, device)
    rows = []

    def record(name, expected, function):
        try:
            notes = function()
            rows.append({"Test case": name, "Expected": expected, "Status": "PASS", "Notes": notes})
        except Exception as exc:
            rows.append({"Test case": name, "Expected": expected, "Status": "FAIL", "Notes": str(exc)})

    record("Load outside notebook", "Standalone API", lambda: str(adapter.load_report))

    def jpeg():
        with Image.open(BytesIO(image_bytes)) as input_image:
            rgb = np.array(input_image.convert("RGB"))
        probability = validate_probability_map(adapter.predict_proba(image_bytes), rgb.shape[:2])
        mask = probability > 0.5
        overlay = np.where(mask[..., None], rgb.astype(np.float32) * 0.55 + [114.75, 0, 0], rgb)
        assert overlay.shape == rgb.shape
        return f"pred_area_pct={100 * mask.mean():.6f}"

    def png():
        with Image.open(BytesIO(image_bytes)) as input_image, BytesIO() as encoded:
            input_image.convert("RGB").save(encoded, "PNG")
            probability, warning = adapter.predict_with_warning(encoded.getvalue())
            validate_probability_map(probability, (input_image.height, input_image.width))
        assert warning and "QF=100" in warning
        return warning

    def tiled():
        with Image.open(BytesIO(image_bytes)) as input_image, BytesIO() as encoded:
            exif = Image.Exif()
            exif[274] = 6
            input_image.convert("RGB").resize((521, 384)).save(encoded, "JPEG", exif=exif)
            probability, _ = adapter.predict_with_warning(encoded.getvalue())
        validate_probability_map(probability, (521, 384))
        return "8×8-aligned tiles, EXIF rotated"

    def corrupt():
        try:
            adapter.predict_proba(b"invalid image")
        except (ValueError, OSError):
            return "Controlled decode error"
        raise AssertionError("Corrupt data unexpectedly accepted.")

    record("JPG upload", "Probability, mask, overlay and area", jpeg)
    record("PNG upload", "Shape and QF=100 warning", png)
    record("Large / non-square", "Shape and EXIF", tiled)
    record("Corrupt image", "Controlled error", corrupt)
    rows.append({"Test case": "Registry switch", "Expected": "Load selected model in website",
                 "Status": "NOT APPLICABLE", "Notes": "No deployed app registry in the project."})
    pd.DataFrame(rows).to_csv(output, index=False)
    return [row for row in rows if row["Status"] == "FAIL"]
