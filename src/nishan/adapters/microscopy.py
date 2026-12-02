from __future__ import annotations

from pathlib import Path
from typing import Any

import daftar
import numpy as np

from nishan.adapters.base import ModalityAdapter
from nishan.adapters.utils import (
    TARGET_SIZE,
    norm_window,
    save_letterbox_png,
    sha256_path,
)
from nishan.schema import CaseBundle, Modality, TextArtifact, VisualUnit

_TIFF_SUFFIXES = (".tif", ".tiff", ".ome.tif", ".ome.tiff")


def _parse_tiff_array(path: Path) -> tuple[np.ndarray, bool, dict[str, Any]]:
    """Load TIFF/OME-TIFF into (Z, C, Y, X), keeping only safe numeric technical metadata."""
    import tifffile

    with tifffile.TiffFile(str(path)) as tif:
        series = tif.series[0]
        raw = np.asarray(series.asarray())
        axes = str(series.axes).upper()

    orig_shape = list(raw.shape)
    orig_dtype = str(raw.dtype)

    # Collapse time/sample extra singleton axes if present
    while raw.ndim > 4:
        raw = raw[0]
        axes = axes[1:] if len(axes) > raw.ndim else axes

    # Detect uint8 3-channel RGB brightfield/histopathology slides
    is_rgb_brightfield = (
        raw.dtype == np.uint8
        and raw.ndim == 3
        and raw.shape[-1] in (3, 4)
        and (axes.endswith(("S", "C")) or axes == "YXS")
    )

    if is_rgb_brightfield:
        rgb = raw[:, :, :3]
        zcyx = np.transpose(rgb, (2, 0, 1))[np.newaxis, ...]  # (1, 3, Y, X)
    elif raw.ndim == 2:
        zcyx = raw[np.newaxis, np.newaxis, ...]  # (1, 1, Y, X)
    elif raw.ndim == 3:
        if axes in ("CYX", "SYX") or (axes == "ZYX" and raw.shape[0] <= 4 and raw.shape[1] > 64):
            if axes in ("CYX", "SYX"):
                zcyx = raw[np.newaxis, ...]  # (1, C, Y, X)
            else:
                zcyx = raw[:, np.newaxis, ...]  # (Z, 1, Y, X)
        elif axes in ("YXC", "YXS"):
            zcyx = np.transpose(raw, (2, 0, 1))[np.newaxis, ...]
        else:
            zcyx = raw[:, np.newaxis, ...]  # (Z, 1, Y, X)
    elif raw.ndim == 4:
        if axes == "ZCYX":
            zcyx = raw
        elif axes == "CZYX":
            zcyx = np.transpose(raw, (1, 0, 2, 3))
        elif axes in ("ZYXC", "ZYXS"):
            zcyx = np.transpose(raw, (0, 3, 1, 2))
        else:
            zcyx = raw
    else:
        raise ValueError(f"Unsupported microscopy array shape {raw.shape} (axes={axes})")

    meta: dict[str, Any] = {
        "source_format": "ome_tiff" if ".ome." in path.name.lower() else "tiff",
        "original_shape": orig_shape,
        "original_axes": axes,
        "original_dtype": orig_dtype,
        "normalized_zcyx_shape": list(zcyx.shape),
        "is_rgb_brightfield": is_rgb_brightfield,
        "operator_metadata_scrubbed": True,
    }
    return zcyx, is_rgb_brightfield, meta


def _compute_channel_bounds(zcyx: np.ndarray) -> list[tuple[float, float]]:
    bounds: list[tuple[float, float]] = []
    for c in range(zcyx.shape[1]):
        ch = zcyx[:, c, :, :].astype(np.float32)
        nonzero = ch[ch > 0]
        ref = nonzero if nonzero.size > 0 else ch
        p_low = float(np.percentile(ch, 1.0))
        p_high = float(np.percentile(ref, 99.9))
        if p_high <= p_low:
            p_low, p_high = float(ch.min()), float(ch.max())
        bounds.append((p_low, p_high))
    return bounds


def _cyx_to_rgb(
    cyx: np.ndarray,
    is_rgb_brightfield: bool,
    bounds: list[tuple[float, float]],
) -> np.ndarray:
    if is_rgb_brightfield:
        return np.transpose(cyx[:3], (1, 2, 0)).astype(np.uint8)

    n_c, h, w = cyx.shape
    if n_c == 1:
        g = norm_window(cyx[0], bounds[0][0], bounds[0][1])
        return np.stack([g, g, g], axis=-1)

    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    for c_idx in range(min(n_c, 3)):
        rgb[:, :, c_idx] = norm_window(
            cyx[c_idx], bounds[c_idx][0], bounds[c_idx][1]
        )
    return rgb


def _tile_score(tile_rgb: np.ndarray, is_rgb_brightfield: bool) -> float:
    gray = tile_rgb.mean(axis=-1)
    std = float(np.std(gray))
    mean = float(np.mean(gray))
    if is_rgb_brightfield:
        # Reject blank white glass background or dead black borders
        if mean > 242.0 and std < 8.0:
            return 0.0
        if mean < 8.0 and std < 5.0:
            return 0.0
        return std * (1.0 + max(0.0, (245.0 - mean) / 245.0))
    return std


class MicroscopyAdapter(ModalityAdapter):
    """Ingests confocal OME-TIFF Z-stacks and tiled brightfield/WSI slides."""

    modality = Modality.MICROSCOPY

    def can_handle(self, source_path: Path) -> bool:
        if not source_path.is_file():
            return False
        name = source_path.name.lower()
        return name.endswith(_TIFF_SUFFIXES)

    def ingest(
        self,
        source_path: Path,
        workspace_dir: Path,
        case_id: str | None = None,
        max_units: int = 16,
    ) -> CaseBundle:
        src_hash = sha256_path(source_path)
        cid = case_id or f"micro-{src_hash[:10]}"
        case_dir = workspace_dir / "cases" / cid

        params = {
            "modality": self.modality.value,
            "max_units": max_units,
            "target_size": TARGET_SIZE,
            "case_id": cid,
        }

        with daftar.track("nishan.ingest.microscopy", params=params, seed=0) as run:
            run.add_input(str(source_path))
            zcyx, is_rgb_brightfield, meta = _parse_tiff_array(source_path)
            n_z, n_c, height, width = zcyx.shape
            bounds = [] if is_rgb_brightfield else _compute_channel_bounds(zcyx)
            window_spec = (
                "native_uint8_rgb_brightfield"
                if is_rgb_brightfield
                else "per_channel_percentile_1_99.9"
            )

            units: list[VisualUnit] = []
            needs_tiling = (height > TARGET_SIZE or width > TARGET_SIZE) and n_z == 1

            if needs_tiling:
                full_rgb = _cyx_to_rgb(zcyx[0], is_rgb_brightfield, bounds)
                candidates: list[tuple[float, int, int, int, int, np.ndarray]] = []
                for y0 in range(0, height, TARGET_SIZE):
                    for x0 in range(0, width, TARGET_SIZE):
                        y1 = min(height, y0 + TARGET_SIZE)
                        x1 = min(width, x0 + TARGET_SIZE)
                        patch = full_rgb[y0:y1, x0:x1]
                        score = _tile_score(patch, is_rgb_brightfield)
                        if score > 0.0:
                            candidates.append((score, y0, x0, y1, x1, patch))

                candidates.sort(key=lambda item: item[0], reverse=True)
                picked = candidates[:max_units]
                picked.sort(key=lambda item: (item[1], item[2]))

                for rank, (score, y0, x0, y1, x1, patch) in enumerate(picked):
                    rel_path = Path("units") / f"tile_{rank:02d}_y{y0}_x{x0}.png"
                    img_hash = save_letterbox_png(patch, case_dir / rel_path, size=TARGET_SIZE)
                    units.append(
                        VisualUnit(
                            unit_id=f"{cid}-t{rank:02d}-y{y0}-x{x0}",
                            modality=self.modality,
                            image_path=str(rel_path),
                            sha256=img_hash,
                            coords={
                                "kind": "wsi_tile",
                                "x0": x0,
                                "y0": y0,
                                "x1": x1,
                                "y1": y1,
                                "z_index": 0,
                                "order_rank": rank,
                                "foreground_score": round(score, 2),
                            },
                            window_spec=window_spec,
                            caption=(
                                f"Microscopy tile ({x0}:{x1}, {y0}:{y1}) of "
                                f"{width}x{height} slide ({window_spec})"
                            ),
                        )
                    )
                strategy = "tiled_2d_foreground"
            else:
                # 3D confocal Z-stack or compact 2D field: emit MIP (when Z>1) + Z planes
                rank = 0
                if n_z > 1 and max_units >= 2:
                    mip_cyx = zcyx.max(axis=0)
                    mip_rgb = _cyx_to_rgb(mip_cyx, is_rgb_brightfield, bounds)
                    rel_mip = Path("units") / "slice_00_mip.png"
                    mip_hash = save_letterbox_png(mip_rgb, case_dir / rel_mip, size=TARGET_SIZE)
                    units.append(
                        VisualUnit(
                            unit_id=f"{cid}-mip",
                            modality=self.modality,
                            image_path=str(rel_mip),
                            sha256=mip_hash,
                            coords={
                                "kind": "max_intensity_projection",
                                "z_range": [0, n_z - 1],
                                "n_channels": n_c,
                                "order_rank": rank,
                            },
                            window_spec=window_spec,
                            caption=(
                                f"Max-intensity projection across {n_z} Z-planes, "
                                f"{n_c} channel(s) ({window_spec})"
                            ),
                        )
                    )
                    rank += 1

                remaining = max(1, max_units - len(units))
                if n_z <= remaining:
                    z_indices = list(range(n_z))
                else:
                    z_indices = [
                        int(i) for i in np.linspace(0, n_z - 1, num=remaining, dtype=int)
                    ]

                for z_idx in z_indices:
                    z_rgb = _cyx_to_rgb(zcyx[z_idx], is_rgb_brightfield, bounds)
                    rel_path = Path("units") / f"slice_{rank:02d}_z{z_idx:04d}.png"
                    img_hash = save_letterbox_png(z_rgb, case_dir / rel_path, size=TARGET_SIZE)
                    units.append(
                        VisualUnit(
                            unit_id=f"{cid}-z{z_idx:04d}",
                            modality=self.modality,
                            image_path=str(rel_path),
                            sha256=img_hash,
                            coords={
                                "kind": "z_plane",
                                "z_index": z_idx,
                                "total_z": n_z,
                                "n_channels": n_c,
                                "order_rank": rank,
                            },
                            window_spec=window_spec,
                            caption=(
                                f"Confocal Z-plane {z_idx + 1}/{n_z} "
                                f"({n_c} channel(s), {width}x{height} px)"
                            ),
                        )
                    )
                    rank += 1
                strategy = "confocal_mip_and_zplanes"

            run.log_result("n_units_extracted", len(units))
            run.log_result("strategy", strategy)
            run_id = getattr(run, "run_id", None) or getattr(run, "id", None)

        summary_text = (
            f"De-identified microscopy dataset ({width}x{height} px, {n_z} Z-planes, "
            f"{n_c} channel(s), strategy={strategy}, window={window_spec}); "
            f"extracted {len(units)} visual units."
        )
        bundle = CaseBundle(
            case_id=cid,
            modality=self.modality,
            source_sha256=src_hash,
            phi_scrubbed=True,
            daftar_run_id=str(run_id) if run_id else None,
            units=units,
            texts=[
                TextArtifact(
                    artifact_id=f"{cid}-acq",
                    title=f"{cid} microscopy acquisition summary",
                    text=summary_text,
                    source_kind="acquisition_metadata",
                )
            ],
            metadata=meta | {"extraction_strategy": strategy},
        )
        bundle.save(case_dir)
        return bundle