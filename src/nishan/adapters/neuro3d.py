from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import daftar
import numpy as np
from PIL import Image, ImageOps

from nishan.adapters.base import ModalityAdapter
from nishan.schema import CaseBundle, Modality, TextArtifact, VisualUnit

TARGET_SIZE = 896

# Safe non-identifying DICOM attributes allowed into metadata
_SAFE_DICOM_FIELDS = (
    "Modality",
    "BodyPartExamined",
    "SliceThickness",
    "PixelSpacing",
    "MagneticFieldStrength",
    "RepetitionTime",
    "EchoTime",
    "KVP",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_path(path: Path) -> str:
    if path.is_file():
        return _sha256_file(path)
    h = hashlib.sha256()
    for p in sorted(p for p in path.rglob("*") if p.is_file()):
        h.update(p.name.encode("utf-8"))
        h.update(_sha256_file(p).encode("ascii"))
    return h.hexdigest()


def _norm_window(slice_2d: np.ndarray, low: float, high: float) -> np.ndarray:
    clipped = np.clip(slice_2d.astype(np.float32), low, high)
    scaled = (clipped - low) / max(high - low, 1e-6)
    return (scaled * 255.0).round().astype(np.uint8)


def _ct_hu_to_rgb(slice_hu: np.ndarray) -> np.ndarray:
    """MedGemma 1.5 3-channel HU representation: wide / soft tissue / brain."""
    r = _norm_window(slice_hu, -1024.0, 1024.0)
    g = _norm_window(slice_hu, -135.0, 215.0)
    b = _norm_window(slice_hu, 0.0, 80.0)
    return np.stack([r, g, b], axis=-1)


def _percentile_to_rgb(slice_2d: np.ndarray, p_low: float, p_high: float) -> np.ndarray:
    gray = _norm_window(slice_2d, p_low, p_high)
    return np.stack([gray, gray, gray], axis=-1)


def _save_letterbox_png(rgb: np.ndarray, out_path: Path, size: int = TARGET_SIZE) -> str:
    img = Image.fromarray(rgb, mode="RGB")
    padded = ImageOps.pad(
        img,
        (size, size),
        method=Image.Resampling.BICUBIC,
        color=(0, 0, 0),
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    padded.save(out_path, format="PNG")
    return _sha256_file(out_path)


def _select_informative_indices(vol: np.ndarray, max_units: int) -> list[int]:
    """Skip near-empty end slices and sample evenly across the informative Z range."""
    z_dim = vol.shape[2]
    slice_std = np.array([float(np.std(vol[:, :, i])) for i in range(z_dim)])
    max_std = float(slice_std.max()) if z_dim > 0 else 0.0
    if max_std <= 1e-8:
        valid = list(range(z_dim))
    else:
        valid = [i for i, s in enumerate(slice_std) if s >= 0.05 * max_std]
        if not valid:
            valid = list(range(z_dim))

    if len(valid) <= max_units:
        return valid
    pick = np.linspace(0, len(valid) - 1, num=max_units, dtype=int)
    return [valid[i] for i in pick]


class Neuro3DAdapter(ModalityAdapter):
    modality = Modality.NEURO_3D

    def can_handle(self, source_path: Path) -> bool:
        if source_path.is_file():
            name = source_path.name.lower()
            return name.endswith((".nii", ".nii.gz", ".dcm"))
        if source_path.is_dir():
            return any(p.suffix.lower() == ".dcm" for p in source_path.iterdir())
        return False

    def _load_nifti(self, path: Path) -> tuple[np.ndarray, str, dict[str, Any]]:
        import nibabel as nib

        img = nib.as_closest_canonical(nib.load(str(path)))
        data = np.asarray(img.dataobj, dtype=np.float32)
        meta: dict[str, Any] = {
            "source_format": "nifti",
            "original_shape": list(data.shape),
            "zooms_mm": [float(z) for z in img.header.get_zooms()[:3]],
            "orientation": "RAS",
        }
        if data.ndim == 4:
            data = data.mean(axis=-1)
            meta["reduced_4d_to_mean"] = True
        if data.ndim != 3:
            raise ValueError(f"Expected 3D or 4D NIfTI volume, got shape {data.shape}")
        return data, "MR_OR_GENERIC", meta

    def _load_dicom_series(self, path: Path) -> tuple[np.ndarray, str, dict[str, Any]]:
        import pydicom

        files = [path] if path.is_file() else sorted(path.glob("*.dcm"))
        if not files:
            raise FileNotFoundError(f"No .dcm files found in {path}")

        datasets = [pydicom.dcmread(str(f)) for f in files]

        def _sort_key(ds: Any) -> float:
            if hasattr(ds, "ImagePositionPatient") and len(ds.ImagePositionPatient) == 3:
                return float(ds.ImagePositionPatient[2])
            return float(getattr(ds, "InstanceNumber", 0))

        datasets.sort(key=_sort_key)
        slices = []
        for ds in datasets:
            arr = ds.pixel_array.astype(np.float32)
            slope = float(getattr(ds, "RescaleSlope", 1.0))
            intercept = float(getattr(ds, "RescaleIntercept", 0.0))
            slices.append(arr * slope + intercept)

        vol = np.stack(slices, axis=-1)
        first = datasets[0]
        dicom_modality = str(getattr(first, "Modality", "UNKNOWN")).upper()

        # Copy ONLY explicit non-identifying technical attributes (zero PHI persisted)
        meta: dict[str, Any] = {
            "source_format": "dicom",
            "n_dicom_files": len(datasets),
            "shape": list(vol.shape),
        }
        for field in _SAFE_DICOM_FIELDS:
            val = getattr(first, field, None)
            if val is not None:
                meta[field] = str(val)
        return vol, dicom_modality, meta

    def ingest(
        self,
        source_path: Path,
        workspace_dir: Path,
        case_id: str | None = None,
        max_units: int = 16,
    ) -> CaseBundle:
        src_hash = _sha256_path(source_path)
        cid = case_id or f"neuro-{src_hash[:10]}"
        case_dir = workspace_dir / "cases" / cid

        params = {
            "modality": self.modality.value,
            "max_units": max_units,
            "target_size": TARGET_SIZE,
            "case_id": cid,
        }

        with daftar.track("nishan.ingest.neuro3d", params=params, seed=0) as run:
            run.add_input(str(source_path))

            if source_path.is_file() and source_path.name.lower().endswith(
                (".nii", ".nii.gz")
            ):
                vol, scan_modality, meta = self._load_nifti(source_path)
            else:
                vol, scan_modality, meta = self._load_dicom_series(source_path)

            indices = _select_informative_indices(vol, max_units=max_units)
            use_ct_hu = scan_modality == "CT"
            window_spec = (
                "ct_hu_rgb_[-1024..1024,-135..215,0..80]"
                if use_ct_hu
                else "volume_percentile_1_99.9"
            )

            nonzero = vol[vol != 0]
            ref = nonzero if nonzero.size > 0 else vol
            p_low = float(np.percentile(vol, 1.0))
            p_high = float(np.percentile(ref, 99.9))
            if p_high <= p_low:
                p_low, p_high = float(vol.min()), float(vol.max())

            units: list[VisualUnit] = []
            for rank, z_idx in enumerate(indices):
                raw_slice = np.rot90(vol[:, :, z_idx])
                rgb = (
                    _ct_hu_to_rgb(raw_slice)
                    if use_ct_hu
                    else _percentile_to_rgb(raw_slice, p_low, p_high)
                )
                rel_path = Path("units") / f"slice_{rank:02d}_z{z_idx:04d}.png"
                img_hash = _save_letterbox_png(
                    rgb, case_dir / rel_path, size=TARGET_SIZE
                )
                units.append(
                    VisualUnit(
                        unit_id=f"{cid}-z{z_idx:04d}",
                        modality=self.modality,
                        image_path=str(rel_path),
                        sha256=img_hash,
                        coords={
                            "axis": "axial",
                            "slice_index": int(z_idx),
                            "total_slices": int(vol.shape[2]),
                            "order_rank": rank,
                        },
                        window_spec=window_spec,
                        caption=(
                            f"Axial slice {z_idx + 1}/{vol.shape[2]} "
                            f"({scan_modality}, window={window_spec})"
                        ),
                    )
                )

            run.log_result("n_units_extracted", len(units))
            run.log_result("total_z_slices", int(vol.shape[2]))
            run_id = getattr(run, "run_id", None) or getattr(run, "id", None)

        summary_text = (
            f"De-identified 3D {scan_modality} volume with {vol.shape[2]} axial slices; "
            f"{len(units)} representative slices extracted using {window_spec}."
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
                    title=f"{cid} acquisition summary",
                    text=summary_text,
                    source_kind="acquisition_metadata",
                )
            ],
            metadata=meta | {"scan_modality": scan_modality, "selected_z": indices},
        )
        bundle.save(case_dir)
        return bundle