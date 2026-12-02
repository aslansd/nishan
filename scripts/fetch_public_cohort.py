from __future__ import annotations

import shutil
import urllib.request
from pathlib import Path

import mne
import nibabel as nib
import numpy as np

OUT_DIR = Path("public_cohort")
CELLS3D_URL = (
    "https://gitlab.com/scikit-image/data/-/raw/"
    "2cdc5ce89b334d28f06a58c9f0ca21aa6992a5ba/cells3d.tif"
)


def fetch_real_mri(out_dir: Path) -> None:
    from nilearn.datasets import load_mni152_template

    mri_dir = out_dir / "neuro3d"
    mri_dir.mkdir(parents=True, exist_ok=True)

    img = load_mni152_template(resolution=1)
    baseline_path = mri_dir / "mni152_baseline.nii.gz"
    nib.save(img, str(baseline_path))

    # Controlled follow-up: embed a focal hyperintense lesion in right frontal white matter
    data = np.asarray(img.dataobj, dtype=np.float32).copy()
    p99 = float(np.percentile(data[data > 0], 99.5))
    cx, cy, cz = (
        int(data.shape[0] * 0.62),
        int(data.shape[1] * 0.60),
        int(data.shape[2] * 0.52),
    )
    xx, yy, zz = np.ogrid[: data.shape[0], : data.shape[1], : data.shape[2]]
    lesion = ((xx - cx) / 10.0) ** 2 + ((yy - cy) / 10.0) ** 2 + ((zz - cz) / 9.0) ** 2 <= 1.0
    data[lesion] = p99 * 1.45

    followup_path = mri_dir / "mni152_focal_followup.nii.gz"
    nib.save(nib.Nifti1Image(data, affine=img.affine), str(followup_path))
    print(f"[MRI] Saved {baseline_path} and {followup_path}")


def fetch_real_confocal(out_dir: Path) -> None:
    micro_dir = out_dir / "microscopy"
    micro_dir.mkdir(parents=True, exist_ok=True)
    target = micro_dir / "allen_cells3d.tif"
    if not target.exists():
        print(f"[Microscopy] Downloading {CELLS3D_URL}...")
        urllib.request.urlretrieve(CELLS3D_URL, target)  # noqa: S310
    print(f"[Microscopy] Ready at {target}")


def fetch_real_eeg(out_dir: Path) -> None:
    paths = mne.datasets.eegbci.load_data(subjects=1, runs=[1, 2], verbose="ERROR")

    cases = [
        (
            "physionet_s001_eyes_open",
            Path(paths[0]),
            "PhysioNet EEGMMIDB Subject 001, Run 01: 1-minute eyes-open resting baseline "
            "(64-channel 10-10 montage, 160 Hz). Expected attenuated occipital alpha.",
        ),
        (
            "physionet_s001_eyes_closed",
            Path(paths[1]),
            "PhysioNet EEGMMIDB Subject 001, Run 02: 1-minute eyes-closed resting baseline "
            "(64-channel 10-10 montage, 160 Hz). Expected prominent posterior 8-13 Hz alpha rhythm.",
        ),
    ]

    for folder_name, edf_src, note in cases:
        cdir = out_dir / "eeg" / folder_name
        cdir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(edf_src, cdir / edf_src.name)
        (cdir / "session_note.md").write_text(
            f"# Public EEG Cohort Note\n\n{note}\n",
            encoding="utf-8",
        )
        print(f"[EEG] Ready at {cdir}")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fetch_real_mri(OUT_DIR)
    fetch_real_confocal(OUT_DIR)
    fetch_real_eeg(OUT_DIR)
    print("\nPublic cohort ready. You can now disable Wi-Fi and ingest with nishan.")


if __name__ == "__main__":
    main()