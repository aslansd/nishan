from __future__ import annotations

from pathlib import Path

from nishan.adapters.base import ModalityAdapter
from nishan.adapters.eeg import EEGReportAdapter
from nishan.adapters.microscopy import MicroscopyAdapter
from nishan.adapters.neuro3d import Neuro3DAdapter


def get_default_adapters() -> list[ModalityAdapter]:
    return [
        Neuro3DAdapter(),
        MicroscopyAdapter(),
        EEGReportAdapter(),
    ]


def resolve_adapter(source_path: Path) -> ModalityAdapter:
    """Select the matching ModalityAdapter for a file or case directory."""
    for adapter in get_default_adapters():
        if adapter.can_handle(source_path):
            return adapter
    raise ValueError(
        f"No registered nishan adapter supports {source_path}. "
        "Supported inputs: .nii/.nii.gz, .dcm/DICOM dir, .tif/.tiff/.ome.tif, "
        ".edf/.fif (or dir with EEG + .txt/.md reports)."
    )