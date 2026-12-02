from __future__ import annotations

import socket
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
from PIL import Image

from nishan.adapters.neuro3d import Neuro3DAdapter
from nishan.airgap import AirGapViolationError, enable_airgap


def test_airgap_blocks_external_socket() -> None:
    enable_airgap()
    with (
        socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s,
        pytest.raises(AirGapViolationError),
    ):
        s.connect(("8.8.8.8", 53))


def test_nifti_ingest_creates_896_units(tmp_path: Path) -> None:
    enable_airgap()
    vol = np.zeros((32, 32, 24), dtype=np.float32)
    vol[6:26, 6:26, 4:20] = 150.0
    nifti_path = tmp_path / "test_scan.nii.gz"
    nib.save(nib.Nifti1Image(vol, np.eye(4)), str(nifti_path))

    adapter = Neuro3DAdapter()
    bundle = adapter.ingest(nifti_path, workspace_dir=tmp_path / "ws", max_units=8)

    assert bundle.phi_scrubbed is True
    assert len(bundle.units) == 8
    first_img = tmp_path / "ws" / "cases" / bundle.case_id / bundle.units[0].image_path
    with Image.open(first_img) as im:
        assert im.size == (896, 896)
        assert im.mode == "RGB"