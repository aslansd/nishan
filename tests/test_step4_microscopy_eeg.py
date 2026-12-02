from __future__ import annotations

from pathlib import Path

import mne
import numpy as np
import tifffile
from PIL import Image

from nishan.adapters.eeg import EEGReportAdapter
from nishan.adapters.microscopy import MicroscopyAdapter
from nishan.adapters.registry import resolve_adapter
from nishan.airgap import enable_airgap
from nishan.embeddings import DeterministicMockEmbedder
from nishan.schema import Modality
from nishan.store import MultimodalVectorStore
from nishan.triage import DeterministicMockVLM, TriageEngine


def test_microscopy_confocal_zstack_and_wsi_tiling(tmp_path: Path) -> None:
    enable_airgap()
    ws = tmp_path / "ws"

    # 1. Synthetic 3-channel confocal Z-stack (Z=6, C=3, Y=128, X=128)
    rng = np.random.default_rng(1)
    zstack = rng.normal(10.0, 2.0, size=(6, 3, 128, 128)).clip(0, 65535).astype(np.uint16)
    zstack[2:4, 1, 50:70, 50:70] += 2200
    confocal_path = tmp_path / "brainbow_stack.ome.tif"
    tifffile.imwrite(str(confocal_path), zstack, ome=True, metadata={"axes": "ZCYX"})

    assert isinstance(resolve_adapter(confocal_path), MicroscopyAdapter)
    b_confocal = MicroscopyAdapter().ingest(
        confocal_path, workspace_dir=ws, case_id="micro-confocal", max_units=5
    )
    assert b_confocal.modality == Modality.MICROSCOPY
    assert len(b_confocal.units) == 5
    assert b_confocal.units[0].coords["kind"] == "max_intensity_projection"

    first_img = ws / "cases" / "micro-confocal" / b_confocal.units[0].image_path
    with Image.open(first_img) as im:
        assert im.size == (896, 896)
        assert im.mode == "RGB"

    # 2. Synthetic large 2D brightfield histopathology slide (1800x1800x3)
    slide = np.full((1800, 1800, 3), 250, dtype=np.uint8)  # white glass background
    # Add stained tissue region in top-left and bottom-right tiles
    slide[100:750, 100:750, 0] = rng.integers(140, 210, size=(650, 650), dtype=np.uint8)
    slide[100:750, 100:750, 1] = rng.integers(80, 140, size=(650, 650), dtype=np.uint8)
    slide[100:750, 100:750, 2] = rng.integers(160, 220, size=(650, 650), dtype=np.uint8)
    slide[1000:1600, 1000:1600] = rng.integers(90, 180, size=(600, 600, 3), dtype=np.uint8)
    wsi_path = tmp_path / "histopath_slide.tif"
    tifffile.imwrite(str(wsi_path), slide, photometric="rgb")

    b_wsi = MicroscopyAdapter().ingest(
        wsi_path, workspace_dir=ws, case_id="micro-wsi", max_units=4
    )
    assert b_wsi.metadata["extraction_strategy"] == "tiled_2d_foreground"
    assert 2 <= len(b_wsi.units) <= 4
    assert all(u.coords["kind"] == "wsi_tile" for u in b_wsi.units)


def test_eeg_ingest_phi_scrubbing_and_multimodal_pipeline(tmp_path: Path) -> None:
    enable_airgap()
    ws = tmp_path / "ws"
    case_src = tmp_path / "eeg_case_src"
    case_src.mkdir()

    ch_names = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "O1", "O2"]
    sfreq = 200.0
    t = np.arange(int(sfreq * 12.0)) / sfreq
    rng = np.random.default_rng(11)
    data = rng.normal(0.0, 10e-6, size=(len(ch_names), t.size))
    data[6] += 30e-6 * np.sin(2.0 * np.pi * 10.0 * t)  # O1 alpha
    data[7] += 30e-6 * np.sin(2.0 * np.pi * 10.0 * t)  # O2 alpha

    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types="eeg")
    raw = mne.io.RawArray(data, info, verbose="ERROR")
    raw.set_montage("standard_1020", on_missing="ignore", verbose="ERROR")
    raw.info["subject_info"] = {"first_name": "Secret", "last_name": "Patient"}
    raw.save(str(case_src / "sample_raw.fif"), overwrite=True, verbose="ERROR")

    (case_src / "report.md").write_text(
        "Patient Name: Secret Patient\n"
        "MRN: 123456\n"
        "Email: secret@hospital.org\n"
        "Finding: prominent 10 Hz occipital alpha peak.\n",
        encoding="utf-8",
    )

    assert isinstance(resolve_adapter(case_src), EEGReportAdapter)
    bundle = EEGReportAdapter().ingest(case_src, workspace_dir=ws, case_id="eeg-001", max_units=4)

    assert bundle.modality == Modality.EEG_MULTIMODAL
    assert len(bundle.units) == 4
    assert len(bundle.texts) == 2

    # Verify zero PHI persisted in bundle JSON
    bundle_json = (ws / "cases" / "eeg-001" / "bundle.json").read_text(encoding="utf-8")
    assert "Secret Patient" not in bundle_json
    assert "123456" not in bundle_json
    assert "secret@hospital.org" not in bundle_json
    assert "10 Hz occipital alpha" in bundle_json

    for unit in bundle.units:
        with Image.open(ws / "cases" / "eeg-001" / unit.image_path) as im:
            assert im.size == (896, 896)
            assert im.mode == "RGB"

    # Verify seamless indexing, search, and triage on the EEG CaseBundle
    embedder = DeterministicMockEmbedder(dim=256)
    store = MultimodalVectorStore(workspace_dir=ws, dim=256)
    res = store.index_case(bundle, ws / "cases" / "eeg-001", embedder=embedder)
    assert res["rows_indexed"] == 6

    hits = store.search_text("occipital alpha peak", embedder=embedder, modality="eeg_multimodal")
    assert len(hits) >= 1

    engine = TriageEngine(workspace_dir=ws, vlm=DeterministicMockVLM(), store=store, embedder=embedder)
    report = engine.triage_case("eeg-001", max_slices=4)
    assert report.status == "completed"
    assert report.daftar_run_id is not None