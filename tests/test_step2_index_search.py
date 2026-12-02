from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np

from nishan.adapters.neuro3d import Neuro3DAdapter
from nishan.airgap import enable_airgap
from nishan.embeddings import DeterministicMockEmbedder
from nishan.store import MultimodalVectorStore


def _write_phantom(path: Path, lesion_center: tuple[int, int, int]) -> None:
    vol = np.zeros((32, 32, 24), dtype=np.float32)
    vol[5:27, 5:27, 3:21] = 100.0
    lx, ly, lz = lesion_center
    vol[lx - 2 : lx + 3, ly - 2 : ly + 3, lz - 2 : lz + 3] = 240.0
    nib.save(nib.Nifti1Image(vol, np.eye(4)), str(path))


def test_index_is_idempotent_and_supports_cross_modal_search(tmp_path: Path) -> None:
    enable_airgap()
    ws = tmp_path / "ws"
    scan_a = tmp_path / "scan_a.nii.gz"
    _write_phantom(scan_a, lesion_center=(10, 12, 12))

    adapter = Neuro3DAdapter()
    bundle = adapter.ingest(scan_a, workspace_dir=ws, case_id="case-alpha", max_units=6)
    case_dir = ws / "cases" / bundle.case_id

    embedder = DeterministicMockEmbedder(dim=256)
    store = MultimodalVectorStore(workspace_dir=ws, dim=256)

    # Index twice to confirm idempotency (no duplicate rows)
    first = store.index_case(bundle, case_dir, embedder=embedder)
    second = store.index_case(bundle, case_dir, embedder=embedder)
    assert first["rows_indexed"] == 7  # 6 visual units + 1 acquisition summary
    assert second["rows_indexed"] == 7
    assert store.count_rows() == 7

    # Index a local SOP protocol
    sop = tmp_path / "lesion_triage_sop.md"
    sop.write_text(
        "# Focal Hyperintensity Triage\nCheck periventricular axial slices and log slice index.",
        encoding="utf-8",
    )
    proto_res = store.index_protocol(sop, embedder=embedder)
    assert proto_res["chunks_indexed"] == 1
    assert store.count_rows() == 8

    # Filtered text search hits the protocol chunk
    text_hits = store.search_text(
        "periventricular axial slices triage",
        embedder=embedder,
        limit=3,
        modality="protocol",
    )
    assert len(text_hits) == 1
    assert text_hits[0].modality == "protocol"

    # Image-to-image search returns the exact same slice at rank 1 (~1.0 cosine)
    target_unit = bundle.units[3]
    target_img = case_dir / target_unit.image_path
    img_hits = store.search_image(
        target_img,
        embedder=embedder,
        limit=3,
        item_kind="visual_unit",
    )
    assert len(img_hits) == 3
    assert img_hits[0].item_id == target_unit.unit_id
    assert img_hits[0].score > 0.99