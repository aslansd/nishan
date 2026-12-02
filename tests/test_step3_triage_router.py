from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError

from nishan.adapters.neuro3d import Neuro3DAdapter
from nishan.airgap import enable_airgap
from nishan.embeddings import DeterministicMockEmbedder
from nishan.router import (
    RoutedToolCall,
    RuleBasedMockRouter,
    WorkstationDispatcher,
)
from nishan.store import MultimodalVectorStore
from nishan.triage import (
    DeterministicMockVLM,
    LongitudinalChange,
    TriageEngine,
)


def _write_phantom(path: Path, lesion_radius: float) -> None:
    x, y, z = np.ogrid[-16:16, -16:16, -12:12]
    brain = ((x / 12.0) ** 2 + (y / 14.0) ** 2 + (z / 9.0) ** 2) <= 1.0
    vol = np.zeros((32, 32, 24), dtype=np.float32)
    vol[brain] = 100.0
    if lesion_radius > 0:
        lesion = (
            ((x - 3.0) / lesion_radius) ** 2
            + ((y - 2.0) / lesion_radius) ** 2
            + ((z - 1.0) / max(lesion_radius * 0.8, 1.0)) ** 2
        ) <= 1.0
        vol[lesion] = 240.0
    nib.save(nib.Nifti1Image(vol, np.eye(4)), str(path))


def test_triage_grounding_and_protocol_retrieval(tmp_path: Path) -> None:
    enable_airgap()
    ws = tmp_path / "ws"
    scan = tmp_path / "case_a.nii.gz"
    _write_phantom(scan, lesion_radius=4.0)

    bundle = Neuro3DAdapter().ingest(scan, workspace_dir=ws, case_id="case-a", max_units=6)
    embedder = DeterministicMockEmbedder(dim=256)
    store = MultimodalVectorStore(workspace_dir=ws, dim=256)
    store.index_case(bundle, ws / "cases" / "case-a", embedder=embedder)

    sop = tmp_path / "hyperintensity_sop.md"
    sop.write_text(
        "# Hyperintensity Screening\nFlag focal bright clusters and log slice unit IDs.",
        encoding="utf-8",
    )
    store.index_protocol(sop, embedder=embedder)

    engine = TriageEngine(
        workspace_dir=ws,
        vlm=DeterministicMockVLM(inject_hallucinated_ref=True),
        store=store,
        embedder=embedder,
    )
    report = engine.triage_case("case-a", focus_query="focal bright clusters", max_slices=6)

    assert report.status == "completed"
    assert report.daftar_run_id is not None
    assert len(report.retrieved_protocol_ids) == 1
    assert len(report.findings) == 1
    # Grounding guardrail must strip the injected fake unit_id
    assert "ghost-unit-9999" not in report.findings[0].unit_ids
    assert any("ghost-unit-9999" in note for note in report.unassessable_aspects)
    saved_reports = list((ws / "cases" / "case-a" / "reports").glob("triage_*.json"))
    assert len(saved_reports) == 1


def test_triage_abstains_on_blank_slices(tmp_path: Path) -> None:
    enable_airgap()
    ws = tmp_path / "ws"
    scan = tmp_path / "case_blank.nii.gz"
    _write_phantom(scan, lesion_radius=0.0)
    bundle = Neuro3DAdapter().ingest(scan, workspace_dir=ws, case_id="case-blank", max_units=4)

    # Corrupt all extracted units to pure black
    case_dir = ws / "cases" / "case-blank"
    black = Image.new("RGB", (896, 896), (0, 0, 0))
    for u in bundle.units:
        black.save(case_dir / u.image_path)

    engine = TriageEngine(workspace_dir=ws, vlm=DeterministicMockVLM())
    report = engine.triage_case("case-blank", max_slices=4)
    assert report.status == "abstained"
    assert report.findings == []


def test_longitudinal_comparison_and_router_dispatch(tmp_path: Path) -> None:
    enable_airgap()
    ws = tmp_path / "ws"
    prior_scan = tmp_path / "prior.nii.gz"
    curr_scan = tmp_path / "current.nii.gz"
    _write_phantom(prior_scan, lesion_radius=2.5)
    _write_phantom(curr_scan, lesion_radius=6.0)

    adapter = Neuro3DAdapter()
    b_prior = adapter.ingest(prior_scan, workspace_dir=ws, case_id="case-t0", max_units=6)
    b_curr = adapter.ingest(curr_scan, workspace_dir=ws, case_id="case-t1", max_units=6)

    embedder = DeterministicMockEmbedder(dim=256)
    store = MultimodalVectorStore(workspace_dir=ws, dim=256)
    store.index_case(b_prior, ws / "cases" / "case-t0", embedder=embedder)
    store.index_case(b_curr, ws / "cases" / "case-t1", embedder=embedder)

    dispatcher = WorkstationDispatcher(
        workspace_dir=ws,
        router=RuleBasedMockRouter(),
        vlm=DeterministicMockVLM(),
        store=store,
        embedder=embedder,
    )

    # Natural-language longitudinal routing
    res = dispatcher.handle_request("Compare case-t0 against case-t1 longitudinally")
    assert res.tool_name == "compare_longitudinal"
    assert res.output["overall_change"] == LongitudinalChange.WORSENED.value

    # Security guardrail: path traversal in case_id must fail Pydantic validation
    bad_call = RoutedToolCall(
        tool_name="run_case_triage",
        arguments={"case_id": "../../etc/passwd"},
        router_model="test-adversarial",
    )
    with pytest.raises(ValidationError):
        dispatcher.execute_call(bad_call)