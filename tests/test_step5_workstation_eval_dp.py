from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
from fastapi.testclient import TestClient

from nishan.adapters.neuro3d import Neuro3DAdapter
from nishan.airgap import enable_airgap
from nishan.api import create_app
from nishan.embeddings import DeterministicMockEmbedder
from nishan.evals import run_offline_eval
from nishan.privacy import (
    build_dp_cohort_corpus,
    compute_sampled_gaussian_rdp_epsilon,
    train_dp_lora_adapter,
)
from nishan.router import RuleBasedMockRouter
from nishan.store import MultimodalVectorStore
from nishan.triage import DeterministicMockVLM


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


def test_fastapi_workstation_endpoints_and_security(tmp_path: Path) -> None:
    enable_airgap()
    ws = tmp_path / "ws"
    s0 = tmp_path / "p0.nii.gz"
    s1 = tmp_path / "p1.nii.gz"
    _write_phantom(s0, lesion_radius=2.5)
    _write_phantom(s1, lesion_radius=6.0)

    adapter = Neuro3DAdapter()
    b0 = adapter.ingest(s0, ws, case_id="ws-t0", max_units=4)
    b1 = adapter.ingest(s1, ws, case_id="ws-t1", max_units=4)

    embedder = DeterministicMockEmbedder(dim=256)
    store = MultimodalVectorStore(ws, dim=256)
    store.index_case(b0, ws / "cases" / "ws-t0", embedder=embedder)
    store.index_case(b1, ws / "cases" / "ws-t1", embedder=embedder)

    app = create_app(
        workspace_dir=ws,
        embedder=embedder,
        vlm=DeterministicMockVLM(),
        router=RuleBasedMockRouter(),
    )
    client = TestClient(app)

    # Zero-CDN UI check
    ui_resp = client.get("/")
    assert ui_resp.status_code == 200
    assert "nishan" in ui_resp.text
    assert "https://" not in ui_resp.text

    # Health & Cases
    health = client.get("/api/health").json()
    assert health["airgap_active"] is True
    assert health["n_cases"] == 2

    case_detail = client.get("/api/cases/ws-t1").json()
    first_unit = case_detail["bundle"]["units"][0]
    fname = Path(first_unit["image_path"]).name
    img_resp = client.get(f"/api/cases/ws-t1/units/{fname}")
    assert img_resp.status_code == 200
    assert img_resp.headers["content-type"] == "image/png"

    # Path traversal blocked
    bad_resp = client.get("/api/cases/..%2Fetc/units/passwd")
    assert bad_resp.status_code in (400, 404)

    # Search, Triage, Compare, and FunctionGemma Ask
    s_resp = client.post("/api/search", json={"query": "axial slices", "limit": 3})
    assert s_resp.status_code == 200
    assert len(s_resp.json()["hits"]) >= 1

    t_resp = client.post("/api/triage", json={"case_id": "ws-t1", "max_slices": 4})
    assert t_resp.status_code == 200
    assert t_resp.json()["status"] == "completed"

    c_resp = client.post(
        "/api/compare",
        json={"prior_case_id": "ws-t0", "current_case_id": "ws-t1", "max_pairs": 4},
    )
    assert c_resp.status_code == 200
    assert c_resp.json()["overall_change"] in ("worsened", "new")

    a_resp = client.post("/api/ask", json={"request": "List all cases"})
    assert a_resp.status_code == 200
    assert a_resp.json()["tool_name"] == "list_cases"


def test_offline_eval_suite_scores_all_contracts(tmp_path: Path) -> None:
    enable_airgap()
    ws = tmp_path / "eval_out"
    scorecard = run_offline_eval(
        output_workspace=ws,
        embedder=DeterministicMockEmbedder(dim=256),
        vlm=DeterministicMockVLM(),
        max_slices=4,
    )
    assert scorecard.phi_scrub_pass_rate == 1.0
    assert scorecard.schema_validity_rate == 1.0
    assert scorecard.blank_abstention_rate == 1.0
    assert scorecard.grounding_pass_rate == 1.0
    assert scorecard.image_self_retrieval_at_1 == 1.0
    assert scorecard.longitudinal_accuracy == 1.0
    assert scorecard.daftar_run_id is not None
    assert len(list((ws / "evals").glob("eval_*.md"))) == 1


def test_dp_rdp_accountant_and_smoke_dp_lora(tmp_path: Path) -> None:
    enable_airgap()
    # More noise must strictly tighten (decrease) epsilon
    eps_noisy, _ = compute_sampled_gaussian_rdp_epsilon(
        sample_rate_q=0.25, noise_multiplier=2.0, steps=20, delta=1e-5
    )
    eps_less_noisy, _ = compute_sampled_gaussian_rdp_epsilon(
        sample_rate_q=0.25, noise_multiplier=1.0, steps=20, delta=1e-5
    )
    assert 0.0 < eps_noisy < eps_less_noisy

    ws = tmp_path / "ws"
    scan = tmp_path / "scan.nii.gz"
    _write_phantom(scan, lesion_radius=4.0)
    Neuro3DAdapter().ingest(scan, ws, case_id="dp-case-1", max_units=4)

    corpus = build_dp_cohort_corpus(ws)
    assert corpus.n_records >= 1

    cert = train_dp_lora_adapter(
        corpus_path=Path(corpus.corpus_path),
        output_dir=ws / "privacy" / "export",
        mode="smoke",
        steps=4,
        sample_rate_q=1.0,
        noise_multiplier=2.0,
        delta=1e-5,
    )
    assert cert.epsilon > 0.0
    assert Path(cert.adapter_path).exists()
    assert (ws / "privacy" / "export" / "privacy_certificate.json").exists()