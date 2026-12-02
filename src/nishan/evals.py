from __future__ import annotations

import json
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import daftar
import numpy as np
from PIL import Image
from pydantic import BaseModel, Field

from nishan.adapters.eeg import EEGReportAdapter
from nishan.adapters.microscopy import MicroscopyAdapter
from nishan.adapters.neuro3d import Neuro3DAdapter
from nishan.embeddings import EmbeddingBackend
from nishan.store import MultimodalVectorStore
from nishan.triage import LongitudinalChange, TriageBackend, TriageEngine


class EvalScorecard(BaseModel):
    """Structured offline benchmark scorecard for one model configuration."""

    created_utc: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    embed_model: str
    vlm_model: str
    embed_dim: int
    n_cases_evaluated: int
    phi_scrub_pass_rate: float
    schema_validity_rate: float
    blank_abstention_rate: float
    grounding_pass_rate: float
    text_retrieval_recall_at_3: float
    image_self_retrieval_at_1: float
    longitudinal_accuracy: float
    mean_triage_latency_ms: float
    details: dict[str, object] = Field(default_factory=dict)
    daftar_run_id: str | None = None

    def to_markdown(self) -> str:
        lines = [
            "# nishan Offline Evaluation Scorecard",
            "",
            f"- **Timestamp (UTC):** {self.created_utc}",
            f"- **Embedding Model:** `{self.embed_model}` ({self.embed_dim}-d)",
            f"- **Triage VLM:** `{self.vlm_model}`",
            f"- **daftar Run ID:** `{self.daftar_run_id}`",
            "",
            "| Metric | Score |",
            "| :--- | ---: |",
            f"| PHI Scrubbing Pass Rate | {self.phi_scrub_pass_rate * 100:.1f}% |",
            f"| Structured JSON Validity Rate | {self.schema_validity_rate * 100:.1f}% |",
            f"| Blank-Slice Abstention Rate | {self.blank_abstention_rate * 100:.1f}% |",
            f"| Citation Grounding Pass Rate | {self.grounding_pass_rate * 100:.1f}% |",
            f"| Cross-Modal Text Recall@3 | {self.text_retrieval_recall_at_3 * 100:.1f}% |",
            f"| Image Self-Retrieval@1 | {self.image_self_retrieval_at_1 * 100:.1f}% |",
            f"| Longitudinal Direction Accuracy | {self.longitudinal_accuracy * 100:.1f}% |",
            f"| Mean Triage Latency | {self.mean_triage_latency_ms:.1f} ms |",
            "",
        ]
        return "\n".join(lines)


def _make_nifti(path: Path, lesion_radius: float) -> None:
    import nibabel as nib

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


def _make_confocal(path: Path) -> None:
    import tifffile

    rng = np.random.default_rng(101)
    stack = rng.normal(12.0, 2.0, size=(6, 3, 128, 128)).clip(0, 65535).astype(np.uint16)
    stack[2:4, 1, 48:72, 48:72] += 2200
    tifffile.imwrite(str(path), stack, ome=True, metadata={"axes": "ZCYX"})


def _make_eeg_case(case_dir: Path) -> None:
    import mne

    case_dir.mkdir(parents=True, exist_ok=True)
    ch_names = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "O1", "O2"]
    sfreq = 200.0
    t = np.arange(int(sfreq * 10.0)) / sfreq
    rng = np.random.default_rng(202)
    data = rng.normal(0.0, 8e-6, size=(len(ch_names), t.size))
    data[6] += 32e-6 * np.sin(2.0 * np.pi * 10.0 * t)
    data[7] += 32e-6 * np.sin(2.0 * np.pi * 10.0 * t)

    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types="eeg")
    raw = mne.io.RawArray(data, info, verbose="ERROR")
    raw.set_montage("standard_1020", on_missing="ignore", verbose="ERROR")
    raw.info["subject_info"] = {"first_name": "Eval", "last_name": "SecretName"}
    raw.save(str(case_dir / "eval_eeg_raw.fif"), overwrite=True, verbose="ERROR")

    (case_dir / "note.md").write_text(
        "Patient Name: Eval SecretName\n"
        "MRN: 998877\n"
        "Email: leak.check@hospital.test\n"
        "Findings: clear 10 Hz occipital alpha rhythm across O1 and O2.\n",
        encoding="utf-8",
    )


def run_offline_eval(
    output_workspace: Path,
    embedder: EmbeddingBackend,
    vlm: TriageBackend,
    max_slices: int = 4,
    save_artifacts: bool = True,
) -> EvalScorecard:
    """Execute the deterministic multi-modality offline benchmark suite."""
    params = {
        "embed_model": embedder.model_id,
        "vlm_model": vlm.model_id,
        "embed_dim": embedder.dim,
        "max_slices": max_slices,
    }

    with (
        tempfile.TemporaryDirectory(prefix="nishan_eval_") as tmp_str,
        daftar.track("nishan.eval.suite", params=params, seed=0) as run,
    ):
        tmp = Path(tmp_str)
        src = tmp / "src"
        src.mkdir()
        eval_ws = tmp / "ws"

        # 1. Build synthetic fixtures across all 3 modalities
        p_t0 = src / "eval_t0.nii.gz"
        p_t1 = src / "eval_t1.nii.gz"
        p_t0_copy = src / "eval_t0_dup.nii.gz"
        p_blank = src / "eval_blank.nii.gz"
        p_confocal = src / "eval_confocal.ome.tif"
        p_eeg_dir = src / "eval_eeg_case"

        _make_nifti(p_t0, lesion_radius=2.5)
        _make_nifti(p_t1, lesion_radius=6.0)
        _make_nifti(p_t0_copy, lesion_radius=2.5)
        _make_nifti(p_blank, lesion_radius=0.0)
        _make_confocal(p_confocal)
        _make_eeg_case(p_eeg_dir)

        neuro = Neuro3DAdapter()
        micro = MicroscopyAdapter()
        eeg = EEGReportAdapter()

        bundles = [
            neuro.ingest(p_t0, eval_ws, case_id="eval-neuro-t0", max_units=6),
            neuro.ingest(p_t1, eval_ws, case_id="eval-neuro-t1", max_units=6),
            neuro.ingest(p_t0_copy, eval_ws, case_id="eval-neuro-t0-dup", max_units=6),
            neuro.ingest(p_blank, eval_ws, case_id="eval-neuro-blank", max_units=4),
            micro.ingest(p_confocal, eval_ws, case_id="eval-micro-01", max_units=4),
            eeg.ingest(p_eeg_dir, eval_ws, case_id="eval-eeg-01", max_units=4),
        ]

        # Blank out eval-neuro-blank slices to test pre-inference abstention
        blank_dir = eval_ws / "cases" / "eval-neuro-blank"
        black = Image.new("RGB", (896, 896), (0, 0, 0))
        for u in bundles[3].units:
            black.save(blank_dir / u.image_path)

        # 2. PHI Scrubbing Check
        eeg_json = (eval_ws / "cases" / "eval-eeg-01" / "bundle.json").read_text(
            encoding="utf-8"
        )
        phi_tokens = ("Eval SecretName", "998877", "leak.check@hospital.test")
        phi_leaks = [tok for tok in phi_tokens if tok in eeg_json]
        phi_pass = 1.0 if not phi_leaks else 0.0

        # 3. Index all cases + SOP and score cross-modal retrieval
        store = MultimodalVectorStore(workspace_dir=eval_ws, dim=embedder.dim)
        for b in bundles:
            store.index_case(b, eval_ws / "cases" / b.case_id, embedder=embedder)

        sop = src / "alpha_sop.md"
        sop.write_text(
            "# EEG Alpha Triage SOP\nVerify posterior occipital 10 Hz alpha peak on O1/O2.",
            encoding="utf-8",
        )
        store.index_protocol(sop, embedder=embedder)

        text_probes = [
            ("occipital alpha rhythm O1 O2", "eval-eeg-01"),
            ("confocal microscopy Z-planes channel", "eval-micro-01"),
            ("de-identified 3D volume axial slices", "eval-neuro-t1"),
        ]
        text_hits_ok = 0
        for q, expected_case in text_probes:
            hits = store.search_text(q, embedder=embedder, limit=3)
            if any(
                h.case_id == expected_case
                or (expected_case == "eval-neuro-t1" and h.case_id.startswith("eval-neuro-"))
                for h in hits
            ):
                text_hits_ok += 1
        text_recall_at_3 = text_hits_ok / len(text_probes)

        img_probes = [
            ("eval-neuro-t1", bundles[1].units[2]),
            ("eval-micro-01", bundles[4].units[0]),
            ("eval-eeg-01", bundles[5].units[0]),
        ]
        img_hits_ok = 0
        for cid, unit in img_probes:
            img_path = eval_ws / "cases" / cid / unit.image_path
            hits = store.search_image(img_path, embedder=embedder, limit=1, item_kind="visual_unit")
            if hits and hits[0].item_id == unit.unit_id:
                img_hits_ok += 1
        img_self_at_1 = img_hits_ok / len(img_probes)

        # 4. Run Triage Engine across active cases + blank case
        engine = TriageEngine(
            workspace_dir=eval_ws,
            vlm=vlm,
            store=store,
            embedder=embedder,
        )

        active_ids = ("eval-neuro-t1", "eval-micro-01", "eval-eeg-01")
        valid_count = 0
        grounded_count = 0
        latencies_ms: list[float] = []

        for cid in active_ids:
            t0 = time.perf_counter()
            try:
                rep = engine.triage_case(cid, max_slices=max_slices, save_report=False)
                valid_count += 1
                inspected = set(rep.inspected_unit_ids)
                all_refs_valid = all(
                    uid in inspected for f in rep.findings for uid in f.unit_ids
                )
                if all_refs_valid:
                    grounded_count += 1
            except ValueError:
                pass
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        blank_rep = engine.triage_case("eval-neuro-blank", max_slices=4, save_report=False)
        blank_abstention = 1.0 if blank_rep.status == "abstained" else 0.0

        # 5. Longitudinal direction check (worsened + unchanged)
        long_ok = 0
        try:
            rep_worsened = engine.compare_cases(
                "eval-neuro-t0", "eval-neuro-t1", max_pairs=4, save_report=False
            )
            if rep_worsened.overall_change in (
                LongitudinalChange.WORSENED,
                LongitudinalChange.NEW,
            ):
                long_ok += 1
        except ValueError:
            pass

        try:
            rep_same = engine.compare_cases(
                "eval-neuro-t0", "eval-neuro-t0-dup", max_pairs=4, save_report=False
            )
            if rep_same.overall_change == LongitudinalChange.UNCHANGED:
                long_ok += 1
        except ValueError:
            pass
        longitudinal_acc = long_ok / 2.0

        schema_rate = valid_count / len(active_ids)
        grounding_rate = grounded_count / len(active_ids)
        mean_lat = float(np.mean(latencies_ms)) if latencies_ms else 0.0

        run.log_result("phi_scrub_pass_rate", phi_pass)
        run.log_result("schema_validity_rate", schema_rate)
        run.log_result("blank_abstention_rate", blank_abstention)
        run.log_result("grounding_pass_rate", grounding_rate)
        run.log_result("text_retrieval_recall_at_3", text_recall_at_3)
        run.log_result("image_self_retrieval_at_1", img_self_at_1)
        run.log_result("longitudinal_accuracy", longitudinal_acc)
        run.log_result("mean_triage_latency_ms", round(mean_lat, 2))
        run_id = getattr(run, "run_id", None) or getattr(run, "id", None)

    scorecard = EvalScorecard(
        embed_model=embedder.model_id,
        vlm_model=vlm.model_id,
        embed_dim=embedder.dim,
        n_cases_evaluated=len(bundles),
        phi_scrub_pass_rate=phi_pass,
        schema_validity_rate=round(schema_rate, 4),
        blank_abstention_rate=blank_abstention,
        grounding_pass_rate=round(grounding_rate, 4),
        text_retrieval_recall_at_3=round(text_recall_at_3, 4),
        image_self_retrieval_at_1=round(img_self_at_1, 4),
        longitudinal_accuracy=round(longitudinal_acc, 4),
        mean_triage_latency_ms=round(mean_lat, 2),
        details={"phi_leaks_detected": phi_leaks},
        daftar_run_id=str(run_id) if run_id else None,
    )

    if save_artifacts:
        evals_dir = output_workspace / "evals"
        evals_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        (evals_dir / f"eval_{stamp}.json").write_text(
            json.dumps(scorecard.model_dump(mode="json"), indent=2),
            encoding="utf-8",
        )
        (evals_dir / f"eval_{stamp}.md").write_text(
            scorecard.to_markdown(),
            encoding="utf-8",
        )
    return scorecard