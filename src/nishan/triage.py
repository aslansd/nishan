from __future__ import annotations

import hashlib
import os
import re
from abc import ABC, abstractmethod
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

import daftar
import numpy as np
from PIL import Image
from pydantic import BaseModel, Field, ValidationError

from nishan.embeddings import EmbeddingBackend
from nishan.schema import CaseBundle, VisualUnit
from nishan.store import MultimodalVectorStore

DISCLAIMER_TEXT = (
    "Research triage, labeling, and QA artifact only. "
    "Not a medical device and not for clinical diagnosis or treatment decisions."
)

BLANK_SLICE_STD_THRESHOLD = 1.0


class ConfidenceTier(StrEnum):
    HIGH = "high"
    MODERATE = "moderate"
    LOW = "low"
    INDETERMINATE = "indeterminate"


class LongitudinalChange(StrEnum):
    NEW = "new"
    IMPROVED = "improved"
    WORSENED = "worsened"
    UNCHANGED = "unchanged"
    INDETERMINATE = "indeterminate"


class TriageFinding(BaseModel):
    """One grounded visual observation tied to specific VisualUnit IDs."""

    label: str
    unit_ids: list[str] = Field(default_factory=list)
    observation: str
    confidence: ConfidenceTier = ConfidenceTier.LOW
    requires_human_review: bool = True


class _RawTriagePayload(BaseModel):
    """Schema requested directly from MedGemma 1.5 structured output."""

    status: Literal["completed", "abstained"] = "completed"
    summary: str
    findings: list[TriageFinding] = Field(default_factory=list)
    unassessable_aspects: list[str] = Field(default_factory=list)
    recommended_followup_units: list[str] = Field(default_factory=list)


class TriageReport(BaseModel):
    """Saved, provenance-tracked triage report for one local CaseBundle."""

    case_id: str
    model_id: str
    created_utc: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    status: Literal["completed", "abstained"] = "completed"
    summary: str
    findings: list[TriageFinding] = Field(default_factory=list)
    unassessable_aspects: list[str] = Field(default_factory=list)
    recommended_followup_units: list[str] = Field(default_factory=list)
    inspected_unit_ids: list[str] = Field(default_factory=list)
    retrieved_protocol_ids: list[str] = Field(default_factory=list)
    disclaimer: str = DISCLAIMER_TEXT
    daftar_run_id: str | None = None

    def save(self, case_dir: Path) -> Path:
        reports_dir = case_dir / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        out = reports_dir / f"triage_{stamp}.json"
        out.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return out


class _RawLongitudinalPayload(BaseModel):
    """Schema requested directly from MedGemma 1.5 for prior-vs-current comparison."""

    overall_change: LongitudinalChange = LongitudinalChange.INDETERMINATE
    rationale: str
    unassessable_aspects: list[str] = Field(default_factory=list)


class LongitudinalReport(BaseModel):
    """Saved, provenance-tracked longitudinal comparison between two CaseBundles."""

    prior_case_id: str
    current_case_id: str
    model_id: str
    created_utc: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    overall_change: LongitudinalChange = LongitudinalChange.INDETERMINATE
    rationale: str
    compared_unit_pairs: list[dict[str, str]] = Field(default_factory=list)
    unassessable_aspects: list[str] = Field(default_factory=list)
    disclaimer: str = DISCLAIMER_TEXT
    daftar_run_id: str | None = None

    def save(self, current_case_dir: Path) -> Path:
        reports_dir = current_case_dir / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        out = reports_dir / f"longitudinal_{self.prior_case_id}_vs_{self.current_case_id}_{stamp}.json"
        out.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return out


def _image_signal_stats(image_path: Path) -> tuple[float, float, float]:
    """Return (std, p99, high_intensity_fraction) for fast blank/lesion checks."""
    with Image.open(image_path) as im:
        arr = np.asarray(im.convert("L"), dtype=np.float32)
    std = float(np.std(arr))
    p99 = float(np.percentile(arr, 99.0))
    bright_frac = float(np.mean(arr >= 200.0))
    return std, p99, bright_frac


def _extract_json_block(raw_text: str) -> str:
    """Strip optional thinking traces or markdown fences around JSON output."""
    text = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.DOTALL)
    if fence:
        return fence.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


def _enforce_grounding(
    payload: _RawTriagePayload,
    valid_unit_ids: set[str],
) -> tuple[list[TriageFinding], list[str], list[str]]:
    """Strip any hallucinated unit_ids and record a grounding note if found."""
    unassessable = list(payload.unassessable_aspects)
    hallucinated: set[str] = set()

    cleaned_findings: list[TriageFinding] = []
    for finding in payload.findings:
        kept = [uid for uid in finding.unit_ids if uid in valid_unit_ids]
        dropped = [uid for uid in finding.unit_ids if uid not in valid_unit_ids]
        hallucinated.update(dropped)
        cleaned_findings.append(finding.model_copy(update={"unit_ids": kept}))

    cleaned_followups = [
        uid for uid in payload.recommended_followup_units if uid in valid_unit_ids
    ]
    if hallucinated:
        unassessable.append(
            "Grounding guardrail removed unverified unit references: "
            + ", ".join(sorted(hallucinated))
        )
    return cleaned_findings, unassessable, cleaned_followups


class TriageBackend(ABC):
    """Unified interface for local multimodal triage VLMs."""

    model_id: str

    @abstractmethod
    def analyze_case(
        self,
        prompt: str,
        image_paths: list[Path],
        unit_ids: list[str],
    ) -> _RawTriagePayload:
        """Analyze an ordered list of visual units and return structured JSON."""

    @abstractmethod
    def compare_pairs(
        self,
        prompt: str,
        prior_paths: list[Path],
        current_paths: list[Path],
    ) -> _RawLongitudinalPayload:
        """Compare paired prior and current visual units longitudinally."""


class OllamaMedGemmaBackend(TriageBackend):
    """Local MedGemma 1.5 4B over loopback-only Ollama HTTP API."""

    def __init__(
        self,
        model: str = "medgemma1.5:4b",
        host: str | None = None,
        num_predict: int = 3072,
        num_ctx: int = 8192,
    ) -> None:
        from ollama import Client

        self.model_id = model
        resolved_host = host or os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
        self._client = Client(host=resolved_host)
        self._num_predict = num_predict
        self._num_ctx = num_ctx

    def _chat_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        image_paths: list[Path],
        schema_cls: type[BaseModel],
    ) -> Any:
        last_exc: ValidationError | None = None
        for attempt in range(2):
            prompt_text = user_prompt
            if attempt == 1:
                prompt_text = (
                    f"{user_prompt}\n\n"
                    "IMPORTANT: Your previous response was truncated. Be extremely concise: "
                    "keep summary to 2 sentences, at most 3 brief findings, and at most 3 "
                    "short unassessable_aspects so the JSON completes cleanly."
                )

            response = self._client.chat(
                model=self.model_id,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {
                        "role": "user",
                        "content": prompt_text,
                        "images": [str(p) for p in image_paths],
                    },
                ],
                format=schema_cls.model_json_schema(),
                options={
                    "temperature": 0.0,
                    "seed": 0,
                    "num_predict": self._num_predict,
                    "num_ctx": self._num_ctx,
                },
            )
            raw = response.message.content or ""
            try:
                return schema_cls.model_validate_json(_extract_json_block(raw))
            except ValidationError as exc:
                last_exc = exc
                if attempt == 0:
                    continue

        raise ValueError(
            f"MedGemma returned invalid structured payload for {schema_cls.__name__}: {last_exc}"
        ) from last_exc

    def analyze_case(
        self,
        prompt: str,
        image_paths: list[Path],
        unit_ids: list[str],
    ) -> _RawTriagePayload:
        _ = unit_ids
        system = (
            "You are a cautious biomedical research triage assistant. "
            "Never make clinical diagnoses or treatment recommendations. "
            "Cite ONLY the exact unit_ids supplied in the prompt. "
            "Be concise: keep summary under 3 sentences, emit at most 4 findings "
            "(1-2 sentences each), and list at most 4 concise unassessable_aspects."
        )
        return self._chat_structured(system, prompt, image_paths, _RawTriagePayload)

    def compare_pairs(
        self,
        prompt: str,
        prior_paths: list[Path],
        current_paths: list[Path],
    ) -> _RawLongitudinalPayload:
        interleaved: list[Path] = []
        for p_img, c_img in zip(prior_paths, current_paths, strict=False):
            interleaved.extend([p_img, c_img])
        system = (
            "You are a cautious biomedical research assistant performing longitudinal image comparison. "
            "Images are supplied in alternating pairs: Prior followed by Current. "
            "Classify overall_change strictly as new, improved, worsened, unchanged, or indeterminate. "
            "Keep rationale concise (1-2 sentences) and list at most 3 unassessable_aspects."
        )
        return self._chat_structured(
            system, prompt, interleaved, _RawLongitudinalPayload
        )


class DeterministicMockVLM(TriageBackend):
    """Offline pixel-aware mock VLM for fast, deterministic unit tests and dry runs."""

    def __init__(self, inject_hallucinated_ref: bool = False) -> None:
        self.model_id = "mock-medgemma-1.5-4b"
        self._inject_hallucinated_ref = inject_hallucinated_ref

    def analyze_case(
        self,
        prompt: str,
        image_paths: list[Path],
        unit_ids: list[str],
    ) -> _RawTriagePayload:
        _ = prompt
        scored: list[tuple[str, float, float]] = []
        for uid, path in zip(unit_ids, image_paths, strict=True):
            std, _p99, bright_frac = _image_signal_stats(path)
            scored.append((uid, std, bright_frac))

        focal_units = [uid for uid, _std, bfrac in scored if bfrac >= 0.002]
        findings: list[TriageFinding] = []
        if focal_units:
            cited = list(focal_units[:3])
            if self._inject_hallucinated_ref:
                cited.append("ghost-unit-9999")
            findings.append(
                TriageFinding(
                    label="focal_hyperintense_region",
                    unit_ids=cited,
                    observation=(
                        f"Elevated high-intensity signal cluster detected across "
                        f"{len(focal_units)} inspected unit(s)."
                    ),
                    confidence=ConfidenceTier.MODERATE,
                    requires_human_review=True,
                )
            )
            summary = (
                f"Inspected {len(unit_ids)} visual units; focal hyperintense region "
                f"flagged for research review on {len(focal_units)} slice(s)."
            )
        else:
            summary = (
                f"Inspected {len(unit_ids)} visual units; no high-intensity focal cluster "
                f"exceeded screening threshold."
            )

        return _RawTriagePayload(
            status="completed",
            summary=summary,
            findings=findings,
            unassessable_aspects=[
                "Only subsampled 2D axial slices were provided; full 3D isotropic review required.",
                "Clinical history and acquisition calibration phantom not included.",
            ],
            recommended_followup_units=focal_units[:2],
        )

    def compare_pairs(
        self,
        prompt: str,
        prior_paths: list[Path],
        current_paths: list[Path],
    ) -> _RawLongitudinalPayload:
        _ = prompt
        prior_bright = float(np.mean([_image_signal_stats(p)[2] for p in prior_paths]))
        curr_bright = float(np.mean([_image_signal_stats(p)[2] for p in current_paths]))
        delta = curr_bright - prior_bright

        if prior_bright < 0.0005 and curr_bright >= 0.002:
            change = LongitudinalChange.NEW
        elif delta >= 0.003:
            change = LongitudinalChange.WORSENED
        elif delta <= -0.003:
            change = LongitudinalChange.IMPROVED
        else:
            change = LongitudinalChange.UNCHANGED

        return _RawLongitudinalPayload(
            overall_change=change,
            rationale=(
                f"Mean high-intensity area fraction moved from {prior_bright:.4f} (prior) "
                f"to {curr_bright:.4f} (current); delta={delta:+.4f}."
            ),
            unassessable_aspects=[
                "Slice registration between timepoints was assumed from normalized index order."
            ],
        )


def _select_units_even(units: list[VisualUnit], max_slices: int) -> list[VisualUnit]:
    if len(units) <= max_slices:
        return list(units)
    picks = np.linspace(0, len(units) - 1, num=max_slices, dtype=int)
    return [units[i] for i in picks]


class TriageEngine:
    """Orchestrates two-stage slice selection, RAG protocol context, MedGemma 1.5, and daftar."""

    def __init__(
        self,
        workspace_dir: Path,
        vlm: TriageBackend,
        store: MultimodalVectorStore | None = None,
        embedder: EmbeddingBackend | None = None,
    ) -> None:
        self.workspace_dir = workspace_dir
        self.vlm = vlm
        self.store = store
        self.embedder = embedder

    def _load_case(self, case_id: str) -> tuple[CaseBundle, Path]:
        case_dir = self.workspace_dir / "cases" / case_id
        bundle_path = case_dir / "bundle.json"
        if not bundle_path.exists():
            raise FileNotFoundError(f"Case bundle not found: {bundle_path}")
        bundle = CaseBundle.model_validate_json(bundle_path.read_text(encoding="utf-8"))
        return bundle, case_dir

    def _select_units(
        self,
        bundle: CaseBundle,
        max_slices: int,
        focus_query: str | None,
    ) -> list[VisualUnit]:
        if focus_query and self.store is not None and self.embedder is not None:
            hits = self.store.search_text(
                query=focus_query,
                embedder=self.embedder,
                limit=max_slices,
                item_kind="visual_unit",
                case_id=bundle.case_id,
            )
            by_id = {u.unit_id: u for u in bundle.units}
            selected = [by_id[h.item_id] for h in hits if h.item_id in by_id]
            if selected:
                selected.sort(key=lambda u: int(u.coords.get("order_rank", 0)))
                return selected
        return _select_units_even(bundle.units, max_slices=max_slices)

    def _retrieve_protocols(
        self,
        bundle: CaseBundle,
        focus_query: str | None,
        limit: int = 3,
    ) -> list[tuple[str, str]]:
        if self.store is None or self.embedder is None:
            return []
        q = focus_query or f"{bundle.modality.value} triage protocol"
        hits = self.store.search_text(
            query=q,
            embedder=self.embedder,
            limit=limit,
            modality="protocol",
        )
        return [(h.item_id, h.text) for h in hits]

    def triage_case(
        self,
        case_id: str,
        focus_query: str | None = None,
        max_slices: int = 8,
        save_report: bool = True,
    ) -> TriageReport:
        bundle, case_dir = self._load_case(case_id)
        selected = self._select_units(bundle, max_slices=max_slices, focus_query=focus_query)
        protocols = self._retrieve_protocols(bundle, focus_query=focus_query)

        image_paths = [case_dir / u.image_path for u in selected]
        unit_ids = [u.unit_id for u in selected]

        # Deterministic pre-inference abstention check on blank/corrupted units
        signal_stds = [_image_signal_stats(p)[0] for p in image_paths]
        all_blank = (not image_paths) or all(s < BLANK_SLICE_STD_THRESHOLD for s in signal_stds)

        unit_lines = "\n".join(
            f"- Image {i + 1}: unit_id={u.unit_id} | {u.caption}"
            for i, u in enumerate(selected)
        )
        proto_block = (
            "\n".join(f"[{pid}] {txt[:400]}" for pid, txt in protocols)
            if protocols
            else "None retrieved."
        )
        prompt = (
            f"Case ID: {bundle.case_id} (modality={bundle.modality.value})\n"
            f"Focus query: {focus_query or 'General research triage screening'}\n\n"
            f"Ordered visual units attached:\n{unit_lines}\n\n"
            f"Local SOP / protocol context:\n{proto_block}\n\n"
            "Return structured JSON describing observable image features, citing only the "
            "exact unit_ids listed above, and explicitly noting any unassessable aspects."
        )
        prompt_sha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()

        params = {
            "case_id": case_id,
            "model_id": self.vlm.model_id,
            "max_slices": max_slices,
            "focus_query": focus_query or "",
            "prompt_sha256": prompt_sha,
            "temperature": 0.0,
            "unit_ids": unit_ids,
            "protocol_ids": [pid for pid, _ in protocols],
        }

        with daftar.track("nishan.triage.case", params=params, seed=0) as run:
            run.add_input(str(case_dir / "bundle.json"))
            if all_blank:
                report = TriageReport(
                    case_id=case_id,
                    model_id=self.vlm.model_id,
                    status="abstained",
                    summary=(
                        "Abstained before inference: all selected visual units have near-zero "
                        "intensity variance (blank or corrupted slices)."
                    ),
                    findings=[],
                    unassessable_aspects=[
                        "All selected visual units failed minimum signal-variance check.",
                        "Re-check source scan windowing or file integrity before triage.",
                    ],
                    inspected_unit_ids=unit_ids,
                    retrieved_protocol_ids=[pid for pid, _ in protocols],
                )
            else:
                raw_payload = self.vlm.analyze_case(
                    prompt=prompt,
                    image_paths=image_paths,
                    unit_ids=unit_ids,
                )
                findings, unassessable, followups = _enforce_grounding(
                    raw_payload,
                    valid_unit_ids=set(unit_ids),
                )
                report = TriageReport(
                    case_id=case_id,
                    model_id=self.vlm.model_id,
                    status=raw_payload.status,
                    summary=raw_payload.summary,
                    findings=findings,
                    unassessable_aspects=unassessable,
                    recommended_followup_units=followups,
                    inspected_unit_ids=unit_ids,
                    retrieved_protocol_ids=[pid for pid, _ in protocols],
                )

            run.log_result("status", report.status)
            run.log_result("n_findings", len(report.findings))
            run.log_result("n_inspected_units", len(unit_ids))
            run_id = getattr(run, "run_id", None) or getattr(run, "id", None)

        report.daftar_run_id = str(run_id) if run_id else None
        if save_report:
            report.save(case_dir)
        return report

    def compare_cases(
        self,
        prior_case_id: str,
        current_case_id: str,
        max_pairs: int = 4,
        save_report: bool = True,
    ) -> LongitudinalReport:
        prior_bundle, prior_dir = self._load_case(prior_case_id)
        curr_bundle, curr_dir = self._load_case(current_case_id)

        n_pairs = min(max_pairs, len(prior_bundle.units), len(curr_bundle.units))
        prior_units = _select_units_even(prior_bundle.units, max_slices=n_pairs)
        curr_units = _select_units_even(curr_bundle.units, max_slices=n_pairs)

        prior_paths = [prior_dir / u.image_path for u in prior_units]
        curr_paths = [curr_dir / u.image_path for u in curr_units]
        pairs = [
            {"prior_unit_id": pu.unit_id, "current_unit_id": cu.unit_id}
            for pu, cu in zip(prior_units, curr_units, strict=True)
        ]

        pair_lines = "\n".join(
            f"- Pair {i + 1}: Prior={p['prior_unit_id']} vs Current={p['current_unit_id']}"
            for i, p in enumerate(pairs)
        )
        prompt = (
            f"Longitudinal comparison:\n"
            f"Prior Case: {prior_case_id}\nCurrent Case: {current_case_id}\n\n"
            f"Alternating image pairs attached (Prior then Current):\n{pair_lines}\n\n"
            "Classify overall_change as one of: new, improved, worsened, unchanged, indeterminate. "
            "Provide a grounded one-to-two sentence rationale and list any unassessable aspects."
        )
        prompt_sha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()

        params = {
            "prior_case_id": prior_case_id,
            "current_case_id": current_case_id,
            "model_id": self.vlm.model_id,
            "n_pairs": len(pairs),
            "prompt_sha256": prompt_sha,
            "temperature": 0.0,
        }

        with daftar.track("nishan.triage.longitudinal", params=params, seed=0) as run:
            run.add_input(str(prior_dir / "bundle.json"))
            run.add_input(str(curr_dir / "bundle.json"))

            raw = self.vlm.compare_pairs(
                prompt=prompt,
                prior_paths=prior_paths,
                current_paths=curr_paths,
            )
            report = LongitudinalReport(
                prior_case_id=prior_case_id,
                current_case_id=current_case_id,
                model_id=self.vlm.model_id,
                overall_change=raw.overall_change,
                rationale=raw.rationale,
                compared_unit_pairs=pairs,
                unassessable_aspects=raw.unassessable_aspects,
            )
            run.log_result("overall_change", report.overall_change.value)
            run.log_result("n_pairs", len(pairs))
            run_id = getattr(run, "run_id", None) or getattr(run, "id", None)

        report.daftar_run_id = str(run_id) if run_id else None
        if save_report:
            report.save(curr_dir)
        return report