from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

from nishan.airgap import enable_airgap
from nishan.embeddings import EmbeddingBackend
from nishan.privacy import build_dp_cohort_corpus
from nishan.router import RouterBackend, WorkstationDispatcher
from nishan.schema import CaseBundle
from nishan.store import MultimodalVectorStore
from nishan.triage import (
    DISCLAIMER_TEXT,
    LongitudinalReport,
    TriageBackend,
    TriageEngine,
    TriageReport,
)

_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9._-]{1,120}$")
_UI_INDEX = Path(__file__).parent / "ui" / "index.html"


def _assert_safe_token(value: str, label: str) -> str:
    if not _SAFE_NAME_RE.match(value) or ".." in value:
        raise HTTPException(status_code=400, detail=f"Invalid {label}: {value!r}")
    return value


class SearchRequest(BaseModel):
    query: str | None = None
    case_id: str | None = None
    unit_id: str | None = None
    modality: str | None = None
    item_kind: str | None = None
    limit: int = Field(default=6, ge=1, le=20)


class TriageRequest(BaseModel):
    case_id: str
    focus_query: str | None = None
    max_slices: int = Field(default=6, ge=1, le=16)


class CompareRequest(BaseModel):
    prior_case_id: str
    current_case_id: str
    max_pairs: int = Field(default=4, ge=1, le=8)


class AskRequest(BaseModel):
    request: str = Field(..., min_length=1, max_length=500)


@dataclass
class WorkstationState:
    workspace_dir: Path
    embedder: EmbeddingBackend
    vlm: TriageBackend
    router: RouterBackend
    store: MultimodalVectorStore
    engine: TriageEngine
    dispatcher: WorkstationDispatcher


def _list_case_bundles(workspace_dir: Path) -> list[CaseBundle]:
    cases_dir = workspace_dir / "cases"
    if not cases_dir.exists():
        return []
    out: list[CaseBundle] = []
    for cdir in sorted(p for p in cases_dir.iterdir() if p.is_dir()):
        bpath = cdir / "bundle.json"
        if bpath.exists():
            out.append(CaseBundle.model_validate_json(bpath.read_text(encoding="utf-8")))
    return out


def _load_saved_reports(case_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    reports_dir = case_dir / "reports"
    triage_reps: list[dict[str, Any]] = []
    long_reps: list[dict[str, Any]] = []
    if not reports_dir.exists():
        return triage_reps, long_reps

    for rpath in sorted(reports_dir.glob("triage_*.json"), reverse=True):
        rep = TriageReport.model_validate_json(rpath.read_text(encoding="utf-8"))
        triage_reps.append(rep.model_dump(mode="json") | {"file": rpath.name})
    for rpath in sorted(reports_dir.glob("longitudinal_*.json"), reverse=True):
        rep = LongitudinalReport.model_validate_json(rpath.read_text(encoding="utf-8"))
        long_reps.append(rep.model_dump(mode="json") | {"file": rpath.name})
    return triage_reps, long_reps


def _collect_provenance(workspace_dir: Path, limit: int = 30) -> list[dict[str, Any]]:
    """Read local daftar JSON manifests if available, plus workspace run IDs."""
    records: list[dict[str, Any]] = []
    for candidate_root in (Path.cwd() / ".daftar", workspace_dir / ".daftar"):
        if not candidate_root.exists():
            continue
        for jpath in sorted(
            candidate_root.rglob("*.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        ):
            try:
                data = json.loads(jpath.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(data, dict):
                continue
            run_id = data.get("run_id") or data.get("id") or jpath.stem
            records.append(
                {
                    "run_id": str(run_id),
                    "label": str(data.get("label", "unknown")),
                    "status": str(data.get("status", "recorded")),
                    "started": str(data.get("started_at") or data.get("started") or ""),
                    "params": data.get("params") or data.get("param") or {},
                    "results": data.get("results") or data.get("result") or {},
                }
            )
            if len(records) >= limit:
                return records
    return records


def create_app(
    workspace_dir: Path,
    embedder: EmbeddingBackend,
    vlm: TriageBackend,
    router: RouterBackend,
) -> FastAPI:
    """Build the air-gapped nishan FastAPI application."""
    enable_airgap()
    store = MultimodalVectorStore(workspace_dir=workspace_dir, dim=embedder.dim)
    engine = TriageEngine(
        workspace_dir=workspace_dir,
        vlm=vlm,
        store=store,
        embedder=embedder,
    )
    dispatcher = WorkstationDispatcher(
        workspace_dir=workspace_dir,
        router=router,
        vlm=vlm,
        store=store,
        embedder=embedder,
    )
    state = WorkstationState(
        workspace_dir=workspace_dir,
        embedder=embedder,
        vlm=vlm,
        router=router,
        store=store,
        engine=engine,
        dispatcher=dispatcher,
    )

    api = FastAPI(
        title="nishan Air-Gapped Biomedical Workstation",
        version="0.1.0",
        docs_url="/api/docs",
        redoc_url=None,
    )

    @api.get("/", response_class=HTMLResponse)
    def serve_ui() -> HTMLResponse:
        if not _UI_INDEX.exists():
            raise HTTPException(status_code=500, detail="Workstation UI asset missing.")
        return HTMLResponse(_UI_INDEX.read_text(encoding="utf-8"))

    @api.get("/api/health")
    def health() -> dict[str, Any]:
        bundles = _list_case_bundles(state.workspace_dir)
        return {
            "status": "ok",
            "airgap_active": True,
            "workspace": str(state.workspace_dir),
            "n_cases": len(bundles),
            "n_vectors": state.store.count_rows(),
            "models": {
                "embedder": state.embedder.model_id,
                "embed_dim": state.embedder.dim,
                "vlm": state.vlm.model_id,
                "router": state.router.model_id,
            },
            "disclaimer": DISCLAIMER_TEXT,
        }

    @api.get("/api/cases")
    def list_cases() -> dict[str, Any]:
        items = []
        for b in _list_case_bundles(state.workspace_dir):
            cdir = state.workspace_dir / "cases" / b.case_id
            triage_reps, long_reps = _load_saved_reports(cdir)
            items.append(
                {
                    "case_id": b.case_id,
                    "modality": b.modality.value,
                    "created_utc": b.created_utc,
                    "phi_scrubbed": b.phi_scrubbed,
                    "n_units": len(b.units),
                    "n_texts": len(b.texts),
                    "n_triage_reports": len(triage_reps),
                    "n_longitudinal_reports": len(long_reps),
                    "daftar_run_id": b.daftar_run_id,
                }
            )
        return {"cases": items}

    @api.get("/api/cases/{case_id}")
    def get_case(case_id: str) -> dict[str, Any]:
        cid = _assert_safe_token(case_id, "case_id")
        cdir = state.workspace_dir / "cases" / cid
        bpath = cdir / "bundle.json"
        if not bpath.exists():
            raise HTTPException(status_code=404, detail=f"Case not found: {cid}")
        bundle = CaseBundle.model_validate_json(bpath.read_text(encoding="utf-8"))
        triage_reps, long_reps = _load_saved_reports(cdir)
        return {
            "bundle": bundle.model_dump(mode="json"),
            "triage_reports": triage_reps,
            "longitudinal_reports": long_reps,
        }

    @api.get("/api/cases/{case_id}/units/{filename}")
    def get_unit_image(case_id: str, filename: str) -> FileResponse:
        cid = _assert_safe_token(case_id, "case_id")
        fname = _assert_safe_token(filename, "filename")
        units_dir = (state.workspace_dir / "cases" / cid / "units").resolve()
        target = (units_dir / fname).resolve()
        if not target.is_relative_to(units_dir) or not target.exists():
            raise HTTPException(status_code=404, detail="Visual unit image not found.")
        return FileResponse(target, media_type="image/png")

    @api.post("/api/search")
    def search_workspace(req: SearchRequest) -> dict[str, Any]:
        if req.unit_id and req.case_id:
            cid = _assert_safe_token(req.case_id, "case_id")
            cdir = state.workspace_dir / "cases" / cid
            bpath = cdir / "bundle.json"
            if not bpath.exists():
                raise HTTPException(status_code=404, detail=f"Case not found: {cid}")
            bundle = CaseBundle.model_validate_json(bpath.read_text(encoding="utf-8"))
            match = next((u for u in bundle.units if u.unit_id == req.unit_id), None)
            if match is None:
                raise HTTPException(status_code=404, detail=f"Unit not found: {req.unit_id}")
            hits = state.store.search_image(
                image_path=cdir / match.image_path,
                embedder=state.embedder,
                limit=req.limit,
                modality=req.modality,
                item_kind=req.item_kind,
            )
            return {"mode": "image", "hits": [h.model_dump(mode="json") for h in hits]}

        if not req.query or not req.query.strip():
            raise HTTPException(
                status_code=400, detail="Provide either query or (case_id + unit_id)."
            )
        hits = state.store.search_text(
            query=req.query.strip(),
            embedder=state.embedder,
            limit=req.limit,
            modality=req.modality,
            item_kind=req.item_kind,
        )
        return {"mode": "text", "hits": [h.model_dump(mode="json") for h in hits]}

    @api.post("/api/triage")
    def run_triage(req: TriageRequest) -> dict[str, Any]:
        cid = _assert_safe_token(req.case_id, "case_id")
        try:
            report = state.engine.triage_case(
                case_id=cid,
                focus_query=req.focus_query,
                max_slices=req.max_slices,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return report.model_dump(mode="json")

    @api.post("/api/compare")
    def run_compare(req: CompareRequest) -> dict[str, Any]:
        prior = _assert_safe_token(req.prior_case_id, "prior_case_id")
        curr = _assert_safe_token(req.current_case_id, "current_case_id")
        try:
            report = state.engine.compare_cases(
                prior_case_id=prior,
                current_case_id=curr,
                max_pairs=req.max_pairs,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return report.model_dump(mode="json")

    @api.post("/api/ask")
    def run_ask(req: AskRequest) -> dict[str, Any]:
        try:
            res = state.dispatcher.handle_request(req.request)
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return res.model_dump(mode="json")

    @api.get("/api/provenance")
    def get_provenance(limit: int = 25) -> dict[str, Any]:
        capped = max(1, min(limit, 100))
        return {"runs": _collect_provenance(state.workspace_dir, limit=capped)}

    @api.post("/api/privacy/prepare")
    def prepare_dp_corpus() -> dict[str, Any]:
        summary = build_dp_cohort_corpus(state.workspace_dir)
        return summary.model_dump(mode="json")

    return api