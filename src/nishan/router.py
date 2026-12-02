from __future__ import annotations

import os
import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import daftar
from pydantic import BaseModel, Field, field_validator

from nishan.embeddings import EmbeddingBackend
from nishan.schema import CaseBundle
from nishan.store import MultimodalVectorStore
from nishan.triage import TriageBackend, TriageEngine

_SAFE_CASE_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,80}$")


def _validate_case_id(value: str) -> str:
    cleaned = value.strip()
    if not _SAFE_CASE_ID_RE.match(cleaned) or ".." in cleaned:
        raise ValueError(f"Unsafe or invalid case_id: {value!r}")
    return cleaned


class ListCasesArgs(BaseModel):
    pass


class SearchWorkspaceArgs(BaseModel):
    query: str = Field(..., min_length=1, max_length=300)
    modality: str | None = None
    limit: int = Field(default=5, ge=1, le=20)


class RunCaseTriageArgs(BaseModel):
    case_id: str
    focus_query: str | None = None
    max_slices: int = Field(default=6, ge=1, le=16)

    @field_validator("case_id")
    @classmethod
    def _check_id(cls, v: str) -> str:
        return _validate_case_id(v)


class CompareLongitudinalArgs(BaseModel):
    prior_case_id: str = Field(
        ...,
        description="Exact full case_id of the earlier baseline scan.",
    )
    current_case_id: str = Field(
        ...,
        description="Exact full case_id of the later follow-up scan.",
    )
    max_pairs: int = Field(default=4, ge=1, le=8)

    @field_validator("prior_case_id", "current_case_id")
    @classmethod
    def _check_ids(cls, v: str) -> str:
        return _validate_case_id(v)


class RoutedToolCall(BaseModel):
    """Normalized tool call emitted by FunctionGemma or a mock router."""

    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    router_model: str


class DispatchResult(BaseModel):
    """Validated result of executing one locally routed tool call."""

    tool_name: str
    arguments: dict[str, Any]
    router_model: str
    output: dict[str, Any]
    daftar_run_id: str | None = None


def _ollama_tool_schemas(available_cases: list[str] | None = None) -> list[dict[str, Any]]:
    triage_schema = RunCaseTriageArgs.model_json_schema()
    compare_schema = CompareLongitudinalArgs.model_json_schema()

    if available_cases:
        triage_schema["properties"]["case_id"]["enum"] = available_cases
        compare_schema["properties"]["prior_case_id"]["enum"] = available_cases
        compare_schema["properties"]["current_case_id"]["enum"] = available_cases

    return [
        {
            "type": "function",
            "function": {
                "name": "list_cases",
                "description": "List all ingested biomedical cases in the local nishan workspace.",
                "parameters": ListCasesArgs.model_json_schema(),
            },
        },
        {
            "type": "function",
            "function": {
                "name": "search_workspace",
                "description": "Search local visual slices, reports, and SOP protocols by text query.",
                "parameters": SearchWorkspaceArgs.model_json_schema(),
            },
        },
        {
            "type": "function",
            "function": {
                "name": "run_case_triage",
                "description": "Run structured MedGemma 1.5 triage on a specific local case_id.",
                "parameters": triage_schema,
            },
        },
        {
            "type": "function",
            "function": {
                "name": "compare_longitudinal",
                "description": "Compare a prior case against a current case longitudinally with MedGemma 1.5.",
                "parameters": compare_schema,
            },
        },
    ]


class RouterBackend(ABC):
    """Maps a natural-language workstation request to one structured tool call."""

    model_id: str

    @abstractmethod
    def route(self, user_request: str, available_cases: list[str]) -> RoutedToolCall:
        """Select a local tool and arguments for the user request."""


class OllamaFunctionGemmaRouter(RouterBackend):
    """Local FunctionGemma (270M) tool dispatcher over loopback Ollama."""

    def __init__(
        self,
        model: str = "functiongemma",
        host: str | None = None,
    ) -> None:
        from ollama import Client

        self.model_id = model
        resolved_host = host or os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
        self._client = Client(host=resolved_host)

    def route(self, user_request: str, available_cases: list[str]) -> RoutedToolCall:
        response = self._client.chat(
            model=self.model_id,
            messages=[
                {
                    "role": "developer",
                    "content": (
                        "You are a local tool router for the nishan biomedical workstation. "
                        f"Available case_ids: {available_cases}. "
                        "Select the single most appropriate tool call using exact full case_ids."
                    ),
                },
                {"role": "user", "content": user_request},
            ],
            tools=_ollama_tool_schemas(available_cases),
            options={"temperature": 0.0, "seed": 0},
        )
        calls = response.message.tool_calls or []
        if not calls:
            raise ValueError(
                f"FunctionGemma did not emit a tool call for request: {user_request!r}"
            )
        first = calls[0]
        raw_args = dict(first.function.arguments or {})
        cleaned_args = {
            k: v.strip() if isinstance(v, str) else v
            for k, v in raw_args.items()
        }
        return RoutedToolCall(
            tool_name=str(first.function.name).strip(),
            arguments=cleaned_args,
            router_model=self.model_id,
        )


class RuleBasedMockRouter(RouterBackend):
    """Deterministic zero-weight router for fast offline unit tests."""

    def __init__(self) -> None:
        self.model_id = "mock-functiongemma-270m"

    def route(self, user_request: str, available_cases: list[str]) -> RoutedToolCall:
        low = user_request.lower()
        found_cases = [cid for cid in available_cases if cid.lower() in low]

        if "compare" in low and len(found_cases) >= 2:
            # Preserve the order they appeared in the user's request
            ordered = sorted(found_cases, key=lambda cid: low.index(cid.lower()))
            return RoutedToolCall(
                tool_name="compare_longitudinal",
                arguments={
                    "prior_case_id": ordered[0],
                    "current_case_id": ordered[1],
                },
                router_model=self.model_id,
            )

        if "triage" in low or "analyze" in low or "screen" in low:
            target = found_cases[0] if found_cases else (available_cases[0] if available_cases else "")
            return RoutedToolCall(
                tool_name="run_case_triage",
                arguments={"case_id": target, "focus_query": user_request},
                router_model=self.model_id,
            )

        if "list" in low and "case" in low:
            return RoutedToolCall(
                tool_name="list_cases",
                arguments={},
                router_model=self.model_id,
            )

        return RoutedToolCall(
            tool_name="search_workspace",
            arguments={"query": user_request, "limit": 5},
            router_model=self.model_id,
        )


class WorkstationDispatcher:
    """Validates and executes locally routed FunctionGemma workstation calls."""

    def __init__(
        self,
        workspace_dir: Path,
        router: RouterBackend,
        vlm: TriageBackend,
        store: MultimodalVectorStore,
        embedder: EmbeddingBackend,
    ) -> None:
        self.workspace_dir = workspace_dir
        self.router = router
        self.store = store
        self.embedder = embedder
        self.engine = TriageEngine(
            workspace_dir=workspace_dir,
            vlm=vlm,
            store=store,
            embedder=embedder,
        )

    def list_case_ids(self) -> list[str]:
        cases_dir = self.workspace_dir / "cases"
        if not cases_dir.exists():
            return []
        return sorted(
            p.name
            for p in cases_dir.iterdir()
            if p.is_dir() and (p / "bundle.json").exists()
        )

    def execute_call(self, call: RoutedToolCall) -> DispatchResult:
        """Strictly validate arguments with Pydantic, then run the local action."""
        params = {
            "tool_name": call.tool_name,
            "router_model": call.router_model,
            "arguments": call.arguments,
        }

        with daftar.track("nishan.router.dispatch", params=params, seed=0) as run:
            if call.tool_name == "list_cases":
                ListCasesArgs.model_validate(call.arguments)
                cases = []
                for cid in self.list_case_ids():
                    b = CaseBundle.model_validate_json(
                        (self.workspace_dir / "cases" / cid / "bundle.json").read_text(
                            encoding="utf-8"
                        )
                    )
                    cases.append(
                        {
                            "case_id": b.case_id,
                            "modality": b.modality.value,
                            "n_units": len(b.units),
                        }
                    )
                output: dict[str, Any] = {"cases": cases}

            elif call.tool_name == "search_workspace":
                args = SearchWorkspaceArgs.model_validate(call.arguments)
                hits = self.store.search_text(
                    query=args.query,
                    embedder=self.embedder,
                    limit=args.limit,
                    modality=args.modality,
                )
                output = {"hits": [h.model_dump(mode="json") for h in hits]}

            elif call.tool_name == "run_case_triage":
                args = RunCaseTriageArgs.model_validate(call.arguments)
                report = self.engine.triage_case(
                    case_id=args.case_id,
                    focus_query=args.focus_query,
                    max_slices=args.max_slices,
                )
                output = report.model_dump(mode="json")

            elif call.tool_name == "compare_longitudinal":
                args = CompareLongitudinalArgs.model_validate(call.arguments)
                report = self.engine.compare_cases(
                    prior_case_id=args.prior_case_id,
                    current_case_id=args.current_case_id,
                    max_pairs=args.max_pairs,
                )
                output = report.model_dump(mode="json")

            else:
                raise ValueError(f"Unknown or disallowed tool: {call.tool_name!r}")

            run.log_result("tool_name", call.tool_name)
            run_id = getattr(run, "run_id", None) or getattr(run, "id", None)

        return DispatchResult(
            tool_name=call.tool_name,
            arguments=call.arguments,
            router_model=call.router_model,
            output=output,
            daftar_run_id=str(run_id) if run_id else None,
        )

    def handle_request(self, user_request: str) -> DispatchResult:
        call = self.router.route(
            user_request=user_request,
            available_cases=self.list_case_ids(),
        )
        return self.execute_call(call)