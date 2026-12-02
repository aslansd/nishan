from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class Modality(StrEnum):
    NEURO_3D = "neuro_3d"
    MICROSCOPY = "microscopy"
    EEG_MULTIMODAL = "eeg_multimodal"


class VisualUnit(BaseModel):
    """One 896x896 RGB image ready for EmbeddingGemma 2 and MedGemma 1.5."""

    unit_id: str
    modality: Modality
    image_path: str  # relative to case directory
    sha256: str
    width: int = 896
    height: int = 896
    coords: dict[str, Any] = Field(default_factory=dict)
    window_spec: str = "volume_percentile_1_99"
    caption: str = ""


class TextArtifact(BaseModel):
    """De-identified report, protocol snippet, or acquisition summary."""

    artifact_id: str
    title: str
    text: str
    source_kind: str = "metadata"


class CaseBundle(BaseModel):
    """Normalized, de-identified local case consumed by all downstream models."""

    case_id: str
    modality: Modality
    created_utc: str = Field(
        default_factory=lambda: datetime.now(UTC).isoformat()
    )
    source_sha256: str
    phi_scrubbed: bool = True
    daftar_run_id: str | None = None
    units: list[VisualUnit] = Field(default_factory=list)
    texts: list[TextArtifact] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    def save(self, case_dir: Path) -> Path:
        case_dir.mkdir(parents=True, exist_ok=True)
        out = case_dir / "bundle.json"
        out.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return out