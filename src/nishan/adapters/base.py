from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from nishan.schema import CaseBundle, Modality


class ModalityAdapter(ABC):
    """Plugin interface implemented by Neuro3D, Microscopy, and EEG adapters."""

    modality: Modality

    @abstractmethod
    def can_handle(self, source_path: Path) -> bool:
        """Return True if this adapter supports the given file or directory."""

    @abstractmethod
    def ingest(
        self,
        source_path: Path,
        workspace_dir: Path,
        case_id: str | None = None,
        max_units: int = 16,
    ) -> CaseBundle:
        """Scrub identifiers, extract 896x896 RGB VisualUnits, and track provenance."""