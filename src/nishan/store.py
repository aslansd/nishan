from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import daftar
from pydantic import BaseModel

from nishan.embeddings import EmbeddingBackend, QueryTask
from nishan.schema import CaseBundle


class SearchHit(BaseModel):
    """Single multimodal match returned from the local LanceDB index."""

    item_id: str
    case_id: str
    modality: str
    item_kind: str
    score: float
    title: str
    text: str
    image_path: str
    coords: dict[str, Any]
    model_id: str


def _escape_sql_literal(value: str) -> str:
    return value.replace("'", "''")


def _chunk_text(text: str, max_chars: int = 1200, overlap: int = 150) -> list[str]:
    clean = text.strip()
    if not clean:
        return []
    chunks: list[str] = []
    start = 0
    while start < len(clean):
        end = min(len(clean), start + max_chars)
        chunks.append(clean[start:end].strip())
        if end >= len(clean):
            break
        start = max(end - overlap, start + 1)
    return [c for c in chunks if c]


class MultimodalVectorStore:
    """Local, air-gapped LanceDB store unifying visual units, notes, and SOPs."""

    table_name = "nishan_items"

    def __init__(self, workspace_dir: Path, dim: int = 256) -> None:
        self.workspace_dir = workspace_dir
        self.dim = dim
        self.db_dir = workspace_dir / "lancedb"
        self.db_dir.mkdir(parents=True, exist_ok=True)
        
        try:
            import lancedb
        except ImportError as exc:
            raise ImportError(
                "LanceDB is required for vector indexing/search. "
                'Install it with: pip install "nishan[search]"'
            ) from exc
        self._db = lancedb.connect(str(self.db_dir))

    def _arrow_schema(self) -> Any:
        import pyarrow as pa
        return pa.schema(
            [
                pa.field("item_id", pa.string()),
                pa.field("case_id", pa.string()),
                pa.field("modality", pa.string()),
                pa.field("item_kind", pa.string()),
                pa.field("title", pa.string()),
                pa.field("text", pa.string()),
                pa.field("image_path", pa.string()),
                pa.field("coords_json", pa.string()),
                pa.field("content_sha256", pa.string()),
                pa.field("model_id", pa.string()),
                pa.field("embed_dim", pa.int32()),
                pa.field("vector", pa.list_(pa.float32(), self.dim)),
            ]
        )

    def _get_or_create_table(self) -> Any:
        return self._db.create_table(
            self.table_name,
            schema=self._arrow_schema(),
            exist_ok=True,
        )

    def count_rows(self) -> int:
        tbl = self._get_or_create_table()
        return int(tbl.count_rows())

    def index_case(
        self,
        bundle: CaseBundle,
        case_dir: Path,
        embedder: EmbeddingBackend,
        interleave_caption: bool = False,
    ) -> dict[str, Any]:
        """Idempotently index all visual units and text artifacts for one CaseBundle."""
        if embedder.dim != self.dim:
            raise ValueError(
                f"Embedder dim ({embedder.dim}) != store dim ({self.dim})"
            )

        params = {
            "case_id": bundle.case_id,
            "modality": bundle.modality.value,
            "model_id": embedder.model_id,
            "embed_dim": embedder.dim,
            "interleave_caption": interleave_caption,
        }

        with daftar.track("nishan.index.case", params=params, seed=0) as run:
            bundle_file = case_dir / "bundle.json"
            if bundle_file.exists():
                run.add_input(str(bundle_file))

            rows: list[dict[str, Any]] = []
            for unit in bundle.units:
                img_abs = case_dir / unit.image_path
                vec = embedder.embed_image(
                    img_abs,
                    caption=unit.caption if interleave_caption else None,
                )
                rel_to_ws = str(img_abs.relative_to(self.workspace_dir))
                rows.append(
                    {
                        "item_id": unit.unit_id,
                        "case_id": bundle.case_id,
                        "modality": unit.modality.value,
                        "item_kind": "visual_unit",
                        "title": unit.unit_id,
                        "text": unit.caption,
                        "image_path": rel_to_ws,
                        "coords_json": json.dumps(unit.coords, sort_keys=True),
                        "content_sha256": unit.sha256,
                        "model_id": embedder.model_id,
                        "embed_dim": embedder.dim,
                        "vector": vec.tolist(),
                    }
                )

            for artifact in bundle.texts:
                vec = embedder.embed_document(artifact.text, title=artifact.title)
                text_hash = hashlib.sha256(artifact.text.encode("utf-8")).hexdigest()
                rows.append(
                    {
                        "item_id": artifact.artifact_id,
                        "case_id": bundle.case_id,
                        "modality": bundle.modality.value,
                        "item_kind": "text_artifact",
                        "title": artifact.title,
                        "text": artifact.text,
                        "image_path": "",
                        "coords_json": "{}",
                        "content_sha256": text_hash,
                        "model_id": embedder.model_id,
                        "embed_dim": embedder.dim,
                        "vector": vec.tolist(),
                    }
                )

            tbl = self._get_or_create_table()
            escaped_case = _escape_sql_literal(bundle.case_id)
            tbl.delete(f"case_id = '{escaped_case}'")
            if rows:
                tbl.add(rows)

            run.log_result("n_visual_units", len(bundle.units))
            run.log_result("n_text_artifacts", len(bundle.texts))
            run.log_result("total_rows_indexed", len(rows))
            run_id = getattr(run, "run_id", None) or getattr(run, "id", None)

        return {
            "case_id": bundle.case_id,
            "rows_indexed": len(rows),
            "daftar_run_id": str(run_id) if run_id else None,
        }

    def index_protocol(
        self,
        protocol_path: Path,
        embedder: EmbeddingBackend,
        title: str | None = None,
    ) -> dict[str, Any]:
        """Chunk and index a local lab SOP / clinical protocol (.md or .txt)."""
        if embedder.dim != self.dim:
            raise ValueError(
                f"Embedder dim ({embedder.dim}) != store dim ({self.dim})"
            )

        raw = protocol_path.read_text(encoding="utf-8")
        doc_hash = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        doc_id = f"protocol-{doc_hash[:10]}"
        doc_title = title or protocol_path.stem.replace("_", " ").strip()
        chunks = _chunk_text(raw)

        params = {
            "protocol_id": doc_id,
            "model_id": embedder.model_id,
            "embed_dim": embedder.dim,
            "n_chunks": len(chunks),
        }

        with daftar.track("nishan.index.protocol", params=params, seed=0) as run:
            run.add_input(str(protocol_path))
            rows: list[dict[str, Any]] = []
            for idx, chunk in enumerate(chunks):
                vec = embedder.embed_document(chunk, title=doc_title)
                rows.append(
                    {
                        "item_id": f"{doc_id}-c{idx:03d}",
                        "case_id": doc_id,
                        "modality": "protocol",
                        "item_kind": "text_artifact",
                        "title": f"{doc_title} (chunk {idx + 1}/{len(chunks)})",
                        "text": chunk,
                        "image_path": "",
                        "coords_json": json.dumps({"chunk_index": idx}),
                        "content_sha256": hashlib.sha256(
                            chunk.encode("utf-8")
                        ).hexdigest(),
                        "model_id": embedder.model_id,
                        "embed_dim": embedder.dim,
                        "vector": vec.tolist(),
                    }
                )

            tbl = self._get_or_create_table()
            escaped_id = _escape_sql_literal(doc_id)
            tbl.delete(f"case_id = '{escaped_id}'")
            if rows:
                tbl.add(rows)

            run.log_result("n_chunks_indexed", len(rows))
            run_id = getattr(run, "run_id", None) or getattr(run, "id", None)

        return {
            "protocol_id": doc_id,
            "chunks_indexed": len(rows),
            "daftar_run_id": str(run_id) if run_id else None,
        }

    def _run_vector_search(
        self,
        query_vec: list[float],
        limit: int = 5,
        modality: str | None = None,
        item_kind: str | None = None,
        case_id: str | None = None,
        exclude_case_id: str | None = None,
    ) -> list[SearchHit]:
        tbl = self._get_or_create_table()
        if tbl.count_rows() == 0:
            return []

        predicates: list[str] = []
        if modality:
            predicates.append(f"modality = '{_escape_sql_literal(modality)}'")
        if item_kind:
            predicates.append(f"item_kind = '{_escape_sql_literal(item_kind)}'")
        if case_id:
            predicates.append(f"case_id = '{_escape_sql_literal(case_id)}'")
        if exclude_case_id:
            predicates.append(f"case_id != '{_escape_sql_literal(exclude_case_id)}'")

        q = tbl.search(query_vec).metric("cosine")
        if predicates:
            q = q.where(" AND ".join(predicates), prefilter=True)

        raw_hits = q.limit(limit).to_list()
        hits: list[SearchHit] = []
        for row in raw_hits:
            dist = float(row.get("_distance", 1.0))
            hits.append(
                SearchHit(
                    item_id=str(row["item_id"]),
                    case_id=str(row["case_id"]),
                    modality=str(row["modality"]),
                    item_kind=str(row["item_kind"]),
                    score=round(1.0 - dist, 4),
                    title=str(row["title"]),
                    text=str(row["text"]),
                    image_path=str(row["image_path"]),
                    coords=json.loads(str(row.get("coords_json", "{}"))),
                    model_id=str(row["model_id"]),
                )
            )
        return hits

    def search_text(
        self,
        query: str,
        embedder: EmbeddingBackend,
        limit: int = 5,
        task: QueryTask = "search",
        modality: str | None = None,
        item_kind: str | None = None,
        case_id: str | None = None,
    ) -> list[SearchHit]:
        q_vec = embedder.embed_query(query, task=task).tolist()
        return self._run_vector_search(
            q_vec,
            limit=limit,
            modality=modality,
            item_kind=item_kind,
            case_id=case_id,
        )

    def search_image(
        self,
        image_path: Path,
        embedder: EmbeddingBackend,
        limit: int = 5,
        modality: str | None = None,
        item_kind: str | None = None,
        exclude_case_id: str | None = None,
    ) -> list[SearchHit]:
        q_vec = embedder.embed_image_query(image_path).tolist()
        return self._run_vector_search(
            q_vec,
            limit=limit,
            modality=modality,
            item_kind=item_kind,
            exclude_case_id=exclude_case_id,
        )