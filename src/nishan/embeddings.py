from __future__ import annotations

import hashlib
import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image

SUPPORTED_MRL_DIMS = (128, 256, 512, 768)
QueryTask = Literal["search", "qa"]


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        return arr
    return (arr / norm).astype(np.float32)


class EmbeddingBackend(ABC):
    """Unified interface for multimodal text + image embedding engines."""

    model_id: str
    dim: int

    @abstractmethod
    def embed_document(self, text: str, title: str | None = None) -> np.ndarray:
        """Embed a corpus text chunk or clinical/lab protocol document."""

    @abstractmethod
    def embed_image(
        self, image_path: Path, caption: str | None = None
    ) -> np.ndarray:
        """Embed a visual unit (optionally interleaved with its caption)."""

    @abstractmethod
    def embed_query(self, query: str, task: QueryTask = "search") -> np.ndarray:
        """Embed a natural-language search or QA query."""

    @abstractmethod
    def embed_image_query(self, image_path: Path) -> np.ndarray:
        """Embed a query image for image-to-image / image-to-protocol search."""


class EmbeddingGemma2Backend(EmbeddingBackend):
    """Local EmbeddingGemma 2 (440M text+vision) via SentenceTransformers."""

    def __init__(
        self,
        model_source: str | Path = "google/embeddinggemma-2",
        dim: int = 256,
        local_files_only: bool = True,
        device: str | None = None,
    ) -> None:
        if dim not in SUPPORTED_MRL_DIMS:
            raise ValueError(f"dim must be one of {SUPPORTED_MRL_DIMS}, got {dim}")

        import torch
        from sentence_transformers import SentenceTransformer

        self.model_id = str(model_source)
        self.dim = dim

        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"

        # EmbeddingGemma 2 is incompatible with float16; use bfloat16 (CUDA) or float32.
        dtype = (
            torch.bfloat16
            if device == "cuda" and torch.cuda.is_bf16_supported()
            else torch.float32
        )

        self._model = SentenceTransformer(
            str(model_source),
            device=device,
            local_files_only=local_files_only,
            model_kwargs={"torch_dtype": dtype},
            config_kwargs={"audio_config": None},
        )

    def embed_document(self, text: str, title: str | None = None) -> np.ndarray:
        formatted = f"title: {title or 'none'} | text: {text}"
        vec = self._model.encode(
            formatted,
            prompt="",
            truncate_dim=self.dim,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return _l2_normalize(vec)

    def embed_image(
        self, image_path: Path, caption: str | None = None
    ) -> np.ndarray:
        if caption:
            payload: dict[str, str] = {
                "text": f"{caption} <|image|>",
                "image": str(image_path),
            }
            vec = self._model.encode(
                payload,
                prompt="",
                truncate_dim=self.dim,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
        else:
            vec = self._model.encode(
                {"image": str(image_path)},
                truncate_dim=self.dim,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
        return _l2_normalize(vec)

    def embed_query(self, query: str, task: QueryTask = "search") -> np.ndarray:
        prompt_name = "QuestionAnswering" if task == "qa" else "SearchQuery"
        vec = self._model.encode(
            query,
            prompt_name=prompt_name,
            truncate_dim=self.dim,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return _l2_normalize(vec)

    def embed_image_query(self, image_path: Path) -> np.ndarray:
        return self.embed_image(image_path, caption=None)


class DeterministicMockEmbedder(EmbeddingBackend):
    """Zero-weight deterministic embedder for fast offline unit tests and dry runs."""

    def __init__(self, dim: int = 256) -> None:
        if dim not in SUPPORTED_MRL_DIMS:
            raise ValueError(f"dim must be one of {SUPPORTED_MRL_DIMS}, got {dim}")
        self.model_id = "mock-deterministic-embedder"
        self.dim = dim

    def _hash_tokens(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = re.findall(r"[a-z0-9_]+", text.lower())
        for tok in tokens:
            digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign
        return vec

    def _image_signature(self, image_path: Path) -> np.ndarray:
        with Image.open(image_path) as im:
            small = im.convert("RGB").resize((8, 8), Image.Resampling.BILINEAR)
            pixels = np.asarray(small, dtype=np.float32).reshape(-1) / 255.0
        vec = np.zeros(self.dim, dtype=np.float32)
        n = min(self.dim, pixels.size)
        vec[:n] = pixels[:n] - float(pixels[:n].mean())
        return vec

    def embed_document(self, text: str, title: str | None = None) -> np.ndarray:
        combined = f"{title or ''} {text}"
        return _l2_normalize(self._hash_tokens(combined))

    def embed_image(
        self, image_path: Path, caption: str | None = None
    ) -> np.ndarray:
        vec = self._image_signature(image_path)
        if caption:
            vec = vec + 0.35 * _l2_normalize(self._hash_tokens(caption))
        return _l2_normalize(vec)

    def embed_query(self, query: str, task: QueryTask = "search") -> np.ndarray:
        _ = task
        return _l2_normalize(self._hash_tokens(query))

    def embed_image_query(self, image_path: Path) -> np.ndarray:
        return _l2_normalize(self._image_signature(image_path))