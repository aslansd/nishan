from __future__ import annotations

import hashlib
import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import daftar
import numpy as np
from pydantic import BaseModel, Field

from nishan.adapters.utils import scrub_text_phi, sha256_file
from nishan.schema import CaseBundle
from nishan.triage import TriageReport

VAULTGEMMA_MAX_TOKENS = 1024
VAULTGEMMA_SAFE_MAX_CHARS = 2400  # conservative char cap well inside 1024 tokens


class CohortCorpusSummary(BaseModel):
    """Metadata describing a scrubbed, token-capped local DP cohort corpus."""

    corpus_path: str
    corpus_sha256: str
    n_records: int
    n_cases_included: int
    max_chars_per_record: int
    daftar_run_id: str | None = None


class PrivacyCertificate(BaseModel):
    """Auditable differential privacy certificate exported alongside a DP-LoRA adapter."""

    created_utc: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    base_model: str
    base_model_pretraining_dp: str = (
        "VaultGemma 1B base checkpoint trained with DP-SGD "
        "(sequence-level eps<=2.0, delta<=1.1e-10)"
    )
    adapter_path: str
    adapter_sha256: str
    corpus_sha256: str
    n_examples: int
    lora_rank: int
    sample_rate_q: float
    steps: int
    noise_multiplier: float
    max_grad_norm: float
    delta: float
    epsilon: float
    optimal_rdp_order: int
    final_loss: float
    daftar_run_id: str | None = None


def _logsumexp(values: list[float]) -> float:
    m = max(values)
    return m + math.log(sum(math.exp(v - m) for v in values))


def compute_sampled_gaussian_rdp_epsilon(
    sample_rate_q: float,
    noise_multiplier: float,
    steps: int,
    delta: float = 1e-5,
    max_alpha: int = 128,
) -> tuple[float, int]:
    """Exact integer-order RDP for Poisson-subsampled Gaussian mechanism (Mironov et al. 2019).

    Returns (epsilon, optimal_alpha) satisfying (epsilon, delta)-DP over `steps` iterations.
    """
    if not (0.0 < sample_rate_q <= 1.0):
        raise ValueError(f"sample_rate_q must be in (0, 1], got {sample_rate_q}")
    if noise_multiplier <= 0.0:
        raise ValueError(f"noise_multiplier must be > 0, got {noise_multiplier}")
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    if not (0.0 < delta < 1.0):
        raise ValueError(f"delta must be in (0, 1), got {delta}")

    best_eps = float("inf")
    best_alpha = 2
    log_inv_delta = math.log(1.0 / delta)

    for alpha in range(2, max_alpha + 1):
        if sample_rate_q >= 1.0:
            rdp_one_step = alpha / (2.0 * noise_multiplier * noise_multiplier)
        else:
            log_q = math.log(sample_rate_q)
            log_1_q = math.log(1.0 - sample_rate_q)
            log_terms: list[float] = []
            for k in range(alpha + 1):
                log_comb = (
                    math.lgamma(alpha + 1)
                    - math.lgamma(k + 1)
                    - math.lgamma(alpha - k + 1)
                )
                quad = (k * (k - 1)) / (2.0 * noise_multiplier * noise_multiplier)
                log_terms.append(log_comb + (alpha - k) * log_1_q + k * log_q + quad)
            rdp_one_step = _logsumexp(log_terms) / (alpha - 1)

        total_rdp = steps * rdp_one_step
        eps = total_rdp + (log_inv_delta / (alpha - 1))
        if eps < best_eps:
            best_eps = eps
            best_alpha = alpha

    return round(best_eps, 4), best_alpha


def build_dp_cohort_corpus(
    workspace_dir: Path,
    out_path: Path | None = None,
    max_chars: int = VAULTGEMMA_SAFE_MAX_CHARS,
) -> CohortCorpusSummary:
    """Compile scrubbed, token-capped cohort notes & triage summaries into local JSONL."""
    target = out_path or (workspace_dir / "privacy" / "cohort_dp_corpus.jsonl")
    target.parent.mkdir(parents=True, exist_ok=True)

    cases_root = workspace_dir / "cases"
    records: list[dict[str, str]] = []
    seen_hashes: set[str] = set()
    included_cases: set[str] = set()

    params = {"max_chars": max_chars, "workspace": str(workspace_dir)}
    with daftar.track("nishan.privacy.build_corpus", params=params, seed=0) as run:
        if cases_root.exists():
            for cdir in sorted(p for p in cases_root.iterdir() if p.is_dir()):
                bundle_path = cdir / "bundle.json"
                if not bundle_path.exists():
                    continue
                bundle = CaseBundle.model_validate_json(
                    bundle_path.read_text(encoding="utf-8")
                )
                snippets: list[tuple[str, str]] = [
                    (a.source_kind, a.text) for a in bundle.texts
                ]

                reports_dir = cdir / "reports"
                if reports_dir.exists():
                    for rpath in sorted(reports_dir.glob("triage_*.json")):
                        rep = TriageReport.model_validate_json(
                            rpath.read_text(encoding="utf-8")
                        )
                        if rep.status == "completed":
                            finding_txt = "; ".join(
                                f"{f.label}: {f.observation}" for f in rep.findings
                            )
                            combined = (
                                f"Modality: {bundle.modality.value}. "
                                f"Summary: {rep.summary}"
                                + (f" Findings: {finding_txt}" if finding_txt else "")
                            )
                            snippets.append(("triage_summary", combined))

                for kind, raw_text in snippets:
                    cleaned = scrub_text_phi(raw_text).strip()[:max_chars]
                    if len(cleaned) < 20:
                        continue
                    digest = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()
                    if digest in seen_hashes:
                        continue
                    seen_hashes.add(digest)
                    included_cases.add(bundle.case_id)
                    records.append(
                        {
                            "record_id": f"rec-{digest[:10]}",
                            "modality": bundle.modality.value,
                            "source_kind": kind,
                            "text": cleaned,
                        }
                    )

        with target.open("w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=True) + "\n")

        corpus_hash = sha256_file(target)
        run.log_result("n_records", len(records))
        run.log_result("n_cases_included", len(included_cases))
        run_id = getattr(run, "run_id", None) or getattr(run, "id", None)

    return CohortCorpusSummary(
        corpus_path=str(target),
        corpus_sha256=corpus_hash,
        n_records=len(records),
        n_cases_included=len(included_cases),
        max_chars_per_record=max_chars,
        daftar_run_id=str(run_id) if run_id else None,
    )


def train_dp_lora_adapter(
    corpus_path: Path,
    output_dir: Path,
    mode: Literal["vaultgemma", "smoke"] = "vaultgemma",
    model_source: str | Path = "models/vaultgemma-1b",
    lora_rank: int = 8,
    steps: int = 12,
    sample_rate_q: float = 0.5,
    noise_multiplier: float = 1.5,
    max_grad_norm: float = 1.0,
    lr: float = 1e-3,
    delta: float = 1e-5,
    seed: int = 42,
) -> PrivacyCertificate:
    """Run Poisson-subsampled DP-SGD LoRA training and export weights + privacy certificate."""
    import torch
    from torch import nn

    lines = [
        json.loads(line)["text"]
        for line in corpus_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not lines:
        raise ValueError(f"Corpus at {corpus_path} contains no training records.")

    corpus_hash = sha256_file(corpus_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    class _LoRALinear(nn.Module):
        def __init__(self, base: nn.Linear, rank: int) -> None:
            super().__init__()
            self.base = base
            for p in self.base.parameters():
                p.requires_grad = False
            self.lora_a = nn.Parameter(
                torch.randn(rank, base.in_features, dtype=torch.float32) * 0.02
            )
            self.lora_b = nn.Parameter(
                torch.zeros(base.out_features, rank, dtype=torch.float32)
            )
            self.scale = 1.0 / max(rank, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            base_out = self.base(x)
            delta_out = (x.float() @ self.lora_a.T @ self.lora_b.T) * self.scale
            return base_out + delta_out.to(base_out.dtype)

    if mode == "smoke":
        base_model_label = "smoke-tiny-causal-lm"
        vocab_size = 128

        class _TinyLM(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.emb = nn.Embedding(vocab_size, 32)
                self.proj = _LoRALinear(nn.Linear(32, 32), rank=lora_rank)
                self.head = nn.Linear(32, vocab_size)
                for p in self.emb.parameters():
                    p.requires_grad = False
                for p in self.head.parameters():
                    p.requires_grad = False

            def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
                h = torch.relu(self.proj(self.emb(input_ids)))
                return self.head(h)

        model: nn.Module = _TinyLM()
        device = torch.device("cpu")
        encoded = [
            torch.tensor([ord(c) % vocab_size for c in text[:96]], dtype=torch.long)
            for text in lines
            if len(text) >= 4
        ]
        loss_fn = nn.CrossEntropyLoss()

        def _example_loss(seq: torch.Tensor) -> torch.Tensor:
            logits = model(seq[:-1].unsqueeze(0))
            return loss_fn(logits.squeeze(0), seq[1:])

    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        src_str = str(model_source)
        base_model_label = src_str
        tokenizer = AutoTokenizer.from_pretrained(src_str, local_files_only=True)
        hf_model = AutoModelForCausalLM.from_pretrained(
            src_str,
            local_files_only=True,
            torch_dtype=torch.float32,
        )
        for p in hf_model.parameters():
            p.requires_grad = False

        # Attach LoRA to last 2 transformer layers' q_proj / v_proj for laptop-tractable DP-SGD
        layers = getattr(getattr(hf_model, "model", hf_model), "layers", [])
        target_layers = layers[-2:] if len(layers) >= 2 else layers
        for layer in target_layers:
            attn = getattr(layer, "self_attn", None)
            if attn is None:
                continue
            for proj_name in ("q_proj", "v_proj"):
                mod = getattr(attn, proj_name, None)
                if isinstance(mod, nn.Linear):
                    setattr(attn, proj_name, _LoRALinear(mod, rank=lora_rank))

        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        model = hf_model.to(device)
        encoded = []
        for text in lines:
            ids = tokenizer(
                text,
                truncation=True,
                max_length=min(512, VAULTGEMMA_MAX_TOKENS),
                return_tensors="pt",
            )["input_ids"].squeeze(0)
            if ids.numel() >= 4:
                encoded.append(ids.to(device))

        def _example_loss(seq: torch.Tensor) -> torch.Tensor:
            out = model(input_ids=seq.unsqueeze(0), labels=seq.unsqueeze(0))
            return out.loss

    lora_params = [p for p in model.parameters() if p.requires_grad]
    if not lora_params:
        raise RuntimeError("No trainable LoRA parameters were attached.")

    n_examples = len(encoded)
    expected_batch = max(sample_rate_q * n_examples, 1.0)
    optimizer = torch.optim.AdamW(lora_params, lr=lr)

    params = {
        "mode": mode,
        "base_model": base_model_label,
        "n_examples": n_examples,
        "lora_rank": lora_rank,
        "steps": steps,
        "sample_rate_q": sample_rate_q,
        "noise_multiplier": noise_multiplier,
        "max_grad_norm": max_grad_norm,
        "delta": delta,
        "corpus_sha256": corpus_hash,
    }

    last_loss = 0.0
    with daftar.track("nishan.privacy.dp_lora_train", params=params, seed=seed) as run:
        run.add_input(str(corpus_path))

        for _step in range(steps):
            # True Poisson subsampling: each example included independently with probability q
            mask = rng.random(n_examples) < sample_rate_q
            batch_indices = [i for i, keep in enumerate(mask) if keep]

            accum_grads = [torch.zeros_like(p) for p in lora_params]
            step_losses: list[float] = []

            for idx in batch_indices:
                optimizer.zero_grad(set_to_none=True)
                loss = _example_loss(encoded[idx])
                loss.backward()
                step_losses.append(float(loss.detach().cpu().item()))

                # Per-example L2 gradient clipping to max_grad_norm (C)
                sq_norm = sum(
                    float(p.grad.detach().float().pow(2).sum().item())
                    for p in lora_params
                    if p.grad is not None
                )
                grad_norm = math.sqrt(sq_norm)
                clip_coef = min(1.0, max_grad_norm / max(grad_norm, 1e-12))
                for acc, p in zip(accum_grads, lora_params, strict=True):
                    if p.grad is not None:
                        acc.add_(p.grad.detach() * clip_coef)

            # Add calibrated Gaussian noise N(0, (sigma * C)^2 I) and divide by expected batch qN
            noise_std = noise_multiplier * max_grad_norm
            optimizer.zero_grad(set_to_none=True)
            for acc, p in zip(accum_grads, lora_params, strict=True):
                noise = torch.normal(
                    mean=0.0,
                    std=noise_std,
                    size=acc.shape,
                    device=acc.device,
                    dtype=acc.dtype,
                )
                p.grad = (acc + noise) / expected_batch
            optimizer.step()

            if step_losses:
                last_loss = float(np.mean(step_losses))

        epsilon, opt_alpha = compute_sampled_gaussian_rdp_epsilon(
            sample_rate_q=sample_rate_q,
            noise_multiplier=noise_multiplier,
            steps=steps,
            delta=delta,
        )

        # Export ONLY LoRA adapter tensors (never base weights or training text)
        adapter_state: dict[str, Any] = {
            name: param.detach().cpu()
            for name, param in model.named_parameters()
            if param.requires_grad
        }
        adapter_path = output_dir / "dp_lora_adapter.pt"
        torch.save(adapter_state, adapter_path)
        adapter_hash = sha256_file(adapter_path)

        run.log_result("epsilon", epsilon)
        run.log_result("optimal_rdp_order", opt_alpha)
        run.log_result("final_loss", round(last_loss, 4))
        run_id = getattr(run, "run_id", None) or getattr(run, "id", None)

    cert = PrivacyCertificate(
        base_model=base_model_label,
        adapter_path=str(adapter_path),
        adapter_sha256=adapter_hash,
        corpus_sha256=corpus_hash,
        n_examples=n_examples,
        lora_rank=lora_rank,
        sample_rate_q=sample_rate_q,
        steps=steps,
        noise_multiplier=noise_multiplier,
        max_grad_norm=max_grad_norm,
        delta=delta,
        epsilon=epsilon,
        optimal_rdp_order=opt_alpha,
        final_loss=round(last_loss, 4),
        daftar_run_id=str(run_id) if run_id else None,
    )
    (output_dir / "privacy_certificate.json").write_text(
        cert.model_dump_json(indent=2),
        encoding="utf-8",
    )
    return cert