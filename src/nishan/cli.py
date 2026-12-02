from __future__ import annotations

import json
import socket
from pathlib import Path
from typing import Annotated

import numpy as np
import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from nishan.adapters.registry import resolve_adapter
from nishan.airgap import AirGapViolationError, enable_airgap
from nishan.embeddings import (
    DeterministicMockEmbedder,
    EmbeddingBackend,
    EmbeddingGemma2Backend,
)
from nishan.router import (
    OllamaFunctionGemmaRouter,
    RouterBackend,
    RuleBasedMockRouter,
    WorkstationDispatcher,
)
from nishan.schema import CaseBundle
from nishan.store import MultimodalVectorStore
from nishan.triage import (
    DeterministicMockVLM,
    OllamaMedGemmaBackend,
    TriageBackend,
    TriageEngine,
)

app = typer.Typer(
    help="nishan — Air-gapped biomedical, neuroimaging, and microscopy triage workstation"
)
console = Console()

DEFAULT_SYNTH_OUT = Path("sample_data/phantom_brain.nii.gz")
DEFAULT_WORKSPACE = Path("./nishan_workspace")
DEFAULT_EMBED_MODEL_DIR = Path("./models/embeddinggemma-2")
DEFAULT_SYNTH_MICRO_OUT = Path("sample_data/phantom_confocal.ome.tif")
DEFAULT_SYNTH_EEG_DIR = Path("sample_data/phantom_eeg_case")
DEFAULT_VAULT_MODEL_DIR = Path("./models/vaultgemma-1b")


def _build_embedder(
    backend: str, model_dir: Path, dim: int
) -> EmbeddingBackend:
    if backend == "mock":
        return DeterministicMockEmbedder(dim=dim)
    if backend == "embeddinggemma2":
        model_source: str | Path = (
            model_dir if model_dir.exists() else "google/embeddinggemma-2"
        )
        return EmbeddingGemma2Backend(
            model_source=model_source,
            dim=dim,
            local_files_only=True,
        )
    console.print(f"[red]Unknown embedding backend:[/red] {backend}")
    raise typer.Exit(code=2)


def _build_vlm(backend: str, model: str) -> TriageBackend:
    if backend == "mock":
        return DeterministicMockVLM()
    if backend == "medgemma":
        return OllamaMedGemmaBackend(model=model)
    console.print(f"[red]Unknown VLM backend:[/red] {backend}")
    raise typer.Exit(code=2)


def _build_router(backend: str, model: str) -> RouterBackend:
    if backend == "mock":
        return RuleBasedMockRouter()
    if backend == "functiongemma":
        return OllamaFunctionGemmaRouter(model=model)
    console.print(f"[red]Unknown router backend:[/red] {backend}")
    raise typer.Exit(code=2)


@app.command()
def verify_airgap() -> None:
    """Confirm that outbound non-loopback connections are blocked."""
    enable_airgap()
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(1.0)
            s.connect(("1.1.1.1", 443))
    except AirGapViolationError as exc:
        console.print(f"[green]PASS[/green] Air-gap active: {exc}")
        return
    console.print("[red]FAIL[/red] Outbound socket was not blocked.")
    raise typer.Exit(code=1)


@app.command()
def synth_nifti(
    out: Annotated[Path, typer.Option("--out", "-o")] = DEFAULT_SYNTH_OUT,
    lesion_radius: Annotated[float, typer.Option("--lesion-radius")] = 5.0,
) -> None:
    """Generate a synthetic 3D brain-like phantom NIfTI volume for offline testing."""
    import nibabel as nib

    out.parent.mkdir(parents=True, exist_ok=True)
    x, y, z = np.ogrid[-32:32, -32:32, -24:24]
    ellipsoid = ((x / 24.0) ** 2 + (y / 28.0) ** 2 + (z / 18.0) ** 2) <= 1.0
    r_xy = max(lesion_radius, 0.5)
    r_z = max(lesion_radius * 0.8, 0.5)
    lesion = (
        ((x - 8.0) / r_xy) ** 2 + ((y - 6.0) / r_xy) ** 2 + ((z - 2.0) / r_z) ** 2
    ) <= 1.0

    vol = np.zeros((64, 64, 48), dtype=np.float32)
    vol[ellipsoid] = 100.0
    if lesion_radius > 0:
        vol[lesion] = 220.0
    rng = np.random.default_rng(42)
    vol[ellipsoid] += rng.normal(0.0, 5.0, size=int(ellipsoid.sum())).astype(np.float32)

    img = nib.Nifti1Image(vol, affine=np.eye(4))
    nib.save(img, str(out))
    console.print(f"Wrote synthetic NIfTI phantom to [cyan]{out}[/cyan]")


@app.command()
def synth_microscopy(
    out: Annotated[Path, typer.Option("--out", "-o")] = DEFAULT_SYNTH_MICRO_OUT,
) -> None:
    """Generate a synthetic 3-channel confocal Z-stack (.ome.tif) for offline testing."""
    import tifffile

    out.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    z_dim, c_dim, h, w = 8, 3, 256, 256
    stack = rng.normal(12.0, 3.0, size=(z_dim, c_dim, h, w)).clip(0, 65535).astype(np.uint16)

    yy, xx = np.ogrid[:h, :w]
    for z in range(z_dim):
        # Channel 0: soma nuclei
        soma = ((xx - 90) ** 2 + (yy - 110) ** 2) <= (24 - abs(z - 4) * 2) ** 2
        stack[z, 0, soma] += 900
        # Channel 1: dendritic branch + bright synaptic punctum at mid-Z
        branch = np.abs((yy - 110) - 0.35 * (xx - 90)) <= 3
        stack[z, 1, branch & (xx >= 90) & (xx <= 220)] += 500
        if 3 <= z <= 5:
            punctum = ((xx - 175) ** 2 + (yy - 140) ** 2) <= 7**2
            stack[z, 1, punctum] += 2400
        # Channel 2: secondary marker cluster
        marker = ((xx - 160) ** 2 + (yy - 70) ** 2) <= 14**2
        stack[z, 2, marker] += 700

    tifffile.imwrite(
        str(out),
        stack,
        ome=True,
        metadata={
            "axes": "ZCYX",
            "PhysicalSizeX": 0.5,
            "PhysicalSizeY": 0.5,
            "PhysicalSizeZ": 1.0,
            "Channel": {"Name": ["DAPI", "GFP_Dendrite", "RFP_Marker"]},
        },
    )
    console.print(f"Wrote synthetic confocal OME-TIFF to [cyan]{out}[/cyan]")


@app.command()
def synth_eeg(
    out_dir: Annotated[Path, typer.Option("--out-dir", "-o")] = DEFAULT_SYNTH_EEG_DIR,
) -> None:
    """Generate a synthetic 19-ch 10-20 EEG (.fif) + sidecar report with dummy PHI."""
    import mne

    out_dir.mkdir(parents=True, exist_ok=True)
    ch_names = [
        "Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
        "F7", "F8", "T7", "T8", "P7", "P8", "Fz", "Cz", "Pz",
    ]
    sfreq = 250.0
    duration_s = 20.0
    n_samp = int(sfreq * duration_s)
    t = np.arange(n_samp) / sfreq
    rng = np.random.default_rng(19)

    data = rng.normal(0.0, 8e-6, size=(len(ch_names), n_samp))
    # Posterior 10 Hz alpha rhythm
    for name in ("O1", "O2", "P3", "P4", "Pz"):
        idx = ch_names.index(name)
        data[idx] += 28e-6 * np.sin(2.0 * np.pi * 10.2 * t)
    # Transient frontal 6 Hz theta burst between 8s and 13s
    burst_mask = (t >= 8.0) & (t <= 13.0)
    for name in ("Fp1", "F3", "Fz"):
        idx = ch_names.index(name)
        data[idx, burst_mask] += 45e-6 * np.sin(2.0 * np.pi * 6.0 * t[burst_mask])

    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types="eeg")
    raw = mne.io.RawArray(data, info, verbose="ERROR")
    raw.set_montage("standard_1020", on_missing="ignore", verbose="ERROR")
    raw.info["subject_info"] = {"first_name": "Jane", "last_name": "Doe", "id": 999}

    fif_path = out_dir / "phantom_eeg_raw.fif"
    raw.save(str(fif_path), overwrite=True, verbose="ERROR")

    report_path = out_dir / "session_notes.md"
    report_path.write_text(
        "# Synthetic EEG Session Note\n"
        "Patient Name: Jane Doe\n"
        "MRN: 445566\n"
        "Contact: jane.doe@example.org\n"
        "Phone: 555-234-5678\n\n"
        "## Observations\n"
        "Posterior dominant rhythm around 10 Hz with a transient left frontal "
        "theta burst observed between 8s and 13s.\n",
        encoding="utf-8",
    )
    console.print(f"Wrote synthetic EEG case directory to [cyan]{out_dir}[/cyan]")


@app.command()
def ingest(
    source: Annotated[
        Path,
        typer.Argument(
            help="NIfTI/DICOM, OME-TIFF/TIFF microscopy, or EDF/FIF EEG (+ report dir)"
        ),
    ],
    workspace: Annotated[Path, typer.Option("--workspace", "-w")] = DEFAULT_WORKSPACE,
    case_id: Annotated[str | None, typer.Option("--case-id")] = None,
    max_units: Annotated[int, typer.Option("--max-units", "-n")] = 12,
) -> None:
    """De-identify and ingest any supported biomedical case into the air-gapped workspace."""
    enable_airgap()
    try:
        adapter = resolve_adapter(source)
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=2) from exc

    bundle = adapter.ingest(
        source_path=source,
        workspace_dir=workspace,
        case_id=case_id,
        max_units=max_units,
    )

    table = Table(title=f"Ingested Case: {bundle.case_id}")
    table.add_column("Field", style="bold")
    table.add_column("Value")
    table.add_row("Modality", bundle.modality.value)
    table.add_row("PHI Scrubbed", str(bundle.phi_scrubbed))
    table.add_row("Visual Units (896x896)", str(len(bundle.units)))
    table.add_row("Text Artifacts", str(len(bundle.texts)))
    table.add_row("daftar Run ID", str(bundle.daftar_run_id))
    table.add_row(
        "Bundle JSON",
        str(workspace / "cases" / bundle.case_id / "bundle.json"),
    )
    console.print(table)


@app.command()
def fetch_embed_model(
    out_dir: Annotated[Path, typer.Option("--out-dir")] = DEFAULT_EMBED_MODEL_DIR,
) -> None:
    """Online provisioning: download google/embeddinggemma-2 locally for air-gapped use."""
    from huggingface_hub import snapshot_download

    console.print(
        f"[yellow]Online provisioning step:[/yellow] downloading "
        f"google/embeddinggemma-2 into [cyan]{out_dir}[/cyan]..."
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id="google/embeddinggemma-2",
        local_dir=str(out_dir),
    )
    console.print("[green]Done.[/green] You can now disable Wi-Fi and run air-gapped.")


@app.command()
def index(
    workspace: Annotated[Path, typer.Option("--workspace", "-w")] = DEFAULT_WORKSPACE,
    case_id: Annotated[str | None, typer.Option("--case-id")] = None,
    protocol: Annotated[Path | None, typer.Option("--protocol", "-p")] = None,
    backend: Annotated[
        str, typer.Option("--backend", help="embeddinggemma2 | mock")
    ] = "embeddinggemma2",
    model_dir: Annotated[Path, typer.Option("--model-dir")] = DEFAULT_EMBED_MODEL_DIR,
    dim: Annotated[int, typer.Option("--dim")] = 256,
    interleave_caption: Annotated[
        bool, typer.Option("--interleave-caption/--visual-only")
    ] = False,
) -> None:
    """Index ingested cases and/or local SOP protocols into LanceDB offline."""
    enable_airgap()
    embedder = _build_embedder(backend=backend, model_dir=model_dir, dim=dim)
    store = MultimodalVectorStore(workspace_dir=workspace, dim=dim)

    summary = Table(title=f"Indexed into LanceDB ({embedder.model_id}, {dim}d)")
    summary.add_column("Target", style="bold")
    summary.add_column("Rows Indexed")
    summary.add_column("daftar Run ID")

    if protocol is not None:
        res = store.index_protocol(protocol, embedder=embedder)
        summary.add_row(
            res["protocol_id"],
            str(res["chunks_indexed"]),
            str(res["daftar_run_id"]),
        )
    else:
        cases_root = workspace / "cases"
        if case_id:
            targets = [cases_root / case_id]
        else:
            targets = sorted(p for p in cases_root.iterdir() if p.is_dir())

        for cdir in targets:
            bundle_path = cdir / "bundle.json"
            if not bundle_path.exists():
                continue
            bundle = CaseBundle.model_validate_json(
                bundle_path.read_text(encoding="utf-8")
            )
            res = store.index_case(
                bundle=bundle,
                case_dir=cdir,
                embedder=embedder,
                interleave_caption=interleave_caption,
            )
            summary.add_row(
                res["case_id"],
                str(res["rows_indexed"]),
                str(res["daftar_run_id"]),
            )

    console.print(summary)
    console.print(f"Total vectors in local store: [cyan]{store.count_rows()}[/cyan]")


@app.command()
def search(
    query: Annotated[str | None, typer.Option("--query", "-q")] = None,
    image: Annotated[Path | None, typer.Option("--image", "-i")] = None,
    workspace: Annotated[Path, typer.Option("--workspace", "-w")] = DEFAULT_WORKSPACE,
    modality: Annotated[str | None, typer.Option("--modality", "-m")] = None,
    kind: Annotated[
        str | None, typer.Option("--kind", help="visual_unit | text_artifact")
    ] = None,
    limit: Annotated[int, typer.Option("--limit", "-k")] = 5,
    backend: Annotated[
        str, typer.Option("--backend", help="embeddinggemma2 | mock")
    ] = "embeddinggemma2",
    model_dir: Annotated[Path, typer.Option("--model-dir")] = DEFAULT_EMBED_MODEL_DIR,
    dim: Annotated[int, typer.Option("--dim")] = 256,
) -> None:
    """Run offline cross-modal search (text->image/text or image->image/text)."""
    enable_airgap()
    if (query is None) == (image is None):
        console.print("[red]Provide exactly one of --query or --image.[/red]")
        raise typer.Exit(code=2)

    embedder = _build_embedder(backend=backend, model_dir=model_dir, dim=dim)
    store = MultimodalVectorStore(workspace_dir=workspace, dim=dim)

    if query is not None:
        hits = store.search_text(
            query=query,
            embedder=embedder,
            limit=limit,
            modality=modality,
            item_kind=kind,
        )
        title = f"Cross-Modal Search (text: {query!r})"
    else:
        assert image is not None
        hits = store.search_image(
            image_path=image,
            embedder=embedder,
            limit=limit,
            modality=modality,
            item_kind=kind,
        )
        title = f"Cross-Modal Search (image: {image.name})"

    table = Table(title=title)
    table.add_column("Rank", justify="right")
    table.add_column("Cosine", justify="right", style="green")
    table.add_column("Case")
    table.add_column("Kind")
    table.add_column("Item ID")
    table.add_column("Preview / Path")

    for rank, hit in enumerate(hits, start=1):
        preview = hit.image_path if hit.image_path else hit.text[:80].replace("\n", " ")
        table.add_row(
            str(rank),
            f"{hit.score:.4f}",
            hit.case_id,
            hit.item_kind,
            hit.item_id,
            preview,
        )
    console.print(table)


@app.command()
def triage(
    case_id: Annotated[str, typer.Argument(help="Ingested case_id to screen")],
    workspace: Annotated[Path, typer.Option("--workspace", "-w")] = DEFAULT_WORKSPACE,
    focus: Annotated[str | None, typer.Option("--focus", "-f")] = None,
    max_slices: Annotated[int, typer.Option("--max-slices", "-n")] = 6,
    vlm_backend: Annotated[
        str, typer.Option("--vlm-backend", help="medgemma | mock")
    ] = "medgemma",
    vlm_model: Annotated[str, typer.Option("--vlm-model")] = "medgemma1.5:4b",
    embed_backend: Annotated[
        str, typer.Option("--embed-backend", help="embeddinggemma2 | mock | none")
    ] = "mock",
    model_dir: Annotated[Path, typer.Option("--model-dir")] = DEFAULT_EMBED_MODEL_DIR,
    dim: Annotated[int, typer.Option("--dim")] = 256,
) -> None:
    """Run structured MedGemma 1.5 triage with abstention and grounding checks."""
    enable_airgap()
    vlm = _build_vlm(vlm_backend, vlm_model)
    store: MultimodalVectorStore | None = None
    embedder: EmbeddingBackend | None = None
    if embed_backend != "none":
        store = MultimodalVectorStore(workspace_dir=workspace, dim=dim)
        embedder = _build_embedder(embed_backend, model_dir=model_dir, dim=dim)

    engine = TriageEngine(
        workspace_dir=workspace,
        vlm=vlm,
        store=store,
        embedder=embedder,
    )
    report = engine.triage_case(
        case_id=case_id,
        focus_query=focus,
        max_slices=max_slices,
    )

    console.print(
        Panel(
            f"[bold]Status:[/bold] {report.status} | [bold]Model:[/bold] {report.model_id} | "
            f"[bold]daftar:[/bold] {report.daftar_run_id}\n\n{report.summary}\n\n"
            f"[dim]{report.disclaimer}[/dim]",
            title=f"Triage Report: {report.case_id}",
        )
    )
    if report.findings:
        ftable = Table(title="Grounded Findings")
        ftable.add_column("Label", style="bold")
        ftable.add_column("Confidence")
        ftable.add_column("Unit IDs")
        ftable.add_column("Observation")
        for f in report.findings:
            ftable.add_row(
                f.label,
                f.confidence.value,
                ", ".join(f.unit_ids),
                f.observation,
            )
        console.print(ftable)
    if report.unassessable_aspects:
        console.print("[yellow]Unassessable aspects:[/yellow]")
        for note in report.unassessable_aspects:
            console.print(f"  - {note}")


@app.command()
def compare(
    prior_case_id: Annotated[str, typer.Argument(help="Baseline / prior case_id")],
    current_case_id: Annotated[str, typer.Argument(help="Follow-up / current case_id")],
    workspace: Annotated[Path, typer.Option("--workspace", "-w")] = DEFAULT_WORKSPACE,
    max_pairs: Annotated[int, typer.Option("--max-pairs", "-n")] = 4,
    vlm_backend: Annotated[
        str, typer.Option("--vlm-backend", help="medgemma | mock")
    ] = "medgemma",
    vlm_model: Annotated[str, typer.Option("--vlm-model")] = "medgemma1.5:4b",
) -> None:
    """Run longitudinal prior-vs-current comparison with MedGemma 1.5."""
    enable_airgap()
    vlm = _build_vlm(vlm_backend, vlm_model)
    engine = TriageEngine(workspace_dir=workspace, vlm=vlm)
    report = engine.compare_cases(
        prior_case_id=prior_case_id,
        current_case_id=current_case_id,
        max_pairs=max_pairs,
    )
    console.print(
        Panel(
            f"[bold]Overall Change:[/bold] {report.overall_change.value.upper()}\n"
            f"[bold]Model:[/bold] {report.model_id} | [bold]daftar:[/bold] {report.daftar_run_id}\n\n"
            f"{report.rationale}\n\n[dim]{report.disclaimer}[/dim]",
            title=f"Longitudinal Diff: {prior_case_id} -> {current_case_id}",
        )
    )


@app.command()
def ask(
    request: Annotated[str, typer.Argument(help="Natural-language workstation command")],
    workspace: Annotated[Path, typer.Option("--workspace", "-w")] = DEFAULT_WORKSPACE,
    router_backend: Annotated[
        str, typer.Option("--router-backend", help="functiongemma | mock")
    ] = "functiongemma",
    router_model: Annotated[str, typer.Option("--router-model")] = "functiongemma",
    vlm_backend: Annotated[
        str, typer.Option("--vlm-backend", help="medgemma | mock")
    ] = "medgemma",
    vlm_model: Annotated[str, typer.Option("--vlm-model")] = "medgemma1.5:4b",
    embed_backend: Annotated[
        str, typer.Option("--embed-backend", help="embeddinggemma2 | mock")
    ] = "mock",
    model_dir: Annotated[Path, typer.Option("--model-dir")] = DEFAULT_EMBED_MODEL_DIR,
    dim: Annotated[int, typer.Option("--dim")] = 256,
) -> None:
    """Route a natural-language command through FunctionGemma to local tools."""
    enable_airgap()
    router = _build_router(router_backend, router_model)
    vlm = _build_vlm(vlm_backend, vlm_model)
    embedder = _build_embedder(embed_backend, model_dir=model_dir, dim=dim)
    store = MultimodalVectorStore(workspace_dir=workspace, dim=dim)

    dispatcher = WorkstationDispatcher(
        workspace_dir=workspace,
        router=router,
        vlm=vlm,
        store=store,
        embedder=embedder,
    )
    result = dispatcher.handle_request(request)
    console.print(
        Panel(
            f"[bold]Tool:[/bold] {result.tool_name}({result.arguments})\n"
            f"[bold]Router:[/bold] {result.router_model} | "
            f"[bold]daftar:[/bold] {result.daftar_run_id}\n\n"
            + json.dumps(result.output, indent=2)[:1800],
            title="FunctionGemma Local Dispatch",
        )
    )

  
@app.command()
def serve(
    workspace: Annotated[Path, typer.Option("--workspace", "-w")] = DEFAULT_WORKSPACE,
    port: Annotated[int, typer.Option("--port", "-p")] = 8000,
    embed_backend: Annotated[
        str, typer.Option("--embed-backend", help="embeddinggemma2 | mock")
    ] = "embeddinggemma2",
    vlm_backend: Annotated[
        str, typer.Option("--vlm-backend", help="medgemma | mock")
    ] = "medgemma",
    vlm_model: Annotated[str, typer.Option("--vlm-model")] = "medgemma1.5:4b",
    router_backend: Annotated[
        str, typer.Option("--router-backend", help="functiongemma | mock")
    ] = "functiongemma",
    router_model: Annotated[str, typer.Option("--router-model")] = "functiongemma",
    model_dir: Annotated[Path, typer.Option("--model-dir")] = DEFAULT_EMBED_MODEL_DIR,
    dim: Annotated[int, typer.Option("--dim")] = 256,
) -> None:
    """Launch the air-gapped FastAPI + split-pane workstation UI strictly on 127.0.0.1."""
    import uvicorn

    from nishan.api import create_app

    enable_airgap()
    embedder = _build_embedder(embed_backend, model_dir=model_dir, dim=dim)
    vlm = _build_vlm(vlm_backend, vlm_model)
    router = _build_router(router_backend, router_model)

    fastapi_app = create_app(
        workspace_dir=workspace,
        embedder=embedder,
        vlm=vlm,
        router=router,
    )
    console.print(
        f"[green]nishan workstation running air-gapped at[/green] "
        f"[cyan]http://127.0.0.1:{port}[/cyan]"
    )
    uvicorn.run(fastapi_app, host="127.0.0.1", port=port, log_level="info")


@app.command(name="eval")
def run_eval_cmd(
    workspace: Annotated[Path, typer.Option("--workspace", "-w")] = DEFAULT_WORKSPACE,
    embed_backend: Annotated[
        str, typer.Option("--embed-backend", help="embeddinggemma2 | mock")
    ] = "mock",
    vlm_backend: Annotated[
        str, typer.Option("--vlm-backend", help="medgemma | mock")
    ] = "mock",
    vlm_model: Annotated[str, typer.Option("--vlm-model")] = "medgemma1.5:4b",
    model_dir: Annotated[Path, typer.Option("--model-dir")] = DEFAULT_EMBED_MODEL_DIR,
    dim: Annotated[int, typer.Option("--dim")] = 256,
    max_slices: Annotated[int, typer.Option("--max-slices")] = 4,
) -> None:
    """Run the offline multi-modality benchmark suite and save a scorecard."""
    from nishan.evals import run_offline_eval

    enable_airgap()
    embedder = _build_embedder(embed_backend, model_dir=model_dir, dim=dim)
    vlm = _build_vlm(vlm_backend, vlm_model)
    scorecard = run_offline_eval(
        output_workspace=workspace,
        embedder=embedder,
        vlm=vlm,
        max_slices=max_slices,
    )

    table = Table(
        title=f"nishan Eval Scorecard ({scorecard.embed_model} + {scorecard.vlm_model})"
    )
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")
    table.add_row("PHI Scrubbing Pass Rate", f"{scorecard.phi_scrub_pass_rate * 100:.1f}%")
    table.add_row("JSON Schema Validity", f"{scorecard.schema_validity_rate * 100:.1f}%")
    table.add_row("Blank-Slice Abstention", f"{scorecard.blank_abstention_rate * 100:.1f}%")
    table.add_row("Citation Grounding", f"{scorecard.grounding_pass_rate * 100:.1f}%")
    table.add_row("Cross-Modal Text Recall@3", f"{scorecard.text_retrieval_recall_at_3 * 100:.1f}%")
    table.add_row("Image Self-Retrieval@1", f"{scorecard.image_self_retrieval_at_1 * 100:.1f}%")
    table.add_row("Longitudinal Accuracy", f"{scorecard.longitudinal_accuracy * 100:.1f}%")
    table.add_row("Mean Triage Latency", f"{scorecard.mean_triage_latency_ms:.1f} ms")
    table.add_row("daftar Run ID", str(scorecard.daftar_run_id))
    console.print(table)


@app.command()
def fetch_vault_model(
    out_dir: Annotated[Path, typer.Option("--out-dir")] = DEFAULT_VAULT_MODEL_DIR,
) -> None:
    """Online provisioning: download google/vaultgemma-1b locally for air-gapped DP-LoRA."""
    from huggingface_hub import snapshot_download

    console.print(
        f"[yellow]Online provisioning step:[/yellow] downloading "
        f"google/vaultgemma-1b into [cyan]{out_dir}[/cyan]..."
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id="google/vaultgemma-1b", local_dir=str(out_dir))
    console.print("[green]Done.[/green] You can now disable Wi-Fi and run DP-LoRA offline.")


@app.command()
def dp_cohort(
    workspace: Annotated[Path, typer.Option("--workspace", "-w")] = DEFAULT_WORKSPACE,
    train: Annotated[bool, typer.Option("--train/--corpus-only")] = False,
    mode: Annotated[
        str, typer.Option("--mode", help="vaultgemma | smoke")
    ] = "vaultgemma",
    model_dir: Annotated[Path, typer.Option("--model-dir")] = DEFAULT_VAULT_MODEL_DIR,
    steps: Annotated[int, typer.Option("--steps")] = 10,
    noise_multiplier: Annotated[float, typer.Option("--noise-multiplier")] = 1.5,
    delta: Annotated[float, typer.Option("--delta")] = 1e-5,
) -> None:
    """Compile scrubbed cohort corpus and optionally run VaultGemma 1B DP-LoRA training."""
    from nishan.privacy import build_dp_cohort_corpus, train_dp_lora_adapter

    enable_airgap()
    corpus = build_dp_cohort_corpus(workspace)
    console.print(
        f"Built scrubbed DP corpus: [cyan]{corpus.corpus_path}[/cyan] "
        f"({corpus.n_records} records across {corpus.n_cases_included} cases, "
        f"daftar={corpus.daftar_run_id})"
    )
    if not train:
        return

    if mode not in ("vaultgemma", "smoke"):
        console.print(f"[red]Unknown DP mode:[/red] {mode}")
        raise typer.Exit(code=2)

    cert = train_dp_lora_adapter(
        corpus_path=Path(corpus.corpus_path),
        output_dir=workspace / "privacy" / "dp_lora_export",
        mode=mode,  # type: ignore[arg-type]
        model_source=model_dir,
        steps=steps,
        noise_multiplier=noise_multiplier,
        delta=delta,
    )
    console.print(
        Panel(
            f"[bold]Base Model:[/bold] {cert.base_model}\n"
            f"[bold]Privacy Guarantee:[/bold] (epsilon={cert.epsilon}, delta={cert.delta}) "
            f"at optimal RDP order alpha={cert.optimal_rdp_order}\n"
            f"[bold]Adapter Export:[/bold] {cert.adapter_path}\n"
            f"[bold]daftar Run ID:[/bold] {cert.daftar_run_id}",
            title="Differentially Private LoRA Certificate",
        )
    )