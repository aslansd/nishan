# nishan Technical Architecture

This document describes the engineering contracts, air-gap guarantees, multi-modality ingestion adapters, specialized Gemma model boundaries, local workstation API, offline evaluation harness, differential privacy pipeline, and packaging design implemented in `nishan` v0.1.0.

## 1. Core Architectural Principles

1. **Verifiable Air-Gap First (`src/nishan/airgap.py`)**

   * Environment flags (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `HF_DATASETS_OFFLINE=1`, `DO_NOT_TRACK=1`) are enforced before model or pipeline execution.

   * `enable_airgap()` patches `socket.socket.connect` at runtime so any outbound `AF_INET` or `AF_INET6` connection to a non-loopback address raises `AirGapViolationError`.

   * Loopback addresses (`127.0.0.1`, `localhost`, `::1`) and Unix domain sockets remain permitted for local Ollama (`127.0.0.1:11434`) and the local FastAPI workstation (`127.0.0.1:8000`).

   * Only explicit online provisioning commands (`fetch-embed-model`, `fetch-vault-model`) and `scripts/fetch_public_cohort.py` omit `enable_airgap()`.

2. **Modular Packaging & Lazy Optional Imports**

   * Base dependencies stay minimal (`daftar`, `numpy`, `pillow`, `pydantic`, `rich`, `typer`) so `pip install nishan` boots `nishan --help` and `nishan verify-airgap` cleanly without requiring `lancedb`, `torch`, `mne`, `nibabel`, `tifffile`, or `ollama`.

   * Optional heavy dependencies are imported lazily inside their respective adapter/backend/store entry points (`neuro`, `microscopy`, `eeg`, `search`, `embed`, `triage`, `api`) and raise actionable install instructions when missing.

3. **Modality-Agnostic Core Contract (`src/nishan/schema.py`)**

   * Every biomedical modality adapter transforms raw files into one canonical **`CaseBundle`** containing:

     * `units`: ordered list of **`VisualUnit`** objects (each stored as a lossless $896 \times 896$ RGB PNG matching MedGemma 1.5's native visual input resolution of 256 tokens per image).

     * `texts`: list of de-identified **`TextArtifact`** records (acquisition summaries, quantitative EEG band summaries, scrubbed clinical/lab notes, SOP snippets).

     * `coords`: structured coordinate dictionary per unit so downstream retrieval, triage citations, and UI overlays operate identically across all modalities:

       * 3D Neuroimaging: `{"axis": "axial", "slice_index": 26, "total_slices": 48, "order_rank": 5}`

       * Confocal Microscopy: `{"kind": "max_intensity_projection" | "z_plane", "z_index": 3, "n_channels": 3, "order_rank": 1}`

       * Brightfield / WSI Microscopy: `{"kind": "wsi_tile", "x0": 0, "y0": 896, "x1": 896, "y1": 1792, "foreground_score": 41.2}`

       * Multimodal EEG: `{"kind": "psd" | "scalp_topomap_2x2" | "channel_band_heatmap" | "multichannel_traces" | "spectrogram", "order_rank": 0}`

4. **Zero-Trust PHI & Metadata Scrubbing (`src/nishan/adapters/utils.py`)**

   * Raw source files (DICOM, OME-TIFF, EDF/FIF, raw clinical text) are never copied verbatim into workspaces.

   * `Neuro3DAdapter` copies only an explicit allowlist of technical DICOM fields.

   * `MicroscopyAdapter` retains only array shape, axes, dtype, and extraction strategy—discarding OME-XML operator names, file paths, and acquisition timestamps.

   * `EEGReportAdapter` discards MNE `subject_info` and `meas_date`, and runs deterministic regex redaction (`scrub_text_phi`) across all sidecar `.txt`/`.md` notes to strip labeled PHI headers (`Patient Name`, `MRN`, `DOB`, `Clinician`, `Operator`, `Hospital`), emails, phone numbers, and SSN-like IDs.

5. **End-to-End Provenance via `daftar`**

   * Every pipeline stage is tracked with `daftar.track(...)`:

     * Ingestion: `nishan.ingest.neuro3d`, `nishan.ingest.microscopy`, `nishan.ingest.eeg`

     * Indexing: `nishan.index.case`, `nishan.index.protocol`

     * Triage & Routing: `nishan.triage.case`, `nishan.triage.longitudinal`, `nishan.router.dispatch`

     * Evaluation & Privacy: `nishan.eval.suite`, `nishan.privacy.build_corpus`, `nishan.privacy.dp_lora_train`

## 2. End-to-End Dataflow

```text
Raw Local Files (NIfTI / DICOM / OME-TIFF / WSI / EDF-FIF + Notes / SOP .md)
                                |
                                v
      [ Steps 1 & 4: Adapter Registry + ModalityAdapter + PHI Scrubber ]
          - resolve_adapter() selects Neuro3D, Microscopy, or EEGReport
          - Allowlist numeric metadata + deterministic text PHI redaction
          - Windowing / tiling / headless figure rendering -> 896x896 RGB PNGs
          - daftar.track("nishan.ingest.*")
                                |
                                v
                 CaseBundle (bundle.json + units/*.png)
                                |
                                v
          [ Step 2: EmbeddingGemma 2 (440M text+vision) + LanceDB ]
          - MRL 256-d L2-normalized vectors in one shared space
          - Unified table: visual_unit + text_artifact across all modalities
          - Cosine metric + SQL pre-filtering
          - daftar.track("nishan.index.*")
                                |
                                v
    [ Step 3: FunctionGemma (270M) + MedGemma 1.5 4B (Loopback Ollama) ]
          - FunctionGemma routes NL command with live case_id enums
          - Strict Pydantic validation blocks malformed args / path traversal
          - Blank-slice pre-inference abstention check
          - MedGemma 1.5 structured JSON triage & longitudinal diff (with retry)
          - Post-inference grounding guardrail strips unverified unit_ids
          - Saved JSON report + daftar.track("nishan.triage.*")
                                |
              +-----------------+-----------------+
              |                 |                 |
              v                 v                 v
    [ Step 5a: Local UI ] [ Step 5b: Evals ] [ Step 5c: VaultGemma DP ]
    - FastAPI (127.0.0.1) - 6-case multi-    - Scrubbed cohort JSONL
    - Zero-CDN SPA          modality suite   - Poisson DP-SGD LoRA
    - Clickable slices &  - JSON + MD cards  - Exact RDP (eps, delta)
      daftar ledger         logged in daftar   privacy_certificate.json
```

## 3. Modality Adapters (`src/nishan/adapters/`)

All adapters implement `ModalityAdapter` (`base.py`) and are registered in `registry.py` (`resolve_adapter`) for automatic dispatch via `nishan ingest`.

### 3.1 `Neuro3DAdapter` (`neuro3d.py`)

* **Inputs:** `.nii`, `.nii.gz`, single `.dcm`, or DICOM series directories.

* **Canonicalization:** NIfTI volumes are canonicalized to RAS via `nibabel.as_closest_canonical(...)` (4D volumes reduced to temporal mean). DICOM series are sorted by `ImagePositionPatient[2]` (fallback `InstanceNumber`) and scaled via `RescaleSlope` and `RescaleIntercept`.

* **Slice Selection:** Filters near-empty end slices ($\sigma_z < 0.05 \max_k \sigma_k$) and samples up to `max_units` slices evenly across the informative Z-range.

* **Windowing:**

  * **CT:** 3-channel Hounsfield Unit RGB stack (`R`: $[-1024, 1024]$ wide, `G`: $[-135, 215]$ soft tissue, `B`: $[0, 80]$ brain).

  * **MRI / Generic (`volume_percentile_1_99.9`):** $p_{\text{low}}$ is the 1st percentile of the full volume (anchoring background near zero) and $p_{\text{high}}$ is the 99.9th percentile of nonzero voxels (preserving small focal hyperintensities occupying $< 1\%$ of volume).

* **Output:** Bicubic aspect-preserving letterboxed $896 \times 896$ RGB PNGs.

### 3.2 `MicroscopyAdapter` (`microscopy.py`)

* **Inputs:** `.ome.tif`, `.ome.tiff`, `.tif`, `.tiff` via `tifffile`.

* **Axis Normalization:** Normalizes `YX`, `ZYX`, `CYX`, `YXS`/`YXC`, `ZCYX`, `CZYX`, and `ZYXC` stacks into canonical `(Z, C, Y, X)`. Automatically detects native `uint8` 3-channel brightfield/histopathology RGB slides versus multi-channel fluorescence stacks.

* **Dual Extraction Strategy:**

  * **Confocal Z-Stacks (`confocal_mip_and_zplanes`):** Computes per-channel $1\%\text{--}99.9\%$ fluorescence normalization across the full Z-stack, emits a Max-Intensity Projection (MIP) as unit 0 (when $Z > 1$), and evenly samples remaining Z-planes into $896 \times 896$ composite RGB PNGs.

  * **Large 2D Slides / WSI (`tiled_2d_foreground`):** When $Z = 1$ and $H > 896$ or $W > 896$, tiles the slide into non-overlapping $896 \times 896$ patches, rejects blank white glass ($\mu > 242, \sigma < 8$) and dead black borders ($\mu < 8, \sigma < 5$), ranks tiles by foreground contrast score, keeps the top `max_units` tiles, and sorts them spatially by `(y0, x0)`.

### 3.3 `EEGReportAdapter` (`eeg.py`)

* **Inputs:** `.edf`, `.fif`, `.fif.gz`, or a directory containing an EEG recording alongside `.txt`/`.md` clinical or lab reports.

* **Automatic Montage Standardization:** When an EDF/FIF recording lacks 3D sensor coordinates (`||loc[:3]|| <= 1e-6`), the adapter detects trailing-dot PhysioNet EEGBCI labels (e.g., `Fc5.`, `Oz..`), applies `mne.datasets.eegbci.standardize(raw)`, and attaches a standard 10–05 scalp montage (`colin27_1005`, with fallback to `standard_1005` for older MNE releases).

* **Signal Analysis:** Loads EEG channels via `mne`, computes Welch PSD ($0.5\text{--}45\text{ Hz}$), integrates relative band power across Delta ($0.5\text{--}4\text{ Hz}$), Theta ($4\text{--}8\text{ Hz}$), Alpha ($8\text{--}13\text{ Hz}$), Beta ($13\text{--}30\text{ Hz}$), and Gamma ($30\text{--}45\text{ Hz}$), extracts peak alpha frequency, and identifies the highest-variance hotspot channel.

* **Headless Diagnostic Rendering (`FigureCanvasAgg`):** Renders up to four $896 \times 896$ RGB visual units without requiring a GUI display server:

  1. `psd`: Channel-mean PSD ($\text{dB re } \text{V}^2/\text{Hz}$) $\pm 1\sigma$ with canonical frequency-band shading.

  2. `topomap`: $2 \times 2$ scalp topographic band-power maps via `mne.viz.plot_topomap` when valid 3D sensor coordinates are present, automatically falling back to a `channel_band_heatmap` when montage coordinates are absent.

  3. `traces`: Highest-variance $10\text{ s}$ multi-channel trace window (up to 16 channels).

  4. `spectrogram`: STFT time-frequency spectrogram ($0.5\text{--}45\text{ Hz}$) of the hotspot channel.

* **Text Artifacts:** Emits both a quantitative band-power summary (`eeg_band_summary`) and PHI-scrubbed sidecar report artifacts (`clinical_or_lab_report`) into the `CaseBundle`.

## 4. Multimodal Vector Memory (`embeddings.py` & `store.py`)

* **`EmbeddingGemma2Backend`:** Loads `google/embeddinggemma-2` locally (`local_files_only=True`) via `SentenceTransformer` with `config_kwargs={"audio_config": None}` (**440M text+vision** footprint), enforcing `bfloat16` (CUDA) or `float32` (MPS/CPU) because activations are incompatible with `float16`. Applies Matryoshka Representation Learning (MRL) truncation to $d \in \{128, 256, 512, 768\}$ (default $d = 256$) with $L_2$ normalization and asymmetric task prompts (`SearchQuery`, `QuestionAnswering`, `title: ... | text: ...`).

* **`DeterministicMockEmbedder`:** Zero-weight deterministic token-hashing + $8 \times 8$ RGB spatial-signature embedder for offline CI and dry runs.

* **`MultimodalVectorStore` (LanceDB):** Lazily imports `lancedb` and `pyarrow` on instantiation, storing all modalities (`neuro_3d`, `microscopy`, `eeg_multimodal`, `protocol`) in embedded directory `<workspace>/lancedb/` (table `nishan_items`) with idempotent per-case delete-before-insert writes, explicit `.metric("cosine")`, and SQL `prefilter=True` to avoid post-filter result starvation.

## 5. Structured Triage & Local Tool Routing (`triage.py` & `router.py`)

### 5.1 MedGemma 1.5 4B Triage Engine (`src/nishan/triage.py`)

* **Two-Stage Context Selection:** Selects top-$k$ visual units via **EmbeddingGemma 2** when `--focus` is supplied (re-sorted by `order_rank`), or samples evenly across the `CaseBundle`, while retrieving up to 3 relevant local SOP chunks from LanceDB.

* **Loopback Structured Output & Truncation Retry:** `OllamaMedGemmaBackend` connects to `127.0.0.1:11434` (`temperature=0.0`, `seed=0`, `num_predict=3072`, `num_ctx=8192`) using Ollama's JSON schema `format` parameter, concise system-prompt bounds (max 4 findings, max 4 unassessable aspects), and one automatic retry with a strict brevity nudge if structured JSON is truncated.

* **Pre-Inference Abstention Guardrail:** Checks per-unit pixel standard deviation $\sigma$; if all selected visual units have $\sigma < 1.0$, immediately returns `status="abstained"` without invoking MedGemma.

* **Post-Inference Citation Grounding Guardrail:** `_enforce_grounding()` strips any cited `unit_id` not present in the inspected set and logs an audit note in `unassessable_aspects`.

* **Longitudinal Comparison:** Interleaves prior and current pairs (`[Prior_1, Current_1, ...]`) and constrains classification to `new`, `improved`, `worsened`, `unchanged`, or `indeterminate`.

### 5.2 FunctionGemma Local Router (`src/nishan/router.py`)

* Runs `functiongemma` (270M) over loopback Ollama across four typed tools (`list_cases`, `search_workspace`, `run_case_triage`, `compare_longitudinal`).

* Injects live workspace `case_id` values as JSON Schema `enum` constraints at call time, strips leading/trailing SentencePiece whitespace from string arguments, validates all parameters with strict Pydantic schemas (blocking `..` path traversal and invalid characters), and serializes outputs via `model_dump(mode="json")`.

## 6. Local Workstation Server, Eval Suite, Differential Privacy & Deployment

### 6.1 Air-Gapped FastAPI Server & Zero-CDN SPA (`src/nishan/api.py`, `src/nishan/ui/index.html`)

* **Loopback-Only Binding:** `nishan serve` calls `enable_airgap()` before startup and binds Uvicorn exclusively to `127.0.0.1`.

* **Zero-CDN Guarantee:** `src/nishan/ui/index.html` is bundled directly in the Python wheel and contains zero external stylesheet, font, or script URLs (verified in unit tests via `"https://" not in ui_resp.text`).

* **Path-Traversal Guard:** All `case_id` and image `filename` parameters pass strict regex validation (`^[A-Za-z0-9._-]{1,120}$`, no `..`) plus `Path.resolve().is_relative_to(...)` confinement before serving files.

* **REST Endpoints:**

  * `GET /` — Split-pane workstation SPA

  * `GET /api/health` — Air-gap status, active model IDs, case/vector counts, research disclaimer

  * `GET /api/cases` & `GET /api/cases/{case_id}` — Case index, `CaseBundle`, and saved triage/longitudinal reports

  * `GET /api/cases/{case_id}/units/{filename}` — Serves $896 \times 896$ RGB PNG visual units

  * `POST /api/search` — Text-to-multimodal or image-to-image search via EmbeddingGemma 2 + LanceDB

  * `POST /api/triage` & `POST /api/compare` — MedGemma 1.5 structured triage and longitudinal diff

  * `POST /api/ask` — FunctionGemma natural-language tool dispatch

  * `GET /api/provenance` — Reads local `.daftar` JSON manifests for live audit inspection

  * `POST /api/privacy/prepare` — Compiles scrubbed cohort corpus for DP-LoRA sharing

### 6.2 Offline Evaluation & Public Cohort Validation (`src/nishan/evals.py`, `scripts/fetch_public_cohort.py`)

* `run_offline_eval` synthesizes an isolated 6-case multi-modality workspace and measures 8 quantitative metrics (PHI scrubbing, JSON schema validity, blank-slice abstention, citation grounding, cross-modal text Recall@3, image self-retrieval@1, longitudinal direction accuracy, and mean triage latency), logging each run under `nishan.eval.suite` in `daftar` and saving JSON + Markdown scorecards.

* `scripts/fetch_public_cohort.py` provides an optional open-access benchmark cohort (1 mm MNI152 T1w MRI pair, Allen Institute `cells3d.tif` confocal Z-stack, and PhysioNet EEGMMIDB 64-channel eyes-open/eyes-closed EDF recordings) to test real-world modality behavior outside synthetic fixtures.

### 6.3 VaultGemma 1B DP-LoRA Cohort Sharing (`src/nishan/privacy.py`)

* **Why DP-SGD LoRA instead of inference-only prompting:** `google/vaultgemma-1b` is a pre-trained checkpoint trained with DP-SGD ($\epsilon \le 2.0, \delta \le 1.1 \times 10^{-10}$) so its base weights do not memorize its pre-training data. Prompting it at inference time does not make a generated summary differentially private. Instead, `nishan` uses it as a frozen base checkpoint for local **Poisson-subsampled DP-SGD LoRA** fine-tuning so collaborators receive only a privacy-accounted LoRA adapter—never raw case notes or images.

* **Corpus Preparation (`build_dp_cohort_corpus`):** Aggregates scrubbed `TextArtifact`s and completed `TriageReport` summaries, deduplicates by SHA-256, applies `scrub_text_phi()`, and caps each record conservatively well within VaultGemma's $1{,}024$-token context limit.

* **DP-SGD Mechanics (`train_dp_lora_adapter`):** Attaches trainable low-rank adapters ($\Delta W = \frac{1}{r} B A$) to frozen attention projections (`q_proj`, `v_proj` of the last 2 layers). At each step $t \in \{1, \dots, T\}$, samples examples independently via Poisson subsampling with probability $q$, clips each per-example gradient $g_i$ in $L_2$ norm to $C$ (`max_grad_norm`), adds isotropic Gaussian noise $\mathcal{N}(0, (\sigma C)^2 I)$, and divides by expected batch size $q N$.

* **Exact RDP Accountant (`compute_sampled_gaussian_rdp_epsilon`):** Computes integer-order Rényi Differential Privacy (Mironov et al., 2019) for the Poisson-subsampled Gaussian mechanism in log-space across orders $\alpha \in \{2, \dots, 128\}$ and converts to $(\epsilon, \delta)$-DP via:

  $$
  \epsilon = \min_{\alpha \ge 2} \left( T \cdot \rho_{\text{SG}}(\alpha; q, \sigma) + \frac{\ln(1 / \delta)}{\alpha - 1} \right)
  $$

* **Export Contract:** Saves only `dp_lora_adapter.pt` and `privacy_certificate.json` (recording base model, adapter SHA-256, corpus SHA-256, $(\epsilon, \delta)$, optimal $\alpha$, hyperparameters, and `daftar_run_id`).

### 6.4 Containerized Air-Gap Deployment (`Dockerfile`, `docker-compose.yml`)

* `Dockerfile` builds a Python 3.12 image with `nishan[all]` and offline Hugging Face flags pre-set, mounting `/workspace` and `/models` as external volumes.
* `docker-compose.yml` isolates `nishan` and `ollama` on a Docker bridge network configured with `internal: true` (preventing outbound internet egress) while binding the web UI exclusively to `127.0.0.1:8000` on the host.

## 7. On-Disk Workspace Layout

```text
nishan_workspace/
├── cases/
│   └── <case_id>/
│       ├── bundle.json                              # Serialized CaseBundle + daftar_run_id
│       ├── units/                                   # 896x896 RGB visual units
│       │   ├── slice_00_z0004.png                   # Neuro3D / Microscopy Z-planes & MIP
│       │   ├── tile_00_y0_x0.png                    # WSI tiles
│       │   └── eeg_00_psd.png ...                   # EEG diagnostic figures
│       └── reports/
│           ├── triage_<timestamp>.json              # Provenance-tracked TriageReport
│           └── longitudinal_<prior>_vs_<curr>.json  # LongitudinalReport
├── lancedb/
│   └── nishan_items.lance/                          # Unified cross-modal vector store
├── evals/
│   ├── eval_<timestamp>.json                        # Structured evaluation scorecard
│   └── eval_<timestamp>.md                          # Human-readable Markdown scorecard
└── privacy/
    ├── cohort_dp_corpus.jsonl                       # Scrubbed, deduplicated DP training corpus
    └── dp_lora_export/
        ├── dp_lora_adapter.pt                       # Exportable DP-trained LoRA weights only
        └── privacy_certificate.json                 # Auditable (epsilon, delta) DP certificate
```

Provenance records are persisted independently in `.daftar/` by `daftar`, enabling `daftar list`, `daftar show`, and `daftar diff` across every ingestion, indexing, triage, routing, evaluation, and DP training run.