from __future__ import annotations

from pathlib import Path
from typing import Any

import daftar
import numpy as np
from PIL import Image

from nishan.adapters.base import ModalityAdapter
from nishan.adapters.utils import (
    TARGET_SIZE,
    scrub_text_phi,
    sha256_file,
    sha256_path,
)
from nishan.schema import CaseBundle, Modality, TextArtifact, VisualUnit

_EEG_SUFFIXES = (".edf", ".fif", ".fif.gz")
_REPORT_SUFFIXES = (".txt", ".md")

_FREQ_BANDS: tuple[tuple[str, float, float, str], ...] = (
    ("Delta", 0.5, 4.0, "#4c78a8"),
    ("Theta", 4.0, 8.0, "#f58518"),
    ("Alpha", 8.0, 13.0, "#54a24b"),
    ("Beta", 13.0, 30.0, "#e45756"),
    ("Gamma", 30.0, 45.0, "#b279a2"),
)


def _find_eeg_and_reports(source_path: Path) -> tuple[Path, list[Path]]:
    if source_path.is_file():
        return source_path, []
    eeg_files = sorted(
        p for p in source_path.iterdir()
        if p.is_file() and p.name.lower().endswith(_EEG_SUFFIXES)
    )
    if not eeg_files:
        raise FileNotFoundError(f"No .edf/.fif EEG file found in {source_path}")
    report_files = sorted(
        p for p in source_path.iterdir()
        if p.is_file() and p.suffix.lower() in _REPORT_SUFFIXES
    )
    return eeg_files[0], report_files


def _save_figure_896(fig: Any, out_path: Path) -> str:
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    rgba = np.asarray(canvas.buffer_rgba())
    img = Image.fromarray(rgba[:, :, :3], mode="RGB")
    if img.size != (TARGET_SIZE, TARGET_SIZE):
        img = img.resize((TARGET_SIZE, TARGET_SIZE), Image.Resampling.BICUBIC)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG")
    return sha256_file(out_path)


def _compute_band_powers(
    freqs: np.ndarray, psd: np.ndarray
) -> tuple[dict[str, np.ndarray], dict[str, float], float]:
    """Return per-channel relative band power, global means, and peak alpha Hz."""
    total_mask = (freqs >= 0.5) & (freqs <= 45.0)
    total_power = np.trapezoid(psd[:, total_mask], freqs[total_mask], axis=-1)
    total_power = np.maximum(total_power, 1e-18)

    per_ch_rel: dict[str, np.ndarray] = {}
    mean_rel: dict[str, float] = {}
    for name, f_lo, f_hi, _color in _FREQ_BANDS:
        mask = (freqs >= f_lo) & (freqs < f_hi)
        if not np.any(mask):
            rel = np.zeros(psd.shape[0], dtype=np.float64)
        else:
            bp = np.trapezoid(psd[:, mask], freqs[mask], axis=-1)
            rel = bp / total_power
        per_ch_rel[name] = rel
        mean_rel[name] = round(float(np.mean(rel)) * 100.0, 2)

    alpha_mask = (freqs >= 8.0) & (freqs <= 13.0)
    if np.any(alpha_mask):
        mean_psd = psd[:, alpha_mask].mean(axis=0)
        peak_alpha_hz = round(float(freqs[alpha_mask][int(np.argmax(mean_psd))]), 2)
    else:
        peak_alpha_hz = 0.0
    return per_ch_rel, mean_rel, peak_alpha_hz


def _render_psd_figure(
    freqs: np.ndarray,
    psd: np.ndarray,
    out_path: Path,
) -> str:
    from matplotlib.figure import Figure

    fig = Figure(figsize=(8.0, 8.0), dpi=112, facecolor="white")
    ax = fig.add_subplot(111)
    mask = (freqs >= 0.5) & (freqs <= 45.0)
    f_plot = freqs[mask]
    psd_db = 10.0 * np.log10(np.maximum(psd[:, mask], 1e-20))
    mean_db = psd_db.mean(axis=0)
    std_db = psd_db.std(axis=0)

    for name, f_lo, f_hi, color in _FREQ_BANDS:
        ax.axvspan(f_lo, f_hi, color=color, alpha=0.14, label=f"{name} ({f_lo}-{f_hi} Hz)")
    ax.plot(f_plot, mean_db, color="#1f2937", linewidth=2.2, label="Channel mean PSD")
    ax.fill_between(f_plot, mean_db - std_db, mean_db + std_db, color="#1f2937", alpha=0.18)

    ax.set_title("EEG Power Spectral Density (0.5 - 45 Hz)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Frequency (Hz)", fontsize=12)
    ax.set_ylabel("Power Spectral Density (dB re V^2/Hz)", fontsize=12)
    ax.set_xlim(0.5, 45.0)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    return _save_figure_896(fig, out_path)


def _render_topomap_or_heatmap(
    raw: Any,
    ch_names: list[str],
    per_ch_rel: dict[str, np.ndarray],
    out_path: Path,
) -> tuple[str, str]:
    import mne
    from matplotlib.figure import Figure

    # Check whether valid 3D sensor coordinates exist on the recording
    has_pos = False
    for ch in raw.info["chs"]:
        if np.linalg.norm(ch["loc"][:3]) > 1e-6:
            has_pos = True
            break

    fig = Figure(figsize=(8.0, 8.0), dpi=112, facecolor="white")
    bands_2x2 = ("Delta", "Theta", "Alpha", "Beta")

    if has_pos and len(ch_names) >= 4:
        try:
            axes = fig.subplots(2, 2)
            for ax, band in zip(axes.flat, bands_2x2, strict=True):
                vals = per_ch_rel[band] * 100.0
                mne.viz.plot_topomap(
                    vals,
                    raw.info,
                    axes=ax,
                    show=False,
                    cmap="RdYlBu_r",
                    contours=4,
                )
                ax.set_title(f"{band} Relative Power (%)", fontsize=12, fontweight="bold")
            fig.suptitle("Scalp Band-Power Topographic Maps", fontsize=14, fontweight="bold")
            fig.tight_layout()
            return _save_figure_896(fig, out_path), "scalp_topomap_2x2"
        except (ValueError, RuntimeError):
            fig = Figure(figsize=(8.0, 8.0), dpi=112, facecolor="white")

    # Fallback: Channel x Band relative power heatmap
    ax = fig.add_subplot(111)
    band_names = [b[0] for b in _FREQ_BANDS]
    mat = np.column_stack([per_ch_rel[b] * 100.0 for b in band_names])
    im = ax.imshow(mat, aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(band_names)))
    ax.set_xticklabels(band_names, fontsize=11)
    ax.set_yticks(range(len(ch_names)))
    ax.set_yticklabels(ch_names, fontsize=8)
    ax.set_title("Channel x Frequency-Band Relative Power (%)", fontsize=13, fontweight="bold")
    fig.colorbar(im, ax=ax, label="Relative Power (%)")
    fig.tight_layout()
    return _save_figure_896(fig, out_path), "channel_band_heatmap"


def _render_traces_figure(
    data: np.ndarray,
    sfreq: float,
    ch_names: list[str],
    out_path: Path,
) -> tuple[str, float, float]:
    from matplotlib.figure import Figure

    n_ch, n_samp = data.shape
    win_samp = min(n_samp, round(10.0 * sfreq))
    # Pick the 10-second window with highest signal energy for clinical triage visibility
    if n_samp > win_samp:
        step = max(1, win_samp // 4)
        best_start = 0
        best_energy = -1.0
        for s in range(0, n_samp - win_samp + 1, step):
            energy = float(np.var(data[:, s : s + win_samp]))
            if energy > best_energy:
                best_energy = energy
                best_start = s
    else:
        best_start = 0

    seg = data[: min(n_ch, 16), best_start : best_start + win_samp]
    shown_names = ch_names[: seg.shape[0]]
    t_sec = np.arange(seg.shape[1]) / sfreq + (best_start / sfreq)

    fig = Figure(figsize=(8.0, 8.0), dpi=112, facecolor="white")
    ax = fig.add_subplot(111)
    scale = float(np.percentile(np.abs(seg), 98.0)) or 1.0
    offsets = np.arange(seg.shape[0])[::-1] * 2.5

    for idx in range(seg.shape[0]):
        trace = (seg[idx] / scale) + offsets[idx]
        ax.plot(t_sec, trace, color="#1d4ed8", linewidth=0.9)

    ax.set_yticks(offsets)
    ax.set_yticklabels(shown_names, fontsize=9)
    ax.set_xlabel("Time (s)", fontsize=12)
    ax.set_title(
        f"Multi-Channel EEG Trace Overview ({t_sec[0]:.1f}s - {t_sec[-1]:.1f}s)",
        fontsize=13,
        fontweight="bold",
    )
    ax.grid(True, axis="x", linestyle="--", alpha=0.35)
    fig.tight_layout()
    return _save_figure_896(fig, out_path), float(t_sec[0]), float(t_sec[-1])


def _render_spectrogram_figure(
    signal_1d: np.ndarray,
    sfreq: float,
    ch_name: str,
    out_path: Path,
) -> str:
    from matplotlib.figure import Figure
    from scipy.signal import spectrogram

    nperseg = min(signal_1d.size, max(64, round(2.0 * sfreq)))
    noverlap = int(nperseg * 0.75)
    f, t, sxx = spectrogram(signal_1d, fs=sfreq, nperseg=nperseg, noverlap=noverlap)
    mask = (f >= 0.5) & (f <= 45.0)
    sxx_db = 10.0 * np.log10(np.maximum(sxx[mask], 1e-20))

    fig = Figure(figsize=(8.0, 8.0), dpi=112, facecolor="white")
    ax = fig.add_subplot(111)
    pcm = ax.pcolormesh(t, f[mask], sxx_db, shading="auto", cmap="inferno")
    ax.set_title(
        f"Time-Frequency Spectrogram — Hotspot Channel {ch_name}",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_xlabel("Time (s)", fontsize=12)
    ax.set_ylabel("Frequency (Hz)", fontsize=12)
    fig.colorbar(pcm, ax=ax, label="Power (dB)")
    fig.tight_layout()
    return _save_figure_896(fig, out_path)


class EEGReportAdapter(ModalityAdapter):
    """Ingests EDF/FIF EEG recordings + optional clinical/lab text reports."""

    modality = Modality.EEG_MULTIMODAL

    def can_handle(self, source_path: Path) -> bool:
        if source_path.is_file():
            return source_path.name.lower().endswith(_EEG_SUFFIXES)
        if source_path.is_dir():
            return any(
                p.is_file() and p.name.lower().endswith(_EEG_SUFFIXES)
                for p in source_path.iterdir()
            )
        return False

    def ingest(
        self,
        source_path: Path,
        workspace_dir: Path,
        case_id: str | None = None,
        max_units: int = 8,
    ) -> CaseBundle:
        import mne
        from scipy.signal import welch

        src_hash = sha256_path(source_path)
        cid = case_id or f"eeg-{src_hash[:10]}"
        case_dir = workspace_dir / "cases" / cid
        eeg_file, report_files = _find_eeg_and_reports(source_path)

        params = {
            "modality": self.modality.value,
            "max_units": max_units,
            "target_size": TARGET_SIZE,
            "case_id": cid,
            "n_sidecar_reports": len(report_files),
        }

        with daftar.track("nishan.ingest.eeg", params=params, seed=0) as run:
            run.add_input(str(eeg_file))
            for rf in report_files:
                run.add_input(str(rf))

            if eeg_file.name.lower().endswith(".edf"):
                raw = mne.io.read_raw_edf(str(eeg_file), preload=True, verbose="ERROR")
            else:
                raw = mne.io.read_raw_fif(str(eeg_file), preload=True, verbose="ERROR")

            eeg_picks = mne.pick_types(raw.info, eeg=True)
            if len(eeg_picks) > 0:
                raw.pick(picks=eeg_picks)
            
            has_pos = any(
                float(np.linalg.norm(ch["loc"][:3])) > 1e-6 for ch in raw.info["chs"]
            )
            if not has_pos:
                if any(name.endswith(".") for name in raw.ch_names):
                    mne.datasets.eegbci.standardize(raw)
                for montage_name in ("colin27_1005", "standard_1005"):
                    try:
                        raw.set_montage(montage_name, match_case=False, on_missing="ignore")
                        break
                    except ValueError:
                        continue

            sfreq = float(raw.info["sfreq"])
            ch_names = list(raw.ch_names)
            data = raw.get_data()
            duration_s = round(data.shape[1] / sfreq, 2)

            nperseg = min(data.shape[1], max(64, round(2.0 * sfreq)))
            freqs, psd = welch(data, fs=sfreq, nperseg=nperseg, axis=-1)
            per_ch_rel, mean_rel, peak_alpha_hz = _compute_band_powers(freqs, psd)

            ch_vars = np.var(data, axis=-1)
            hotspot_idx = int(np.argmax(ch_vars))
            hotspot_ch = ch_names[hotspot_idx]

            units: list[VisualUnit] = []

            if len(units) < max_units:
                rel_psd = Path("units") / "eeg_00_psd.png"
                psd_hash = _render_psd_figure(freqs, psd, case_dir / rel_psd)
                units.append(
                    VisualUnit(
                        unit_id=f"{cid}-psd",
                        modality=self.modality,
                        image_path=str(rel_psd),
                        sha256=psd_hash,
                        coords={"kind": "psd", "order_rank": 0, "f_range_hz": [0.5, 45.0]},
                        window_spec="welch_psd_db_0.5_45hz",
                        caption=(
                            f"EEG Power Spectral Density across {len(ch_names)} channels "
                            f"(peak alpha {peak_alpha_hz} Hz)"
                        ),
                    )
                )

            if len(units) < max_units:
                rel_topo = Path("units") / "eeg_01_topomap.png"
                topo_hash, topo_kind = _render_topomap_or_heatmap(
                    raw, ch_names, per_ch_rel, case_dir / rel_topo
                )
                units.append(
                    VisualUnit(
                        unit_id=f"{cid}-topomap",
                        modality=self.modality,
                        image_path=str(rel_topo),
                        sha256=topo_hash,
                        coords={"kind": topo_kind, "order_rank": 1, "n_channels": len(ch_names)},
                        window_spec="relative_band_power_pct",
                        caption=(
                            f"Spatial band-power map ({topo_kind}) for Delta, Theta, Alpha, Beta"
                        ),
                    )
                )

            if len(units) < max_units:
                rel_tr = Path("units") / "eeg_02_traces.png"
                tr_hash, t0, t1 = _render_traces_figure(data, sfreq, ch_names, case_dir / rel_tr)
                units.append(
                    VisualUnit(
                        unit_id=f"{cid}-traces",
                        modality=self.modality,
                        image_path=str(rel_tr),
                        sha256=tr_hash,
                        coords={
                            "kind": "multichannel_traces",
                            "order_rank": 2,
                            "t_start_s": round(t0, 2),
                            "t_end_s": round(t1, 2),
                        },
                        window_spec="highest_variance_10s_window",
                        caption=(
                            f"Multi-channel EEG traces ({t0:.1f}s-{t1:.1f}s) across "
                            f"up to 16 channels"
                        ),
                    )
                )

            if len(units) < max_units:
                rel_spec = Path("units") / f"eeg_03_spec_{hotspot_ch}.png"
                spec_hash = _render_spectrogram_figure(
                    data[hotspot_idx], sfreq, hotspot_ch, case_dir / rel_spec
                )
                units.append(
                    VisualUnit(
                        unit_id=f"{cid}-spec-{hotspot_ch.lower()}",
                        modality=self.modality,
                        image_path=str(rel_spec),
                        sha256=spec_hash,
                        coords={
                            "kind": "spectrogram",
                            "order_rank": 3,
                            "channel": hotspot_ch,
                        },
                        window_spec="stft_db_0.5_45hz",
                        caption=(
                            f"Time-frequency spectrogram of highest-variance channel {hotspot_ch}"
                        ),
                    )
                )

            band_str = ", ".join(f"{k}={v:.1f}%" for k, v in mean_rel.items())
            texts: list[TextArtifact] = [
                TextArtifact(
                    artifact_id=f"{cid}-eeg-summary",
                    title=f"{cid} EEG quantitative summary",
                    text=(
                        f"De-identified EEG recording: {len(ch_names)} channels, "
                        f"sfreq={sfreq:.1f} Hz, duration={duration_s:.1f} s. "
                        f"Relative band powers: {band_str}. "
                        f"Peak alpha frequency: {peak_alpha_hz:.2f} Hz. "
                        f"Highest-variance channel: {hotspot_ch}."
                    ),
                    source_kind="eeg_band_summary",
                )
            ]

            for idx, rfile in enumerate(report_files):
                raw_report = rfile.read_text(encoding="utf-8", errors="replace")
                scrubbed = scrub_text_phi(raw_report)
                texts.append(
                    TextArtifact(
                        artifact_id=f"{cid}-report-{idx:02d}",
                        title=f"{cid} scrubbed report ({rfile.stem})",
                        text=scrubbed,
                        source_kind="clinical_or_lab_report",
                    )
                )

            run.log_result("n_units_extracted", len(units))
            run.log_result("n_channels", len(ch_names))
            run.log_result("peak_alpha_hz", peak_alpha_hz)
            run_id = getattr(run, "run_id", None) or getattr(run, "id", None)

        # Explicitly store ONLY safe technical metadata (never subject_info or meas_date)
        meta: dict[str, Any] = {
            "source_format": "edf" if eeg_file.name.lower().endswith(".edf") else "fif",
            "sfreq_hz": sfreq,
            "n_channels": len(ch_names),
            "duration_s": duration_s,
            "channel_names": ch_names,
            "relative_band_power_pct": mean_rel,
            "peak_alpha_hz": peak_alpha_hz,
            "hotspot_channel": hotspot_ch,
            "n_sidecar_reports": len(report_files),
            "subject_info_scrubbed": True,
        }
        bundle = CaseBundle(
            case_id=cid,
            modality=self.modality,
            source_sha256=src_hash,
            phi_scrubbed=True,
            daftar_run_id=str(run_id) if run_id else None,
            units=units,
            texts=texts,
            metadata=meta,
        )
        bundle.save(case_dir)
        return bundle