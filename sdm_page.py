"""
Scattering Dark Matter (SDM) Emulator Page
------------------------------------------
Interactive 8D SDM + 21-cm Power Spectrum emulator powered by ONNX Runtime
(trained on 9,985 21cmFirstCLASS simulations; Torch-free for Streamlit Cloud).
Uses plain-dict Plotly figures + @st.fragment for near-instant slider updates.
"""

import os
import time
import numpy as np
import streamlit as st

from sdmemu.runtime import Emulator

# -------------------------------------------------------------------------
# 1. BUNDLE PATH & CACHED ONNX LOADER / INFERENCE
# -------------------------------------------------------------------------
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
SDM_BUNDLE_DIR = os.path.join(CURRENT_DIR, "bundles", "sdm_v1")


@st.cache_resource(show_spinner="Loading SDM ONNX Emulator...")
def load_sdm_emulator(bundle_dir: str) -> Emulator:
    """Load the ONNX Runtime sessions once per server process."""
    return Emulator(bundle_dir, threads=2)


@st.cache_data(max_entries=4096, show_spinner=False)
def run_sdm_prediction(bundle_dir: str, theta_tuple: tuple, n_sigma: float = 1.0) -> dict:
    """Run cached Stage-1 (global + tau) and Stage-2 (power spectrum) inference."""
    emu = load_sdm_emulator(bundle_dir)
    t0 = time.perf_counter()
    out = emu.predict(np.asarray(theta_tuple, dtype=np.float64), spectrum=True, n_sigma=n_sigma)
    out["_ms"] = (time.perf_counter() - t0) * 1e3
    return out


# -------------------------------------------------------------------------
# 2. PARAMETER METADATA GROUPED BY PHYSICS CATEGORY
#    Format: (key, short_latex_label, default_val, tooltip_help)
#    Min/max bounds are read directly from the loaded ONNX bundle config.json.
# -------------------------------------------------------------------------
# Emulator stores sigma_SDM = -log10(sigma_0 / cm^2) and f_chi = -log10(f_chi).
# Flip those two signs in the UI so sliders show intuitive log10 values increasing left-to-right.
NEGATED_UI_PARAMS = {"sigma_SDM", "f_chi"}


def _ui_bounds(key: str, ranges: dict) -> tuple[float, float]:
    lo, hi = float(ranges[key][0]), float(ranges[key][1])
    return (-hi, -lo) if key in NEGATED_UI_PARAMS else (lo, hi)


SDM_PARAM_GROUPS = [
    ("Dark Matter (SDM)", [
        ("sigma_SDM", r"$\log_{10}(\sigma_0 / \mathrm{cm}^2)$", -42.5,
         r"Scattering Cross-Section ($\log_{10}(\sigma_0 / \mathrm{cm}^2)$): Rutherford-like cross-section $\sigma(v) = \sigma_0 (v/c)^{-4}$, spanning $10^{-44}$ ($-44$) to $10^{-41}\,\mathrm{cm}^2$ ($-41$). Higher (less negative) values mean stronger baryon–DM scattering."),
        ("m_chi", r"$\log_{10}(m_\chi / \mathrm{eV})$", 7.5,
         r"Dark Matter Mass ($\log_{10}(m_\chi / \mathrm{eV})$): Spans 5 orders of magnitude from $100\,\mathrm{keV}$ ($5.0$) to $10\,\mathrm{GeV}$ ($10.0$). Light DM ($m_\chi \lesssim 1\,\mathrm{GeV}$) cools the gas; heavy DM ($m_\chi \gtrsim \mathrm{few\,GeV}$) heats it via frictional drag."),
        ("f_chi", r"$\log_{10}(f_\chi)$", -1.0,
         r"Interacting DM Fraction ($\log_{10} f_\chi$): Fraction of dark matter that scatters with baryons, spanning $1\%$ ($-2.0$) to $100\%$ ($0.0$). Higher (less negative) values mean a larger interacting fraction and a stronger SDM effect."),
    ]),
    ("Astrophysics", [
        ("F_STAR10", r"$\log_{10} f_{*,10}$", -1.5,
         r"Star Formation Efficiency ($\log_{10} f_{*,10}$): Fraction of gas converted into stars in $10^{10}\,M_\odot$ halos."),
        ("F_ESC10", r"$\log_{10} f_{\mathrm{esc},10}$", -1.5,
         r"Escape Fraction ($\log_{10} f_{\mathrm{esc},10}$): Fraction of ionizing UV photons escaping into the IGM, driving reionization."),
        ("L_X", r"$\log_{10}(L_X / \mathrm{SFR})$", 40.0,
         r"X-ray Luminosity ($\log_{10}(L_X / \mathrm{SFR})$ in $\mathrm{erg\,s^{-1}\,M_\odot^{-1}\,yr}$): X-ray output per star formation rate, governing IGM heating."),
    ]),
    ("Cosmology", [
        ("OMm", r"$\Omega_m$", 0.3111,
         r"Matter Density Parameter ($\Omega_m$): Total matter density of the universe (Planck 2018 prior)."),
        ("hlittle", r"$h$", 0.6766,
         r"Hubble Parameter ($h = H_0 / 100\,\mathrm{km\,s^{-1}\,Mpc^{-1}}$): Controls cosmic expansion rate and derived $\Omega_b = 0.02242 / h^2$."),
    ]),
]

# 3 SDM Parameter Cards (deep crimson / ruby palette)
SDM_CARDS = [
    {
        "title": "Scattering Cross-Section (<i>&sigma;</i><sub>0</sub>)",
        "desc": (
            "Parameterized as log<sub>10</sub>(&sigma;<sub>0</sub> / cm<sup>2</sup>) for a Rutherford-like "
            "velocity-dependent cross-section <span style=\"white-space: nowrap;\">&sigma;(<i>v</i>) = &sigma;<sub>0</sub> (<i>v</i>/<i>c</i>)<sup>&minus;4</sup></span>, "
            "spanning 10<sup>&minus;44</sup> (&minus;44.0) up to 10<sup>&minus;41</sup> cm<sup>2</sup> (&minus;41.0).<br> "
            "Higher (less negative) values correspond to a larger cross-section and stronger baryon&ndash;DM thermal and momentum coupling."
        ),
        "color": "rgba(153, 27, 27, 0.38)",
    },
    {
        "title": "Dark Matter Mass (<i>m</i><sub>&chi;</sub>)",
        "desc": (
            "Parameterized as log<sub>10</sub>(<i>m</i><sub>&chi;</sub> / eV), spanning 5 orders of magnitude from 100 keV (5.0) to 10 GeV (10.0).<br>"
            "Sub-GeV particles (<i>m</i><sub>&chi;</sub> &lesssim; 1 GeV) predominantly cool the baryon gas, whereas "
            "heavier particles (<i>m</i><sub>&chi;</sub> &gtrsim; few GeV) increasingly heat it via relative-velocity frictional drag."
        ),
        "color": "rgba(153, 27, 27, 0.38)",
    },
    {
        "title": "Interacting DM Fraction (<i>f</i><sub>&chi;</sub>)",
        "desc": (
            "Parameterized as log<sub>10</sub>(<i>f</i><sub>&chi;</sub>), spanning 1% (&minus;2.0) up to 100% (0.0).<br> "
            "Higher (less negative) values set a larger fraction of the dark matter budget participating in baryon scattering, modulating both the "
            "interaction rate and the dark matter heat capacity and thus the depth of the global trough and the "
            "21-cm power spectrum boost."
        ),
        "color": "rgba(153, 27, 27, 0.38)",
    },
]


# -------------------------------------------------------------------------
# 3. PAGE-SPECIFIC STYLING (Subtle dark-matter tint + dark dropdown + cards)
# -------------------------------------------------------------------------
SDM_PAGE_CSS = """
<style>
[data-testid="stAppViewContainer"] {
    background-color: #020206 !important;
    background-image:
        radial-gradient(ellipse at 20% 15%, rgba(76, 29, 149, 0.12) 0%, transparent 50%),
        radial-gradient(ellipse at 85% 80%, rgba(14, 116, 144, 0.09) 0%, transparent 55%),
        url("https://www.transparenttextures.com/patterns/stardust.png") !important;
    background-repeat: no-repeat, no-repeat, repeat !important;
    background-attachment: fixed !important;
    color: white;
}

.sdm-group-title {
    font-size: 0.82rem;
    font-weight: 700;
    color: #c4b5fd;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    margin-top: 12px;
    margin-bottom: 4px;
    border-bottom: 1px solid rgba(196, 181, 253, 0.22);
    padding-bottom: 2px;
}

div[data-testid="stSelectbox"] > div > div {
    background-color: rgba(255, 255, 255, 0.06) !important;
    color: white !important;
    border: 1px solid rgba(255, 255, 255, 0.22) !important;
    border-radius: 8px !important;
}
div[data-testid="stSelectbox"] svg {
    fill: white !important;
}

.sdm-readout {
    font-size: 0.92rem;
    color: #cbd5e1;
    margin-top: 2px;
    margin-bottom: 10px;
    padding: 6px 12px;
    background: rgba(255, 255, 255, 0.03);
    border: 1px solid rgba(255, 255, 255, 0.10);
    border-radius: 8px;
    display: flex;
    gap: 24px;
    flex-wrap: wrap;
}
.sdm-readout span b {
    color: #f8fafc;
}

.sdm-article-box {
    background: rgba(255, 255, 255, 0.03);
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-left: 4px solid rgba(248, 113, 113, 0.75);
    border-radius: 10px;
    padding: 22px 26px;
    margin-top: 10px;
    margin-bottom: 28px;
    line-height: 1.65;
    color: #e2e8f0;
}

.sdm-physics-box {
    background: rgba(30, 58, 138, 0.22);
    border: 1px solid rgba(96, 165, 250, 0.28);
    border-left: 4px solid rgba(96, 165, 250, 0.85);
    border-radius: 10px;
    padding: 22px 26px;
    margin-top: 6px;
    margin-bottom: 28px;
    line-height: 1.65;
    color: #e2e8f0;
}

.sdm-category-header {
    font-size: 1.8rem;
    font-weight: 600;
    color: white;
    margin-top: 10px;
    margin-bottom: 15px;
    padding-bottom: 5px;
    border-bottom: 2px solid rgba(255, 255, 255, 0.3);
}
.sdm-cards-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 1rem;
    align-items: stretch;
    margin-bottom: 25px;
}
@media (max-width: 850px) {
    .sdm-cards-grid {
        grid-template-columns: 1fr;
    }
}
.sdm-param-card {
    box-sizing: border-box;
    height: 100%;
    display: flex;
    flex-direction: column;
    padding: 20px;
    border-radius: 12px;
    margin-bottom: 0;
    border: 1px solid rgba(255, 255, 255, 0.12);
    min-height: 175px;
    box-shadow: 0 4px 6px rgba(0, 0, 0, 0.25);
    transition: transform 0.3s ease, box-shadow 0.3s ease;
}
.sdm-param-card:hover {
    transform: translateY(-5px);
    box-shadow: 0 8px 15px rgba(0, 0, 0, 0.45);
}
.sdm-param-card-title {
    font-size: 1.15rem;
    font-weight: bold;
    margin-bottom: 12px;
    border-bottom: 1px solid rgba(255, 255, 255, 0.2);
    padding-bottom: 10px;
    color: white;
}
.sdm-param-card-desc {
    font-size: 0.85rem;
    color: #e5e7eb;
    line-height: 1.5;
}
</style>
"""


# -------------------------------------------------------------------------
# 4. FAST PLAIN-DICT PLOTLY BUILDERS (no go.Figure Pydantic overhead)
# -------------------------------------------------------------------------
def _finite_list(arr) -> list:
    """Convert numeric array to JSON-safe Python list (NaN/Inf -> None)."""
    a = np.asarray(arr, dtype=np.float64)
    return [float(v) if np.isfinite(v) else None for v in a]


def _band_xy(x, lo, hi) -> tuple[list[float], list[float]]:
    """Build closed polygon lists skipping non-finite points (e.g. post-reionization PS)."""
    xa = np.asarray(x, dtype=np.float64)
    la = np.asarray(lo, dtype=np.float64)
    ha = np.asarray(hi, dtype=np.float64)
    m = np.isfinite(xa) & np.isfinite(la) & np.isfinite(ha)
    if not np.any(m):
        return [], []
    xv = xa[m].tolist()
    lv = la[m].tolist()
    hv = ha[m].tolist()
    return xv + xv[::-1], hv + lv[::-1]


def _build_sdm_plotly_dict(
    z_nodes: np.ndarray,
    z_ps: np.ndarray,
    tb_data: np.ndarray,
    tb_lo: np.ndarray,
    tb_hi: np.ndarray,
    ps_mean: np.ndarray,
    ps_lo: np.ndarray,
    ps_hi: np.ndarray,
    tk_data: np.ndarray,
    tk_lo: np.ndarray,
    tk_hi: np.ndarray,
    ts_data: np.ndarray,
    ts_lo: np.ndarray,
    ts_hi: np.ndarray,
    tcmb_data: np.ndarray,
    k_val: float,
    z_primary: bool = False,
    show_bands: bool = True,
    lcdm_tb: np.ndarray | None = None,
    lcdm_ps: np.ndarray | None = None,
    lcdm_tk: np.ndarray | None = None,
) -> dict:
    """Build a 3-panel stacked Plotly figure as a plain dict with dual top/bottom axes."""
    freq_nodes = 1420.4 / (1.0 + z_nodes)
    freq_ps = 1420.4 / (1.0 + z_ps)
    freq_min = 1420.4 / (1.0 + 35.2)
    freq_max = 1420.4 / (1.0 + 6.0)

    if z_primary:
        x_glob, x_ps = z_nodes, z_ps
        c_glob, c_ps = freq_nodes, freq_ps
        x_range = [6.0, 35.2]
        bot_title = "Redshift (z)"
        top_title = "Frequency (MHz)"
        top_vals = [(1420.4 / f) - 1.0 for f in (200, 160, 120, 100, 80, 60, 50, 40)]
        top_text = ["200", "160", "120", "100", "80", "60", "50", "40"]
        hover_x = "z = %{x:.2f}  |  ν = %{customdata:.1f} MHz"
    else:
        x_glob, x_ps = freq_nodes, freq_ps
        c_glob, c_ps = z_nodes, z_ps
        x_range = [freq_max, freq_min]
        bot_title = "Frequency (MHz)"
        top_title = "Redshift (z)"
        top_vals = [1420.4 / (1.0 + z) for z in (7, 8, 10, 12, 15, 20, 25, 30, 35)]
        top_text = ["7", "8", "10", "12", "15", "20", "25", "30", "35"]
        hover_x = "ν = %{x:.1f} MHz  |  z = %{customdata:.2f}"

    x_glob_l = _finite_list(x_glob)
    x_ps_l = _finite_list(x_ps)
    c_glob_l = _finite_list(c_glob)
    c_ps_l = _finite_list(c_ps)

    # Exact Y-axis ranges matching the Matplotlib version (include ΛCDM baseline when shown)
    tb_min_val = float(np.min(tb_data))
    tb_max_val = float(np.max(tb_data))
    if lcdm_tb is not None:
        tb_min_val = min(tb_min_val, float(np.min(lcdm_tb)))
        tb_max_val = max(tb_max_val, float(np.max(lcdm_tb)))
    tb_yrange = [min(-250.0, tb_min_val * 1.15), max(50.0, tb_max_val * 1.2 + 10.0)]

    valid_ps = ps_mean[np.isfinite(ps_mean)]
    if lcdm_ps is not None:
        valid_lcdm_ps = lcdm_ps[np.isfinite(lcdm_ps)]
        if valid_lcdm_ps.size:
            valid_ps = np.concatenate([valid_ps, valid_lcdm_ps])
    ps_top = max(1e4, float(np.max(valid_ps)) * 3.0) if valid_ps.size else 1e4
    ps_yrange_log = [-2.0, float(np.log10(ps_top))]

    tk_max_val = float(np.max(tk_data))
    if lcdm_tk is not None:
        tk_max_val = max(tk_max_val, float(np.max(lcdm_tk)))
    tk_top = max(1e4, tk_max_val * 2.0)
    tk_yrange_log = [-2.0, float(np.log10(tk_top))]

    data = []

    # --- Panel 1: Global 21-cm Signal (δTb) ---
    if show_bands:
        bx, by = _band_xy(x_glob, tb_lo, tb_hi)
        if bx:
            data.append({
                "type": "scatter", "x": bx, "y": by, "fill": "toself",
                "fillcolor": "rgba(138, 43, 226, 0.25)", "line": {"width": 0},
                "showlegend": False, "hoverinfo": "skip", "xaxis": "x", "yaxis": "y",
            })
    data.append({
        "type": "scatter", "x": x_glob_l, "y": _finite_list(tb_data), "customdata": c_glob_l,
        "mode": "lines", "line": {"color": "#8A2BE2", "width": 2.5},
        "name": "Brightness Temperature (δT<sub>b</sub>)",
        "hovertemplate": f"{hover_x}<br>δT<sub>b</sub> = %{{y:.2f}} mK<extra></extra>",
        "xaxis": "x", "yaxis": "y", "legend": "legend",
    })
    if lcdm_tb is not None:
        data.append({
            "type": "scatter", "x": x_glob_l, "y": _finite_list(lcdm_tb), "customdata": c_glob_l,
            "mode": "lines", "line": {"color": "#22d3ee", "width": 1.8, "dash": "dash"},
            "name": "ΛCDM Baseline (δT<sub>b</sub>)",
            "hovertemplate": f"{hover_x}<br>ΛCDM δT<sub>b</sub> = %{{y:.2f}} mK<extra></extra>",
            "xaxis": "x", "yaxis": "y", "legend": "legend",
        })

    # --- Panel 2: 21-cm Power Spectrum (Δ²₂₁) ---
    if show_bands:
        bx, by = _band_xy(x_ps, ps_lo, ps_hi)
        if bx:
            data.append({
                "type": "scatter", "x": bx, "y": by, "fill": "toself",
                "fillcolor": "rgba(100, 149, 237, 0.25)", "line": {"width": 0},
                "showlegend": False, "hoverinfo": "skip", "xaxis": "x2", "yaxis": "y2",
            })
    data.append({
        "type": "scatter", "x": x_ps_l, "y": _finite_list(ps_mean), "customdata": c_ps_l,
        "mode": "lines+markers", "connectgaps": False,
        "line": {"color": "#6495ED", "width": 2.5}, "marker": {"size": 5, "color": "#6495ED"},
        "name": f"Δ²<sub>21</sub>(z, k = {k_val:.3f} Mpc<sup>−1</sup>)",
        "hovertemplate": f"{hover_x}<br>Δ²<sub>21</sub> = %{{y:.3g}} mK²<extra></extra>",
        "xaxis": "x2", "yaxis": "y2", "legend": "legend2",
    })
    if lcdm_ps is not None:
        data.append({
            "type": "scatter", "x": x_ps_l, "y": _finite_list(lcdm_ps), "customdata": c_ps_l,
            "mode": "lines", "connectgaps": False,
            "line": {"color": "#22d3ee", "width": 1.8, "dash": "dash"},
            "name": "ΛCDM Baseline (Δ²<sub>21</sub>)",
            "hovertemplate": f"{hover_x}<br>ΛCDM Δ²<sub>21</sub> = %{{y:.3g}} mK²<extra></extra>",
            "xaxis": "x2", "yaxis": "y2", "legend": "legend2",
        })

    # --- Panel 3: Thermal History (Tk, Ts, Tcmb) ---
    if show_bands:
        bx, by = _band_xy(x_glob, np.maximum(tk_lo, 1e-3), tk_hi)
        if bx:
            data.append({
                "type": "scatter", "x": bx, "y": by, "fill": "toself",
                "fillcolor": "rgba(239, 68, 68, 0.18)", "line": {"width": 0},
                "showlegend": False, "hoverinfo": "skip", "xaxis": "x3", "yaxis": "y3",
            })
        bx, by = _band_xy(x_glob, np.maximum(ts_lo, 1e-3), ts_hi)
        if bx:
            data.append({
                "type": "scatter", "x": bx, "y": by, "fill": "toself",
                "fillcolor": "rgba(249, 115, 22, 0.18)", "line": {"width": 0},
                "showlegend": False, "hoverinfo": "skip", "xaxis": "x3", "yaxis": "y3",
            })
    data.append({
        "type": "scatter", "x": x_glob_l, "y": _finite_list(tk_data), "customdata": c_glob_l,
        "mode": "lines", "line": {"color": "#ef4444", "width": 2.0},
        "name": "T<sub>k</sub> (Gas Temp)",
        "hovertemplate": f"{hover_x}<br>T<sub>k</sub> = %{{y:.2f}} K<extra></extra>",
        "xaxis": "x3", "yaxis": "y3", "legend": "legend3",
    })
    if lcdm_tk is not None:
        data.append({
            "type": "scatter", "x": x_glob_l, "y": _finite_list(lcdm_tk), "customdata": c_glob_l,
            "mode": "lines", "line": {"color": "#22d3ee", "width": 1.6, "dash": "dash"},
            "name": "T<sub>k</sub> (ΛCDM)",
            "hovertemplate": f"{hover_x}<br>ΛCDM T<sub>k</sub> = %{{y:.2f}} K<extra></extra>",
            "xaxis": "x3", "yaxis": "y3", "legend": "legend3",
        })
    data.append({
        "type": "scatter", "x": x_glob_l, "y": _finite_list(ts_data), "customdata": c_glob_l,
        "mode": "lines", "line": {"color": "#f97316", "width": 2.0},
        "name": "T<sub>s</sub> (Spin Temp)",
        "hovertemplate": f"{hover_x}<br>T<sub>s</sub> = %{{y:.2f}} K<extra></extra>",
        "xaxis": "x3", "yaxis": "y3", "legend": "legend3",
    })
    data.append({
        "type": "scatter", "x": x_glob_l, "y": _finite_list(tcmb_data), "customdata": c_glob_l,
        "mode": "lines", "line": {"color": "#ffffff", "width": 2.0, "dash": "dash"},
        "name": "T<sub>CMB</sub>",
        "hovertemplate": f"{hover_x}<br>T<sub>CMB</sub> = %{{y:.2f}} K<extra></extra>",
        "xaxis": "x3", "yaxis": "y3", "legend": "legend3",
    })

    # Invisible anchor traces so Plotly always draws the top secondary axes
    for x_ax, y_ax, y_ref in (("x4", "y", 0.0), ("x5", "y2", 1.0), ("x6", "y3", 1.0)):
        data.append({
            "type": "scatter", "x": x_range, "y": [y_ref, y_ref],
            "mode": "lines", "opacity": 0.0, "line": {"width": 0},
            "showlegend": False, "hoverinfo": "skip", "xaxis": x_ax, "yaxis": y_ax,
        })

    # Shared axis styling helpers
    axis_frame = {
        "showline": True, "linewidth": 1, "linecolor": "rgba(255,255,255,0.75)",
        "tickfont": {"color": "white", "size": 10},
        "color": "white",
        "fixedrange": True,
    }
    grid_style = {
        "showgrid": True, "gridcolor": "rgba(255,255,255,0.18)",
        "gridwidth": 1, "griddash": "dash",
        "zeroline": False,
    }

    def bot_xaxis(y_anchor: str) -> dict:
        return {
            **axis_frame, **grid_style,
            "anchor": y_anchor, "domain": [0.0, 1.0], "range": x_range,
            "title": {"text": bot_title, "standoff": 4, "font": {"color": "white", "size": 11}},
            "ticks": "outside", "tickcolor": "rgba(255,255,255,0.75)",
        }

    def top_xaxis(x_overlay: str, y_anchor: str, show_title: bool) -> dict:
        ax = {
            **axis_frame,
            "overlaying": x_overlay, "anchor": y_anchor, "side": "top",
            "range": x_range, "showgrid": False, "zeroline": False,
            "tickmode": "array", "tickvals": top_vals, "ticktext": top_text,
            "ticks": "outside", "tickcolor": "rgba(255,255,255,0.75)",
        }
        if show_title:
            ax["title"] = {"text": top_title, "standoff": 4, "font": {"color": "white", "size": 11}}
        return ax

    def legend_cfg(y_bottom: float) -> dict:
        return {
            "x": 0.99, "y": y_bottom, "xanchor": "right", "yanchor": "bottom",
            "bgcolor": "rgba(15, 23, 42, 0.72)",
            "bordercolor": "rgba(255, 255, 255, 0.25)", "borderwidth": 1,
            "font": {"color": "white", "size": 10.5},
        }

    layout = {
        "autosize": True,
        "height": 995,
        "margin": {"l": 62, "r": 14, "t": 42, "b": 42},
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0.22)",
        "font": {"color": "white"},
        "hovermode": "closest",
        "dragmode": False,
        "showlegend": True,
        # Bottom primary axes
        "xaxis": bot_xaxis("y"),
        "xaxis2": bot_xaxis("y2"),
        "xaxis3": bot_xaxis("y3"),
        # Top secondary axes
        "xaxis4": top_xaxis("x", "y", True),
        "xaxis5": top_xaxis("x2", "y2", False),
        "xaxis6": top_xaxis("x3", "y3", False),
        # Three stacked Y axes (~294 px tall each, ~73 px clean gap for dual ticks)
        "yaxis": {
            **axis_frame, **grid_style,
            "domain": [0.71, 0.99], "range": tb_yrange, "mirror": True,
            "title": {"text": "δT<sub>b</sub> [mK]", "font": {"color": "white", "size": 11.5}},
            "ticks": "outside", "tickcolor": "rgba(255,255,255,0.75)",
        },
        "yaxis2": {
            **axis_frame, **grid_style,
            "domain": [0.36, 0.64], "type": "log", "range": ps_yrange_log, "mirror": True,
            "title": {"text": "Δ²<sub>21</sub> [mK²]", "font": {"color": "white", "size": 11.5}},
            "ticks": "outside", "tickcolor": "rgba(255,255,255,0.75)",
        },
        "yaxis3": {
            **axis_frame, **grid_style,
            "domain": [0.02, 0.30], "type": "log", "range": tk_yrange_log, "mirror": True,
            "title": {"text": "Temperature [K]", "font": {"color": "white", "size": 11.5}},
            "ticks": "outside", "tickcolor": "rgba(255,255,255,0.75)",
        },
        # Dashed zero line on δTb panel
        "shapes": [{
            "type": "line", "xref": "x", "yref": "y",
            "x0": x_range[0], "x1": x_range[1], "y0": 0, "y1": 0,
            "line": {"color": "rgba(255,255,255,0.5)", "width": 1.2, "dash": "dash"},
        }],
        "legend": legend_cfg(0.72),
        "legend2": legend_cfg(0.37),
        "legend3": legend_cfg(0.03),
    }

    return {"data": data, "layout": layout}


def _build_heatmap_dict(ps_2d: np.ndarray, k_ps: np.ndarray, z_ps: np.ndarray) -> dict:
    """Build a plain-dict 2D Plotly heatmap for log10(Δ²₂₁(z, k))."""
    with np.errstate(divide="ignore", invalid="ignore"):
        log_z = np.where(np.isfinite(ps_2d), np.log10(np.maximum(ps_2d, 1e-30)), np.nan)
    z_list = [[float(v) if np.isfinite(v) else None for v in row] for row in log_z]
    return {
        "data": [{
            "type": "heatmap",
            "z": z_list,
            "x": _finite_list(k_ps),
            "y": _finite_list(z_ps),
            "colorscale": "Viridis",
            "colorbar": {"title": {"text": "log₁₀ Δ² [mK²]", "font": {"color": "white"}}},
            "hovertemplate": "k = %{x:.3f} Mpc⁻¹<br>z = %{y:.2f}<br>log₁₀ Δ² = %{z:.2f}<extra></extra>",
        }],
        "layout": {
            "height": 340,
            "paper_bgcolor": "rgba(0,0,0,0)",
            "plot_bgcolor": "rgba(0,0,0,0.4)",
            "font": {"color": "white"},
            "margin": {"l": 60, "r": 20, "t": 20, "b": 48},
            "dragmode": False,
            "xaxis": {"type": "log", "title": {"text": "k [Mpc⁻¹]"}, "color": "white", "fixedrange": True},
            "yaxis": {"title": {"text": "Redshift z"}, "color": "white", "fixedrange": True},
        },
    }


# -------------------------------------------------------------------------
# 5. INTERACTIVE EXPLORER FRAGMENT (only this block reruns on slider move)
# -------------------------------------------------------------------------
@st.fragment
def _render_sdm_explorer(emu: Emulator, ranges: dict):
    col_controls, col_graphs = st.columns([1, 3], gap="medium")

    # ---------------- LEFT COLUMN: 8 GROUPED PARAMETERS ----------------
    params = {}
    with col_controls:
        with st.container(height=865):
            st.subheader("Parameters", anchor=False)

            if st.button("Reset Parameters", key="sdm_reset_btn"):
                for _, group_items in SDM_PARAM_GROUPS:
                    for key, _, default_val, _ in group_items:
                        ui_lo, ui_hi = _ui_bounds(key, ranges)
                        st.session_state[f"sdm_slider_v2_{key}"] = float(np.clip(default_val, ui_lo, ui_hi))

            for group_name, group_items in SDM_PARAM_GROUPS:
                st.markdown(
                    f"<div class='sdm-group-title'>{group_name}</div>",
                    unsafe_allow_html=True,
                )
                for key, label, default_val, help_txt in group_items:
                    ui_lo, ui_hi = _ui_bounds(key, ranges)
                    s_key = f"sdm_slider_v2_{key}"
                    if s_key not in st.session_state:
                        st.session_state[s_key] = float(np.clip(default_val, ui_lo, ui_hi))
                    else:
                        st.session_state[s_key] = float(np.clip(st.session_state[s_key], ui_lo, ui_hi))
                    ui_val = st.slider(
                        label=label,
                        min_value=ui_lo,
                        max_value=ui_hi,
                        step=float((ui_hi - ui_lo) / 100.0),
                        format="%.4f" if key in ("OMm", "hlittle") else "%.2f",
                        help=help_txt,
                        key=s_key,
                    )
                    # Convert negated UI log10 sliders back to internal emulator convention
                    params[key] = -ui_val if key in NEGATED_UI_PARAMS else ui_val

            # Derived baryon density from fixed Planck 2018 Omega_b h^2
            omega_b = 0.02242 / (params["hlittle"] ** 2)
            st.markdown(
                "<div style='font-size: 0.83rem; color: #94a3b8; margin-top: 10px;'>"
                "Fixed by Planck 2018 (&Omega;<sub>b</sub><i>h</i><sup>2</sup> = 0.02242):</div>",
                unsafe_allow_html=True,
            )
            st.latex(rf"\small \Omega_b = \frac{{\Omega_b h^2}}{{h^2}} = {omega_b:.5f}")

    # ---------------- BUILD EXACT INPUT VECTOR IN EMULATOR ORDER ----------------
    theta_tuple = tuple(round(float(params[name]), 8) for name in emu.param_names)

    # ---------------- RIGHT COLUMN: 3 FAST INTERACTIVE PLOTLY GRAPHS ----------------
    with col_graphs:
        st.subheader("Global Signal, Power Spectrum & Thermal History", anchor=False)

        k_ps = emu.k_ps
        default_k_idx = int(np.argmin(np.abs(k_ps - 0.23)))
        c_axis, c_k, c_band, c_lcdm = st.columns([1.20, 1.42, 0.78, 0.88], vertical_alignment="center")
        with c_axis:
            z_primary = st.toggle(
                "Use Redshift (z) as Primary X-Axis",
                value=False,
                key="sdm_z_primary",
            )
        with c_k:
            k_idx = st.selectbox(
                "Power Spectrum k",
                options=list(range(len(k_ps))),
                index=default_k_idx,
                key="sdm_k_idx",
                label_visibility="collapsed",
                format_func=lambda i: f"Power Spectrum: k = {k_ps[i]:.3f} Mpc⁻¹",
            )
        with c_band:
            show_bands = st.toggle("Show ±1σ Band", value=True, key="sdm_show_bands")
        with c_lcdm:
            compare_lcdm = st.toggle(
                "Compare ΛCDM",
                value=False,
                key="sdm_compare_lcdm",
                help=r"Overlay the $\Lambda$CDM limit ($\log_{10}(\sigma_0 / \mathrm{cm}^2) = -44.0$, $\log_{10} f_\chi = -2.0$, $\log_{10}(m_\chi / \mathrm{eV}) = 7.5$) at the same astrophysical & cosmological parameters.",
            )

        # Run cached ONNX inference (~5-8 ms)
        out = run_sdm_prediction(SDM_BUNDLE_DIR, theta_tuple, n_sigma=1.0)
        z_nodes = out["z_nodes"]
        z_ps = out["z_ps"]

        g_mean = out["globals"]["mean"][0]  # [84, 4]: x_HI, T_b, T_k, T_s
        g_lo = out["globals"]["lo"][0]
        g_hi = out["globals"]["hi"][0]

        tb_data, tb_lo, tb_hi = g_mean[:, 1], g_lo[:, 1], g_hi[:, 1]
        tk_data, tk_lo, tk_hi = g_mean[:, 2], g_lo[:, 2], g_hi[:, 2]
        ts_data, ts_lo, ts_hi = g_mean[:, 3], g_lo[:, 3], g_hi[:, 3]
        tcmb_data = 2.7255 * (1.0 + z_nodes)

        tau_mean = float(out["tau"]["mean"][0])
        tau_lo = float(out["tau"]["lo"][0])
        tau_hi = float(out["tau"]["hi"][0])

        # Power spectrum slice at chosen k_idx (mask post-reionization zeros with NaN)
        ps_on = out["ps"]["on"][0][:, k_idx]
        ps_mean = np.where(ps_on, np.maximum(out["ps"]["mean"][0][:, k_idx], 1e-3), np.nan)
        ps_lo = np.where(ps_on, np.maximum(out["ps"]["lo"][0][:, k_idx], 1e-3), np.nan)
        ps_hi = np.where(ps_on, np.maximum(out["ps"]["hi"][0][:, k_idx], 1e-3), np.nan)

        # Optional ΛCDM baseline at matching astrophysical & cosmological parameters
        if compare_lcdm:
            lcdm_params = dict(params)
            lcdm_params["sigma_SDM"] = float(ranges["sigma_SDM"][1])
            lcdm_params["m_chi"] = 7.5
            lcdm_params["f_chi"] = float(ranges["f_chi"][1])
            lcdm_tuple = tuple(round(float(lcdm_params[name]), 8) for name in emu.param_names)
            lcdm_out = run_sdm_prediction(SDM_BUNDLE_DIR, lcdm_tuple, n_sigma=1.0)
            lcdm_tb = lcdm_out["globals"]["mean"][0][:, 1]
            lcdm_tk = lcdm_out["globals"]["mean"][0][:, 2]
            lcdm_ps_on = lcdm_out["ps"]["on"][0][:, k_idx]
            lcdm_ps = np.where(lcdm_ps_on, np.maximum(lcdm_out["ps"]["mean"][0][:, k_idx], 1e-3), np.nan)
        else:
            lcdm_tb = None
            lcdm_ps = None
            lcdm_tk = None

        # Build plain-dict Plotly figure (~2 ms)
        fig_dict = _build_sdm_plotly_dict(
            z_nodes=z_nodes, z_ps=z_ps,
            tb_data=tb_data, tb_lo=tb_lo, tb_hi=tb_hi,
            ps_mean=ps_mean, ps_lo=ps_lo, ps_hi=ps_hi,
            tk_data=tk_data, tk_lo=tk_lo, tk_hi=tk_hi,
            ts_data=ts_data, ts_lo=ts_lo, ts_hi=ts_hi,
            tcmb_data=tcmb_data,
            k_val=float(k_ps[k_idx]),
            z_primary=z_primary,
            show_bands=show_bands,
            lcdm_tb=lcdm_tb,
            lcdm_ps=lcdm_ps,
            lcdm_tk=lcdm_tk,
        )

        # Clean scientific readout bar (τ_reio and min δTb only)
        lcdm_tb_note = (
            f" <small style='color:#22d3ee;'>(&Lambda;CDM: {np.min(lcdm_tb):.1f} mK)</small>"
            if lcdm_tb is not None else ""
        )
        st.markdown(
            f"<div class='sdm-readout'>"
            f"<span>&tau;<sub>reio</sub> = <b>{tau_mean:.4f}</b> "
            f"<small style='color:#94a3b8;'>[{tau_lo:.4f}, {tau_hi:.4f}]</small></span>"
            f"<span>min &delta;T<sub>b</sub> = <b>{np.min(tb_data):.1f} mK</b>{lcdm_tb_note}</span>"
            f"</div>",
            unsafe_allow_html=True,
        )

        _locked_cfg = {
            "displaylogo": False,
            "responsive": True,
            "scrollZoom": False,
            "modeBarButtonsToRemove": [
                "zoom2d", "pan2d", "select2d", "lasso2d",
                "zoomIn2d", "zoomOut2d", "autoScale2d", "resetScale2d",
            ],
        }
        with st.container(height=680):
            st.plotly_chart(
                fig_dict,
                width="stretch",
                theme=None,
                key="sdm_main_3panel",
                config=_locked_cfg,
            )

        # Optional collapsible 2D Power Spectrum heatmap (z vs k)
        with st.expander("View Full 2D Power Spectrum Heatmap Δ²₂₁(z, k)"):
            ps_2d = np.where(out["ps"]["on"][0], out["ps"]["mean"][0], np.nan)
            st.plotly_chart(
                _build_heatmap_dict(ps_2d, k_ps, z_ps),
                width="stretch",
                theme=None,
                key="sdm_ps_heatmap",
                config=_locked_cfg,
            )


# -------------------------------------------------------------------------
# 6. MAIN PAGE RENDERER (called from app.py)
# -------------------------------------------------------------------------
def render_sdm_page():
    st.markdown(SDM_PAGE_CSS, unsafe_allow_html=True)

    if not os.path.exists(os.path.join(SDM_BUNDLE_DIR, "config.json")):
        st.error(f"SDM ONNX bundle not found at `{SDM_BUNDLE_DIR}`. Please copy bundles/sdm_v1 first.")
        st.stop()

    emu = load_sdm_emulator(SDM_BUNDLE_DIR)
    ranges = emu.param_ranges

    st.markdown(
        "<div style='text-align: center; font-size: 2.05rem; font-weight: 700; "
        "color: #f8fafc; margin-top: 12px; margin-bottom: 18px;'>"
        "Probing Scattering Dark Matter with the 21-cm Global Signal &amp; Power Spectrum</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<p style='font-size: 1.02rem; line-height: 1.65; color: #e2e8f0; margin-bottom: 6px;'>"
        "Could dark matter interact with ordinary matter through more than just gravity?<br>"
        "The cosmic 21-cm signal opens a unique window into subtle dark matter&ndash;baryon interactions "
        "during the universe's earliest eras.<br>"
        "Adjust the dark matter, astrophysical, and cosmological parameters below to explore their real-time "
        "imprint on the 21-cm global signal, power spectrum, and thermal history of the IGM.</p>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<hr style='border: none; border-top: 1px solid rgba(255, 255, 255, 0.22); margin: 18px 0 14px 0;'>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<div style='text-align: center; font-size: 1.75rem; font-weight: 700; color: #f8fafc; margin: 0 0 14px 0;'>"
        "Interactive Parameter Exploration</div>",
        unsafe_allow_html=True,
    )
    _render_sdm_explorer(emu, ranges)

    # ---------------- BOTTOM 1: SCIENTIFIC EXPLANATION FIRST ----------------
    st.markdown("---")
    st.markdown(
        """
        <div class="sdm-article-box">
            <h3 style="color: #F07184; margin-top: 0; margin-bottom: 12px; font-size: 1.3rem;"> Why 21-cm Cosmology Probes Scattering Dark Matter</h4>
            <p style="margin-bottom: 0;">
                In standard &Lambda;CDM cosmology, dark matter interacts with baryons solely through gravity.<br>
                Models of <b>Scattering Dark Matter (SDM)</b> with a velocity-dependent cross-section
                <span style="white-space: nowrap;">(<i>&sigma;</i>(<i>v</i>) = <i>&sigma;</i><sub>0</sub>(<i>v</i>/<i>c</i>)<sup>&minus;4</sup>)</span>
                allow cold dark matter to exchange heat and momentum with the baryon gas most efficiently
                during the Dark Ages and Cosmic Dawn, when baryon&ndash;Dark Matter relative velocities reach their minimum.
                Because these relative velocities vary across the universe, the steep <i>v</i><sup>&minus;4</sup>
                dependence amplifies them into large spatial temperature fluctuations, leaving a distinctive boost
                in the <b>21-cm power spectrum</b> that helps break degeneracies with astrophysical X-ray heating.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ---------------- BOTTOM 2: 3 SDM PARAMETER CARDS ----------------
    st.markdown(
        "<div class='sdm-category-header'>Scattering Dark Matter Parameters</div>",
        unsafe_allow_html=True,
    )

    cards_html = "".join(
        f'<div class="sdm-param-card" style="background-color: {card["color"]};">'
        f'<div class="sdm-param-card-title">{card["title"]}</div>'
        f'<div class="sdm-param-card-desc">{card["desc"]}</div>'
        f'</div>'
        for card in SDM_CARDS
    )
    st.markdown(f'<div class="sdm-cards-grid">{cards_html}</div>', unsafe_allow_html=True)

    # ---------------- BOTTOM 3: BARYON-DM INTERACTION PHYSICS (BLUE BOX) ----------------
    # --- Heat Transfer & Cosmic Timeline Box ---
    st.markdown("""
    <div style="
        background-color: rgba(25, 22, 35, 0.75);
        border: 1px solid rgba(255, 255, 255, 0.12);
        border-left: 4px solid #E05A6D;
        border-radius: 10px;
        padding: 24px 28px;
        margin-top: 20px;
        margin-bottom: 32px;
    ">
        <h3 style="color: #F07184; margin-top: 0; margin-bottom: 12px; font-size: 1.3rem;">
            Heat Transfer Across Cosmic Time
        </h3>
        <p style="color: #E5E7EB; font-size: 1rem; line-height: 1.7; margin-bottom: 0;">
            Because cold dark matter is significantly colder than the ordinary baryon gas
            (<i>T</i><sub>&chi;</sub> &lt; <i>T</i><sub>b</sub>), elastic scattering allows heat to flow
            from the warmer baryons into the colder dark matter, cooling the gas below the standard
            &Lambda;CDM adiabatic limit and deepening the 21-cm absorption trough <br> The timing of this effect
            is governed by the steep <i>&sigma;</i>(<i>v</i>) &prop; <i>v</i><sup>&minus;4</sup> velocity
            dependence: early on (<i>z</i> &gtrsim; 200), baryons remain locked to the CMB and particle
            velocities are too high for strong scattering. As the universe expands, velocities drop and
            scattering becomes most efficient during the <b>Dark Ages and early Cosmic Dawn</b>
            (<i>z</i> &sim; 15&ndash;100), before X-ray heating from the first stars and galaxies eventually
            takes over and warms the gas back up.
        </p>
    </div>
    """,
        unsafe_allow_html=True,
    )
