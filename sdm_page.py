"""
Scattering Dark Matter (SDM) Emulator Page
------------------------------------------
Interactive 8D SDM + 21-cm Power Spectrum emulator powered by ONNX Runtime
(trained on 9,985 21cmFirstCLASS simulations; Torch-free for Streamlit Cloud).
"""

import os
import time
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import streamlit as st

from sdmemu.runtime import Emulator
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import PchipInterpolator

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
SDM_PARAM_GROUPS = [
    ("Dark Matter (SDM)", [
        ("sigma_SDM", r"$\sigma_{\rm SDM}$", 42.5,
         "Scattering Cross-Section (-log10(sigma_0 / cm^2)): Lower values mean stronger baryon-DM scattering (sigma ~ v^-4)."),
        ("m_chi", r"$m_\chi$", 7.5,
         "Dark Matter Mass (log10(m_chi / eV)): Ranges from 100 keV (5.0) to 10 GeV (10.0). Light DM cools the gas; heavy DM heats it."),
        ("f_chi", r"$f_\chi$", 1.0,
         "Interacting DM Fraction (-log10(f_chi)): Fraction of dark matter that scatters with baryons (0.0 = 100%, 1.0 = 10%, 2.0 = 1%)."),
    ]),
    ("Astrophysics", [
        ("F_STAR10", r"$f_{*,10}$", -1.5,
         "Star Formation Efficiency (log10 f_{*,10}): Fraction of gas converted into stars in 10^10 M_sun halos."),
        ("F_ESC10", r"$f_{esc,10}$", -1.5,
         "Escape Fraction (log10 f_{esc,10}): Fraction of ionizing UV photons escaping into the IGM, driving reionization."),
        ("L_X", r"$L_X/SFR$", 40.0,
         "X-ray Luminosity (log10(L_X / SFR)): X-ray output per star formation rate, governing IGM heating."),
    ]),
    ("Cosmology", [
        ("OMm", r"$\Omega_m$", 0.3111,
         "Matter Density Parameter (Omega_m): Total matter density of the universe (Planck 2018 prior)."),
        ("hlittle", r"$h$", 0.6766,
         "Hubble Parameter (h = H0 / 100 km/s/Mpc): Controls cosmic expansion rate and derived Omega_b = 0.02242 / h^2."),
    ]),
]

# 3 SDM Parameter Cards (deep crimson / ruby palette)
SDM_CARDS = [
    {
        "title": "Scattering Cross-Section (<i>&sigma;</i><sub>SDM</sub>)",
        "desc": (
            "Defined as &minus;log<sub>10</sub>(&sigma;<sub>0</sub> / cm<sup>2</sup>) for a Rutherford-like "
            "velocity-dependent cross-section &sigma;(v) = &sigma;<sub>0</sub> v<sup>&minus;4</sup>. "
            "Lower values correspond to stronger baryon&ndash;DM scattering and stronger thermal coupling."
        ),
        "color": "rgba(153, 27, 27, 0.38)",
    },
    {
        "title": "Dark Matter Mass (<i>m</i><sub>&chi;</sub>)",
        "desc": (
            "Defined as log<sub>10</sub>(<i>m</i><sub>&chi;</sub> / eV), spanning 100 keV (5.0) to 10 GeV (10.0). "
            "Light particles (<i>m</i><sub>&chi;</sub> &lesssim; 1 GeV) cool the hydrogen gas, whereas heavy "
            "particles (<i>m</i><sub>&chi;</sub> &gtrsim; 1 GeV) heat it via relative-velocity drag."
        ),
        "color": "rgba(127, 29, 29, 0.42)",
    },
    {
        "title": "Interacting DM Fraction (<i>f</i><sub>&chi;</sub>)",
        "desc": (
            "Defined as &minus;log<sub>10</sub>(<i>f</i><sub>&chi;</sub>), spanning 100% (0.0) down to 1% (2.0). "
            "Sets the fraction of the dark matter budget participating in baryon scattering, scaling both "
            "the global temperature shift and the 21-cm power spectrum boost."
        ),
        "color": "rgba(136, 19, 55, 0.40)",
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

.sdm-category-header {
    font-size: 1.8rem;
    font-weight: 600;
    color: white;
    margin-top: 10px;
    margin-bottom: 15px;
    padding-bottom: 5px;
    border-bottom: 2px solid rgba(255, 255, 255, 0.3);
}
.sdm-param-card {
    padding: 20px;
    border-radius: 12px;
    margin-bottom: 25px;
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
# 4. MAIN PAGE RENDERER (called from app.py)
# -------------------------------------------------------------------------
def _smooth_curve(x_vals, y_vals, sigma: float = 0.8, n_dense: int = 400):
    """Gentle Gaussian smoothing + shape-preserving PCHIP upsampling for smooth plotting."""
    y_arr = np.asarray(y_vals, dtype=np.float64)
    if sigma > 0:
        y_arr = gaussian_filter1d(y_arr, sigma=sigma, mode="nearest")
    order = np.argsort(x_vals)
    x_s, y_s = np.asarray(x_vals)[order], y_arr[order]
    x_dense = np.linspace(x_s[0], x_s[-1], n_dense)
    y_dense = PchipInterpolator(x_s, y_s)(x_dense)
    return x_dense, y_dense

def render_sdm_page():
    st.markdown(SDM_PAGE_CSS, unsafe_allow_html=True)

    # Check that the ONNX bundle exists before rendering
    if not os.path.exists(os.path.join(SDM_BUNDLE_DIR, "config.json")):
        st.error(f"SDM ONNX bundle not found at `{SDM_BUNDLE_DIR}`. Please copy bundles/sdm_v1 first.")
        st.stop()

    emu = load_sdm_emulator(SDM_BUNDLE_DIR)
    ranges = emu.param_ranges

    # Subtitle & intro
    st.markdown(
        "<div style='text-align: center; font-size: 1.5rem; font-weight: 500; "
        "margin-top: 10px; margin-bottom: 18px;'>"
        "Probing Scattering Dark Matter with the 21-cm Global Signal &amp; Power Spectrum</div>",
        unsafe_allow_html=True,
    )
    st.write(
        "Velocity-dependent scattering between dark matter and baryons "
        "(σ ∝ v⁻⁴) introduces a new thermal and momentum-exchange channel during "
        "the Dark Ages and Cosmic Dawn. Adjust the dark matter, astrophysical, and "
        "cosmological parameters below to explore their real-time imprint on the "
        "21-cm global signal, power spectrum, and IGM thermal history."
    )

    st.subheader("Interactive Parameter Exploration", anchor=False)
    col_controls, col_graphs = st.columns([1, 3], gap="medium")

    # ---------------- LEFT COLUMN: 8 GROUPED PARAMETERS ----------------
    params = {}
    with col_controls:
        with st.container(height=690):
            st.subheader("Parameters", anchor=False)

            if st.button("Reset Parameters", key="sdm_reset_btn"):
                for _, group_items in SDM_PARAM_GROUPS:
                    for key, _, default_val, _ in group_items:
                        lo, hi = ranges[key]
                        st.session_state[f"sdm_slider_{key}"] = float(np.clip(default_val, lo, hi))

            for group_name, group_items in SDM_PARAM_GROUPS:
                st.markdown(
                    f"<div class='sdm-group-title'>{group_name}</div>",
                    unsafe_allow_html=True,
                )
                for key, label, default_val, help_txt in group_items:
                    lo, hi = float(ranges[key][0]), float(ranges[key][1])
                    s_key = f"sdm_slider_{key}"
                    if s_key not in st.session_state:
                        st.session_state[s_key] = float(np.clip(default_val, lo, hi))
                    params[key] = st.slider(
                        label=label,
                        min_value=lo,
                        max_value=hi,
                        step=float((hi - lo) / 100.0),
                        help=help_txt,
                        key=s_key,
                    )

            # Derived baryon density formatted cleanly in LaTeX
            omega_b = 0.02242 / (params["hlittle"] ** 2)
            st.markdown(
                rf"<div style='font-size: 0.85rem; color: #94a3b8; margin-top: 10px;'>"
                rf"Derived (Planck $\Omega_b h^2$):</div>",
                unsafe_allow_html=True,
            )
            st.latex(rf"\small \Omega_b = \frac{{0.02242}}{{h^2}} = {omega_b:.5f}")

    # ---------------- BUILD EXACT INPUT VECTOR IN EMULATOR ORDER ----------------
    theta_tuple = tuple(round(float(params[name]), 8) for name in emu.param_names)
    edge_params = emu.near_edge(np.asarray(theta_tuple))

    # ---------------- RIGHT COLUMN: 3 REAL STACKED GRAPHS ----------------
    with col_graphs:
        st.subheader("Global Signal, Power Spectrum & Thermal History", anchor=False)

        # Compact single-row toolbar using the exact 11 simulated k_ps bins
        k_ps = emu.k_ps
        default_k_idx = int(np.argmin(np.abs(k_ps - 0.23)))
        c_axis, c_k, c_band = st.columns([1.4, 1.15, 0.85], vertical_alignment="center")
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

        # Run REAL ONNX inference (~5 ms)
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

        # Power spectrum slice at chosen k_idx (mask post-reionization zeros with NaN for log plot)
        ps_on = out["ps"]["on"][0][:, k_idx]
        ps_mean = np.where(ps_on, np.maximum(out["ps"]["mean"][0][:, k_idx], 1e-3), np.nan)
        ps_lo = np.where(ps_on, np.maximum(out["ps"]["lo"][0][:, k_idx], 1e-3), np.nan)
        ps_hi = np.where(ps_on, np.maximum(out["ps"]["hi"][0][:, k_idx], 1e-3), np.nan)

        # Clean scientific readout bar
        edge_note = (
            f"<span style='color:#fbbf24;'>Near prior edge: {', '.join(edge_params)}</span>"
            if edge_params
            else f"<span style='color:#94a3b8;'>Inference: {out['_ms']:.1f} ms</span>"
        )
        st.markdown(
            f"<div class='sdm-readout'>"
            f"<span>&tau;<sub>reio</sub> = <b>{tau_mean:.4f}</b> "
            f"<small style='color:#94a3b8;'>[{tau_lo:.4f}, {tau_hi:.4f}]</small></span>"
            f"<span>min &delta;T<sub>b</sub> = <b>{np.min(tb_data):.1f} mK</b></span>"
            f"{edge_note}"
            f"</div>",
            unsafe_allow_html=True,
        )

        # X-axis coordinates (Global on 84 z_nodes, Power Spectrum on 15 z_ps)
        freq_nodes = 1420.4 / (1.0 + z_nodes)
        freq_ps = 1420.4 / (1.0 + z_ps)
        freq_min = 1420.4 / (1.0 + 35.2)
        freq_max = 1420.4 / (1.0 + 6.0)

        if z_primary:
            x_glob, x_ps = z_nodes, z_ps
            x_min, x_max = 35.2, 6.0
        else:
            x_glob, x_ps = freq_nodes, freq_ps
            x_min, x_max = freq_min, freq_max

        def freq_to_z(f):
            return (1420.4 / f) - 1.0

        def z_to_freq(z):
            return 1420.4 / (1.0 + z)

        with st.container(height=590):
            fig, (ax1, ax2, ax3) = plt.subplots(
                3, 1, figsize=(12, 14), sharex=False,
                gridspec_kw={"height_ratios": [1, 1, 1]},
            )

            # --- Plot 1: Global 21-cm Signal (δTb) ---
            x_tb_s, tb_s = _smooth_curve(x_glob, tb_data, sigma=0.8)
            if show_bands:
                _, tb_lo_s = _smooth_curve(x_glob, tb_lo, sigma=0.8)
                _, tb_hi_s = _smooth_curve(x_glob, tb_hi, sigma=0.8)
                ax1.fill_between(x_tb_s, tb_lo_s, tb_hi_s, color="BlueViolet", alpha=0.25)
            ax1.plot(
                x_tb_s, tb_s, color="BlueViolet", linewidth=2.5,
                label=r"$\rm{Brightness \,\, Temperature} \,\, (\delta T_b)$",
            )
            ax1.set_ylabel(r"$\delta T_b \,\, [\rm{mK}]$", fontsize=12)
            ax1.set_xlim(x_max, x_min)
            tb_min_val = float(np.min(tb_data))
            ax1.set_ylim(min(-250.0, tb_min_val * 1.15), max(50.0, float(np.max(tb_data)) * 1.2 + 10.0))
            ax1.axhline(y=0, color="white", linestyle="--", alpha=0.5)
            ax1.grid(True, which="both", linestyle="--", alpha=0.3)
            ax1.legend(loc="lower right")

            # --- Plot 2: 21-cm Power Spectrum (Δ²₂₁) ---
            if show_bands:
                ax2.fill_between(x_ps, ps_lo, ps_hi, color="CornflowerBlue", alpha=0.25)
            ax2.semilogy(
                x_ps, ps_mean, color="CornflowerBlue", linewidth=2.5, marker="o", markersize=4,
                label=rf"$\Delta^2_{{21}}(z,\, k = {k_ps[k_idx]:.3f}\ \mathrm{{Mpc}}^{{-1}})$",
            )
            ax2.set_ylabel(r"$\Delta^2_{21} \,\, [\rm{mK}^2]$", fontsize=12)
            ax2.set_xlim(x_max, x_min)
            valid_ps = ps_mean[np.isfinite(ps_mean)]
            ps_top = max(1e4, float(np.max(valid_ps)) * 3.0) if valid_ps.size else 1e4
            ax2.set_ylim(1e-2, ps_top)
            ax2.grid(True, which="major", linestyle="--", alpha=0.3)
            ax2.legend(loc="lower right")

            # --- Plot 3: Thermal History (Tk, Ts, Tcmb) ---
            if show_bands:
                ax3.fill_between(x_glob, np.maximum(tk_lo, 1e-3), tk_hi, color="red", alpha=0.18)
                ax3.fill_between(x_glob, np.maximum(ts_lo, 1e-3), ts_hi, color="orange", alpha=0.18)
            ax3.semilogy(x_glob, tk_data, color="red", linewidth=2, label=r"$T_k \,\, \rm{(Gas \,\, Temp)}$")
            ax3.semilogy(x_glob, ts_data, color="orange", linewidth=2, label=r"$T_s \,\, \rm{(Spin \,\, Temp)}$")
            ax3.semilogy(x_glob, tcmb_data, color="white", linestyle="--", linewidth=2, label=r"$T_{\rm{cmb}}$")
            ax3.set_ylabel(r"$\rm{Temperature \,\, [K]}$", fontsize=12)
            ax3.set_xlim(x_max, x_min)
            ax3.set_ylim(1e-2, max(1e4, float(np.max(tk_data)) * 2.0))
            ax3.grid(True, which="major", linestyle="--", alpha=0.3)
            ax3.legend(loc="lower right")

            # Dual top/bottom axes + dark theme styling
            fig.patch.set_alpha(0.0)
            for ax in (ax1, ax2, ax3):
                if z_primary:
                    ax.set_xlabel(r"$\rm{Redshift} \,\, (z)$", fontsize=12)
                    secax = ax.secondary_xaxis("top", functions=(z_to_freq, freq_to_z))
                    if ax is ax1:
                        secax.set_xlabel(r"$\rm{Frequency} \,\, (\rm{MHz})$", fontsize=12, labelpad=10)
                else:
                    ax.set_xlabel(r"$\rm{Frequency} \,\, (\rm{MHz})$", fontsize=12)
                    secax = ax.secondary_xaxis("top", functions=(freq_to_z, z_to_freq))
                    if ax is ax1:
                        secax.set_xlabel(r"$\rm{Redshift} \,\, (z)$", fontsize=12, labelpad=10)

                secax.tick_params(colors="white")
                secax.xaxis.label.set_color("white")
                for spine in secax.spines.values():
                    spine.set_color("white")

                ax.set_facecolor((0, 0, 0, 0.2))
                ax.tick_params(colors="white")
                ax.xaxis.label.set_color("white")
                ax.yaxis.label.set_color("white")
                for spine in ax.spines.values():
                    spine.set_color("white")

            plt.subplots_adjust(hspace=0.45)
            st.pyplot(fig)
            plt.close(fig)

        # Optional collapsible 2D Power Spectrum heatmap (z vs k)
        with st.expander("View Full 2D Power Spectrum Heatmap Δ²₂₁(z, k)"):
            ps_2d = np.where(out["ps"]["on"][0], out["ps"]["mean"][0], np.nan)
            heat = go.Figure(
                go.Heatmap(
                    z=np.log10(np.maximum(ps_2d, 1e-30)),
                    x=k_ps,
                    y=z_ps,
                    colorscale="Viridis",
                    colorbar=dict(title="log₁₀ Δ² [mK²]"),
                )
            )
            heat.update_layout(
                height=340,
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0.4)",
                margin=dict(l=20, r=20, t=20, b=20),
                xaxis_title="k [Mpc⁻¹]",
                yaxis_title="Redshift z",
            )
            heat.update_xaxes(type="log")
            st.plotly_chart(heat, use_container_width=True, key="sdm_ps_heatmap")

    # ---------------- BOTTOM 1: SCIENTIFIC EXPLANATION FIRST ----------------
    st.markdown("---")
    st.markdown(
        """
        <div class="sdm-article-box">
            <h4 style="color: #fca5a5; margin-top: 0;">Why 21-cm Cosmology Probes Scattering Dark Matter</h4>
            <p style="margin-bottom: 0;">
                In standard &Lambda;CDM cosmology, dark matter interacts with baryons solely through gravity.
                Models of <b>Scattering Dark Matter (SDM)</b> with a velocity-dependent cross-section
                (&sigma;(v) = &sigma;<sub>0</sub> v<sup>&minus;4</sup>) allow cold dark matter particles to exchange
                heat and momentum with neutral hydrogen during the Dark Ages and Cosmic Dawn, when baryon&ndash;DM
                relative velocities are smallest. Because these relative velocities vary coherently on large scales
                (~100 Mpc), SDM leaves a distinctive boost in the <b>21-cm power spectrum</b> that helps break
                degeneracies with astrophysical X-ray heating.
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

    card_cols = st.columns(3, gap="medium")
    for col, card in zip(card_cols, SDM_CARDS):
        with col:
            st.markdown(
                f"""
                <div class="sdm-param-card" style="background-color: {card['color']};">
                    <div class="sdm-param-card-title">{card['title']}</div>
                    <div class="sdm-param-card-desc">{card['desc']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )