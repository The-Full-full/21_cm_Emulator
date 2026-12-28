"""numpy-only core shared by training-time evaluation and the Streamlit app.

Nothing here imports torch, so the app can use it with onnxruntime alone.

Encoded ("e") space is what the networks see and predict:
  params : min-max to [-1, 1]
  x_HI   : identity (stays in [0, 1]; the model outputs sigmoid(mean))
  T_b    : asinh(T_b / 1 mK), then z-score
  T_k,T_s: log10, then z-score
  tau    : z-score
  PS     : log10(max(P, floor)), then z-score (stats from cells >= floor)

Each network output comes as a mean mu_e and a log-variance s = log sigma_e^2 in
encoded space. Error bands are mapped back through the inverse transform, so they
are asymmetric in physical units.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import schema


# ---------------------------------------------------------------- transforms
def forward_transform(kind: str, x: np.ndarray, floor: float | None = None) -> np.ndarray:
    if kind == "identity":
        return np.asarray(x, dtype=np.float64)
    if kind == "asinh":
        return np.arcsinh(np.asarray(x, dtype=np.float64) / schema.ASINH_SCALE_MK)
    if kind == "log10":
        return np.log10(np.maximum(np.asarray(x, dtype=np.float64), 1e-30))
    if kind == "log10_floor":
        return np.log10(np.maximum(np.asarray(x, dtype=np.float64), floor))
    raise ValueError(f"unknown transform {kind}")


def inverse_transform(kind: str, t: np.ndarray) -> np.ndarray:
    if kind == "identity":
        return t
    if kind == "asinh":
        return np.sinh(t) * schema.ASINH_SCALE_MK
    if kind in ("log10", "log10_floor"):
        return np.power(10.0, t)
    raise ValueError(f"unknown transform {kind}")


@dataclass
class Normalizer:
    """Holds every statistic needed to go between physical and encoded space."""

    param_names: list
    p_min: np.ndarray
    p_max: np.ndarray
    channels: dict          # name -> {"transform", "mean", "std"}
    tau: dict               # {"mean", "std"}
    ps: dict                # {"transform": "log10_floor", "floor", "mean", "std"}

    # ---- (de)serialization
    def to_dict(self) -> dict:
        return {
            "params": {"names": list(self.param_names), "min": self.p_min.tolist(), "max": self.p_max.tolist()},
            "channels": self.channels, "tau": self.tau, "ps": self.ps,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Normalizer":
        return cls(
            param_names=list(d["params"]["names"]),
            p_min=np.asarray(d["params"]["min"], dtype=np.float64),
            p_max=np.asarray(d["params"]["max"], dtype=np.float64),
            channels=d["channels"], tau=d["tau"], ps=d["ps"],
        )

    # ---- parameters
    def encode_params(self, theta: np.ndarray) -> np.ndarray:
        span = np.where(self.p_max > self.p_min, self.p_max - self.p_min, 1.0)
        return (2.0 * (np.asarray(theta, dtype=np.float64) - self.p_min) / span - 1.0).astype(np.float32)

    def decode_params(self, x: np.ndarray) -> np.ndarray:
        return self.p_min + (np.asarray(x, dtype=np.float64) + 1.0) * 0.5 * (self.p_max - self.p_min)

    # ---- global histories, shape [..., nz, 4]
    def encode_globals(self, g_phys: np.ndarray) -> np.ndarray:
        out = np.empty(g_phys.shape, dtype=np.float32)
        for c, name in enumerate(schema.GLOBAL_CHANNELS):
            st = self.channels[name]
            out[..., c] = (forward_transform(st["transform"], g_phys[..., c]) - st["mean"]) / st["std"]
        return out

    def decode_globals(self, g_enc: np.ndarray) -> np.ndarray:
        out = np.empty(g_enc.shape, dtype=np.float64)
        for c, name in enumerate(schema.GLOBAL_CHANNELS):
            st = self.channels[name]
            out[..., c] = inverse_transform(st["transform"], g_enc[..., c] * st["std"] + st["mean"])
        out[..., 0] = np.clip(out[..., 0], 0.0, 1.0)
        return out

    # ---- tau
    def encode_tau(self, tau: np.ndarray) -> np.ndarray:
        return ((np.asarray(tau, dtype=np.float64) - self.tau["mean"]) / self.tau["std"]).astype(np.float32)

    def decode_tau(self, t_enc: np.ndarray) -> np.ndarray:
        return np.asarray(t_enc, dtype=np.float64) * self.tau["std"] + self.tau["mean"]

    # ---- power spectrum
    def encode_ps(self, ps: np.ndarray) -> np.ndarray:
        t = forward_transform("log10_floor", ps, self.ps["floor"])
        return ((t - self.ps["mean"]) / self.ps["std"]).astype(np.float32)

    def decode_ps(self, p_enc: np.ndarray) -> np.ndarray:
        return np.power(10.0, np.asarray(p_enc, dtype=np.float64) * self.ps["std"] + self.ps["mean"])

    @property
    def ps_floor_enc(self) -> float:
        return float((np.log10(self.ps["floor"]) - self.ps["mean"]) / self.ps["std"])


# ------------------------------------------------------------ interpolation
@dataclass
class InterpWeights:
    i0: np.ndarray
    w: np.ndarray


def make_interp_weights(z_src: np.ndarray, z_dst: np.ndarray) -> InterpWeights:
    """Linear interpolation weights in u = ln(1+z). z_src must be ascending."""
    u_src = np.log1p(np.asarray(z_src, dtype=np.float64))
    u_dst = np.clip(np.log1p(np.asarray(z_dst, dtype=np.float64)), u_src[0], u_src[-1])
    i0 = np.clip(np.searchsorted(u_src, u_dst, side="right") - 1, 0, len(u_src) - 2)
    w = (u_dst - u_src[i0]) / (u_src[i0 + 1] - u_src[i0])
    return InterpWeights(i0=i0.astype(np.int64), w=w.astype(np.float64))


def apply_interp(y: np.ndarray, iw: InterpWeights, axis: int = -2) -> np.ndarray:
    """Interpolate y along `axis` (the redshift axis)."""
    y = np.moveaxis(y, axis, -1)
    out = (1.0 - iw.w) * y[..., iw.i0] + iw.w * y[..., iw.i0 + 1]
    return np.moveaxis(out, -1, axis)


# ---------------------------------------------------------------------- gate
def gate_mask(xhi_at_zps: np.ndarray, eps: float, n_k: int) -> np.ndarray:
    """Spectrum cell (z, k) is on where the interpolated x_HI(z) > eps. -> [..., nz_ps, n_k]"""
    on = np.asarray(xhi_at_zps) > eps
    return np.repeat(on[..., None], n_k, axis=-1)


def fit_gate_eps(xhi_at_zps: np.ndarray, ps: np.ndarray,
                 candidates=(0.0, 1e-8, 1e-6, 1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2)) -> tuple[float, float]:
    """Choose eps so that (x_HI(z_PS) > eps) best matches (P > 0) on the given runs."""
    truth = ps > 0
    best = (None, np.inf)
    for eps in candidates:
        pred = gate_mask(xhi_at_zps, eps, ps.shape[-1])
        err = float(np.mean(pred != truth))
        if err < best[1]:
            best = (float(eps), err)
    return best


# ----------------------------------------------------------------- decoding
def sigma_from_s(s: np.ndarray, kappa: float = 1.0) -> np.ndarray:
    s = np.clip(np.asarray(s, dtype=np.float64), schema.S_MIN, schema.S_MAX)
    return kappa * np.exp(0.5 * s)


def decode_with_bands(norm: Normalizer, out: dict, calib: dict | None = None,
                      n_sigma: float = 1.0, gate_eps: float = 1e-3,
                      iw_ps: InterpWeights | None = None, n_k: int | None = None) -> dict:
    """Turn raw network outputs (encoded mu and s) into physical means and bands.

    out keys: glob_mu, glob_s [B, nz, 4]; tau_mu, tau_s [B, 1]; optional ps_mu, ps_s [B, nzps, nk]
    """
    calib = calib or {}
    res = {}
    if "glob_mu" in out:
        mu, s = np.asarray(out["glob_mu"]), np.asarray(out["glob_s"])
        sig = np.stack([sigma_from_s(s[..., c], calib.get(n, 1.0))
                        for c, n in enumerate(schema.GLOBAL_CHANNELS)], -1)
        res["globals"] = {
            "mean": norm.decode_globals(mu),
            "lo": norm.decode_globals(mu - n_sigma * sig),
            "hi": norm.decode_globals(mu + n_sigma * sig),
        }
        # decode_globals of (mu - k sigma) gives the lower band for monotone transforms
        lo, hi = res["globals"]["lo"], res["globals"]["hi"]
        res["globals"]["lo"], res["globals"]["hi"] = np.minimum(lo, hi), np.maximum(lo, hi)
    if "tau_mu" in out:
        mu, s = np.asarray(out["tau_mu"])[..., 0], np.asarray(out["tau_s"])[..., 0]
        sig = sigma_from_s(s, calib.get("tau", 1.0))
        res["tau"] = {"mean": norm.decode_tau(mu), "lo": norm.decode_tau(mu - n_sigma * sig),
                      "hi": norm.decode_tau(mu + n_sigma * sig)}
    if "ps_mu" in out:
        mu, s = np.asarray(out["ps_mu"]), np.asarray(out["ps_s"])
        sig = sigma_from_s(s, calib.get("ps", 1.0))
        on = np.ones(mu.shape, dtype=bool)
        if "globals" in res and iw_ps is not None:
            xhi_zps = apply_interp(res["globals"]["mean"][..., 0:1], iw_ps, axis=-2)[..., 0]
            on = gate_mask(xhi_zps, gate_eps, n_k or mu.shape[-1])
        res["ps"] = {"mean": np.where(on, norm.decode_ps(mu), 0.0),
                     "lo": np.where(on, norm.decode_ps(mu - n_sigma * sig), 0.0),
                     "hi": np.where(on, norm.decode_ps(mu + n_sigma * sig), 0.0),
                     "on": on}
    return res


def history_tokens(norm: Normalizer, glob_mu_enc: np.ndarray, iw_ps: InterpWeights) -> np.ndarray:
    """Model-1 means in encoded space, interpolated to z_PS -> stage-2 input [B, nzps, 4]."""
    return apply_interp(np.asarray(glob_mu_enc, dtype=np.float64), iw_ps, axis=-2).astype(np.float32)
