"""ONNX Runtime inference for the app. Imports numpy, onnxruntime and sdmemu.core only (no torch).

    emu = Emulator("bundles/sdm-v1")
    out = emu.predict(theta, spectrum=True)     # theta: [8] or [B, 8] in physical (stored) units
    out["globals"]["mean"][..., 0]              # x_HI(z) ; also "lo"/"hi" bands
    out["tau"]["mean"], out["ps"]["mean"]
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import core, schema


class Emulator:
    def __init__(self, bundle_dir, threads: int | None = None):
        import onnxruntime as ort

        self.dir = Path(bundle_dir)
        with open(self.dir / "config.json") as f:
            self.cfg = json.load(f)
        if self.cfg["schema_version"] != schema.SCHEMA_VERSION:
            raise ValueError(f"bundle schema {self.cfg['schema_version']} != supported {schema.SCHEMA_VERSION}")
        self.norm = core.Normalizer.from_dict(self.cfg["normalizer"])
        g = self.cfg["grids"]
        self.z_nodes = np.asarray(g["z_nodes"])
        self.z_ps = np.asarray(g["z_ps"])
        self.k_ps = np.asarray(g["k_ps"])
        self.iw_ps = core.make_interp_weights(self.z_nodes, self.z_ps)
        self.kind = self.cfg["kind"]
        self.calib = self.cfg.get("calibration", {})
        self.gate_eps = float(self.cfg["gate_eps"])
        threads = int(threads or self.cfg.get("threads", 1))

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        prov = ["CPUExecutionProvider"]
        self.s1 = ort.InferenceSession(str(self.dir / self.cfg["files"]["stage1"]), so, providers=prov)
        self.s2 = None
        if self.cfg["files"].get("stage2"):
            self.s2 = ort.InferenceSession(str(self.dir / self.cfg["files"]["stage2"]), so, providers=prov)
        self.out1 = self.cfg["outputs"]["stage1"]

    # ------------------------------------------------------------------ info
    @property
    def param_names(self):
        return self.cfg["params"]["names"]

    @property
    def param_ranges(self):
        p = self.cfg["params"]
        return {n: (lo, hi) for n, lo, hi in zip(p["names"], p["min"], p["max"])}

    @property
    def has_spectrum(self) -> bool:
        return self.kind in ("cascade", "joint")

    def omega_b(self, theta) -> np.ndarray:
        theta = np.atleast_2d(theta)
        h = theta[:, self.param_names.index(self.cfg["physics"]["h_param"])]
        return self.cfg["physics"]["omega_b_h2"] / h ** 2

    def near_edge(self, theta, frac: float = 0.02) -> list[str]:
        """Names of parameters within frac of their training range edge (sparser data there)."""
        out = []
        for n, v in zip(self.param_names, np.atleast_2d(theta)[0]):
            lo, hi = self.param_ranges[n]
            w = hi - lo
            if w > 0 and (v - lo < frac * w or hi - v < frac * w):
                out.append(n)
        return out

    # --------------------------------------------------------------- predict
    def predict_raw(self, theta, spectrum: bool = True) -> dict:
        x = self.norm.encode_params(np.atleast_2d(np.asarray(theta, dtype=np.float64)))
        raw = dict(zip(self.out1, self.s1.run(None, {"x": x})))
        if not spectrum and self.kind == "joint":
            raw.pop("ps_mu", None)
            raw.pop("ps_s", None)
        if spectrum and self.s2 is not None:
            hist = core.history_tokens(self.norm, raw["glob_mu"], self.iw_ps)
            ps_mu, ps_s = self.s2.run(None, {"x": x, "hist": hist})
            raw["ps_mu"], raw["ps_s"] = ps_mu, ps_s
        return raw

    def predict(self, theta, spectrum: bool = True, n_sigma: float = 1.0) -> dict:
        raw = self.predict_raw(theta, spectrum)
        out = core.decode_with_bands(self.norm, raw, self.calib, n_sigma, self.gate_eps, self.iw_ps, len(self.k_ps))
        out["z_nodes"], out["z_ps"], out["k_ps"] = self.z_nodes, self.z_ps, self.k_ps
        return out
