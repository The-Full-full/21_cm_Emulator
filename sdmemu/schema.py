"""Constants shared by training, export and the app."""

SCHEMA_VERSION = 1

# Global-history channels, in the order the models output them.
GLOBAL_CHANNELS = ("x_HI", "T_b", "T_k", "T_s")

# Keys of the raw .npz files (format of sample_3_runs.npz).
RAW_GLOBAL_KEYS = {"x_HI": "xHI", "T_b": "Tb", "T_k": "Tk", "T_s": "Ts"}
REQUIRED_RAW_KEYS = (
    "param_names", "X_params", "node_redshifts",
    "xHI", "Tb", "Tk", "Ts", "tau_reio",
    "z_PS", "k_PS", "ps_values",
)
OPTIONAL_RAW_KEYS = ("run_ids", "OMb")
IGNORED_RAW_KEYS = ("T_chi", "V_chi_b")   # not emulated

# Per-channel transforms applied before z-scoring.
#   identity : x_HI is kept in [0, 1]; the model applies a sigmoid to its mean
#   asinh    : T_b (signed, exactly 0 after reionization)
#   log10    : T_k, T_s
CHANNEL_TRANSFORMS = {"x_HI": "identity", "T_b": "asinh", "T_k": "log10", "T_s": "log10"}
ASINH_SCALE_MK = 1.0

# Power spectrum: log10(max(P, floor)), z-scored on cells >= floor.
PS_FLOOR = 1e-2          # mK^2, numerical floor (not tied to an experiment)

# Physics constants (21cmFirstCLASS conventions).
OMEGA_B_H2 = 0.02242     # Omega_b = OMEGA_B_H2 / h^2 in every run
T_CMB0 = 2.7255          # K
Y_HE = 0.245
Z_FULL_IONIZATION = 6.0  # gas is fully ionized below the lowest node (21cmFirstCLASS)
Z_HEII = 3.0             # helium doubly ionized below this redshift

# Names of the cosmological parameters inside X_params, used by physics layers.
PARAM_H = "hlittle"
PARAM_OMEGA_M = "OMm"

# Numerical bounds on predicted log-variance s = log sigma^2.
S_MIN, S_MAX = -20.0, 10.0

# Selection targets (Evaluation section of the plan). The composite score is the
# mean of (median metric / target); lower is better, 1.0 means "on target".
TARGETS = {
    "tau_abs": 1e-3,        # absolute error on tau
    "xhi_maxabs": 1e-2,     # max |dx_HI| over z, per run
    "tb_rms_mK": 1.0,       # rms T_b error over z, per run [mK]
    "ts_frac": 1e-2,        # median fractional error of T_s over z, per run
    "tk_frac": 1e-2,        # median fractional error of T_k over z, per run
    "ps_dex": 1e-2,         # median |d log10 Delta^2| on cells above the floor [dex]
    "gate_err": 5e-3,       # share of spectrum cells gated wrongly
}
LATENCY_BUDGET_MS = 100.0   # p95, stage 1 + stage 2, one CPU thread, one prediction
MODEL1_LATENCY_BUDGET_MS = 30.0   # p95, stage 1 alone (leaves at least 70 ms for stage 2)
