"""sdmemu: fast emulators of 21cmFirstCLASS runs with scattering dark matter (SDM).

Modules
-------
schema    constants shared by every part of the package
utils     config handling, JSON I/O, seeding
core      numpy-only transforms, interpolation, gate and decoding (used by training AND the app)
physics   tau integral and T_b baseline (numpy + torch)
data      raw-file loading, checks, splits, normalization statistics, prepared datasets
models    PyTorch models: 1-A GlobalTBE, 1-B PCA+MLP, 2-A SpectrumTBE, 2-B JointTBE, 2-C PCA+MLP spectrum
losses    beta-NLL and the masked spectrum term
metrics   physical-unit metrics, calibration and the composite selection score
train     training entry point (one run = one config)
export    ONNX export, parity test and app bundle
runtime   ONNX Runtime inference for the Streamlit app (no torch import)
hpo       grid search on SGE: expand, submit (qsub), monitor (qstat), collect, select
"""

__version__ = "0.1.0"
