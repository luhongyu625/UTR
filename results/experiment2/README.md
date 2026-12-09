# Experiment 2 (SNR fix)

This is a corrected version of experiment2_rff_capacity.py.

**Change**: SNR crosstalk power uses Re(G_jk)² instead of |G_jk|², because the decode pipeline (project_simplex_nonnegative) only uses the real part of the readout. Expected SNR increase: ~3 dB.

All other logic is identical to the original.
