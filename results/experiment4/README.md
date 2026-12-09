# Experiment 4 (fixed) — Global Transition Controls + POCML

## Fixes applied

1. **Prop 3.1' scope**: Added `global_unitary_Wa` method.  Full matrices are
   first learned by complex least squares, then projected via polar decomposition
   (SVD → U @ Vh) to the nearest unitary matrix.  This matches the constraint
   assumed by Proposition 3.1' and provides a direct experimental test.

2. **POCML state count**: Default changed from `"positions"` (oracle ground-truth
   state count) to `"observations_x_clones"` (agnostic upper bound).  Use
   `--pocml-state-count positions` to restore the original behavior.

## Compared methods

- `UTR_CSCG_transition`
- `global_linear_Wa` — full D×D complex (NOT unitary; outside Prop 3.1' scope)
- `global_unitary_Wa` — learned full, then projected to unitary (matches Prop 3.1')
- `learned_elementwise_binding`
- `learned_phase_binding`
- `POCML_original_paper` (default uses `observations_x_clones` states)

## Configuration

```json
{
  "seed": 11,
  "train_n": 140,
  "test_n": 35,
  "length": 80,
  "n_iter": 25,
  "restarts": 1,
  "latent_dim": 4,
  "lengthscale": 1.5,
  "embedding_scale": 3.0,
  "coord_scale": 1.0,
  "clone_jitter": 0.0,
  "ridge_lambda": 0.001,
  "linear_ridge": 0.01,
  "d_values": [
    16,
    32,
    64,
    128
  ],
  "codebook_seeds": [
    101,
    202
  ],
  "embedding_mode": "structured",
  "run_paper_pocml": true,
  "include_oracle_shift_control": false,
  "pocml_standard_dim": 32,
  "pocml_epochs": 10,
  "pocml_lr_v": 0.03,
  "pocml_lr_q": 0.008,
  "pocml_mem_decay": 1.0,
  "pocml_mem_alpha": 0.02,
  "pocml_init_mem": 0.01,
  "pocml_lengthscale": 1.0,
  "pocml_max_grad_norm": 10.0,
  "pocml_state_count": "observations_x_clones"
}
```
