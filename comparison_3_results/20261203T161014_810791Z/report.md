# Three-model evaluation comparison

- Episodes per model: 100
- Evaluation seeds: 0–99
- Policy actions: deterministic
- Action masking: enabled for all models
- Device: cpu
- Bootstrap resamples: 10,000

## Checkpoints

- **MaskablePPO:** `D:\School files\Deep learning\pvz_deeplearning\saved_models\best_model.zip`
- **MaskedA2C:** `D:\School files\Deep learning\pvz_deeplearning\saved_models\a2c\best_model.zip`
- **MaskedA3C:** `D:\School files\Deep learning\pvz_deeplearning\saved_models\a3c\run_90m_seed0\a3c_pvz_final.pt`

## Per-model results

| Model | Mean return (95% bootstrap CI) | Median return | Survival rate (95% bootstrap CI) | Mean decisions | Invalid actions | Training steps |
|---|---:|---:|---:|---:|---:|---:|
| MaskablePPO | 142.00 (127.80, 155.26) | 179.64 | 70.0% (61.0%, 79.0%) | 272.8 | 0 | 950,000 |
| MaskedA2C | -2.39 (-2.86, -1.91) | -3.49 | 0.0% (0.0%, 0.0%) | 136.4 | 0 | 540,000 |
| MaskedA3C | 32.51 (22.70, 43.45) | 12.47 | 2.0% (0.0%, 5.0%) | 160.1 | 0 | 27,354,560 |

## Paired comparisons

### MaskablePPO − MaskedA2C

- Mean reward difference: 144.39 (95% paired bootstrap CI 130.35 to 157.46)
- Survival-rate difference: 70.0% (95% paired bootstrap CI 61.0% to 79.0%)
- Per-seed reward outcomes: MaskablePPO wins 98, MaskedA2C wins 2, ties 0

### MaskablePPO − MaskedA3C

- Mean reward difference: 109.49 (95% paired bootstrap CI 90.17 to 127.56)
- Survival-rate difference: 68.0% (95% paired bootstrap CI 58.0% to 78.0%)
- Per-seed reward outcomes: MaskablePPO wins 87, MaskedA3C wins 13, ties 0

### MaskedA2C − MaskedA3C

- Mean reward difference: -34.90 (95% paired bootstrap CI -46.10 to -24.85)
- Survival-rate difference: -2.0% (95% paired bootstrap CI -5.0% to 0.0%)
- Per-seed reward outcomes: MaskedA2C wins 22, MaskedA3C wins 78, ties 0

The confidence intervals describe evaluation variability; they do not replace evaluations across independently trained model seeds. Survival means the agent still has lives remaining when the episode ends.
