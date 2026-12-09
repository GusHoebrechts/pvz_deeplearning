# Three-model evaluation comparison

- Episodes per model: 100
- Evaluation seeds: 0–99
- Policy actions: deterministic
- Action masking: enabled for all models
- Device: cpu
- Bootstrap resamples: 10,000

## Checkpoints

- **MaskablePPO:** `D:\School files\Deep learning\pvz_deeplearning\saved_models\best_model.zip`
- **MaskedA2C:** `D:\School files\Deep learning\pvz_deeplearning\saved_models\a2c\a2c_pvz_final.zip`
- **MaskedA3C:** `D:\School files\Deep learning\pvz_deeplearning\saved_models\a3c\run_90m_seed0\best_model.pt`

## Per-model results

| Model | Mean return (95% bootstrap CI) | Median return | Survival rate (95% bootstrap CI) | Mean decisions | Invalid actions | Training steps |
|---|---:|---:|---:|---:|---:|---:|
| MaskablePPO | 142.00 (127.80, 155.26) | 179.64 | 70.0% (61.0%, 79.0%) | 272.8 | 0 | 950,000 |
| MaskedA2C | -3.39 (-3.40, -3.39) | -3.37 | 0.0% (0.0%, 0.0%) | 121.8 | 0 | 1,001,472 |
| MaskedA3C | 43.12 (32.02, 55.43) | 14.14 | 4.0% (1.0%, 8.0%) | 232.6 | 0 | 23,000,044 |

## Paired comparisons

### MaskablePPO − MaskedA2C

- Mean reward difference: 145.39 (95% paired bootstrap CI 131.23 to 158.45)
- Survival-rate difference: 70.0% (95% paired bootstrap CI 61.0% to 79.0%)
- Per-seed reward outcomes: MaskablePPO wins 100, MaskedA2C wins 0, ties 0

### MaskablePPO − MaskedA3C

- Mean reward difference: 98.88 (95% paired bootstrap CI 78.39 to 118.38)
- Survival-rate difference: 66.0% (95% paired bootstrap CI 56.0% to 76.0%)
- Per-seed reward outcomes: MaskablePPO wins 81, MaskedA3C wins 19, ties 0

### MaskedA2C − MaskedA3C

- Mean reward difference: -46.52 (95% paired bootstrap CI -58.87 to -35.32)
- Survival-rate difference: -4.0% (95% paired bootstrap CI -8.0% to -1.0%)
- Per-seed reward outcomes: MaskedA2C wins 0, MaskedA3C wins 100, ties 0

The confidence intervals describe evaluation variability; they do not replace evaluations across independently trained model seeds. Survival means the agent still has lives remaining when the episode ends.
