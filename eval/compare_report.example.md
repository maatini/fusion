# Fusion A/B Comparison Report (Example)

- **Modes:** `fusion`, `single_oracle`
- **Baseline for ROI:** `single_oracle`
- **Prompts:** 2

## Summary

- **Ensemble lohnt sich bei 50% der komplex-Prompts (ROI > 0.5, Ø ROI 20.00).**
- Komplex prompts with rubric: 2
- Worth-it rate (ROI > 0.5): 50.0%
- Average ROI: 20.000

## Per-prompt comparison

| # | Description | Fusion $ | single_oracle $ | Δ Cost | Fusion score | single_oracle score | ROI |
|---|-------------|----------|-----------------|--------|--------------|---------------------|-----|
| 1 | Complex architecture design | $0.018000 | $0.004500 | $+0.013500 | 1.00 | 0.50 | 37.04 |
| 2 | Distributed rate limiter | $0.015000 | $0.003800 | $+0.011200 | 0.67 | 0.67 | 0.00 |

> Example only. Regenerate with `devbox run eval-compare --limit 15 --modes fusion,single_oracle`.