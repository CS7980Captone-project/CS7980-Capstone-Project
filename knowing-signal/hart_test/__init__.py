"""Hart test: when the model cannot recall the answer, does the knowing signal predict that it recognizes the right
answer among options (Hart, 1965), and does the model's own decision?

    run.py       items (CPU): four options per question answered wrongly; run (GPU): P(right option)
    analyze.py   analyze (CPU): rank partial correlations with the probe (probe/scores.npz) and Tz
See README.md."""
