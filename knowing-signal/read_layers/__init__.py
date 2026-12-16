"""Read layers: does the answer-or-search decision use the knowing signal at the last question token ('?'), in which
layers does it read '?', and has the signal formed there?

    prepare.py   pairs (CPU), states (GPU), fit (CPU): the pairs, the '?' states of the decision prompt, the readings
    swap.py      swap (GPU): one-layer swaps of a reading; the unchanged model's decision on a random sample
    analyze.py   analyze (CPU): use against validity; where '?' is read; signal formation
    base.py      constants per model, file locations, helpers (also used by LoRA readout repair)
See README.md."""
