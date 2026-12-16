"""Probe: is whether the model will answer a question right readable at the last token of the question ('?'), before
any answer token, and beyond popularity?

    states.py   states (GPU): the '?' state of the plain prompt at every layer, every question -> <run_dir>/hidden.h5
    fit.py      fit, analyze (CPU): ridge probes for "answered right" and popularity at every layer, cross-fitted
                by title (subject); the layer chosen on one half; the numbers reported; a shuffled-label control
    mlp.py      mlp (GPU, appendix): a one-hidden-layer MLP against the linear probe at the main layer
See README.md."""
