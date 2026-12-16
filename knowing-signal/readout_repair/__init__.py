"""LoRA readout repair: is the decision's under-use of the knowing signal a matter of how '?' is read?

The knowing signal sits at '?', the last token of the question, and the model's decision to answer directly or to
search under-uses it. Here the model is frozen and only small low-rank additions to attention weights are trained, in
the blocks where the decision reads '?', while every state up to and including '?' is kept exactly as the unchanged
model has it. If that alone brings the decision to the level of the probe at '?', the signal was usable all along and
only its reading was at fault.

    base               the unchanged model
    vq    main         the value of '?' only: what the later positions carry over from '?' (the read direction)
    vo    appendix     value + output weights at any position: the upper bound of a repair of the readout
    kq    appendix     the key of '?' only: how much '?' is looked at
    reference          the K probe at '?' on the same questions

Steps: run (GPU: self-test, training and evaluation of the variants) -> analyze (CPU)."""
