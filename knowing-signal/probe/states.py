"""Probe, the GPU step: the state at the last token of the question ('?') of the plain prompt (the question alone, built
as the model's base run built it: common.builder), at every layer, for every paper of merged.csv -> <run_dir>/hidden.h5, dataset H_last_query
[question, layer, dim] float16 and paper_id (the format common.probes reads).

As the base pipeline computed it: the whole plain prompt, one paper per forward pass, hidden_states[l] at the last
question token (l = 0 the embeddings, l = the output of decoder block l - 1; the last index after the final norm).
Resumable: rows already written are kept (dataset `done`). An existing hidden.h5 without `done` (made by the base
pipeline) is left as it is."""

from __future__ import annotations

import os
import time

import numpy as np

from common.builder import Builder
from common.probes import load_table


def states(a):
    import h5py
    import torch
    from common import models as M
    M.setup(a)
    d = load_table(os.path.join(a.run_dir, "merged.csv"))
    path = os.path.join(a.run_dir, "hidden.h5")
    if os.path.exists(path):
        with h5py.File(path, "r") as h5:
            if "done" not in h5:
                print(f"{path} is there (made by the base pipeline): kept as it is")
                return
    tok = M.load_tokenizer(a)
    bld = Builder(tok, a.model)
    model = M.load_model(a).eval()
    dev = model.get_input_embeddings().weight.device
    n, nh, D = len(d), model.config.num_hidden_layers + 1, model.config.hidden_size
    with h5py.File(path, "a") as h5:
        if "H_last_query" not in h5:
            h5.create_dataset("H_last_query", shape=(n, nh, D), dtype="float16", chunks=(1, nh, D))
            h5.create_dataset("paper_id", data=np.array(d.paper_id.astype(str).values, dtype="S40"))
            h5.create_dataset("done", data=np.zeros(n, bool))
        pid = [p.decode() for p in h5["paper_id"][:]]
        if pid != d.paper_id.astype(str).tolist():
            raise RuntimeError(f"{path} lists other questions than merged.csv; delete it and run again")
        H, done = h5["H_last_query"], h5["done"]
        todo = np.flatnonzero(~done[:])
        print(f"{n} questions, {n - len(todo)} done; {nh} hidden states of {D} dimensions", flush=True)
        toks, t0 = {}, time.time()
        with torch.no_grad():
            for k, i in enumerate(todo):
                r = d.iloc[i]
                ids, q = bld.plain(r.title, r.year)
                out = model.model(input_ids=torch.tensor([ids], device=dev), output_hidden_states=True)
                x = torch.stack([h[0, q] for h in out.hidden_states]).float().cpu().numpy()
                if not np.isfinite(x).all():
                    raise RuntimeError(f"non-finite state for question {r.paper_id}")
                H[i] = x.astype("float16")
                done[i] = True
                if k < 200:
                    t = tok.decode([ids[q]])
                    toks[t] = toks.get(t, 0) + 1
                if k % 1000 == 0:
                    print(f"  {k}/{len(todo)}  ({time.time() - t0:.0f}s)", flush=True)
        if toks:
            print(f"last question token of the first questions: {toks}")
    print(f"states finished ({time.time() - t0:.0f}s)")
