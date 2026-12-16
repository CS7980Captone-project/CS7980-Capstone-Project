"""Prompt-only multi-layer P1 extraction; layer mapping adapted from DUA Stage 1.

HF hidden_states[0] is the embedding output; [l + 1] is the block-l state
as exposed by the model. Some architectures normalize the final tuple entry.
This protocol uses that tuple, not unnormalized block hooks.
"""
import torch
import inspect


def resolve_layers(selection, n_blocks):
    layers = list(range(n_blocks)) if selection == "all" else selection
    if not isinstance(layers, list) or len(layers) < 2:
        raise ValueError("Extract at least two transformer layers, or use 'all'")
    if any(type(layer) is not int or layer < 0 or layer >= n_blocks for layer in layers):
        raise ValueError(f"Layer indices must be in [0, {n_blocks - 1}]")
    if len(layers) != len(set(layers)):
        raise ValueError("Layer indices must be unique")
    return sorted(layers)


def last_prompt_indices(attention_mask):
    if attention_mask.ndim != 2 or attention_mask.shape[1] == 0:
        raise ValueError("attention_mask must have nonempty shape [B,T]")
    if not torch.all((attention_mask == 0) | (attention_mask == 1)):
        raise ValueError("attention_mask must contain only zero and one")
    positions = torch.arange(attention_mask.shape[1], device=attention_mask.device)
    indices = positions.expand_as(attention_mask).masked_fill(attention_mask == 0, -1).amax(dim=1)
    if torch.any(indices < 0):
        raise ValueError("All-padding prompts are invalid")
    return indices


def extract_last_prompt_states(model, input_ids, attention_mask, layers):
    if input_ids.shape != attention_mask.shape:
        raise ValueError("input_ids and attention_mask shapes differ")
    if not layers or len(set(layers)) != len(layers) or any(type(l) is not int or l < 0 for l in layers):
        raise ValueError("Invalid transformer layer indices")
    indices = last_prompt_indices(attention_mask)
    model.eval()
    with torch.inference_mode():
        extra = {"logits_to_keep": 1} if "logits_to_keep" in inspect.signature(model.forward).parameters else {}
        output = model(input_ids=input_ids, attention_mask=attention_mask,
                       output_hidden_states=True, use_cache=False, return_dict=True, **extra)
        if output.hidden_states is None or max(layers) + 1 >= len(output.hidden_states):
            raise ValueError("Model did not return requested transformer states")
        selected = []
        for layer in layers:
            hidden = output.hidden_states[layer + 1]
            if hidden.ndim != 3 or hidden.shape[:2] != input_ids.shape:
                raise ValueError("Unexpected hidden-state shape")
            batch_indices = torch.arange(hidden.shape[0], device=hidden.device)
            selected.append(hidden[batch_indices, indices.to(hidden.device)].float().cpu())
        states = torch.stack(selected, dim=1).numpy()
    return states, indices.cpu().numpy()


def tokenize_prompts(tokenizer, prompts, device, max_prompt_tokens):
    if prompts and isinstance(prompts[0], list):
        if any(not row or any(type(t) is not int or t < 0 for t in row) for row in prompts):
            raise ValueError("Invalid native chat token IDs")
        width = max(map(len, prompts))
        if width > max_prompt_tokens:
            raise ValueError("Prompt exceeds max_prompt_tokens; no silent truncation is allowed")
        pad = tokenizer.pad_token_id
        if pad is None or pad < 0:
            pad = tokenizer.eos_token_id
        if pad is None or pad < 0:
            raise ValueError("Tokenizer needs a valid padding or EOS token ID")
        ids = torch.full((len(prompts), width), pad, dtype=torch.long, device=device)
        mask = torch.zeros_like(ids)
        for i, row in enumerate(prompts):
            ids[i, :len(row)] = torch.tensor(row, device=device)
            mask[i, :len(row)] = 1
        return ids, mask
    # The chat template already adds special tokens. Never add them a second time.
    encoded = tokenizer(prompts, add_special_tokens=False, padding=True,
                        truncation=False, return_tensors="pt")
    if encoded["input_ids"].shape[1] > max_prompt_tokens:
        raise ValueError("Prompt exceeds max_prompt_tokens; no silent truncation is allowed")
    return encoded["input_ids"].to(device), encoded["attention_mask"].to(device)
