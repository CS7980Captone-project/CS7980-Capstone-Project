"""Prompts as token ids, built per model the way that model's base run built them, so that every experiment sees the
same tokens up to the question's last token ('?') as the states in hidden.h5.

    qwen, llama   the chat template (common.prompts, the reported runs' retrieval_prompts.py). For llama the template
                  gets a fixed date and the tool list in the system block (common.models.load_tokenizer).
    mistral       Mistral's V7-Tekken format written out as ids, as mistral_run.py did:
                    <s>[SYSTEM_PROMPT]system[/SYSTEM_PROMPT]([AVAILABLE_TOOLS]json[/AVAILABLE_TOOLS])[INST]user[/INST]
                  The question's last token is then known exactly. Ids at or above 131072 (unusable after the
                  conversion of Mistral's tokenizer) are replaced by the encoding of their characters.

Every method returns (ids, index of the question's last token)."""

from __future__ import annotations

import json

from . import prompts as rp

VOCAB_LIMIT = 131072
LETTERS = ["A", "B", "C", "D"]
MC_INSTRUCTION = "\n\nAnswer with A, B, C or D only."


class Builder:
    def __init__(self, tok, model_key):
        self.tok, self.key = tok, model_key
        if model_key == "mistral":
            v = tok.get_vocab()
            self.ctl = {k: v[k] for k in ["[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[INST]", "[/INST]",
                                           "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]", "[TOOL_CALLS]"]}
            self.bos = tok.bos_token_id

    # ---- encoding
    def enc(self, text):
        if self.key != "mistral":
            return self.tok(text, add_special_tokens=False)["input_ids"]
        ids = self.tok.encode(text, add_special_tokens=False)
        if all(i < VOCAB_LIMIT for i in ids):
            return ids
        out = []
        for i in ids:
            if i < VOCAB_LIMIT:
                out.append(i)
            else:
                for ch in self.tok.decode([i]):
                    out += [c for c in self.tok.encode(ch, add_special_tokens=False) if c < VOCAB_LIMIT]
        return out

    def _tekken(self, user_before_q, question, user_after_q="", system=rp.SYSTEM_MSG, tools=None):
        c = self.ctl
        ids = [self.bos, c["[SYSTEM_PROMPT]"]] + self.enc(system) + [c["[/SYSTEM_PROMPT]"]]
        if tools is not None:
            ids += [c["[AVAILABLE_TOOLS]"]] + self.enc(json.dumps(tools, ensure_ascii=False)) + [c["[/AVAILABLE_TOOLS]"]]
        ids += [c["[INST]"]] + self.enc(user_before_q)
        ids += self.enc(question)
        q_idx = len(ids) - 1
        ids += self.enc(user_after_q) + [c["[/INST]"]]
        return ids, q_idx

    def _template(self, prompt, title, year):
        return self.enc(prompt), rp.last_query_token_index(self.tok, prompt, title, year)

    # ---- the prompts
    def plain(self, title, year):
        if self.key == "mistral":
            return self._tekken("", rp.build_question(title, year))
        return self._template(rp.build_plain_prompt(self.tok, title, year), title, year)

    def forced_choice(self, title, year, swap=False):
        if self.key == "mistral":
            a, b = (rp._FC_RETRIEVE, rp._FC_DIRECT) if swap else (rp._FC_DIRECT, rp._FC_RETRIEVE)
            q = rp.build_question(title, year)
            full = rp.FORCED_CHOICE_TEMPLATE.format(question=q, option_a=a, option_b=b)
            assert full.startswith(q)
            return self._tekken("", q, full[len(q):])
        return self._template(rp.build_forced_choice_prompt(self.tok, title, year, swap), title, year)

    def answer(self, title, year):
        if self.key == "mistral":
            return self._tekken("", rp.build_question(title, year), " " + rp.ANSWER_FORMAT["all"])
        return self._template(rp.build_answer_prompt(self.tok, title, year, "all"), title, year)

    def tool(self, title, year, variant="main"):
        if self.key == "mistral":
            system, tool = rp.TOOL_VARIANTS[variant]
            return self._tekken("", rp.build_question(title, year), system=system, tools=[tool])
        return self._template(rp.build_tool_prompt(self.tok, title, year, variant, "all"), title, year)

    def multiple_choice(self, title, year, options):
        """The Hart test's prompt: the question, four options (A)..(D), the instruction."""
        q = rp.build_question(title, year)
        rest = "\n\n" + "\n".join(f"({L}) {o}" for L, o in zip(LETTERS, options)) + MC_INSTRUCTION
        if self.key == "mistral":
            return self._tekken("", q, rest)
        p = rp._apply_template(self.tok, [{"role": "system", "content": rp.SYSTEM_MSG}, {"role": "user", "content": q + rest}])
        return self._template(p, title, year)

    # ---- single-token labels
    def label_ids(self, labels=("A", "B")):
        out = {}
        for label in labels:
            ids = self.enc(label)
            if len(ids) != 1:
                raise ValueError(f"label {label!r} is not a single token: {ids}")
            out[label] = ids[0]
        return out
