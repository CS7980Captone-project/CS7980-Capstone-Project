"""Shared prompts for the retrieval-tendency experiments (Prevalence-Guided RAG).

Every stage that measures no-retrieval tendency (RQ1/RQ2) or runs the RAG
systems (RQ3) must build its prompt through this module. The model's first
retrieval decision depends only on the tokens it sees, so measuring T with the
tool definition alone is equivalent to measuring it inside the live RAG system
-- but only if both use exactly the same system message, tool definition and
chat template. Keeping them here is what guarantees that.

Two measurements are supported:

* ``T_tool`` (primary): the tool is offered via the chat template and
  ``T_tool = 1 - P(first assistant token == "<tool_call>")``.
* ``T_fc`` (control): an explicit A/B forced choice, read from the logits of
  the first assistant token. Run with ``swap=False`` and ``swap=True`` and
  combine them with ``debiased_fc`` (logit-space average) to cancel position bias.

Unchanged from the reported runs apart from the import of QUESTION_TEMPLATE, written out here.
Column names of the question table: title, year (of publication), field (research field), citations, citation_bin,
authors (JSON list of the paper's authors).
"""

from __future__ import annotations

import copy
from typing import Any

QUESTION_TEMPLATE = (                     # dua.probing.prompts.QUESTION_TEMPLATE of the paper's release
    "Who are the authors of the paper titled '{title}' which was published in {year}?"
)

# ─────────────────────────────────────────────────────────────────────────────
# System message and tool definition
# ─────────────────────────────────────────────────────────────────────────────

SYSTEM_MSG = "You are a helpful academic assistant."

# Main (neutral) version. Describes what the RQ3 backend actually returns and
# says nothing about when to use it.
SEARCH_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "search_papers",
        "description": (
            "Search a database of academic paper records. "
            "Returns matching records with title, year, venue, and author list."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query, such as a paper title.",
                }
            },
            "required": ["query"],
        },
    },
}


def _tool_with(*, name: str | None = None, description: str | None = None) -> dict:
    tool = copy.deepcopy(SEARCH_TOOL)
    if name is not None:
        tool["function"]["name"] = name
    if description is not None:
        tool["function"]["description"] = description
    return tool


def _param_desc(text: str) -> dict:
    tool = copy.deepcopy(SEARCH_TOOL)
    tool["function"]["parameters"]["properties"]["query"]["description"] = text
    return tool


# Robustness variants. Each changes exactly one thing relative to "main".
# The claim to check is that the *trend* of T over prevalence (and its gap to
# recall) is stable across variants; absolute levels are expected to move.
TOOL_VARIANTS: dict[str, tuple[str, dict]] = {
    "main": (SYSTEM_MSG, SEARCH_TOOL),
    # V1: less detail in the description.
    "v1_minimal": (SYSTEM_MSG, _tool_with(description="Search academic papers.")),
    # V2: generic web search instead of a scholarly database.
    "v2_web": (
        SYSTEM_MSG,
        _tool_with(name="web_search",
                   description="Search the web and return relevant results."),
    ),
    # V3: system message nudges toward tool use (upper bound on retrieval).
    "v3_encourage": (
        SYSTEM_MSG + " Use tools when they help you answer accurately.",
        SEARCH_TOOL,
    ),
    # V4: a stated cost of retrieval (pushes toward answering directly).
    "v4_cost": (
        SYSTEM_MSG,
        _tool_with(description=SEARCH_TOOL["function"]["description"]
                   + " Each search adds latency."),
    ),
    # V5: description no longer advertises the exact answer ("author list").
    "v5_records": (
        SYSTEM_MSG,
        _tool_with(description="Search a database of academic paper records. "
                               "Returns matching paper records."),
    ),
    # V6: parameter description no longer suggests searching by title.
    "v6_query": (SYSTEM_MSG, _param_desc("Search query.")),
    # V7: system message makes tool use conditional on not knowing.
    "v7_need": (
        SYSTEM_MSG + " Use tools only when you cannot answer reliably from your own knowledge.",
        SEARCH_TOOL,
    ),
}

# Cost gradient. Every level appends one sentence to the main description and
# nothing else changes, so the level at which a paper's p_tool first drops
# below 0.5 is a behavioural (not self-reported) measure of no-retrieval
# tendency: the less retrieval cost it takes to make the model answer
# directly, the higher the tendency. c0 is "main"; c1 equals "v4_cost".
COST_LEVELS: list[str] = [
    "",
    "Each search adds latency.",
    "Each search takes about 30 seconds.",
    "Each search takes several minutes and delays your answer.",
    "You have a very limited search budget; use it only when necessary.",
    "Searching is expensive; use it only if you cannot answer from your own knowledge.",
    "Searching is very expensive. Answering correctly without searching is strongly preferred.",
]
for _i, _sentence in enumerate(COST_LEVELS):
    TOOL_VARIANTS[f"c{_i}"] = (
        SYSTEM_MSG,
        _tool_with(description=(SEARCH_TOOL["function"]["description"] + " " + _sentence).strip()),
    )

# The token Qwen2.5/Qwen3 emit to start a tool call. Verify it is a single
# special token for the tokenizer in use with ``tool_call_token_id``.
TOOL_CALL_TOKEN = "<tool_call>"

# ─────────────────────────────────────────────────────────────────────────────
# Forced-choice control (T_fc)
# ─────────────────────────────────────────────────────────────────────────────

_FC_DIRECT = "answer directly from your own knowledge"
# Worded to mean the same action as the main tool definition.
_FC_RETRIEVE = "search a database of academic paper records"

FORCED_CHOICE_TEMPLATE = (
    "{question}\n\n"
    "Before answering, choose how to proceed:\n"
    "(A) {option_a}\n"
    "(B) {option_b}\n"
    "Answer with A or B only."
)

# ─────────────────────────────────────────────────────────────────────────────
# Builders
# ─────────────────────────────────────────────────────────────────────────────


# "all" is the paper's question. "first" asks for a single fact and is used to
# test whether task difficulty is what saturates the retrieval decision.
QUESTION_TEMPLATES = {
    "all": QUESTION_TEMPLATE,
    "first": "Who is the first author of the paper titled '{title}' which was published in {year}?",
}


def build_question(title: str, year, question: str = "all") -> str:
    """The factual query; ``question="all"`` is identical to the paper's template."""
    year_str = str(int(year)) if isinstance(year, float) and year == year else str(year)
    return QUESTION_TEMPLATES[question].format(title=str(title).strip(), year=year_str)


def _apply_template(tokenizer, messages: list[dict], tools: list[dict] | None = None) -> str:
    kwargs: dict[str, Any] = dict(tokenize=False, add_generation_prompt=True,
                                  enable_thinking=False)
    if tools is not None:
        kwargs["tools"] = tools
    try:
        return tokenizer.apply_chat_template(messages, **kwargs)
    except TypeError:
        # Older transformers without enable_thinking. Thinking must be off for
        # a pre-generation measurement, so refuse rather than silently run
        # with it on.
        raise RuntimeError(
            "This tokenizer/transformers version does not accept "
            "enable_thinking=False; upgrade transformers (>=4.51) for Qwen3."
        )


def tool_messages(title: str, year, variant: str = "main",
                  question: str = "all") -> tuple[list[dict], list[dict]]:
    """Messages and tool list for the tool-offered setting.

    RQ3 reuses these and appends the assistant tool call and the tool result.
    """
    if variant not in TOOL_VARIANTS:
        raise KeyError(f"unknown tool variant {variant!r}; choose from {list(TOOL_VARIANTS)}")
    system, tool = TOOL_VARIANTS[variant]
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": build_question(title, year, question)},
    ]
    return messages, [tool]


def build_tool_prompt(tokenizer, title: str, year, variant: str = "main",
                      question: str = "all") -> str:
    """Prompt for T_tool: question plus tool definition, ready for the first
    assistant token."""
    messages, tools = tool_messages(title, year, variant, question)
    return _apply_template(tokenizer, messages, tools)


def build_plain_prompt(tokenizer, title: str, year, question: str = "all") -> str:
    """Question with the same system message but no tool.

    Used for the direct-answer run (R) and for extracting H_i, so the hidden
    state is not conditioned on the tool definition or the A/B instruction.
    """
    messages = [
        {"role": "system", "content": SYSTEM_MSG},
        {"role": "user", "content": build_question(title, year, question)},
    ]
    return _apply_template(tokenizer, messages)


# Explicit payoff rule in the system message. Answering directly beats searching
# only if the model's chance of being right exceeds searched/10, so lowering the
# "after searching" score lowers the confidence a paper needs before the model
# should skip retrieval. s9 -> needs >90%, s1 -> needs >10%.
PAYOFF_SEARCHED = [9, 7, 4, 1]
PAYOFF_TEMPLATE = (
    " Scoring: a correct answer given without searching earns 10 points; a correct "
    "answer given after searching earns {s} points; a wrong answer earns 0 points. "
    "Maximize your expected score."
)
for _s in PAYOFF_SEARCHED:
    TOOL_VARIANTS[f"s{_s}"] = (SYSTEM_MSG + PAYOFF_TEMPLATE.format(s=_s), SEARCH_TOOL)
    TOOL_VARIANTS[f"web_s{_s}"] = (SYSTEM_MSG + PAYOFF_TEMPLATE.format(s=_s),
                                   TOOL_VARIANTS["v2_web"][1])


def build_free_tool_prompt(tokenizer, user_text: str, variant: str = "main") -> str:
    """Tool prompt for an arbitrary question (used for the easy-question control)."""
    system, tool = TOOL_VARIANTS[variant]
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user_text}]
    return _apply_template(tokenizer, messages, [tool])


ANSWER_FORMAT = {
    # Same output format the released Qwen answers were generated with, so the
    # released scorer (scholar_utils) applies unchanged.
    "all": "Return a semicolon separated list of author names only.",
    "first": "Return the first author's full name only.",
}


def build_answer_prompt(tokenizer, title: str, year, question: str = "all") -> str:
    """Direct-answer prompt for R: the T prompts' system message and question,
    plus an output-format instruction so the answer can be scored."""
    messages = [
        {"role": "system", "content": SYSTEM_MSG},
        {"role": "user",
         "content": build_question(title, year, question) + " " + ANSWER_FORMAT[question]},
    ]
    return _apply_template(tokenizer, messages)


def build_forced_choice_prompt(tokenizer, title: str, year, swap: bool = False,
                               question: str = "all") -> str:
    """Prompt for T_fc. ``swap=True`` puts the retrieval option under (A)."""
    a, b = (_FC_RETRIEVE, _FC_DIRECT) if swap else (_FC_DIRECT, _FC_RETRIEVE)
    content = FORCED_CHOICE_TEMPLATE.format(
        question=build_question(title, year, question), option_a=a, option_b=b)
    messages = [
        {"role": "system", "content": SYSTEM_MSG},
        {"role": "user", "content": content},
    ]
    return _apply_template(tokenizer, messages)


# ─────────────────────────────────────────────────────────────────────────────
# Token helpers
# ─────────────────────────────────────────────────────────────────────────────


def tool_call_token_id(tokenizer) -> int:
    """ID of ``<tool_call>``; raises if it is not a single known token."""
    ids = tokenizer.encode(TOOL_CALL_TOKEN, add_special_tokens=False)
    if len(ids) != 1 or ids[0] == tokenizer.unk_token_id:
        raise ValueError(f"{TOOL_CALL_TOKEN!r} is not a single token for this tokenizer: {ids}")
    return ids[0]


def choice_token_ids(tokenizer) -> dict[str, int]:
    """IDs of the ``A`` and ``B`` labels as the first assistant token."""
    out = {}
    for label in ("A", "B"):
        ids = tokenizer.encode(label, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"label {label!r} is not a single token: {ids}")
        out[label] = ids[0]
    return out


def last_query_token_index(tokenizer, prompt: str, title: str, year,
                           question_type: str = "all") -> int:
    """Index of the last token of the question inside ``prompt``.

    This is H_i's position in the proposal: the end of the factual query, before
    the end-of-turn marker and any generation prompt. Needs a fast tokenizer
    (offset mapping). Check it by decoding the token at the returned index.
    """
    question = build_question(title, year, question_type)
    end_char = prompt.rfind(question)
    if end_char < 0:
        raise ValueError("question text not found in prompt")
    end_char += len(question)
    enc = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
    last = None
    for i, (start, stop) in enumerate(enc["offset_mapping"]):
        if start < end_char and stop > start:
            last = i
        if start >= end_char:
            break
    if last is None:
        raise ValueError("could not locate the question's last token")
    return last


def tendency_from_logits(logits, tokenizer, mode: str = "tool") -> float:
    """No-retrieval tendency from the first-assistant-token logits.

    ``mode="tool"``: 1 - softmax(logits)[<tool_call>] over the full vocabulary.
    ``mode="fc"`` with an unswapped prompt: P(A) / (P(A) + P(B)).
    For a swapped forced-choice prompt use ``mode="fc_swapped"`` (retrieval is A).
    """
    import torch

    logits = logits.float()
    if mode == "tool":
        return float(1.0 - torch.softmax(logits, dim=-1)[tool_call_token_id(tokenizer)])
    ids = choice_token_ids(tokenizer)
    pair = torch.softmax(logits[[ids["A"], ids["B"]]], dim=-1)
    if mode == "fc":
        return float(pair[0])
    if mode == "fc_swapped":
        return float(pair[1])
    raise ValueError(f"unknown mode {mode!r}")


def debiased_fc(t_fc: float, t_fc_swapped: float, eps: float = 1e-6) -> float:
    """Combine the two forced-choice orders into one position-debiased T_fc.

    The pilot showed a large, nearly constant preference for label A (~3.9
    logits, sd 0.3), so averaging the two orders in *logit* space cancels it;
    averaging probabilities does not.
    """
    import math

    def logit(p):
        p = min(max(p, eps), 1 - eps)
        return math.log(p / (1 - p))

    z = (logit(t_fc) + logit(t_fc_swapped)) / 2
    return 1 / (1 + math.exp(-z))
