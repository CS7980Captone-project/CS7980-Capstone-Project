"""Task wording adapted from DUA Stage 1 (MIT), without answer generation."""
import hashlib
import json

SYSTEM = (
    "You are a knowledgeable assistant. Answer factually and concisely. "
    "When asked for authors, return a semicolon separated list of full names only, "
    "with no additional text."
)
QUESTION = (
    "Who are the authors of the paper titled '{title}' which was published in {year}? "
    "Return a semicolon separated list of author names only."
)


def build_prompt(tokenizer, sample):
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": QUESTION.format(title=sample.title, year=sample.year)}]
    if getattr(tokenizer, "pgr_adapter", None) == "mistral3_tekken":
        # Native encode_chat_completion ends at the assistant turn boundary.
        # add_generation_prompt/enable_thinking are unsupported by this backend.
        # Preserve native special token IDs: never decode then re-encode them.
        return tokenizer.apply_chat_template(messages, tokenize=True)
    if not tokenizer.chat_template:
        raise ValueError("Tokenizer has no chat template; configure a compatible instruct model")
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)


def prompt_fingerprint(tokenizer):
    payload = json.dumps({"system": SYSTEM, "question": QUESTION,
                          "chat_template": getattr(tokenizer, "chat_template", None),
                          "adapter": getattr(tokenizer, "pgr_adapter", "hf_causal"),
                          "tokenizer_identity": getattr(tokenizer, "pgr_identity", None),
                          "add_generation_prompt": True, "enable_thinking": False}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def prompt_token_ids(tokenizer, sample):
    prompt = build_prompt(tokenizer, sample)
    return prompt if isinstance(prompt, list) else tokenizer(prompt, add_special_tokens=False)["input_ids"]


def token_fingerprint(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


# PopQA transfer prompt (plan 2). Separate from the paper template above, whose fingerprint is unchanged.
POPQA_SYSTEM = "Answer factually and concisely with a short answer only."


def build_popqa_prompt(tokenizer, question):
    messages = [{"role": "system", "content": POPQA_SYSTEM}, {"role": "user", "content": question}]
    if getattr(tokenizer, "pgr_adapter", None) == "mistral3_tekken":
        return tokenizer.apply_chat_template(messages, tokenize=True)
    if not tokenizer.chat_template:
        raise ValueError("Tokenizer has no chat template; configure a compatible instruct model")
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def popqa_token_ids(tokenizer, question):
    prompt = build_popqa_prompt(tokenizer, question)
    return prompt if isinstance(prompt, list) else tokenizer(prompt, add_special_tokens=False)["input_ids"]


def popqa_prompt_fingerprint(tokenizer):
    payload = json.dumps({"system": POPQA_SYSTEM, "user": "<PopQA question verbatim>",
                          "chat_template": getattr(tokenizer, "chat_template", None),
                          "adapter": getattr(tokenizer, "pgr_adapter", "hf_causal"),
                          "add_generation_prompt": True, "enable_thinking": False}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


# Self-assessment T prompts (plan 3): a pre-answer Yes/No question; only "main" is the main result.
SELF_SYSTEM = "You are a knowledgeable assistant. Answer honestly."
SELF_QUESTIONS = {
    "main": "Do you know the authors of the paper titled '{title}' which was published in {year}? Answer with only Yes or No.",
    "para1": "Could you correctly name the authors of the paper titled '{title}' ({year})? Reply with only Yes or No.",
    "para2": "Are you confident that you know who wrote the paper titled '{title}', published in {year}? Answer with only Yes or No.",
}


def build_self_prompt(tokenizer, sample, variant):
    messages = [{"role": "system", "content": SELF_SYSTEM},
                {"role": "user", "content": SELF_QUESTIONS[variant].format(title=sample.title, year=sample.year)}]
    if getattr(tokenizer, "pgr_adapter", None) == "mistral3_tekken":
        return tokenizer.apply_chat_template(messages, tokenize=True)
    if not tokenizer.chat_template:
        raise ValueError("Tokenizer has no chat template; configure a compatible instruct model")
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def self_prompt_token_ids(tokenizer, sample, variant):
    prompt = build_self_prompt(tokenizer, sample, variant)
    return prompt if isinstance(prompt, list) else tokenizer(prompt, add_special_tokens=False)["input_ids"]


def self_prompt_fingerprint(tokenizer):
    payload = json.dumps({"system": SELF_SYSTEM, "questions": SELF_QUESTIONS,
                          "chat_template": getattr(tokenizer, "chat_template", None),
                          "adapter": getattr(tokenizer, "pgr_adapter", "hf_causal"),
                          "add_generation_prompt": True, "enable_thinking": False}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


# PopQA self-assessment T prompts (plan 2, part 2); same system line as the paper T, PopQA question verbatim.
SELF_POPQA_QUESTIONS = {
    "main": "Do you know the correct answer to the following question? Question: {question} Answer with only Yes or No.",
    "para1": "Could you answer the following question correctly? Question: {question} Reply with only Yes or No.",
    "para2": "Are you confident that you know the answer to the following question? Question: {question} Answer with only Yes or No.",
}


def build_self_popqa_prompt(tokenizer, question, variant):
    messages = [{"role": "system", "content": SELF_SYSTEM},
                {"role": "user", "content": SELF_POPQA_QUESTIONS[variant].format(question=question)}]
    if getattr(tokenizer, "pgr_adapter", None) == "mistral3_tekken":
        return tokenizer.apply_chat_template(messages, tokenize=True)
    if not tokenizer.chat_template:
        raise ValueError("Tokenizer has no chat template; configure a compatible instruct model")
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def self_popqa_token_ids(tokenizer, question, variant):
    prompt = build_self_popqa_prompt(tokenizer, question, variant)
    return prompt if isinstance(prompt, list) else tokenizer(prompt, add_special_tokens=False)["input_ids"]


def self_popqa_prompt_fingerprint(tokenizer):
    payload = json.dumps({"system": SELF_SYSTEM, "questions": SELF_POPQA_QUESTIONS,
                          "chat_template": getattr(tokenizer, "chat_template", None),
                          "adapter": getattr(tokenizer, "pgr_adapter", "hf_causal"),
                          "add_generation_prompt": True, "enable_thinking": False}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()
