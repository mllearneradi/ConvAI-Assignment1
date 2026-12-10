"""Optional local LLM wrapper. Every failure degrades to None so the rule-based flow keeps working."""
import json
import logging
import re

import config

log = logging.getLogger(__name__)

tokenizer = None
model = None
_load_attempted = False


def load_local_model():
    global tokenizer, model, _load_attempted
    if _load_attempted or not config.USE_LOCAL_LLM:
        return
    _load_attempted = True
    try:  # heavy imports are lazy so the app starts even if torch/transformers are missing
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME, local_files_only=config.LOCAL_FILES_ONLY)
        model = AutoModelForCausalLM.from_pretrained(
            config.MODEL_NAME, torch_dtype=torch.float32, local_files_only=config.LOCAL_FILES_ONLY)
        model.eval()
    except Exception as exc:  # noqa: BLE001 - any load problem just disables the LLM
        log.warning("Local LLM unavailable (%s); using rule-based understanding only.", exc)
        tokenizer = model = None


def generate_response(system_prompt, user_prompt, max_new_tokens=128):
    """Return the model's reply, or None if the LLM is disabled/unavailable/failed."""
    load_local_model()
    if model is None:
        return None
    try:
        import torch
        messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt")
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                    pad_token_id=tokenizer.eos_token_id)
        new_tokens = output[:, inputs["input_ids"].shape[1]:]
        return tokenizer.decode(new_tokens[0], skip_special_tokens=True).strip()
    except Exception as exc:  # noqa: BLE001
        log.warning("LLM generation failed: %s", exc)
        return None


def extract_json(text):
    """Pull the first JSON object out of an LLM reply; None if absent/invalid."""
    if not text:
        return None
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        return None
    try:
        parsed = json.loads(match.group())
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None
