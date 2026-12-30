"""Run schema-constrained Qwen generation through the selected library on C500."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path


CASES = {
    "route_enum": ("Return a JSON object with route equal to prefill or decode.", {
        "type": "object", "properties": {"route": {"enum": ["prefill", "decode"]}},
        "required": ["route"], "additionalProperties": False,
    }),
    "nested_object": ("Return a JSON object with a nested worker assignment.", {
        "type": "object", "properties": {"worker": {
            "type": "object", "properties": {"enabled": {"type": "boolean"}}, "required": ["enabled"],
            "additionalProperties": False,
        }}, "required": ["worker"], "additionalProperties": False,
    }),
    "count_schema": ("Return a JSON object with a count equal to 1 or 2.", {
        "type": "object", "properties": {"count": {"enum": [1, 2]}},
        "required": ["count"], "additionalProperties": False,
    }),
}
VERSIONS = {"outlines": "1.2.8", "lm-format-enforcer": "0.11.3", "xgrammar": "0.1.27",
            "llguidance": "1.1.0", "guidance": "0.2.5"}


def generate_outlines(model, tokenizer, prompt, schema):
    import outlines
    from outlines.types import JsonSchema

    wrapped = outlines.from_transformers(model, tokenizer)
    generator = outlines.Generator(wrapped, JsonSchema(schema), backend="outlines_core")
    return generator(prompt, max_new_tokens=64, do_sample=False)


def generate_lmfe(model, tokenizer, prompt, schema):
    from lmformatenforcer import JsonSchemaParser
    from lmformatenforcer.integrations.transformers import build_transformers_prefix_allowed_tokens_fn

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    prefix = build_transformers_prefix_allowed_tokens_fn(tokenizer, JsonSchemaParser(schema))
    tokens = model.generate(**inputs, prefix_allowed_tokens_fn=prefix, max_new_tokens=64, do_sample=False)
    return tokenizer.decode(tokens[0, inputs.input_ids.shape[-1]:], skip_special_tokens=True)


def generate_xgrammar(model, tokenizer, prompt, schema):
    import xgrammar as xgr
    from xgrammar.contrib.hf import LogitsProcessor

    info = xgr.TokenizerInfo.from_huggingface(tokenizer, vocab_size=model.config.vocab_size)
    grammar = xgr.GrammarCompiler(info).compile_json_schema(json.dumps(schema))
    apply_mask = LogitsProcessor(grammar)

    def apply_on_host(input_ids, scores):
        # The public xgrammar wheel selects a CUDA kernel for tensors whose device type is cuda.
        # Keep grammar masking on the host while mcPyTorch runs model inference on C500.
        return apply_mask(input_ids.cpu(), scores.cpu()).to(scores.device)

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    tokens = model.generate(**inputs, logits_processor=[apply_on_host], max_new_tokens=64, do_sample=False)
    return tokenizer.decode(tokens[0, inputs.input_ids.shape[-1]:], skip_special_tokens=True)


def generate_llguidance(model, tokenizer, prompt, schema):
    import llguidance
    from llguidance.hf import from_tokenizer
    import numpy as np
    import torch

    info = from_tokenizer(tokenizer, n_vocab=model.config.vocab_size)
    matcher = llguidance.LLMatcher(info, llguidance.grammar_from("json_schema", json.dumps(schema)))
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    consumed = inputs.input_ids.shape[-1]

    def apply_mask(input_ids, scores):
        nonlocal consumed
        for token in input_ids[0, consumed:].tolist():
            if not matcher.consume_token(token):
                raise ValueError(matcher.get_error())
        consumed = input_ids.shape[-1]
        packed = matcher.compute_bitmask()
        if matcher.is_error():
            raise ValueError(matcher.get_error())
        allowed = np.unpackbits(np.frombuffer(packed, dtype=np.uint8), bitorder="little")[:scores.shape[-1]]
        if allowed.size != scores.shape[-1] or not allowed.any():
            raise ValueError("Invalid LLGuidance mask for the model vocabulary")
        mask = torch.from_numpy(allowed.astype(bool)).to(scores.device)
        return scores.masked_fill(~mask, float("-inf"))

    tokens = model.generate(**inputs, logits_processor=[apply_mask], max_new_tokens=64, do_sample=False)
    return tokenizer.decode(tokens[0, inputs.input_ids.shape[-1]:], skip_special_tokens=True)


def generate_guidance(model, tokenizer, prompt, schema):
    import guidance

    wrapped = guidance.models.Transformers(model, tokenizer, echo=False, enable_monitoring=False)
    result = wrapped + prompt + guidance.json(name="record", schema=schema, temperature=0, max_tokens=64)
    return result["record"]


GENERATORS = {"outlines": generate_outlines, "lm-format-enforcer": generate_lmfe, "xgrammar": generate_xgrammar,
              "llguidance": generate_llguidance, "guidance": generate_guidance}


def main():
    import jsonschema
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", choices=tuple(VERSIONS), required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    runtime = Path("/opt/maca/Version.txt").read_text().strip().split(":")[-1].strip()
    gpu = torch.cuda.get_device_properties(0)
    if runtime != "3.3.0.15" or "MetaX C500" not in gpu.name or torch.__version__ != "2.8.0+metax3.3.0.2":
        raise RuntimeError("The run requires the frozen C500 and MACA environment")
    package_version = version(args.project)
    if package_version != VERSIONS[args.project] or version("transformers") != "4.57.3":
        raise RuntimeError("Dependency versions differ from the migration recipe")
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, local_files_only=True, torch_dtype=torch.float16).to("cuda:0").eval()
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    generator = GENERATORS[args.project]
    checks = {}
    with torch.inference_mode():
        for name, (request, schema) in CASES.items():
            prompt = tokenizer.apply_chat_template([{"role": "user", "content": request}], tokenize=False,
                                                   add_generation_prompt=True, enable_thinking=False)
            response = generator(model, tokenizer, prompt, schema)
            payload = json.loads(response)
            jsonschema.validate(payload, schema)
            checks[name] = {"passed": True, "value": payload}
    allocated = int(torch.cuda.max_memory_allocated(0))
    checks["gpu_execution"] = {"passed": model.device.type == "cuda" and allocated > 0,
                                "model_device": str(model.device), "allocated_bytes": allocated}
    args.out.write_text(json.dumps({"passed": all(row["passed"] for row in checks.values()), "checks": checks,
                                   "device": gpu.name, "visible_vram_bytes": gpu.total_memory,
                                   "maca_version": runtime, "framework": torch.__version__,
                                   "package_version": package_version, "grammar_runtime": {
                                       "xgrammar": "host_logits_mask", "llguidance": "host_grammar_device_mask",
                                       "guidance": "transformers_harness",
                                   }.get(args.project)}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
