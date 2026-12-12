"""Runs inside the isolated RKLLM image. Never import the SDK on the host."""

import json
import math
from pathlib import Path


def write(path, data):
    Path(path).write_text(json.dumps(data, allow_nan=False), encoding="utf-8")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def check(status, operation):
    if status != 0:
        raise RuntimeError(f"{operation} returned {status}")


def score(logits, ids, start):
    import torch.nn.functional as nn

    if (logits is None or logits.ndim != 3 or logits.shape[:2] != ids.shape
            or not 0 < start < ids.shape[1]):
        raise ValueError("Expected one untruncated sequence with prompt and answer")
    # Token at position i is predicted by the logits at i - 1.
    values = logits[0, start - 1:-1].float()
    truth = ids[0, start:].to(values.device)
    total = float(nn.cross_entropy(values, truth, reduction="sum").item())
    if not math.isfinite(total):
        raise ValueError("Invalid cross entropy")
    return {"nll": total, "top": values.argmax(-1).cpu().tolist()}


def reference(job):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("/hf", local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        "/hf", local_files_only=True, trust_remote_code=False, use_safetensors=True,
        dtype=torch.float32, attn_implementation="eager",
    ).eval()
    scored = []
    for sample in read("/job/holdout.json"):
        prompt, answer = (tokenizer.encode(sample[k], add_special_tokens=False) for k in ("input", "target"))
        if not prompt or not answer or len(prompt) + len(answer) > job["max_context"]:
            raise ValueError("Empty or overlong token sequence in holdout")
        ids = torch.tensor([prompt + answer], dtype=torch.long)
        logits = model(input_ids=ids, use_cache=False).logits
        scored.append({"ids": ids[0].tolist(), "start": len(prompt),
                       **score(logits, ids, len(prompt))})
    for sample in read("/job/calibration.json"):
        if len(tokenizer.encode(sample["input"] + sample["target"])) > job["max_context"]:
            raise ValueError("Overlong calibration sequence")
    write("/out/reference.json", scored)


def build(job):
    import torch
    from rkllm.api import RKLLM

    sdk = RKLLM()
    if job["format"] == "gguf":
        check(sdk.load_gguf(model="/source.gguf"), "load_gguf")
    else:
        check(sdk.load_huggingface(model="/hf", device="cpu", dtype="float32", model_lora=None,
                                   custom_config=None, load_weight=True), "load_huggingface")
    check(sdk.build(
        do_quantization=True, optimization_level=1, quantized_dtype=job["quantized_dtype"].upper(),
        quantized_algorithm="normal", target_platform=job["target"].upper(),
        num_npu_core=job["num_npu_core"], dataset="/job/calibration.json",
        hybrid_rate=job["hybrid_rate"], max_context=job["max_context"],
    ), "build")
    # Only the calibration file is handed to the quantizer. Evaluate the same
    # teacher-forced token IDs used for the independent floating reference.
    scored = []
    for sample in read("/job/reference.json"):
        ids = torch.tensor([sample["ids"]], dtype=torch.long)
        result = score(sdk.get_logits({"input_ids": ids}), ids, sample["start"])
        matches = sum(a == b for a, b in zip(result["top"], sample["top"], strict=True))
        scored.append({"tokens": len(sample["top"]), "matches": matches,
                       "float_nll": sample["nll"], "quantized_nll": result["nll"]})
    check(sdk.export_rkllm("/out/model.rkllm"), "export_rkllm")
    write("/out/scores.json", scored)


def main():
    import torch

    torch.set_num_threads(4)
    torch.manual_seed(42)
    job = read("/job/job.json")
    if job["stage"] == "reference":
        with torch.inference_mode():
            reference(job)
    else:
        build(job)


if __name__ == "__main__":
    main()
