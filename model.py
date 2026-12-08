import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def _compute_dtype():
    """bfloat16 needs compute capability >= 8.0 (A100/L4/RTX30+). Older GPUs such as the Colab T4 use float16."""
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
        return torch.bfloat16
    return torch.float16


class GPUOutOfMemory(RuntimeError):
    """The prompt did not fit in GPU memory; the cache has been cleared so the next call can proceed."""


class LLM:
    def __init__(self, model_name: str, load_4bit: bool = False):
        self.name = model_name
        dtype = _compute_dtype()
        self.tok = AutoTokenizer.from_pretrained(model_name)
        kwargs = {"device_map": "auto"}
        if load_4bit:
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype
            )
        else:
            kwargs["torch_dtype"] = dtype
        self.model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs).eval()

    def _encode(self, user_prompt: str):
        msgs = [{"role": "user", "content": user_prompt}]
        return self.tok.apply_chat_template(
            msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True
        )

    def n_tokens(self, user_prompt: str) -> int:
        return int(self._encode(user_prompt)["input_ids"].shape[1])

    @torch.no_grad()
    def chat(self, user_prompt: str, temperature: float = 0.0, max_new_tokens: int = 512, seed: int = 0) -> str:
        enc = self._encode(user_prompt).to(self.model.device)
        gen = dict(max_new_tokens=max_new_tokens, repetition_penalty=1.0, pad_token_id=self.tok.eos_token_id)
        if temperature > 0:
            torch.manual_seed(seed)
            gen.update(do_sample=True, temperature=temperature, top_p=1.0, top_k=0)
        else:  # greedy
            gen.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        try:
            out = self.model.generate(**enc, **gen)
        except torch.OutOfMemoryError as e:
            del enc
            torch.cuda.empty_cache()
            raise GPUOutOfMemory(str(e)[:200]) from e
        return self.tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
