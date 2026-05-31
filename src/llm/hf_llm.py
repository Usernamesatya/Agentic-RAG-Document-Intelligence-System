"""
llm/hf_llm.py
-------------
HuggingFace LLM Wrapper.

Model: Mistral-7B-Instruct-v0.2 (default) — free, powerful, runs locally.
Kaam:
  - Model load karta hai (4-bit quantization optional for low VRAM)
  - Prompt template apply karta hai (Mistral instruction format)
  - Inference run karta hai with configurable params
  - Confidence estimation karta hai output ke liye
"""

from __future__ import annotations

import time
from typing import Optional

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    pipeline,
    BitsAndBytesConfig,
)

from src.utils.config import get_settings
from src.utils.logger import get_logger

settings = get_settings()
logger = get_logger(__name__)


class HuggingFaceLLM:
    """
    Mistral-7B (ya koi bhi HF causal LM) ka wrapper.
    
    Memory optimization:
      - 4-bit quantization (bitsandbytes) → VRAM ~4GB mein bhi chalega
      - CPU offloading supported
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        use_4bit: bool = True,
        device: Optional[str] = None,
    ):
        self.model_name = model_name or settings.llm_model_name
        self.use_4bit = use_4bit
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._pipe = None
        logger.info("llm_init", model=self.model_name, device=self.device)

    def load(self):
        """Model aur tokenizer load karta hai. Ek baar call karo."""
        logger.info("loading_model", model=self.model_name)
        start = time.time()

        tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            token=settings.huggingface_token or None,
        )

        # 4-bit quantization config — GPU memory bachaata hai
        quant_config = None
        if self.use_4bit and self.device == "cuda":
            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
            )

        model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            quantization_config=quant_config,
            device_map="auto" if self.device == "cuda" else None,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            token=settings.huggingface_token or None,
        )

        self._pipe = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=settings.max_tokens,
            temperature=settings.temperature,
            do_sample=True,
            repetition_penalty=1.1,
            return_full_text=False,   # sirf generated text chahiye, prompt nahi
        )

        elapsed = time.time() - start
        logger.info("model_loaded", elapsed_sec=round(elapsed, 2))

    def generate(self, prompt: str, max_tokens: Optional[int] = None) -> str:
        """
        Prompt dо → generated text lo.
        Mistral instruction format:
          [INST] user message [/INST]
        """
        if self._pipe is None:
            self.load()

        formatted = self._format_prompt(prompt)
        logger.info("llm_generate", prompt_len=len(formatted))

        start = time.time()
        outputs = self._pipe(
            formatted,
            max_new_tokens=max_tokens or settings.max_tokens,
        )
        elapsed = time.time() - start

        result = outputs[0]["generated_text"].strip()
        logger.info("llm_done", output_len=len(result), elapsed_sec=round(elapsed, 2))
        return result

    def estimate_confidence(self, answer: str, context: str) -> float:
        """
        Simple heuristic-based confidence:
          - Agar answer context mein key terms overlap kare → high conf
          - "I don't know" / "not mentioned" type phrases → low conf
          
        Production mein yeh NLI model se replace karo.
        """
        LOW_CONF_PHRASES = [
            "i don't know", "not mentioned", "cannot find",
            "no information", "unclear", "not provided",
        ]
        answer_lower = answer.lower()
        for phrase in LOW_CONF_PHRASES:
            if phrase in answer_lower:
                return 0.2

        # Token overlap
        ctx_tokens = set(context.lower().split())
        ans_tokens = set(answer.lower().split())
        if not ans_tokens:
            return 0.3
        overlap = len(ctx_tokens & ans_tokens) / len(ans_tokens)
        # Scale to 0.5–0.95
        return round(min(0.95, 0.5 + overlap * 0.45), 3)

    def _format_prompt(self, user_message: str) -> str:
        """Mistral-7B-Instruct ka expected prompt format."""
        return f"<s>[INST] {user_message} [/INST]"
