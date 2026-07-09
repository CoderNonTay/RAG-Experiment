from __future__ import annotations

import logging
import torch
from typing import Any
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

from .env import get_env

logger = logging.getLogger(__name__)

class LocalT5Client:
    _instance: LocalT5Client | None = None
    
    def __new__(cls, *args: Any, **kwargs: Any) -> LocalT5Client:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self) -> None:
        if self._initialized:
            return
            
        model_name = get_env("LOCAL_T5_MODEL", "google/flan-t5-large")
        logger.info(f"Initializing LocalT5Client with model: {model_name}")
        
        # Determine device
        if torch.cuda.is_available():
            self.device = "cuda"
            # Using float16/bfloat16 for RTX 2080 Super (8GB VRAM) to prevent OOM
            self.torch_dtype = torch.float16
            logger.info("CUDA is available. Using GPU (float16) for local T5 inference.")
        else:
            self.device = "cpu"
            self.torch_dtype = torch.float32
            logger.warning("CUDA is NOT available. Falling back to CPU (float32) for local T5 inference. This will be slow!")
            
        try:
            # Try loading from local cache first to avoid SSL / network handshake issues on Windows
            logger.info(f"Attempting to load {model_name} from local cache...")
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(
                model_name, 
                torch_dtype=self.torch_dtype,
                local_files_only=True
            ).to(self.device)
            self._initialized = True
            logger.info(f"LocalT5Client loaded successfully from local cache on {self.device}.")
        except Exception as cache_err:
            logger.warning(f"Could not load from local cache: {cache_err}. Attempting online download...")
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(model_name)
                self.model = AutoModelForSeq2SeqLM.from_pretrained(
                    model_name, 
                    torch_dtype=self.torch_dtype
                ).to(self.device)
                self._initialized = True
                logger.info(f"LocalT5Client loaded successfully from Hugging Face Hub on {self.device}.")
            except Exception as online_err:
                logger.error(f"Failed to load local T5 model: {online_err}")
                raise RuntimeError(f"Could not load local T5 model: {online_err}")


    def generate(self, prompt: str, max_new_tokens: int = 400, temperature: float = 0.1) -> str:
        if not self._initialized:
            raise RuntimeError("LocalT5Client is not initialized.")
            
        try:
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
            
            # Setup generation params
            gen_kwargs = {
                "max_new_tokens": max_new_tokens,
                "do_sample": temperature > 0.0,
            }
            if temperature > 0.0:
                gen_kwargs["temperature"] = temperature
                
            with torch.no_grad():
                outputs = self.model.generate(**inputs, **gen_kwargs)
                
            decoded = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            return decoded.strip()
        except Exception as e:
            logger.error(f"Error during T5 inference: {e}")
            return f"Error: {e}"

def get_t5_client() -> LocalT5Client:
    return LocalT5Client()
