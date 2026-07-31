"""
Minimal local Python inference wrapper for WSI-LLaVA.
Directly mirrors the official ``WSI_LLAVA/llava/eval/model_vqa.py`` inference loop.

Usage::

    backend = WSILLavaBackend("/path/to/checkpoint")
    answer = backend.generate("features.pt", "Describe this WSI.")
"""

from __future__ import annotations

import os
import sys
from typing import Optional

import torch

# ---------------------------------------------------------------------------
# Ensure the WSI-LLaVA package is importable as ``llava.*``.
# This file lives at the repo root; the library is nested under Compo/.
# ---------------------------------------------------------------------------
_WSILLAVA_ROOT: str = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "Compo", "WSI-LLaVA", "WSI_LLAVA",
)
if _WSILLAVA_ROOT not in sys.path:
    sys.path.insert(0, _WSILLAVA_ROOT)

from llava.constants import (  # noqa: E402
    DEFAULT_IMAGE_TOKEN,
    DEFAULT_IM_END_TOKEN,
    DEFAULT_IM_START_TOKEN,
    IMAGE_TOKEN_INDEX,
)
from llava.conversation import conv_templates  # noqa: E402
from llava.mm_utils import (  # noqa: E402
    get_model_name_from_path,
    tokenizer_image_token,
)
from llava.model.builder import load_pretrained_model  # noqa: E402
from llava.utils import disable_torch_init  # noqa: E402


class WSILLavaBackend:
    """Minimal inference wrapper reusing WSI-LLaVA's official loading pipeline.

    The class mirrors the inference logic in
    ``WSI_LLAVA/llava/eval/model_vqa.py`` but exposes a clean single-call
    ``generate()`` API instead of the batch-JSONL loop.

    Parameters
    ----------
    model_path : str
        Path to a WSI-LLaVA checkpoint directory (contains ``config.json``,
        ``pytorch_model.bin``, …).
    conv_mode : str
        Conversation-template key (default ``"llava_v1"``).  Must be a key
        in ``llava.conversation.conv_templates``.
    """

    def __init__(self, model_path: str, conv_mode: str = "llava_v1") -> None:
        if not os.path.isdir(model_path):
            raise FileNotFoundError(
                f"Model path does not exist or is not a directory: {model_path}"
            )

        # --- Mirror eval_model(): suppress redundant torch init ---
        disable_torch_init()

        self._model_path: str = os.path.expanduser(model_path)
        self._model_name: str = get_model_name_from_path(self._model_path)
        self._conv_mode: str = conv_mode

        # --- Load model once (same signature as official model_vqa.py l.35) ---
        (
            self.tokenizer,
            self.model,
            self._image_processor,
            self._context_len,
        ) = load_pretrained_model(
            model_path=self._model_path,
            model_base=None,
            model_name=self._model_name,
        )

        # Resolve device & dtype from the loaded model (no hard-coded .cuda()).
        self._device: torch.device = self.model.device
        self._dtype: torch.dtype = self.model.dtype

    # ------------------------------------------------------------------
    # Prompt construction — identical to model_vqa.py lines 74–83
    # ------------------------------------------------------------------
    def _build_prompt(self, question: str) -> str:
        """Build a prompt string exactly as the official eval loop does."""
        if self.model.config.mm_use_im_start_end:
            qs = (
                DEFAULT_IM_START_TOKEN
                + DEFAULT_IMAGE_TOKEN
                + DEFAULT_IM_END_TOKEN
                + "\n"
                + question
            )
        else:
            qs = DEFAULT_IMAGE_TOKEN + "\n" + question

        conv = conv_templates[self._conv_mode].copy()
        conv.append_message(conv.roles[0], qs)
        conv.append_message(conv.roles[1], None)
        return conv.get_prompt()

    # ------------------------------------------------------------------
    # Public inference API
    # ------------------------------------------------------------------
    def generate(
        self,
        feature_path: str,
        prompt: str,
        temperature: float = 0.0,
        max_new_tokens: int = 512,
        num_beams: int = 1,
    ) -> str:
        """Run inference on a pre-extracted WSI feature file.

        Parameters
        ----------
        feature_path : str
            Path to a ``.pt`` file saved via ``torch.save``.  Expected
            tensor shape is ``[576, 1024]``; ``[1, 576, 1024]`` is also
            accepted (the leading dimension is squeezed).
        prompt : str
            Natural-language question / instruction.
        temperature : float
            Sampling temperature.  ``0.0`` (default) switches to greedy
            decoding (``do_sample=False``).
        max_new_tokens : int
            Maximum number of tokens to generate.
        num_beams : int
            Number of beams for beam search.

        Returns
        -------
        str
            Decoded model response with special tokens removed.
        """
        # ---- 1. Load & validate feature tensor ----------------------------
        if not os.path.isfile(feature_path):
            raise FileNotFoundError(f"Feature file not found: {feature_path}")

        image = torch.load(feature_path, map_location="cpu")

        if not isinstance(image, torch.Tensor):
            raise TypeError(
                f"Expected a torch.Tensor in {feature_path}, "
                f"got {type(image).__name__}"
            )

        # Normalise shape → [576, 1024]
        if image.ndim == 3:
            if image.shape[0] == 1:
                image = image.squeeze(0)
            else:
                raise ValueError(
                    f"Unexpected 3-D feature shape {tuple(image.shape)}. "
                    f"Expected [576, 1024] or [1, 576, 1024]."
                )

        if image.ndim != 2:
            raise ValueError(
                f"Expected a 2-D feature tensor, got shape {tuple(image.shape)}"
            )

        # Move to model device & dtype (no hard-coded .cuda() / .half()).
        image_tensor = image.to(device=self._device, dtype=self._dtype)

        # ---- 2. Build prompt & tokenize (mirrors model_vqa.py ll.74-87) --
        prompt_str = self._build_prompt(prompt)

        input_ids = (
            tokenizer_image_token(
                prompt_str,
                self.tokenizer,
                IMAGE_TOKEN_INDEX,
                return_tensors="pt",
            )
            .unsqueeze(0)
            .to(self._device)
        )

        # ---- 3. Generate (mirrors model_vqa.py ll.93-105) ----------------
        with torch.inference_mode():
            output_ids = self.model.generate(
                input_ids,
                images=image_tensor.unsqueeze(0),
                image_sizes=[tuple(image.shape)],
                do_sample=(temperature > 0.0),
                temperature=temperature,
                num_beams=num_beams,
                max_new_tokens=max_new_tokens,
                no_repeat_ngram_size=3,
                use_cache=True,
            )

        # ---- 4. Decode (mirrors model_vqa.py l.107) ----------------------
        result: str = self.tokenizer.batch_decode(
            output_ids, skip_special_tokens=True
        )[0].strip()

        return result
