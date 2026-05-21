import gc
import functools
import logging
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from transformers import Gemma3ForConditionalGeneration, Gemma3Processor

from ltx_core.loader.module_ops import ModuleOps
from ltx_core.text_encoders.gemma.tokenizer import LTXVGemmaTokenizer
from ltx_core.utils import find_matching_file

logger = logging.getLogger(__name__)


class GemmaTextEncoder(torch.nn.Module):
    """Pure Gemma text encoder — runs the LLM and returns raw hidden states.
    Prompt enhancement (generate) is also supported since the full
    Gemma3ForConditionalGeneration model (including lm_head) is loaded.
    """

    def __init__(
        self,
        model: Gemma3ForConditionalGeneration | None = None,
        tokenizer: LTXVGemmaTokenizer | None = None,
        processor: Gemma3Processor | None = None,
        processor_root: str | None = None,
        dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.model = model
        self.tokenizer = tokenizer
        self.processor = processor
        self._processor_root = processor_root
        self._dtype = dtype

    def encode(
        self,
        text: str,
        padding_side: str = "left",  # noqa: ARG002
    ) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
        """Run Gemma LLM and return raw hidden states + attention mask.
        Calls the inner model (self.model.model) to skip lm_head logits computation (~500 MiB saving).
        Returns:
            (hidden_states, attention_mask) where hidden_states is a tuple of per-layer tensors.
        """
        token_pairs = self.tokenizer.tokenize_with_weights(text)["gemma"]
        input_ids = torch.tensor([[t[0] for t in token_pairs]], device=self.model.device)
        attention_mask = torch.tensor([[w[1] for w in token_pairs]], device=self.model.device)
        with torch.inference_mode():
            outputs = self.model.model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        hidden_states = outputs.hidden_states
        del outputs
        return hidden_states, attention_mask

    # --- Prompt enhancement methods ---

    def _enhance(
        self,
        messages: list[dict[str, str]],
        image: torch.Tensor | None = None,
        max_new_tokens: int = 512,
        seed: int = 10,
    ) -> str:
        self._ensure_processor()
        text = self.processor.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        model_inputs = self.processor(
            text=text,
            images=image,
            return_tensors="pt",
        ).to(self.model.device)
        pad_token_id = self.processor.tokenizer.pad_token_id if self.processor.tokenizer.pad_token_id is not None else 0
        model_inputs = _pad_inputs_for_attention_alignment(model_inputs, pad_token_id=pad_token_id)

        with torch.inference_mode(), torch.random.fork_rng(devices=[self.model.device]):
            torch.manual_seed(seed)
            outputs = self.model.generate(
                **model_inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.7,
            )
            generated_ids = outputs[0][len(model_inputs.input_ids[0]) :]
            enhanced_prompt = self.processor.tokenizer.decode(generated_ids, skip_special_tokens=True)

        return enhanced_prompt

    def _ensure_processor(self) -> None:
        if self.processor is not None:
            return
        if self.tokenizer is None or self._processor_root is None:
            raise RuntimeError("Gemma processor is unavailable for prompt enhancement.")

        from transformers import Gemma3ImageProcessorPil

        image_processor = Gemma3ImageProcessorPil.from_pretrained(self._processor_root, local_files_only=True)
        self.processor = Gemma3Processor(image_processor=image_processor, tokenizer=self.tokenizer.tokenizer)

    def enhance_t2v(
        self,
        prompt: str,
        max_new_tokens: int = 512,
        system_prompt: str | None = None,
        seed: int = 10,
    ) -> str:
        """Enhance a text prompt for T2V generation."""
        system_prompt = system_prompt or self.default_gemma_t2v_system_prompt

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"user prompt: {prompt}"},
        ]

        return self._enhance(messages, max_new_tokens=max_new_tokens, seed=seed)

    def enhance_i2v(
        self,
        prompt: str,
        image: torch.Tensor,
        max_new_tokens: int = 512,
        system_prompt: str | None = None,
        seed: int = 10,
    ) -> str:
        """Enhance a text prompt for I2V generation using a reference image."""
        system_prompt = system_prompt or self.default_gemma_i2v_system_prompt
        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": f"User Raw Input Prompt: {prompt}."},
                ],
            },
        ]
        return self._enhance(messages, image=image, max_new_tokens=max_new_tokens, seed=seed)

    @functools.cached_property
    def default_gemma_i2v_system_prompt(self) -> str:
        return _load_system_prompt("gemma_i2v_system_prompt.txt")

    @functools.cached_property
    def default_gemma_t2v_system_prompt(self) -> str:
        return _load_system_prompt("gemma_t2v_system_prompt.txt")


class MlxGemmaTextEncoder(GemmaTextEncoder):
    """Gemma text encoder backed by MLX/MLX-VLM on Apple Silicon."""

    def __init__(
        self,
        gemma_root: str,
        tokenizer: LTXVGemmaTokenizer,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__(model=None, tokenizer=tokenizer, processor=None, dtype=dtype)
        self._gemma_root = gemma_root
        self._mlx_model = None
        self._mx = None
        self._create_attention_mask = None

    def _ensure_loaded(self) -> None:
        if self._mlx_model is not None:
            return

        try:
            from mlx_vlm.models.base import create_attention_mask
            from mlx_vlm.utils import load_model
            import mlx.core as mx
        except ImportError as exc:
            raise RuntimeError(
                "MLX Gemma loading requires the Apple Silicon extras. Reinstall dependencies or run "
                "`pip install mlx mlx-vlm` in the project environment."
            ) from exc

        logger.info("Loading MLX Gemma from %s...", self._gemma_root)
        self._mlx_model = load_model(Path(self._gemma_root), lazy=False)
        self._mx = mx
        self._create_attention_mask = create_attention_mask

    @staticmethod
    def _mx_to_torch(array) -> torch.Tensor:
        import mlx.core as mx

        materialized = array.astype(mx.float32)
        mx.eval(materialized)
        return torch.from_numpy(np.asarray(materialized))

    def encode(
        self,
        text: str,
        padding_side: str = "left",  # noqa: ARG002
    ) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
        self._ensure_loaded()
        if self._mx is None or self._create_attention_mask is None or self._mlx_model is None:
            raise RuntimeError("MLX Gemma encoder failed to initialize correctly.")

        token_pairs = self.tokenizer.tokenize_with_weights(text)["gemma"]
        input_ids = [int(token_id) for token_id, _weight in token_pairs]
        attention_mask = [int(weight) for _token_id, weight in token_pairs]
        full_sequence_length = len(attention_mask)

        first_active = next((idx for idx, weight in enumerate(attention_mask) if weight > 0), len(attention_mask) - 1)
        active_ids = input_ids[first_active:]
        active_length = len(active_ids)

        mx = self._mx
        ids = mx.array([active_ids], dtype=mx.int32)

        language_model = self._mlx_model.language_model.model
        hidden_state = language_model.embed_tokens(ids)
        hidden_state *= mx.array(language_model.config.hidden_size**0.5, mx.bfloat16).astype(hidden_state.dtype)

        hidden_states: list[torch.Tensor] = [self._mx_to_torch(hidden_state)]
        cache = [None] * len(language_model.layers)
        global_mask = self._create_attention_mask(hidden_state, cache[language_model.sliding_window_pattern - 1])
        if language_model.sliding_window_pattern > 1:
            sliding_window_mask = self._create_attention_mask(
                hidden_state,
                cache[0],
                window_size=language_model.window_size,
            )
        else:
            sliding_window_mask = None

        for idx, (layer, layer_cache) in enumerate(zip(language_model.layers, cache)):
            is_global = idx % language_model.sliding_window_pattern == language_model.sliding_window_pattern - 1
            local_mask = global_mask if is_global else sliding_window_mask
            hidden_state = layer(hidden_state, local_mask, layer_cache)
            if idx + 1 < len(language_model.layers):
                hidden_states.append(self._mx_to_torch(hidden_state))

        hidden_state = language_model.norm(hidden_state)
        hidden_states.append(self._mx_to_torch(hidden_state))

        pad_length = full_sequence_length - active_length
        if pad_length > 0:
            hidden_states = [torch.nn.functional.pad(state, (0, 0, pad_length, 0), value=0.0) for state in hidden_states]

        mask_tensor = torch.tensor([attention_mask], dtype=torch.int64)
        return tuple(hidden_states), mask_tensor

    def _enhance(  # noqa: D401
        self,
        messages: list[dict[str, str]],
        image: torch.Tensor | None = None,
        max_new_tokens: int = 512,
        seed: int = 10,
    ) -> str:
        raise NotImplementedError("Prompt enhancement is not implemented for the MLX Gemma backend.")

    def release(self) -> None:
        if self._mlx_model is None:
            return
        try:
            if self._mx is not None:
                if hasattr(self._mx, "clear_cache"):
                    self._mx.clear_cache()
                elif hasattr(self._mx, "metal") and hasattr(self._mx.metal, "clear_cache"):
                    self._mx.metal.clear_cache()
        finally:
            self._mlx_model = None
            self.processor = None
            self._mx = None
            self._create_attention_mask = None
            gc.collect()


# --- Standalone utility functions ---


@functools.lru_cache(maxsize=2)
def _load_system_prompt(prompt_name: str) -> str:
    with open(Path(__file__).parent / "prompts" / f"{prompt_name}", "r") as f:
        return f.read()


def _cat_with_padding(
    tensor: torch.Tensor,
    padding_length: int,
    value: int | float,
) -> torch.Tensor:
    """Concatenate a tensor with a padding tensor of the given value."""
    return torch.cat(
        [
            tensor,
            torch.full(
                (1, padding_length),
                value,
                dtype=tensor.dtype,
                device=tensor.device,
            ),
        ],
        dim=1,
    )


def _pad_inputs_for_attention_alignment(
    model_inputs: dict[str, torch.Tensor],
    pad_token_id: int = 0,
    alignment: int = 8,
) -> dict[str, torch.Tensor]:
    """Pad sequence length to multiple of alignment for Flash Attention compatibility."""
    seq_len = model_inputs.input_ids.shape[1]
    padded_len = ((seq_len + alignment - 1) // alignment) * alignment
    padding_length = padded_len - seq_len

    if padding_length > 0:
        model_inputs["input_ids"] = _cat_with_padding(model_inputs.input_ids, padding_length, pad_token_id)
        model_inputs["attention_mask"] = _cat_with_padding(model_inputs.attention_mask, padding_length, 0)
        if "token_type_ids" in model_inputs and model_inputs["token_type_ids"] is not None:
            model_inputs["token_type_ids"] = _cat_with_padding(model_inputs["token_type_ids"], padding_length, 0)

    return model_inputs


@functools.lru_cache(maxsize=8)
def is_mlx_gemma_root(gemma_root: str) -> bool:
    try:
        model_path = find_matching_file(gemma_root, "model*.safetensors")
    except (FileNotFoundError, StopIteration):
        return False

    try:
        with safe_open(str(model_path), framework="np") as handle:
            metadata = handle.metadata() or {}
        if metadata.get("format") == "mlx":
            return True
    except Exception:
        pass

    readme = Path(gemma_root) / "README.md"
    if not readme.exists():
        return False
    try:
        return "converted to MLX format" in readme.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return False


def resolve_gemma_backend(gemma_root: str, requested: str = "auto") -> str:
    backend = requested.lower()
    if backend not in {"auto", "torch", "mlx"}:
        raise ValueError(f"Unsupported Gemma backend '{requested}'. Choose from: auto, torch, mlx.")
    if backend == "auto":
        return "mlx" if is_mlx_gemma_root(gemma_root) else "torch"
    return backend


def load_mlx_gemma_text_encoder(gemma_root: str) -> MlxGemmaTextEncoder:
    if not is_mlx_gemma_root(gemma_root):
        raise RuntimeError(f"{gemma_root} does not look like an MLX Gemma checkpoint directory.")

    tokenizer_root = str(find_matching_file(gemma_root, "tokenizer.model").parent)
    tokenizer = LTXVGemmaTokenizer(tokenizer_root, 1024)
    return MlxGemmaTextEncoder(gemma_root=gemma_root, tokenizer=tokenizer)


def load_torch_gemma_text_encoder(
    gemma_root: str,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> GemmaTextEncoder:
    tokenizer_root = str(find_matching_file(gemma_root, "tokenizer.model").parent)
    processor_root = str(find_matching_file(gemma_root, "preprocessor_config.json").parent)

    model = Gemma3ForConditionalGeneration.from_pretrained(
        gemma_root,
        local_files_only=True,
        torch_dtype=dtype,
    ).to(device).eval()
    tokenizer = LTXVGemmaTokenizer(tokenizer_root, 1024)
    return GemmaTextEncoder(
        model=model,
        tokenizer=tokenizer,
        processor=None,
        processor_root=processor_root,
        dtype=dtype,
    )


def module_ops_from_gemma_root(gemma_root: str) -> tuple[ModuleOps, ...]:
    tokenizer_root = str(find_matching_file(gemma_root, "tokenizer.model").parent)
    processor_root = str(find_matching_file(gemma_root, "preprocessor_config.json").parent)

    def load_tokenizer(module: GemmaTextEncoder) -> GemmaTextEncoder:
        module.tokenizer = LTXVGemmaTokenizer(tokenizer_root, 1024)
        return module

    def load_processor(module: GemmaTextEncoder) -> GemmaTextEncoder:
        if not module.tokenizer:
            raise ValueError("Tokenizer model operation must be performed before processor model operation")
        module._processor_root = processor_root
        return module

    tokenizer_load_ops = ModuleOps(
        "TokenizerLoad",
        matcher=lambda module: isinstance(module, GemmaTextEncoder) and module.tokenizer is None,
        mutator=load_tokenizer,
    )
    processor_load_ops = ModuleOps(
        "ProcessorLoad",
        matcher=lambda module: isinstance(module, GemmaTextEncoder) and module.processor is None,
        mutator=load_processor,
    )
    return (tokenizer_load_ops, processor_load_ops)
