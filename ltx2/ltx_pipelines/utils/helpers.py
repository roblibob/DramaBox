import gc
import json
import importlib.metadata as importlib_metadata
import logging
import sys

import torch

from ltx_core.components.noisers import Noiser
from ltx_core.conditioning import (
    ConditioningItem,
    VideoConditionByKeyframeIndex,
    VideoConditionByLatentIndex,
)
from ltx_core.model.audio_vae import encode_audio
from ltx_core.model.transformer import Modality
from ltx_core.model.video_vae import TilingConfig, VideoEncoder
from ltx_core.text_encoders.gemma import GemmaTextEncoder
from ltx_core.tools import LatentTools
from ltx_core.types import AudioLatentShape, LatentState, VideoLatentShape, VideoPixelShape
from ltx_pipelines.utils.args import ImageConditioningInput
from ltx_pipelines.utils.media_io import (
    decode_audio_from_file,
    decode_image,
    decode_video_from_file,
    get_videostream_fps,
    load_image_and_preprocess,
    resize_aspect_ratio_preserving,
    video_preprocess,
)


def has_mps() -> bool:
    return bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())

def get_device(preferred: str | torch.device | None = None) -> torch.device:
    if isinstance(preferred, torch.device):
        return preferred

    requested = (preferred or "auto").lower()
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda", torch.cuda.current_device())
        if has_mps():
            return torch.device("mps")
        return torch.device("cpu")

    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested, but no CUDA device is available.")
        return torch.device("cuda", torch.cuda.current_device())

    if requested == "mps":
        if not has_mps():
            raise RuntimeError("MPS was requested, but no Apple Metal device is available.")
        return torch.device("mps")

    if requested == "cpu":
        return torch.device("cpu")

    raise ValueError(f"Unsupported device '{preferred}'. Choose from: auto, cuda, mps, cpu.")


def dtype_from_name(name: str) -> torch.dtype:
    mapping = {
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
        "fp32": torch.float32,
    }
    try:
        return mapping[name]
    except KeyError as exc:
        raise ValueError(f"Unsupported dtype '{name}'. Choose from: auto, fp16, bf16, fp32.") from exc


def dtype_name(dtype: torch.dtype) -> str:
    mapping = {
        torch.float16: "fp16",
        torch.bfloat16: "bf16",
        torch.float32: "fp32",
    }
    return mapping.get(dtype, str(dtype))


def default_dtype_for_device(device: torch.device) -> torch.dtype:
    if device.type == "cuda":
        return torch.bfloat16
    if device.type == "mps":
        return torch.float16
    return torch.float32


def resolve_dtype(device: torch.device, requested: str | torch.dtype | None = None) -> torch.dtype:
    if requested in (None, "auto"):
        return default_dtype_for_device(device)

    dtype = requested if isinstance(requested, torch.dtype) else dtype_from_name(requested)

    if device.type == "mps" and dtype == torch.bfloat16:
        raise ValueError("bfloat16 is not supported reliably on MPS. Use fp16 or fp32 instead.")
    if device.type == "cpu" and dtype != torch.float32:
        raise ValueError("CPU inference is only supported with fp32 in this project.")
    return dtype


def default_use_bnb_4bit(device: torch.device) -> bool:
    return device.type == "cuda"


def default_gemma_backend(device: torch.device) -> str:
    return "mlx" if device.type == "mps" else "auto"


def validate_bnb_4bit(device: torch.device, enabled: bool) -> None:
    if not enabled:
        return
    if device.type == "mps":
        raise RuntimeError(
            "Apple Silicon 4-bit Gemma is currently disabled because it produces gibberish prompt conditioning. "
            "Use --no-bnb-4bit with the full-precision Gemma checkpoint."
        )
    if device.type == "cpu":
        raise RuntimeError(
            "4-bit Gemma loading is unavailable on CPU. Use --no-bnb-4bit with a full-precision Gemma checkpoint."
        )


def synchronize_device(device: torch.device | str | None = None) -> None:
    target = get_device(device) if device is not None else None
    if target is None:
        if torch.cuda.is_available():
            target = get_device("cuda")
        elif has_mps():
            target = get_device("mps")
        else:
            return

    if target.type == "cuda":
        torch.cuda.synchronize(device=target)


def clear_device_cache(device: torch.device | str | None = None) -> None:
    target = get_device(device) if device is not None else None
    if target is None:
        if torch.cuda.is_available():
            target = get_device("cuda")
        elif has_mps():
            target = get_device("mps")
        else:
            return

    if target.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device=target)
    elif target.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()


def cleanup_memory(device: torch.device | str | None = None) -> None:
    gc.collect()
    clear_device_cache(device)


def prepare_bitsandbytes_backend(device: torch.device) -> None:
    if device.type == "cpu":
        raise RuntimeError(
            "4-bit Gemma loading is unavailable on CPU. Use --no-bnb-4bit with a full-precision Gemma checkpoint."
        )

    try:
        import bitsandbytes  # noqa: F401
        return
    except ImportError as exc:
        if device.type != "mps":
            raise RuntimeError(
                "bitsandbytes is required for 4-bit Gemma loading. Reinstall dependencies or use --no-bnb-4bit."
            ) from exc

    try:
        import mps_bitsandbytes as mps_bitsandbytes
    except ImportError as exc:
        raise RuntimeError(
            "Apple Silicon 4-bit Gemma loading requires mps-bitsandbytes. Install the macOS dependencies or use "
            "--no-bnb-4bit with a full-precision Gemma checkpoint."
        ) from exc

    _patch_mps_bitsandbytes_for_transformers(mps_bitsandbytes)
    sys.modules.setdefault("bitsandbytes", mps_bitsandbytes)
    if not getattr(importlib_metadata, "_dramabox_bitsandbytes_alias", False):
        original_version = importlib_metadata.version
        bitsandbytes_version = "0.45.0"

        def _version(name: str) -> str:
            if name == "bitsandbytes":
                return bitsandbytes_version
            return original_version(name)

        importlib_metadata.version = _version
        importlib_metadata._dramabox_bitsandbytes_alias = True

    from transformers import integrations as transformers_integrations
    from transformers import utils as transformers_utils
    from transformers.quantizers import quantizer_bnb_4bit
    from transformers.utils import import_utils as transformers_import_utils

    def _is_bitsandbytes_available(*_args, **_kwargs) -> bool:
        return True

    def _validate_bnb_backend_availability(*_args, **_kwargs) -> bool:
        return True

    transformers_import_utils.is_bitsandbytes_available = _is_bitsandbytes_available
    transformers_utils.is_bitsandbytes_available = _is_bitsandbytes_available
    transformers_utils.is_bitsandbytes_multi_backend_available = _is_bitsandbytes_available
    quantizer_bnb_4bit.is_bitsandbytes_available = _is_bitsandbytes_available
    transformers_integrations.validate_bnb_backend_availability = _validate_bnb_backend_availability


_BITSANDBYTES_DTYPE_NAMES = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
    "uint8": torch.uint8,
}


def _dtype_from_bitsandbytes_name(name: str) -> torch.dtype:
    return _BITSANDBYTES_DTYPE_NAMES.get(name, torch.float16)


def _decode_mps_prequantized_state(
    quantized_stats: dict[str, torch.Tensor],
    device: torch.device,
) -> tuple["QuantState", torch.dtype]:
    from mps_bitsandbytes.functional import QuantState

    metadata_key = next(key for key in quantized_stats if ".quant_state.bitsandbytes__" in key)
    metadata = json.loads(bytes(quantized_stats[metadata_key].tolist()).decode("utf-8"))

    absmax_quant = quantized_stats[next(key for key in quantized_stats if key.endswith(".weight.absmax"))]
    absmax_quant = absmax_quant.to(device=device)

    nested_absmax_key = next((key for key in quantized_stats if key.endswith(".weight.nested_absmax")), None)
    nested_quant_map_key = next((key for key in quantized_stats if key.endswith(".weight.nested_quant_map")), None)
    if nested_absmax_key and nested_quant_map_key:
        nested_absmax = quantized_stats[nested_absmax_key].to(device=device, dtype=torch.float32)
        nested_quant_map = quantized_stats[nested_quant_map_key].to(device=device, dtype=torch.float32)
        nested_blocksize = int(metadata.get("nested_blocksize", 256))
        nested_offset = float(metadata.get("nested_offset", 0.0))
        scales = nested_absmax.repeat_interleave(nested_blocksize)[: absmax_quant.numel()]
        absmax = nested_quant_map[absmax_quant.long()].to(torch.float32) * scales + nested_offset
    else:
        absmax = absmax_quant.to(device=device, dtype=torch.float32)

    quant_state = QuantState(
        absmax=absmax,
        shape=torch.Size(metadata["shape"]),
        blocksize=int(metadata["blocksize"]),
        quant_type=metadata["quant_type"],
        dtype=_dtype_from_bitsandbytes_name(metadata.get("dtype", "float16")),
    )
    return quant_state, _dtype_from_bitsandbytes_name(metadata.get("dtype", "float16"))


def _patch_mps_bitsandbytes_for_transformers(mps_bitsandbytes) -> None:
    if getattr(mps_bitsandbytes, "_dramabox_hf_compat", False):
        return

    from mps_bitsandbytes.functional import matmul_4bit

    class Params4bit(torch.nn.Parameter):
        def __new__(
            cls,
            data=None,
            requires_grad: bool = False,
            quant_state=None,
            blocksize: int = 64,
            compress_statistics: bool = False,
            quant_type: str = "nf4",
            quant_storage: torch.dtype = torch.uint8,
            bnb_quantized: bool = False,
            module=None,
            **_kwargs,
        ):
            if data is None:
                data = torch.empty(0, dtype=quant_storage)
            instance = torch.Tensor._make_subclass(cls, data, requires_grad)
            instance.quant_state = quant_state
            instance.blocksize = blocksize
            instance.compress_statistics = compress_statistics
            instance.quant_type = quant_type
            instance.quant_storage = quant_storage
            instance.bnb_quantized = bnb_quantized
            instance.module = module
            return instance

        @classmethod
        def from_prequantized(
            cls,
            data: torch.Tensor,
            quantized_stats: dict[str, torch.Tensor],
            requires_grad: bool = False,
            device: torch.device | str | None = None,
            module=None,
            **kwargs,
        ):
            target_device = get_device(device) if device is not None else data.device
            quant_state, original_dtype = _decode_mps_prequantized_state(quantized_stats, target_device)
            return cls(
                data.to(device=target_device),
                requires_grad=requires_grad,
                quant_state=quant_state,
                blocksize=quant_state.blocksize,
                compress_statistics=quant_state.state2 is not None,
                quant_type=quant_state.quant_type,
                quant_storage=data.dtype,
                bnb_quantized=True,
                module=module,
                dtype=original_dtype,
                **kwargs,
            )

        def to(self, *args, **kwargs):
            tensor = torch.Tensor.to(self, *args, **kwargs)
            quant_state = self.quant_state
            if quant_state is not None:
                target_device = tensor.device
                quant_state = quant_state.to(target_device)
            return type(self)(
                tensor,
                requires_grad=self.requires_grad,
                quant_state=quant_state,
                blocksize=getattr(self, "blocksize", 64),
                compress_statistics=getattr(self, "compress_statistics", False),
                quant_type=getattr(self, "quant_type", "nf4"),
                quant_storage=getattr(self, "quant_storage", tensor.dtype),
                bnb_quantized=getattr(self, "bnb_quantized", True),
                module=getattr(self, "module", None),
            )

        def detach(self):
            return type(self)(
                torch.Tensor.detach(self),
                requires_grad=False,
                quant_state=getattr(self, "quant_state", None),
                blocksize=getattr(self, "blocksize", 64),
                compress_statistics=getattr(self, "compress_statistics", False),
                quant_type=getattr(self, "quant_type", "nf4"),
                quant_storage=getattr(self, "quant_storage", self.dtype),
                bnb_quantized=getattr(self, "bnb_quantized", True),
                module=getattr(self, "module", None),
            )

    class Linear4bit(torch.nn.Module):
        def __init__(
            self,
            in_features: int,
            out_features: int,
            bias: bool = True,
            compute_dtype: torch.dtype = torch.float16,
            compress_statistics: bool = False,
            quant_type: str = "nf4",
            device=None,
            quant_storage: torch.dtype = torch.uint8,
            **_kwargs,
        ):
            super().__init__()
            self.in_features = in_features
            self.out_features = out_features
            self.compute_dtype = compute_dtype
            self.compress_statistics = compress_statistics
            self.quant_type = quant_type
            self.blocksize = 64
            self.quant_storage = quant_storage
            self.weight = Params4bit(
                torch.empty(0, dtype=quant_storage, device=device),
                requires_grad=False,
                quant_state=None,
                blocksize=self.blocksize,
                compress_statistics=compress_statistics,
                quant_type=quant_type,
                quant_storage=quant_storage,
                bnb_quantized=True,
                module=self,
            )
            if bias:
                self.bias = torch.nn.Parameter(torch.zeros(out_features, dtype=compute_dtype, device=device))
            else:
                self.register_parameter("bias", None)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if getattr(self.weight, "quant_state", None) is None:
                raise RuntimeError("Weight not quantized. Expected a pre-quantized 4-bit checkpoint.")
            return matmul_4bit(
                x,
                self.weight.data,
                self.weight.quant_state,
                self.bias,
                compute_dtype=self.compute_dtype,
            )

        def _apply(self, fn):
            super()._apply(fn)
            if getattr(self.weight, "quant_state", None) is not None:
                self.weight.quant_state = self.weight.quant_state.to(self.weight.device)
            return self

    mps_bitsandbytes.nn.Linear4bit = Linear4bit
    mps_bitsandbytes.nn.Params4bit = Params4bit
    mps_bitsandbytes._dramabox_hf_compat = True


def create_generator(device: torch.device, seed: int) -> torch.Generator | None:
    try:
        return torch.Generator(device=device).manual_seed(seed)
    except RuntimeError:
        logging.warning("Device-specific RNG is unavailable on %s; falling back to the global PyTorch seed.", device)
        torch.manual_seed(seed)
        return None


def _conform_latent_length(latent: torch.Tensor, expected_frames_count: int) -> torch.Tensor:
    actual_frames = latent.shape[2]
    if actual_frames > expected_frames_count:
        latent = latent[:, :, :expected_frames_count]
    elif actual_frames < expected_frames_count:
        shape_as_list = list(latent.shape)
        shape_as_list[2] = expected_frames_count - actual_frames
        pad = torch.zeros(
            shape_as_list,
            device=latent.device,
            dtype=latent.dtype,
        )
        latent = torch.cat([latent, pad], dim=2)
    return latent


def video_latent_from_file(
    video_encoder: VideoEncoder,
    file_path: str,
    output_shape: VideoPixelShape,
    device: torch.device,
    dtype: torch.dtype,
    start_time: float = 0.0,
    max_duration: float | None = None,
    tiling_config: TilingConfig | None = None,
) -> torch.Tensor | None:
    """Load video from a file, and construct the video latent conforming to video output shape.
    Args:
        video_encoder: Model used to encode pixel frames to latent space.
        file_path: Path to the video file.
        output_shape: Target pixel shape (height, width, frames, fps) for the conditioning.
        device: Device to run the encoder and hold tensors on.
        dtype: Dtype for the output latents.
        start_time: Start time in seconds to begin reading the video (default 0.0).
        max_duration: Maximum duration in seconds. If None, uses output_shape.frames at
            output_shape.fps (default None).
        tiling_config: Tiling configuration for the encoder. Defaults to TilingConfig.default().
    Returns:
        Encoded video latents of shape (1, C, T, H, W) with T = required_latent_frames, or
        None (currently this function always returns a tensor).
    """
    fps = get_videostream_fps(file_path)
    if fps != output_shape.fps:
        raise ValueError(f"Input video FPS {fps} does not match output FPS {output_shape.fps}, not supported")
    max_duration = max_duration or output_shape.frames / fps
    frame_gen = decode_video_from_file(path=file_path, device=device, start_time=start_time, max_duration=max_duration)
    frames = video_preprocess(frame_gen, output_shape.height, output_shape.width, dtype, device)
    latents = video_encoder.tiled_encode(frames, tiling_config or TilingConfig.default())
    required_latent_frames = VideoLatentShape.from_pixel_shape(output_shape).frames
    return _conform_latent_length(latents, required_latent_frames)


def audio_latent_from_file(
    audio_encoder: torch.nn.Module,
    file_path: str,
    output_shape: VideoPixelShape,
    device: torch.device,
    dtype: torch.dtype,
    start_time: float = 0.0,
    max_duration: float | None = None,
) -> torch.Tensor | None:
    """Load audio from a file, and construct the audio latent conforming to video output shape.
    Args:
        audio_encoder: Model used to encode audio to latent space.
        file_path: Path to the audio or video file containing an audio stream.
        output_shape: Target video pixel shape; used to derive required latent frames
            and, when max_duration is None, the audio duration (output_shape.frames / fps).
        device: Device to run the encoder and hold tensors on.
        dtype: Dtype for the output latents.
        start_time: Start time in seconds to begin reading the audio (default 0.0).
        max_duration: Maximum duration in seconds. If None, uses the full span implied
            by output_shape (default None).
    Returns:
        Encoded audio latents of shape (1, C, T, ...) with T = required_latent_frames, or
        None if the file has no audio stream.
    """
    max_duration = max_duration or output_shape.frames / output_shape.fps
    audio_in = decode_audio_from_file(file_path, device, start_time, max_duration)
    if audio_in is None:
        return None
    latents = encode_audio(audio_in, audio_encoder, None).to(device, dtype)
    required_latent_frames = AudioLatentShape.from_video_pixel_shape(output_shape).frames
    return _conform_latent_length(latents, required_latent_frames)


def combined_image_conditionings(
    images: list[ImageConditioningInput],
    height: int,
    width: int,
    video_encoder: VideoEncoder,
    dtype: torch.dtype,
    device: torch.device,
) -> list[ConditioningItem]:
    """Create a list of conditionings by replacing the latent at the first frame with the encoded image if present
    and using other encoded images as the keyframe conditionings."""
    conditionings = []
    for img in images:
        image = load_image_and_preprocess(
            image_path=img.path,
            height=height,
            width=width,
            dtype=dtype,
            device=device,
            crf=img.crf,
        )
        encoded_image = video_encoder(image)
        if img.frame_idx == 0:
            conditioning = VideoConditionByLatentIndex(
                latent=encoded_image,
                strength=img.strength,
                latent_idx=0,
            )
        else:
            conditioning = VideoConditionByKeyframeIndex(
                keyframes=encoded_image,
                strength=img.strength,
                frame_idx=img.frame_idx,
            )
        conditionings.append(conditioning)
    return conditionings


def image_conditionings_by_replacing_latent(
    images: list[ImageConditioningInput],
    height: int,
    width: int,
    video_encoder: VideoEncoder,
    dtype: torch.dtype,
    device: torch.device,
) -> list[ConditioningItem]:
    conditionings = []
    for img in images:
        image = load_image_and_preprocess(
            image_path=img.path,
            height=height,
            width=width,
            dtype=dtype,
            device=device,
            crf=img.crf,
        )
        encoded_image = video_encoder(image)
        conditionings.append(
            VideoConditionByLatentIndex(
                latent=encoded_image,
                strength=img.strength,
                latent_idx=img.frame_idx,
            )
        )

    return conditionings


def image_conditionings_by_adding_guiding_latent(
    images: list[ImageConditioningInput],
    height: int,
    width: int,
    video_encoder: VideoEncoder,
    dtype: torch.dtype,
    device: torch.device,
) -> list[ConditioningItem]:
    conditionings = []
    for img in images:
        image = load_image_and_preprocess(
            image_path=img.path,
            height=height,
            width=width,
            dtype=dtype,
            device=device,
            crf=img.crf,
        )
        encoded_image = video_encoder(image)
        conditionings.append(
            VideoConditionByKeyframeIndex(keyframes=encoded_image, frame_idx=img.frame_idx, strength=img.strength)
        )
    return conditionings


def create_noised_state(
    tools: LatentTools,
    conditionings: list[ConditioningItem],
    noiser: Noiser,
    dtype: torch.dtype,
    device: torch.device,
    noise_scale: float = 1.0,
    initial_latent: torch.Tensor | None = None,
) -> LatentState:
    """Create a noised latent state from empty state, conditionings, and noiser.
    Creates an empty latent state, applies conditionings, and then adds noise
    using the provided noiser. Returns the final noised state ready for diffusion.
    """
    state = tools.create_initial_state(device, dtype, initial_latent)
    state = state_with_conditionings(state, conditionings, tools)
    state = noiser(state, noise_scale)

    return state


def state_with_conditionings(
    latent_state: LatentState, conditioning_items: list[ConditioningItem], latent_tools: LatentTools
) -> LatentState:
    """Apply a list of conditionings to a latent state.
    Iterates through the conditioning items and applies each one to the latent
    state in sequence. Returns the modified state with all conditionings applied.
    """
    for conditioning in conditioning_items:
        latent_state = conditioning.apply_to(latent_state=latent_state, latent_tools=latent_tools)

    return latent_state


def post_process_latent(denoised: torch.Tensor, denoise_mask: torch.Tensor, clean: torch.Tensor) -> torch.Tensor:
    """Blend denoised output with clean state based on mask."""
    return (denoised * denoise_mask + clean.float() * (1 - denoise_mask)).to(denoised.dtype)


def modality_from_latent_state(
    state: LatentState,
    context: torch.Tensor,
    sigma: torch.Tensor,
    enabled: bool = True,
) -> Modality:
    """Create a Modality from a latent state.
    Constructs a Modality object with the latent state's data, timesteps derived
    from the denoise mask and sigma, positions, and the provided context.
    """
    return Modality(
        enabled=enabled,
        latent=state.latent,
        sigma=sigma,
        timesteps=timesteps_from_mask(state.denoise_mask, sigma),
        positions=state.positions,
        context=context,
        context_mask=None,
        attention_mask=state.attention_mask,
    )


def timesteps_from_mask(denoise_mask: torch.Tensor, sigma: float | torch.Tensor) -> torch.Tensor:
    """Compute timesteps from a denoise mask and sigma value.
    Multiplies the denoise mask by sigma to produce timesteps for each position
    in the latent state. Areas where the mask is 0 will have zero timesteps.
    When sigma is ``(B,)`` it is reshaped to ``(B, 1, ...)`` so the batch
    dimension aligns correctly with ``denoise_mask``.
    """
    if isinstance(sigma, torch.Tensor) and sigma.dim() == 1:
        sigma = sigma.view(-1, *([1] * (denoise_mask.dim() - 1)))
    return denoise_mask * sigma


_UNICODE_REPLACEMENTS = str.maketrans("\u2018\u2019\u201c\u201d\u2014\u2013\u00a0\u2032\u2212", "''\"\"-- '-")


def clean_response(text: str) -> str:
    """Clean a response from curly quotes and leading non-letter characters which Gemma tends to insert."""
    text = text.translate(_UNICODE_REPLACEMENTS)

    # Remove leading non-letter characters
    for i, char in enumerate(text):
        if char.isalpha():
            return text[i:]
    return text


def generate_enhanced_prompt(
    text_encoder: GemmaTextEncoder,
    prompt: str,
    image_path: str | None = None,
    image_long_side: int = 896,
    seed: int = 42,
) -> str:
    """Generate an enhanced prompt from a text encoder and a prompt."""
    image = None
    if image_path:
        image = decode_image(image_path=image_path)
        image = torch.tensor(image)
        image = resize_aspect_ratio_preserving(image, image_long_side).to(torch.uint8)
        prompt = text_encoder.enhance_i2v(prompt, image, seed=seed)
    else:
        prompt = text_encoder.enhance_t2v(prompt, seed=seed)
    logging.info(f"Enhanced prompt: {prompt}")
    return clean_response(prompt)


def assert_resolution(height: int, width: int, is_two_stage: bool) -> None:
    """Assert that the resolution is divisible by the required divisor.
    For two-stage pipelines, the resolution must be divisible by 64.
    For one-stage pipelines, the resolution must be divisible by 32.
    """
    divisor = 64 if is_two_stage else 32
    if height % divisor != 0 or width % divisor != 0:
        raise ValueError(
            f"Resolution ({height}x{width}) is not divisible by {divisor}. "
            f"For {'two-stage' if is_two_stage else 'one-stage'} pipelines, "
            f"height and width must be multiples of {divisor}."
        )
