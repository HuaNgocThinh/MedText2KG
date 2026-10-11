"""Optional LoRA/QLoRA model setup with explicit hardware and module validation."""

from dataclasses import dataclass
from typing import Any

from medtext2kg.hardware import cuda_has_native_bf16
from medtext2kg.training.config import StudentSFTExperimentConfig


class StudentTrainingEnvironmentError(RuntimeError):
    """Requested Student training mode is unavailable on the current hardware."""


@dataclass(frozen=True)
class DTypeSelection:
    device: str
    dtype_name: str
    use_bf16: bool
    use_fp16: bool


def select_training_dtype(torch_module: Any) -> DTypeSelection:
    if not torch_module.cuda.is_available():
        return DTypeSelection(
            device="cpu",
            dtype_name="float32",
            use_bf16=False,
            use_fp16=False,
        )
    if cuda_has_native_bf16(torch_module):
        return DTypeSelection(
            device="cuda",
            dtype_name="bfloat16",
            use_bf16=True,
            use_fp16=False,
        )
    return DTypeSelection(
        device="cuda",
        dtype_name="float16",
        use_bf16=False,
        use_fp16=True,
    )


def resolve_training_dtype(torch_module: Any, policy: str) -> DTypeSelection:
    automatic = select_training_dtype(torch_module)
    if policy == "auto":
        return automatic
    if automatic.device != "cuda":
        raise StudentTrainingEnvironmentError(
            f"Requested {policy} compute dtype requires CUDA; current device is CPU"
        )
    if policy == "bf16":
        if not cuda_has_native_bf16(torch_module):
            raise StudentTrainingEnvironmentError(
                "BF16 was requested but this CUDA GPU lacks native BF16 support"
            )
        return DTypeSelection("cuda", "bfloat16", True, False)
    if policy == "fp16":
        return DTypeSelection("cuda", "float16", False, True)
    raise StudentTrainingEnvironmentError(f"Unsupported compute dtype policy: {policy!r}")


def validate_lora_target_modules(model: Any, target_modules: list[str]) -> dict[str, int]:
    configured = set(target_modules)
    matches = {target: 0 for target in target_modules}
    for name, _module in model.named_modules():
        leaf_name = name.rsplit(".", maxsplit=1)[-1]
        if leaf_name in configured:
            matches[leaf_name] += 1
    missing = sorted(name for name, count in matches.items() if count == 0)
    if missing:
        raise StudentTrainingEnvironmentError(
            f"Configured LoRA target modules do not exist in the model: {missing}"
        )
    if not sum(matches.values()):
        raise StudentTrainingEnvironmentError("No LoRA target modules matched the model")
    return matches


def load_lora_model(
    config: StudentSFTExperimentConfig,
) -> tuple[Any, Any, DTypeSelection, dict[str, int]]:
    """Load Qwen and attach PEFT adapters; QLoRA never silently falls back."""
    try:
        import torch
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    except ImportError as exc:
        raise StudentTrainingEnvironmentError(
            "Student training dependencies are unavailable; install the student extra"
        ) from exc

    dtype = resolve_training_dtype(torch, config.quantization.compute_dtype)
    if config.quantization.enabled and dtype.device != "cuda":
        raise StudentTrainingEnvironmentError(
            "4-bit QLoRA requires a CUDA GPU with bitsandbytes. Set quantization.enabled=false "
            "explicitly for non-quantized LoRA."
        )
    torch_dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[dtype.dtype_name]
    model_kwargs: dict[str, Any] = {
        "revision": config.model.revision,
        "torch_dtype": torch_dtype,
    }
    if config.quantization.enabled:
        try:
            import bitsandbytes  # noqa: F401
        except ImportError as exc:
            raise StudentTrainingEnvironmentError(
                "bitsandbytes is required for configured 4-bit QLoRA"
            ) from exc
        model_kwargs.update(
            {
                "device_map": "auto",
                "quantization_config": BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type=config.quantization.quant_type,
                    bnb_4bit_use_double_quant=config.quantization.double_quant,
                    bnb_4bit_compute_dtype=torch_dtype,
                ),
            }
        )
    tokenizer = AutoTokenizer.from_pretrained(
        config.model.name_or_path,
        revision=config.model.revision,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(config.model.name_or_path, **model_kwargs)
    matches = validate_lora_target_modules(model, config.lora.target_modules)
    if config.quantization.enabled:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=config.training.gradient_checkpointing,
        )
    lora_config = LoraConfig(
        r=config.lora.r,
        lora_alpha=config.lora.alpha,
        lora_dropout=config.lora.dropout,
        target_modules=config.lora.target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    if not any(parameter.requires_grad for parameter in model.parameters()):
        raise StudentTrainingEnvironmentError("PEFT attached zero trainable LoRA parameters")
    if config.training.gradient_checkpointing:
        model.config.use_cache = False
    return model, tokenizer, dtype, matches
