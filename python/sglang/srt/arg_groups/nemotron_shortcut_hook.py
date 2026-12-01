from __future__ import annotations

import logging
from typing import Any

from sglang.srt.arg_groups.model_override_base import model_config_of, resolving_view
from sglang.srt.configs.nemotron_shortcut import TEXT_MODEL_TYPE
from sglang.srt.environ import envs

logger = logging.getLogger(__name__)


def apply_nemotron_shortcut_env_defaults(server_args: Any) -> None:
    """Per-token NVFP4 activation scales for the experts on CuTe-DSL MoE; an
    explicit SGLANG_FLASHINFER_NVFP4_PER_TOKEN_ACTIVATION takes precedence."""
    cfg = resolving_view(server_args)
    if (
        cfg.moe_runner_backend != "flashinfer_cutedsl"
        or envs.SGLANG_FLASHINFER_NVFP4_PER_TOKEN_ACTIVATION.is_set()
    ):
        return
    model_config = model_config_of(server_args)
    if model_config.hf_text_config.model_type != TEXT_MODEL_TYPE:
        return
    if model_config.quantization not in ("modelopt_fp4", "modelopt_mixed"):
        return
    # The checkpoint calibrated the down_proj input scale on router-weighted
    # activations; FlashInfer applies the router weight after GEMM2, so a
    # static scale can saturate.
    envs.SGLANG_FLASHINFER_NVFP4_PER_TOKEN_ACTIVATION.set(True)
    logger.info(
        "Nemotron Shortcut NVFP4 experts on flashinfer_cutedsl: "
        "SGLANG_FLASHINFER_NVFP4_PER_TOKEN_ACTIVATION=True"
    )
