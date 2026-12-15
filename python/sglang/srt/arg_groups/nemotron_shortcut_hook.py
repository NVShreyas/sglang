from __future__ import annotations

import logging
from typing import Any, Optional

from sglang.srt.arg_groups.model_override_base import (
    model_config_of,
    resolved_view,
    resolving_view,
)
from sglang.srt.arg_groups.overrides import declare_resolution
from sglang.srt.configs.nemotron_shortcut import TEXT_MODEL_TYPE
from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

# Largest attention-TP group of the sharded attention exchange, and the KV page
# the K/V cache is sharded by (one SDSA index-key page).
MAX_DCP_SIZE = 4
SDSA_PAGE_SIZE = 64

_NVFP4_QUANTIZATIONS = ("modelopt_fp4", "modelopt_mixed")
_CUTEDSL_QUANTIZATIONS = (*_NVFP4_QUANTIZATIONS, "mxfp8")


def apply_nemotron_shortcut_launch_defaults(server_args: Any) -> None:
    """Defaults that serve the checkpoint without backend flags; explicit flags
    take precedence."""
    model_config = model_config_of(server_args)
    if model_config.hf_text_config.model_type != TEXT_MODEL_TYPE:
        return
    cfg = resolving_view(server_args)
    defaults = {}
    quantization = cfg.quantization
    if quantization is None and not cfg._quantization_explicitly_unset:
        # The CuTe-DSL MoE check runs before the checkpoint's quantization is
        # detected, so resolve it here.
        quantization = model_config.quantization
        if quantization is not None:
            defaults["quantization"] = quantization
    moe_runner_backend = cfg.moe_runner_backend
    if moe_runner_backend == "auto":
        # The experts' soft-clamped squared ReLU runs on CuTe-DSL (quantized) or
        # Triton (BF16); auto would pick flashinfer_trtllm, which lacks it.
        moe_runner_backend = (
            "flashinfer_cutedsl" if quantization in _CUTEDSL_QUANTIZATIONS else "triton"
        )
        defaults["moe_runner_backend"] = moe_runner_backend
    if cfg.speculative_algorithm is not None:
        defaults.update(_mtp_defaults(cfg, model_config.hf_text_config))
    if defaults:
        declare_resolution(server_args, "nemotron_shortcut_launch_defaults", **defaults)
        logger.info("Nemotron Shortcut launch defaults: %s", defaults)
    _default_per_token_activation(moe_runner_backend, quantization)


def shards_kv_over_dcp(server_args: Any) -> bool:
    """Whether ``--dcp-size > 1`` is served by Nemotron Shortcut's own sharding.

    The model shards over the attention-TP group (page ``p`` of the KV slots is
    owned by rank ``p % world``) with its own symmetric-memory exchange, so none
    of the generic decode-context-parallel machinery (DCP group, widened allocator
    and radix pages, cyclic KV layout) is used for it."""
    if resolving_view(server_args).dcp_size <= 1:
        return False
    return model_config_of(server_args).hf_text_config.model_type == TEXT_MODEL_TYPE


def validate_dcp_launch(
    *,
    dcp_size: int,
    attn_tp_size: int,
    attn_dp_size: int,
    disaggregation_mode: str,
    enable_hisparse: bool,
    decode_select: bool,
    sdsa: bool,
    page_size: int,
    speculative_algorithm: Optional[str],
    speculative_num_steps: Optional[int],
) -> None:
    """Startup checks for ``--dcp-size > 1`` on Nemotron Shortcut."""
    if dcp_size <= 1:
        return
    if not sdsa:
        raise ValueError(
            "--dcp-size > 1 needs SDSA attention; this Nemotron Shortcut "
            "checkpoint uses dense attention."
        )
    if dcp_size != attn_tp_size:
        raise ValueError(
            f"--dcp-size {dcp_size} must equal the attention-TP size "
            f"({attn_tp_size}) for Nemotron Shortcut: it shards over the whole "
            "attention-TP group (the generic --dcp-size also allows any divisor "
            "of --tp-size)."
        )
    if dcp_size & (dcp_size - 1):
        raise ValueError(
            f"--dcp-size {dcp_size} must be a power of two (2, 4 or 8) for "
            "Nemotron Shortcut."
        )
    if dcp_size > MAX_DCP_SIZE:
        raise ValueError(
            f"--dcp-size {dcp_size} is above {MAX_DCP_SIZE}, the largest group the "
            "sharded attention exchange supports."
        )
    if page_size != SDSA_PAGE_SIZE:
        raise ValueError(
            f"--dcp-size > 1 needs --page-size {SDSA_PAGE_SIZE} for Nemotron "
            f"Shortcut (got {page_size}): the K/V cache is sharded by page."
        )
    if attn_dp_size != 1:
        raise ValueError(
            "--dcp-size > 1 does not support attention data parallelism "
            "(--attn-dp-size > 1) for Nemotron Shortcut."
        )
    if disaggregation_mode != "null":
        raise ValueError(
            "--dcp-size > 1 does not support PD disaggregation for Nemotron Shortcut."
        )
    if enable_hisparse:
        raise ValueError(
            "--dcp-size > 1 does not support --enable-hisparse for Nemotron Shortcut."
        )
    if speculative_algorithm is not None and speculative_num_steps != 1:
        raise ValueError(
            "--dcp-size > 1 with speculative decoding needs --speculative-num-steps 1 "
            "for Nemotron Shortcut: the sharded draft layer does not run several "
            f"draft steps yet (got {speculative_num_steps})."
        )
    if not decode_select:
        raise ValueError(
            "--dcp-size > 1 needs SGLANG_NEMOTRON_SHORTCUT_SDSA_DECODE_SELECT=1: "
            "the sharded Top-K select extends the fused decode select."
        )


def check_nemotron_shortcut_server_args(server_args: Any) -> None:
    """`check_server_args` for Nemotron Shortcut (a no-op for other models)."""
    cfg = resolved_view(server_args)
    if not shards_kv_over_dcp(server_args):
        return
    from sglang.srt.configs.nemotron_shortcut import sdsa_index_head_dim
    from sglang.srt.runtime_context import derive_attn_tp_size

    hf_config = model_config_of(server_args).hf_config
    validate_dcp_launch(
        dcp_size=cfg.dcp_size,
        attn_tp_size=derive_attn_tp_size(
            tp_size=cfg.tp_size,
            attn_cp_size=cfg.attn_cp_size,
            attn_dp_size=cfg.attn_dp_size,
        ),
        attn_dp_size=cfg.attn_dp_size,
        disaggregation_mode=cfg.disaggregation_mode,
        enable_hisparse=cfg.enable_hisparse,
        decode_select=envs.SGLANG_NEMOTRON_SHORTCUT_SDSA_DECODE_SELECT.get(),
        sdsa=sdsa_index_head_dim(hf_config) is not None,
        page_size=cfg.page_size,
        speculative_algorithm=cfg.speculative_algorithm,
        speculative_num_steps=cfg.speculative_num_steps,
    )


def _mtp_defaults(cfg: Any, text_config: Any) -> dict:
    """The MTP head ships in the target checkpoint, unquantized, with one
    repeated layer trained for num_nextn_predict_layers chain steps."""
    defaults = {}
    if cfg.speculative_draft_model_path is None:
        defaults["speculative_draft_model_path"] = cfg.model_path
    if cfg.speculative_moe_runner_backend is None:
        defaults["speculative_moe_runner_backend"] = "triton"
    if (
        cfg.speculative_num_steps is None
        and cfg.speculative_eagle_topk is None
        and cfg.speculative_num_draft_tokens is None
    ):
        steps = text_config.num_nextn_predict_layers
        defaults.update(
            speculative_num_steps=steps,
            speculative_eagle_topk=1,
            speculative_num_draft_tokens=steps + 1,
        )
    return defaults


def _default_per_token_activation(moe_runner_backend: str, quantization) -> None:
    """Per-token NVFP4 activation scales for the experts on CuTe-DSL MoE; an
    explicit SGLANG_FLASHINFER_NVFP4_PER_TOKEN_ACTIVATION takes precedence."""
    if (
        moe_runner_backend != "flashinfer_cutedsl"
        or quantization not in _NVFP4_QUANTIZATIONS
        or envs.SGLANG_FLASHINFER_NVFP4_PER_TOKEN_ACTIVATION.is_set()
    ):
        return
    # The checkpoint calibrated the down_proj input scale on router-weighted
    # activations; FlashInfer applies the router weight after GEMM2, so a
    # static scale can saturate.
    envs.SGLANG_FLASHINFER_NVFP4_PER_TOKEN_ACTIVATION.set(True)
    logger.info(
        "Nemotron Shortcut NVFP4 experts on flashinfer_cutedsl: "
        "SGLANG_FLASHINFER_NVFP4_PER_TOKEN_ACTIVATION=True"
    )
