# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Per-channel weight-only INT8 (W8A16) quantization for LoopMap trunk linears.

Quantizes ``nn.Linear`` and ``LinearKMaskedBias`` weights inside
``image_encoder`` and ``aggregator`` to symmetric per-output-channel ``int8``
weights plus ``float32`` scales (~3.30 GiB -> ~0.83 GiB for trunk linears,
bringing total resident model weights from 4.27 GiB to 1.81 GiB). Sensitive
physical-quantity layers (``patch_embed.proj``, ``token_fusion``,
``camera_head``, ``dense_head``, norms, and special tokens) stay in full
``float32``.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from loopmap.models._device import (
    device_context,
    device_supports_bf16,
    is_rocm_device,
    is_xpu_available,
)

from .accelerated.config import triton_is_usable
from .layers.attention import LinearKMaskedBias

W8_WEIGHT_BUF = "_w8_weight"
W8_SCALE_BUF = "_w8_scale"
W8_BIAS_BF16_BUF = "_w8_bias_bf16"
W8_BIAS_SIG_ATTR = "_w8_bias_sig"
W8_BIAS_FP16_BUF = "_w8_bias_fp16"
W8_BIAS_FP16_SIG_ATTR = "_w8_bias_fp16_sig"

_QUANTIZABLE_LINEAR_TYPES = (nn.Linear, LinearKMaskedBias)


@lru_cache(maxsize=1)
def _get_triton_dequant_kernel() -> tuple[Any, Any]:
    import triton
    import triton.language as tl

    @triton.jit
    def _dequant_w8_2d_kernel(
        W_Q,
        W_SCALE,
        W_OUT,
        N,
        K,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        rn = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
        rk = tl.program_id(1) * BLOCK_K + tl.arange(0, BLOCK_K)
        mn = rn < N
        mk = rk < K
        mask = mn[:, None] & mk[None, :]
        offs = rn[:, None].to(tl.int64) * K + rk[None, :].to(tl.int64)
        wq = tl.load(W_Q + offs, mask=mask, other=0).to(tl.float32)
        ws = tl.load(W_SCALE + rn.to(tl.int64), mask=mn, other=0.0).to(
            tl.float32
        )
        tl.store(
            W_OUT + offs,
            (wq * ws[:, None]).to(W_OUT.dtype.element_ty),
            mask=mask,
        )

    return triton, _dequant_w8_2d_kernel


def _safe_tensor_version(tensor: Tensor) -> int | None:
    return None if tensor.is_inference() else tensor._version


def masked_linear_bias(linear: nn.Linear) -> Tensor | None:
    """Return ``linear.bias`` after applying ``bias_mask`` if present."""
    if linear.bias is None:
        return None
    mask = getattr(linear, "bias_mask", None)
    if mask is None:
        return linear.bias
    return linear.bias * mask.to(linear.bias.dtype)


def _bias_signature(linear: nn.Linear) -> tuple[object, ...]:
    bias = linear.bias
    mask = getattr(linear, "bias_mask", None)
    return (
        None
        if bias is None
        else (bias.data_ptr(), _safe_tensor_version(bias), bias.device),
        None
        if mask is None
        else (mask.data_ptr(), _safe_tensor_version(mask), mask.device),
    )


def _triton_supports_dequant(device: torch.device, dtype: torch.dtype) -> bool:
    if dtype not in (torch.bfloat16, torch.float16):
        return False
    if device.type == "cuda":
        if not torch.cuda.is_available():
            return False
        if is_rocm_device(device):
            if dtype == torch.bfloat16 and not device_supports_bf16(device):
                return False
            return triton_is_usable(device)
        idx = (
            torch.cuda.current_device()
            if device.index is None
            else device.index
        )
        major, _ = torch.cuda.get_device_capability(idx)
        if dtype == torch.bfloat16 and major < 8:
            return False
        if dtype == torch.float16 and major < 7:
            return False
        return triton_is_usable(device)
    if device.type == "xpu" and is_xpu_available():
        if dtype == torch.bfloat16 and not device_supports_bf16(device):
            return False
        return triton_is_usable(device)
    return False


def _dequantize_int8_rows(
    w_q: Tensor, w_scale: Tensor, dtype: torch.dtype
) -> Tensor:
    n_rows, k_cols = w_q.shape
    if (
        _triton_supports_dequant(w_q.device, dtype)
        and w_q.is_contiguous()
        and w_scale.is_contiguous()
    ):
        try:
            triton_mod, kernel = _get_triton_dequant_kernel()
            with device_context(w_q.device):
                out = torch.empty(
                    (n_rows, k_cols), device=w_q.device, dtype=dtype
                )
                block_n = 16
                block_k = 256
                grid = (
                    triton_mod.cdiv(n_rows, block_n),
                    triton_mod.cdiv(k_cols, block_k),
                )
                kernel[grid](
                    w_q,
                    w_scale,
                    out,
                    n_rows,
                    k_cols,
                    BLOCK_N=block_n,
                    BLOCK_K=block_k,
                    num_warps=4,
                )
                return out
        except Exception:
            pass
    return (w_q.to(torch.float32) * w_scale.unsqueeze(1)).to(dtype)


class W8A16Linear(nn.Linear):
    """``nn.Linear`` storing per-channel ``int8`` weights in buffers."""

    _w8_weight: Tensor
    _w8_scale: Tensor

    def _apply(self, fn: Any, recurse: bool = True) -> W8A16Linear:
        super()._apply(fn, recurse=recurse)
        w_buf = self._buffers.get(W8_WEIGHT_BUF)
        if w_buf is not None and w_buf.dtype != torch.int8:
            self._buffers[W8_WEIGHT_BUF] = w_buf.to(torch.int8)
        s_buf = self._buffers.get(W8_SCALE_BUF)
        if s_buf is not None and s_buf.dtype != torch.float32:
            self._buffers[W8_SCALE_BUF] = s_buf.to(torch.float32)
        b_buf = self._buffers.get(W8_BIAS_BF16_BUF)
        if b_buf is not None and b_buf.dtype != torch.bfloat16:
            self._buffers[W8_BIAS_BF16_BUF] = b_buf.to(torch.bfloat16)
        b16_buf = self._buffers.get(W8_BIAS_FP16_BUF)
        if b16_buf is not None and b16_buf.dtype != torch.float16:
            self._buffers[W8_BIAS_FP16_BUF] = b16_buf.to(torch.float16)
        return self

    def dequantize_weight(
        self, dtype: torch.dtype, *, out_rows: int | None = None
    ) -> Tensor:
        """Dequantize all rows (or ``[:out_rows]``) into ``dtype``."""
        w_q = (
            self._w8_weight if out_rows is None else self._w8_weight[:out_rows]
        )
        w_s = self._w8_scale if out_rows is None else self._w8_scale[:out_rows]
        return _dequantize_int8_rows(w_q, w_s, dtype)

    def cached_bf16_bias(self, *, out_rows: int | None = None) -> Tensor | None:
        """Return validated ``bfloat16`` masked bias (or ``[:out_rows]``)."""
        if self.bias is None:
            return None
        sig = _bias_signature(self)
        cached = self._buffers.get(W8_BIAS_BF16_BUF)
        if (
            cached is None
            or getattr(self, W8_BIAS_SIG_ATTR, None) != sig
            or cached.device != self._w8_weight.device
        ):
            bias = masked_linear_bias(self)
            cached = (
                None
                if bias is None
                else bias.detach()
                .to(device=self._w8_weight.device, dtype=torch.bfloat16)
                .contiguous()
            )
            self.register_buffer(W8_BIAS_BF16_BUF, cached, persistent=False)
            setattr(self, W8_BIAS_SIG_ATTR, sig)
        if cached is None or out_rows is None:
            return cached
        return cached[:out_rows]

    def cached_bias(
        self, dtype: torch.dtype, *, out_rows: int | None = None
    ) -> Tensor | None:
        """Return validated masked bias in ``dtype`` (or ``[:out_rows]``)."""
        if self.bias is None:
            return None
        if dtype == torch.bfloat16:
            return self.cached_bf16_bias(out_rows=out_rows)
        if dtype == torch.float16:
            sig = _bias_signature(self)
            cached = self._buffers.get(W8_BIAS_FP16_BUF)
            if (
                cached is None
                or getattr(self, W8_BIAS_FP16_SIG_ATTR, None) != sig
                or cached.device != self._w8_weight.device
            ):
                bias = masked_linear_bias(self)
                cached = (
                    None
                    if bias is None
                    else bias.detach()
                    .to(device=self._w8_weight.device, dtype=torch.float16)
                    .contiguous()
                )
                self.register_buffer(W8_BIAS_FP16_BUF, cached, persistent=False)
                setattr(self, W8_BIAS_FP16_SIG_ATTR, sig)
            if cached is None or out_rows is None:
                return cached
            return cached[:out_rows]
        bias = masked_linear_bias(self)
        if bias is None:
            return None
        sliced = bias if out_rows is None else bias[:out_rows]
        return sliced.to(dtype)

    def forward(self, input: Tensor) -> Tensor:
        dev_type = input.device.type
        if torch.is_autocast_enabled(dev_type):
            compute_dtype = torch.get_autocast_dtype(dev_type)
        else:
            compute_dtype = (
                input.dtype if input.is_floating_point() else torch.float32
            )
        x = input.to(compute_dtype) if input.dtype != compute_dtype else input
        w = self.dequantize_weight(compute_dtype)
        b = self.cached_bias(compute_dtype)
        return F.linear(x, w, b)

    def _save_to_state_dict(
        self, destination: dict[str, Any], prefix: str, keep_vars: bool
    ) -> None:
        super()._save_to_state_dict(destination, prefix, keep_vars)
        reconstructed = self._w8_weight.detach().to(
            torch.float32
        ) * self._w8_scale.detach().unsqueeze(1)
        destination[prefix + "weight"] = (
            nn.Parameter(reconstructed, requires_grad=False)
            if keep_vars
            else reconstructed
        )

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        weight_key = prefix + "weight"
        if weight_key not in state_dict:
            for attr in (
                W8_BIAS_BF16_BUF,
                W8_BIAS_FP16_BUF,
            ):
                self._buffers.pop(attr, None)
                self.__dict__.pop(attr, None)
            self.__dict__.pop(W8_BIAS_SIG_ATTR, None)
            self.__dict__.pop(W8_BIAS_FP16_SIG_ATTR, None)
            saved_param = self._parameters.pop("weight", None)
            try:
                super()._load_from_state_dict(
                    state_dict,
                    prefix,
                    local_metadata,
                    strict,
                    missing_keys,
                    unexpected_keys,
                    error_msgs,
                )
            finally:
                if saved_param is not None:
                    self._parameters["weight"] = saved_param
            missing_keys.append(weight_key)
            return

        fallback_weight = self.dequantize_weight(torch.float32)
        orig_cls = self.__dict__.pop("_w8_orig_class", None)
        if orig_cls is None:
            orig_cls = (
                LinearKMaskedBias
                if isinstance(self, LinearKMaskedBias)
                else nn.Linear
            )
        for attr in (
            W8_WEIGHT_BUF,
            W8_SCALE_BUF,
            W8_BIAS_BF16_BUF,
            W8_BIAS_FP16_BUF,
        ):
            self._buffers.pop(attr, None)
            self.__dict__.pop(attr, None)
        self.__dict__.pop(W8_BIAS_SIG_ATTR, None)
        self.__dict__.pop(W8_BIAS_FP16_SIG_ATTR, None)
        self.__class__ = orig_cls
        self.weight = nn.Parameter(fallback_weight)
        before_err_count = len(error_msgs)
        orig_cls._load_from_state_dict(
            self,
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
        if len(error_msgs) == before_err_count:
            quantize_linear_module_w8a16(self, target_device=self.weight.device)


class W8A16LinearKMaskedBias(W8A16Linear, LinearKMaskedBias):
    """W8A16 variant preserving :class:`LinearKMaskedBias` ``isinstance``."""


def has_w8a16_weights(module: nn.Module) -> bool:
    """Return whether ``module`` contains any :class:`W8A16Linear` layer."""
    return any(isinstance(sub, W8A16Linear) for sub in module.modules())


def quantize_linear_module_w8a16(
    linear: nn.Linear, *, target_device: torch.device | None = None
) -> None:
    """Convert ``linear`` in place into a :class:`W8A16Linear`."""
    if (
        isinstance(linear, W8A16Linear)
        or type(linear) not in _QUANTIZABLE_LINEAR_TYPES
        or linear.weight.numel() == 0
    ):
        return
    with torch.no_grad():
        dev = linear.weight.device if target_device is None else target_device
        w_f32 = linear.weight.detach().to(device=dev, dtype=torch.float32)
        absmax = w_f32.abs().amax(dim=1).clamp_min(1e-8)
        w_scale = (absmax / 127.0).contiguous()
        w_i8 = (
            torch.round(w_f32 * (127.0 / absmax[:, None]))
            .clamp(-127.0, 127.0)
            .to(torch.int8)
            .contiguous()
        )
        del w_f32, absmax

        for attr in (
            "_cached_w_bf16",
            "_cached_b_bf16",
            "_cached_qw_bf16",
            "_cached_qb_bf16",
            "_loopmap_acc_w_bf16",
            "_loopmap_acc_b_bf16",
            "_loopmap_acc_qw_bf16",
            "_loopmap_acc_qb_bf16",
        ):
            linear._buffers.pop(attr, None)
            linear.__dict__.pop(attr, None)
        linear.__dict__.pop("_cached_sig", None)
        linear.__dict__.pop("_loopmap_acc_cache_sig", None)

        orig_cls = type(linear)
        linear.weight = nn.Parameter(
            torch.empty(0, device=dev, dtype=linear.weight.dtype),
            requires_grad=False,
        )
        linear.register_buffer(W8_WEIGHT_BUF, w_i8, persistent=False)
        linear.register_buffer(W8_SCALE_BUF, w_scale, persistent=False)
        linear.__dict__["_w8_orig_class"] = orig_cls
        linear.__class__ = (
            W8A16LinearKMaskedBias
            if orig_cls is LinearKMaskedBias
            else W8A16Linear
        )


def ensure_w8a16_module(
    module: nn.Module, *, target_device: torch.device | None = None
) -> None:
    """Quantize standard ``nn.Linear`` submodules inside ``module`` to W8A16."""
    for sub in module.modules():
        if type(sub) in _QUANTIZABLE_LINEAR_TYPES:
            quantize_linear_module_w8a16(sub, target_device=target_device)


def ensure_w8a16_trunk_weights(
    model: nn.Module, *, target_device: torch.device | None = None
) -> None:
    """Quantize ``image_encoder`` and ``aggregator`` linears on ``model``."""
    for trunk_name in ("image_encoder", "aggregator"):
        trunk = getattr(model, trunk_name, None)
        if isinstance(trunk, nn.Module):
            ensure_w8a16_module(trunk, target_device=target_device)
