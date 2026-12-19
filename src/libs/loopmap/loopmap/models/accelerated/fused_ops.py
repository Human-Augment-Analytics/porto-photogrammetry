# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Fused Triton normalization, RoPE, MLP, and FlashAttention/SDPA dispatch."""

from __future__ import annotations

from functools import lru_cache

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.attention import SDPBackend, sdpa_kernel

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU/macOS/Windows without Triton
    from types import SimpleNamespace

    triton = SimpleNamespace(  # type: ignore[assignment]
        jit=lambda fn=None, **_kw: fn if fn is not None else (lambda f: f),
        cdiv=lambda a, b: (a + b - 1) // b,
    )
    tl = SimpleNamespace(constexpr=lambda x=None: x)  # type: ignore[assignment]

from loopmap.models._device import (
    device_context,
    is_nvidia_cuda_device,
    normalize_device,
)
from loopmap.models.memory_efficient_inference import (
    MemoryEfficientInference,
    _frame_tiles,
)
from loopmap.models.weight_quantization import W8A16Linear, masked_linear_bias

NORM_ROW_BLOCK = 4
RESIDUAL_ROW_BLOCK = 8
FUSED_RES_NORM_ROW_BLOCK = 8
HEAD_ROW_BLOCK = 64
GELU_BLOCK = 4096
GELU_WARPS = 8
NUM_WARPS = 4
UNFRAMED_ROWS = 1 << 30
INVERSE_SQRT_TWO = tl.constexpr(0.7071067811865476)

CACHED_W_ATTR = "_loopmap_acc_w_bf16"
CACHED_B_ATTR = "_loopmap_acc_b_bf16"
CACHED_QW_ATTR = "_loopmap_acc_qw_bf16"
CACHED_QB_ATTR = "_loopmap_acc_qb_bf16"
CACHED_SIG_ATTR = "_loopmap_acc_cache_sig"

CUTE_FA_WORK_THRESHOLD = 4_000_000


@lru_cache(maxsize=8)
def _probe_flash_backends(device_index: int) -> tuple[int, bool, bool]:
    """Return ``(sm_major, has_flash_attn_cute, has_flash_attn)``."""
    major, _ = torch.cuda.get_device_capability(device_index)
    if major < 8:
        return major, False, False
    has_cute = False
    has_fa = False
    try:
        import flash_attn.cute as fac

        has_cute = hasattr(fac, "flash_attn_func")
    except Exception:
        has_cute = False
    try:
        import flash_attn as fa

        has_fa = hasattr(fa, "flash_attn_func")
    except Exception:
        has_fa = False
    return major, has_cute, has_fa


def scaled_dot_product_attention_bthd(
    q_bthd: Tensor, k_bthd: Tensor, v_bthd: Tensor
) -> Tensor:
    """Dense attention on contiguous ``(B, T, H, D)`` tensors, returning
    contiguous ``(B * T_q, H * D)`` without extra layout copies."""
    batch_size, seq_q, num_heads, head_dim = q_bthd.shape
    seq_kv = k_bthd.shape[1]
    channels = num_heads * head_dim
    if not is_nvidia_cuda_device(q_bthd.device):
        out = F.scaled_dot_product_attention(
            q_bthd.transpose(1, 2),
            k_bthd.transpose(1, 2),
            v_bthd.transpose(1, 2),
        )
        return out.transpose(1, 2).reshape(-1, channels)

    dev_idx = 0 if q_bthd.device.index is None else q_bthd.device.index
    major, has_cute, has_fa = _probe_flash_backends(dev_idx)

    if major < 8:
        orig_dtype = q_bthd.dtype
        q16 = (
            q_bthd.to(torch.float16) if orig_dtype == torch.bfloat16 else q_bthd
        )
        k16 = (
            k_bthd.to(torch.float16) if orig_dtype == torch.bfloat16 else k_bthd
        )
        v16 = (
            v_bthd.to(torch.float16) if orig_dtype == torch.bfloat16 else v_bthd
        )
        with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
            out16 = F.scaled_dot_product_attention(
                q16.transpose(1, 2),
                k16.transpose(1, 2),
                v16.transpose(1, 2),
            )
        return out16.transpose(1, 2).to(orig_dtype).reshape(-1, channels)

    work = batch_size * seq_q * seq_kv
    if work >= CUTE_FA_WORK_THRESHOLD and head_dim in (64, 128):
        if has_cute and major >= 9:
            try:
                import flash_attn.cute as fac

                out_cute = fac.flash_attn_func(q_bthd, k_bthd, v_bthd)
                if isinstance(out_cute, tuple):
                    out_cute = out_cute[0]
                return out_cute.view(-1, channels)
            except Exception:
                pass
        if has_fa:
            try:
                import flash_attn as fa

                return fa.flash_attn_func(q_bthd, k_bthd, v_bthd).view(
                    -1, channels
                )
            except Exception:
                pass

    out_sdpa = F.scaled_dot_product_attention(
        q_bthd.transpose(1, 2),
        k_bthd.transpose(1, 2),
        v_bthd.transpose(1, 2),
    ).transpose(1, 2)
    return out_sdpa.reshape(-1, channels)


def _linear_cache_signature(linear: nn.Linear) -> tuple[object, ...]:
    weight = linear.weight
    bias = linear.bias
    mask = getattr(linear, "bias_mask", None)
    w_ver = None if weight.is_inference() else weight._version
    b_ver = None if bias is None or bias.is_inference() else bias._version
    m_ver = None if mask is None or mask.is_inference() else mask._version
    return (
        weight.data_ptr(),
        w_ver,
        weight.device,
        None if bias is None else (bias.data_ptr(), b_ver),
        None if mask is None else (mask.data_ptr(), m_ver),
    )


def _refresh_linear_bf16(
    linear: nn.Linear, dtype: torch.dtype = torch.bfloat16
) -> None:
    sig = (dtype, *_linear_cache_signature(linear))
    cached_w = getattr(linear, CACHED_W_ATTR, None)
    if (
        cached_w is not None
        and getattr(linear, CACHED_SIG_ATTR, None) == sig
        and cached_w.device == linear.weight.device
    ):
        return
    with torch.no_grad():
        w_bf16 = linear.weight.to(dtype).contiguous()
        bias = masked_linear_bias(linear)
        b_bf16 = None if bias is None else bias.to(dtype).contiguous()
        linear.register_buffer(CACHED_W_ATTR, w_bf16, persistent=False)
        linear.register_buffer(CACHED_B_ATTR, b_bf16, persistent=False)
        if linear.out_features == 3 * linear.in_features:
            dim = linear.in_features
            linear.register_buffer(
                CACHED_QW_ATTR, w_bf16[:dim].contiguous(), persistent=False
            )
            linear.register_buffer(
                CACHED_QB_ATTR,
                None if b_bf16 is None else b_bf16[:dim].contiguous(),
                persistent=False,
            )
        setattr(linear, CACHED_SIG_ATTR, sig)


def ensure_bf16_linear_cache(
    module: nn.Module,
    *,
    enabled: bool,
    dtype: torch.dtype = torch.bfloat16,
) -> None:
    """Populate or clear cached low-precision weights on ``nn.Linear``."""
    if not enabled:
        clear_bf16_linear_cache(module)
        return
    for sub in module.modules():
        if (
            isinstance(sub, nn.Linear)
            and not isinstance(sub, W8A16Linear)
            and sub.weight.numel() > 0
            and sub.weight.device.type in ("cuda", "xpu")
        ):
            _refresh_linear_bf16(sub, dtype)


def clear_bf16_linear_cache(module: nn.Module) -> None:
    """Remove cached BF16 weights from ``nn.Linear`` submodules."""
    for sub in module.modules():
        if isinstance(sub, nn.Linear):
            for attr in (
                CACHED_W_ATTR,
                CACHED_B_ATTR,
                CACHED_QW_ATTR,
                CACHED_QB_ATTR,
            ):
                sub._buffers.pop(attr, None)
                sub.__dict__.pop(attr, None)
            sub.__dict__.pop(CACHED_SIG_ATTR, None)


def linear_bf16(x_bf16: Tensor, linear: nn.Linear) -> Tensor:
    """Apply ``linear`` in ``x_bf16.dtype`` using W8A16 or validated cache."""
    if isinstance(linear, W8A16Linear):
        w = linear.dequantize_weight(x_bf16.dtype)
        b = linear.cached_bias(x_bf16.dtype)
        return F.linear(x_bf16, w, b)
    if CACHED_W_ATTR in linear._buffers:
        expected_sig = (x_bf16.dtype, *_linear_cache_signature(linear))
        if getattr(linear, CACHED_SIG_ATTR, None) != expected_sig:
            _refresh_linear_bf16(linear, x_bf16.dtype)
        weight = linear._buffers.get(CACHED_W_ATTR)
        if weight is not None and weight.device == x_bf16.device:
            return F.linear(x_bf16, weight, linear._buffers.get(CACHED_B_ATTR))
    if torch.is_autocast_enabled(x_bf16.device.type):
        return linear(x_bf16)
    bias = masked_linear_bias(linear)
    return F.linear(
        x_bf16,
        linear.weight.to(x_bf16.dtype),
        None if bias is None else bias.to(x_bf16.dtype),
    )


def q_linear_bf16(x_bf16: Tensor, qkv: nn.Linear, channels: int) -> Tensor:
    """Project only the query rows ``[:channels]`` of ``qkv``."""
    if isinstance(qkv, W8A16Linear):
        w = qkv.dequantize_weight(x_bf16.dtype, out_rows=channels)
        b = qkv.cached_bias(x_bf16.dtype, out_rows=channels)
        return F.linear(x_bf16, w, b)
    if CACHED_QW_ATTR in qkv._buffers:
        expected_sig = (x_bf16.dtype, *_linear_cache_signature(qkv))
        if getattr(qkv, CACHED_SIG_ATTR, None) != expected_sig:
            _refresh_linear_bf16(qkv, x_bf16.dtype)
        q_weight = qkv._buffers.get(CACHED_QW_ATTR)
        if q_weight is not None and q_weight.device == x_bf16.device:
            return F.linear(x_bf16, q_weight, qkv._buffers.get(CACHED_QB_ATTR))
    bias = masked_linear_bias(qkv)
    if torch.is_autocast_enabled(x_bf16.device.type):
        return F.linear(
            x_bf16,
            qkv.weight[:channels],
            None if bias is None else bias[:channels],
        )
    return F.linear(
        x_bf16,
        qkv.weight[:channels].to(x_bf16.dtype),
        None if bias is None else bias[:channels].to(x_bf16.dtype),
    )


@triton.jit
def _layer_norm_halves(low, high, WEIGHT, BIAS, eps, D: tl.constexpr):
    half_dims = tl.arange(0, D // 2)
    mean = (tl.sum(low, 1) + tl.sum(high, 1)) / D
    low = low - mean[:, None]
    high = high - mean[:, None]
    inv_std = 1.0 / tl.sqrt(
        (tl.sum(low * low, 1) + tl.sum(high * high, 1)) / D + eps
    )
    low = (
        low * inv_std[:, None] * tl.load(WEIGHT + half_dims)[None, :]
        + tl.load(BIAS + half_dims)[None, :]
    )
    high = (
        high * inv_std[:, None] * tl.load(WEIGHT + D // 2 + half_dims)[None, :]
        + tl.load(BIAS + D // 2 + half_dims)[None, :]
    )
    return low, high


@triton.jit
def _head_offset(
    token, h, rows_per_frame, frame_stride, head_stride, row_stride
):
    return (
        (token // rows_per_frame) * frame_stride
        + h.to(tl.int64) * head_stride
        + (token % rows_per_frame) * row_stride
    )


@triton.jit
def _normalize_heads_kernel(
    PROJECTION,
    projection_stride,
    num_rows,
    Q_WEIGHT,
    Q_BIAS,
    K_WEIGHT,
    K_BIAS,
    SIN,
    COS,
    num_prefix,
    rows_per_frame,
    Q_OUT,
    K_OUT,
    V_OUT,
    frame_stride,
    head_stride,
    row_stride,
    KEY_POSITION,
    first_row,
    eps,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    HAS_QK_NORM: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    HAS_KEY_POSITION: tl.constexpr,
    HAS_KEYS: tl.constexpr,
):
    h = tl.program_id(1)
    rows = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    is_row = rows < num_rows
    half_dims = tl.arange(0, D // 2)
    source = PROJECTION + rows[:, None].to(tl.int64) * projection_stride + h * D
    token = (rows + first_row).to(tl.int64)
    query_dest = _head_offset(
        token, h, rows_per_frame, frame_stride, head_stride, row_stride
    )
    if HAS_KEY_POSITION:
        token = tl.load(KEY_POSITION + token, mask=is_row, other=0).to(tl.int64)
    key_dest = _head_offset(
        token, h, rows_per_frame, frame_stride, head_stride, row_stride
    )
    if HAS_ROPE:
        patch = (rows + first_row) % rows_per_frame - num_prefix
        is_patch = (patch >= 0) & is_row
        rope_offset = tl.where(is_patch, patch, 0)[:, None] * D
        sin_low = tl.load(
            SIN + rope_offset + half_dims[None, :],
            mask=is_patch[:, None],
            other=0.0,
        ).to(tl.float32)
        sin_high = tl.load(
            SIN + rope_offset + D // 2 + half_dims[None, :],
            mask=is_patch[:, None],
            other=0.0,
        ).to(tl.float32)
        cos_low = tl.load(
            COS + rope_offset + half_dims[None, :],
            mask=is_patch[:, None],
            other=1.0,
        ).to(tl.float32)
        cos_high = tl.load(
            COS + rope_offset + D // 2 + half_dims[None, :],
            mask=is_patch[:, None],
            other=1.0,
        ).to(tl.float32)

    for part in tl.static_range(3):
        if part == 0 or HAS_KEYS:
            low = tl.load(
                source + part * H * D + half_dims[None, :],
                mask=is_row[:, None],
                other=0.0,
            ).to(tl.float32)
            high = tl.load(
                source + part * H * D + D // 2 + half_dims[None, :],
                mask=is_row[:, None],
                other=0.0,
            ).to(tl.float32)
            if part == 0:
                if HAS_QK_NORM:
                    low, high = _layer_norm_halves(
                        low, high, Q_WEIGHT, Q_BIAS, eps, D
                    )
                dest = Q_OUT + query_dest[:, None]
            elif part == 1:
                if HAS_QK_NORM:
                    low, high = _layer_norm_halves(
                        low, high, K_WEIGHT, K_BIAS, eps, D
                    )
                dest = K_OUT + key_dest[:, None]
            else:
                dest = V_OUT + key_dest[:, None]
            if HAS_ROPE and part < 2:
                low, high = (
                    low * cos_low - high * sin_low,
                    high * cos_high + low * sin_high,
                )
            tl.store(
                dest + half_dims[None, :],
                low.to(Q_OUT.dtype.element_ty),
                mask=is_row[:, None],
            )
            tl.store(
                dest + D // 2 + half_dims[None, :],
                high.to(Q_OUT.dtype.element_ty),
                mask=is_row[:, None],
            )


def normalize_heads(
    projection: Tensor,
    attention: nn.Module,
    outputs: tuple[Tensor, ...],
    strides: tuple[int, int, int],
    rows_per_frame: int = UNFRAMED_ROWS,
    rope: tuple[Tensor, Tensor] | None = None,
    key_position: Tensor | None = None,
    first_row: int = 0,
) -> None:
    """Normalize Q/K, apply 2D RoPE if given, and scatter into ``outputs``."""
    num_rows = projection.shape[0]
    num_heads = attention.num_heads
    head_dim = attention.qkv.in_features // num_heads
    has_keys = len(outputs) == 3
    queries, keys, values = (
        outputs if has_keys else (outputs[0], outputs[0], outputs[0])
    )
    sin, cos = rope if rope is not None else (projection, projection)
    num_prefix = rows_per_frame - sin.shape[-2] if rope is not None else 0
    has_qk_norm = bool(getattr(attention, "use_qk_norm", False))
    if has_qk_norm:
        qw, qb = attention.q_norm.weight, attention.q_norm.bias
        kw, kb = attention.k_norm.weight, attention.k_norm.bias
        eps = attention.q_norm.eps
    else:
        qw = qb = kw = kb = projection
        eps = 1e-5

    _normalize_heads_kernel[(triton.cdiv(num_rows, HEAD_ROW_BLOCK), num_heads)](
        projection,
        projection.stride(0),
        num_rows,
        qw,
        qb,
        kw,
        kb,
        sin,
        cos,
        num_prefix,
        rows_per_frame,
        queries,
        keys,
        values,
        *strides,
        key_position if key_position is not None else projection,
        first_row,
        eps,
        H=num_heads,
        D=head_dim,
        BLOCK_ROWS=HEAD_ROW_BLOCK,
        HAS_QK_NORM=has_qk_norm,
        HAS_ROPE=rope is not None,
        HAS_KEY_POSITION=key_position is not None,
        HAS_KEYS=has_keys,
        num_warps=NUM_WARPS,
    )


@triton.jit
def _layer_norm_kernel(
    INPUT,
    WEIGHT,
    BIAS,
    OUT,
    num_rows,
    stride_x,
    stride_out,
    eps,
    C: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    is_row = rows < num_rows
    channels = tl.arange(0, C)
    inputs = tl.load(
        INPUT + rows[:, None].to(tl.int64) * stride_x + channels[None, :],
        mask=is_row[:, None],
        other=0.0,
    ).to(tl.float32)
    centered = inputs - (tl.sum(inputs, 1) / C)[:, None]
    inv_std = 1.0 / tl.sqrt(tl.sum(centered * centered, 1) / C + eps)
    weight = tl.load(WEIGHT + channels).to(tl.float32)
    bias = tl.load(BIAS + channels).to(tl.float32)
    normed = centered * inv_std[:, None] * weight[None, :] + bias[None, :]
    tl.store(
        OUT + rows[:, None].to(tl.int64) * stride_out + channels[None, :],
        normed.to(OUT.dtype.element_ty),
        mask=is_row[:, None],
    )


def layer_norm_to_bf16(
    x: Tensor, norm: nn.LayerNorm, compute_dtype: torch.dtype = torch.bfloat16
) -> Tensor:
    """Compute FP32 LayerNorm on ``x`` ``(M, C)`` in ``compute_dtype``."""
    num_rows, channels = x.shape
    out = torch.empty(num_rows, channels, device=x.device, dtype=compute_dtype)
    _layer_norm_kernel[(triton.cdiv(num_rows, NORM_ROW_BLOCK),)](
        x,
        norm.weight,
        norm.bias,
        out,
        num_rows,
        x.stride(0),
        out.stride(0),
        norm.eps,
        C=channels,
        BLOCK_ROWS=NORM_ROW_BLOCK,
        num_warps=NUM_WARPS,
    )
    return out


@triton.jit
def _add_scaled_kernel(
    X,
    UPDATE,
    GAMMA,
    num_rows,
    stride_x,
    stride_update,
    C: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    is_row = rows < num_rows
    channels = tl.arange(0, C)
    x_ptrs = X + rows[:, None].to(tl.int64) * stride_x + channels[None, :]
    u_ptrs = (
        UPDATE + rows[:, None].to(tl.int64) * stride_update + channels[None, :]
    )
    update = tl.load(u_ptrs, mask=is_row[:, None], other=0.0).to(tl.float32)
    x = tl.load(x_ptrs, mask=is_row[:, None], other=0.0).to(tl.float32)
    gamma = tl.load(GAMMA + channels).to(tl.float32)
    res = x + update * gamma[None, :]
    tl.store(x_ptrs, res.to(X.dtype.element_ty), mask=is_row[:, None])


def add_scaled_residual(x: Tensor, update: Tensor, gamma: Tensor) -> None:
    """In-place LayerScale residual update ``x += float(update) * gamma``."""
    num_rows, channels = x.shape
    _add_scaled_kernel[(triton.cdiv(num_rows, RESIDUAL_ROW_BLOCK),)](
        x,
        update,
        gamma,
        num_rows,
        x.stride(0),
        update.stride(0),
        C=channels,
        BLOCK_ROWS=RESIDUAL_ROW_BLOCK,
        num_warps=NUM_WARPS,
    )


@triton.jit
def _add_scaled_and_layer_norm_kernel(
    X,
    UPDATE,
    GAMMA,
    WEIGHT,
    BIAS,
    OUT,
    num_rows,
    stride_x,
    stride_update,
    stride_out,
    eps,
    C: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    is_row = rows < num_rows
    channels = tl.arange(0, C)
    x_ptrs = X + rows[:, None].to(tl.int64) * stride_x + channels[None, :]
    u_ptrs = (
        UPDATE + rows[:, None].to(tl.int64) * stride_update + channels[None, :]
    )
    x = tl.load(x_ptrs, mask=is_row[:, None], other=0.0).to(tl.float32)
    u = tl.load(u_ptrs, mask=is_row[:, None], other=0.0).to(tl.float32)
    gamma = tl.load(GAMMA + channels).to(tl.float32)
    x = x + u * gamma[None, :]
    tl.store(x_ptrs, x.to(X.dtype.element_ty), mask=is_row[:, None])

    centered = x - (tl.sum(x, 1) / C)[:, None]
    inv_std = 1.0 / tl.sqrt(tl.sum(centered * centered, 1) / C + eps)
    w = tl.load(WEIGHT + channels).to(tl.float32)
    b = tl.load(BIAS + channels).to(tl.float32)
    normed = centered * inv_std[:, None] * w[None, :] + b[None, :]
    out_ptrs = OUT + rows[:, None].to(tl.int64) * stride_out + channels[None, :]
    tl.store(out_ptrs, normed.to(OUT.dtype.element_ty), mask=is_row[:, None])


def add_scaled_and_layer_norm_to_bf16(
    x: Tensor,
    update: Tensor,
    gamma: Tensor,
    norm: nn.LayerNorm,
    compute_dtype: torch.dtype = torch.bfloat16,
) -> Tensor:
    """Update ``x`` in place with ``update * gamma`` and return LN(x)."""
    num_rows, channels = x.shape
    out = torch.empty(num_rows, channels, device=x.device, dtype=compute_dtype)
    _add_scaled_and_layer_norm_kernel[
        (triton.cdiv(num_rows, FUSED_RES_NORM_ROW_BLOCK),)
    ](
        x,
        update,
        gamma,
        norm.weight,
        norm.bias,
        out,
        num_rows,
        x.stride(0),
        update.stride(0),
        out.stride(0),
        norm.eps,
        C=channels,
        BLOCK_ROWS=FUSED_RES_NORM_ROW_BLOCK,
        num_warps=NUM_WARPS,
    )
    return out


@triton.jit
def _gelu_inplace_kernel(X, num_elements, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    is_elem = offsets < num_elements
    x = tl.load(X + offsets, mask=is_elem, other=0.0).to(tl.float32)
    tl.store(
        X + offsets,
        (0.5 * x * (1.0 + tl.math.erf(x * INVERSE_SQRT_TWO))).to(
            X.dtype.element_ty
        ),
        mask=is_elem,
    )


def apply_mlp(mlp: nn.Module, hidden_bf16: Tensor) -> Tensor:
    """Run ``fc1 -> exact GELU in place -> fc2`` in BF16."""
    activations = linear_bf16(hidden_bf16, mlp.fc1)
    _gelu_inplace_kernel[(triton.cdiv(activations.numel(), GELU_BLOCK),)](
        activations,
        activations.numel(),
        BLOCK=GELU_BLOCK,
        num_warps=GELU_WARPS,
    )
    return linear_bf16(activations, mlp.fc2)


def finish_block_inplace(
    block: nn.Module,
    x: Tensor,
    attended: Tensor,
    compute_dtype: torch.dtype = torch.bfloat16,
) -> None:
    """Apply output projection, LayerScale residual, norm2, and MLP in place."""
    proj_out = linear_bf16(attended, block.attn.proj)
    norm2_bf16 = add_scaled_and_layer_norm_to_bf16(
        x, proj_out, block.ls1.gamma, block.norm2, compute_dtype
    )
    mlp_out = apply_mlp(block.mlp, norm2_bf16)
    add_scaled_residual(x, mlp_out, block.ls2.gamma)


def run_dense_block_inplace(
    block: nn.Module,
    tokens_3d: Tensor,
    rope: tuple[Tensor, Tensor] | None = None,
    compute_dtype: torch.dtype = torch.bfloat16,
) -> None:
    """Run a dense ``SelfAttentionBlock`` in place on ``(B_frames, T, C)``."""
    b_frames, seq_len, channels = tokens_3d.shape
    num_heads = block.attn.num_heads
    head_dim = channels // num_heads
    flat_tokens = tokens_3d.view(-1, channels)
    norm1_bf16 = layer_norm_to_bf16(flat_tokens, block.norm1, compute_dtype)
    projection = linear_bf16(norm1_bf16, block.attn.qkv)

    strides_bthd = (
        seq_len * num_heads * head_dim,
        head_dim,
        num_heads * head_dim,
    )
    shape_bthd = (b_frames, seq_len, num_heads, head_dim)
    q = torch.empty(shape_bthd, device=flat_tokens.device, dtype=compute_dtype)
    k = torch.empty_like(q)
    v = torch.empty_like(q)
    normalize_heads(
        projection,
        block.attn,
        (q, k, v),
        strides_bthd,
        rows_per_frame=seq_len if rope is not None else UNFRAMED_ROWS,
        rope=rope,
    )
    del projection, norm1_bf16
    attended = scaled_dot_product_attention_bthd(q, k, v)
    del q, k, v
    finish_block_inplace(block, flat_tokens, attended, compute_dtype)


def run_dense_global_block_inplace(
    block: nn.Module,
    tokens: Tensor,
    chunks: list[slice],
    *,
    free_vram_bytes: int,
    compute_dtype: torch.dtype = torch.bfloat16,
) -> None:
    """Run exact dense global attention in place on ``(N, C)`` FP32 tokens."""
    num_tokens, channels = tokens.shape
    num_heads = block.attn.num_heads
    head_dim = channels // num_heads
    strides_bthd = (0, head_dim, num_heads * head_dim)

    if free_vram_bytes >= int(16.5 * num_tokens * channels):
        q = torch.empty(
            (1, num_tokens, num_heads, head_dim),
            device=tokens.device,
            dtype=compute_dtype,
        )
        k = torch.empty_like(q)
        v = torch.empty_like(q)
        for chunk in chunks:
            norm1_bf16 = layer_norm_to_bf16(
                tokens[chunk], block.norm1, compute_dtype
            )
            projection = linear_bf16(norm1_bf16, block.attn.qkv)
            normalize_heads(
                projection,
                block.attn,
                (q, k, v),
                strides_bthd,
                first_row=chunk.start,
            )
            del projection, norm1_bf16
        attended_all = scaled_dot_product_attention_bthd(q, k, v)
        del q, k, v
        for chunk in chunks:
            finish_block_inplace(
                block, tokens[chunk], attended_all[chunk], compute_dtype
            )
        del attended_all
        return

    k = torch.empty(
        (1, num_tokens, num_heads, head_dim),
        device=tokens.device,
        dtype=compute_dtype,
    )
    v = torch.empty_like(k)
    q_tmp = torch.empty(
        (1, chunks[0].stop - chunks[0].start, num_heads, head_dim),
        device=tokens.device,
        dtype=compute_dtype,
    )
    for chunk in chunks:
        c_len = chunk.stop - chunk.start
        norm1_bf16 = layer_norm_to_bf16(
            tokens[chunk], block.norm1, compute_dtype
        )
        projection = linear_bf16(norm1_bf16, block.attn.qkv)
        normalize_heads(
            projection,
            block.attn,
            (q_tmp[:, :c_len], k[:, chunk], v[:, chunk]),
            strides_bthd,
        )
        del projection, norm1_bf16
    del q_tmp

    for chunk in chunks:
        c_len = chunk.stop - chunk.start
        norm1_bf16 = layer_norm_to_bf16(
            tokens[chunk], block.norm1, compute_dtype
        )
        q_proj = q_linear_bf16(norm1_bf16, block.attn.qkv, channels)
        q_chunk = torch.empty(
            (1, c_len, num_heads, head_dim),
            device=tokens.device,
            dtype=compute_dtype,
        )
        normalize_heads(q_proj, block.attn, (q_chunk,), strides_bthd)
        del q_proj, norm1_bf16
        attended = scaled_dot_product_attention_bthd(q_chunk, k, v)
        del q_chunk
        finish_block_inplace(block, tokens[chunk], attended, compute_dtype)
        del attended


def run_dense_global_block_sp_inplace(
    block: nn.Module,
    tokens: Tensor,
    chunks: list[slice],
    sequence_parallel: object,
    tokens_per_frame: int,
    compute_dtype: torch.dtype = torch.bfloat16,
) -> None:
    """Run exact dense global attention across sequence-parallel ranks."""
    local_tokens, channels = tokens.shape
    num_heads = block.attn.num_heads
    head_dim = channels // num_heads
    strides_bthd = (0, head_dim, num_heads * head_dim)
    global_tokens = sequence_parallel.global_view_count * tokens_per_frame
    token_offset = sequence_parallel.view_offset * tokens_per_frame

    k = torch.empty(
        (1, global_tokens, num_heads, head_dim),
        device=tokens.device,
        dtype=compute_dtype,
    )
    v = torch.empty_like(k)
    q_tmp = torch.empty(
        (1, chunks[0].stop - chunks[0].start, num_heads, head_dim),
        device=tokens.device,
        dtype=compute_dtype,
    )
    for chunk in chunks:
        c_len = chunk.stop - chunk.start
        norm1_bf16 = layer_norm_to_bf16(
            tokens[chunk], block.norm1, compute_dtype
        )
        projection = linear_bf16(norm1_bf16, block.attn.qkv)
        dst = slice(token_offset + chunk.start, token_offset + chunk.stop)
        normalize_heads(
            projection,
            block.attn,
            (q_tmp[:, :c_len], k[:, dst], v[:, dst]),
            strides_bthd,
        )
        del projection, norm1_bf16
    del q_tmp

    sequence_parallel.fill_from_owners(
        k, dim=1, units_per_view=tokens_per_frame
    )
    sequence_parallel.fill_from_owners(
        v, dim=1, units_per_view=tokens_per_frame
    )

    for chunk in chunks:
        c_len = chunk.stop - chunk.start
        norm1_bf16 = layer_norm_to_bf16(
            tokens[chunk], block.norm1, compute_dtype
        )
        q_proj = q_linear_bf16(norm1_bf16, block.attn.qkv, channels)
        q_chunk = torch.empty(
            (1, c_len, num_heads, head_dim),
            device=tokens.device,
            dtype=compute_dtype,
        )
        normalize_heads(q_proj, block.attn, (q_chunk,), strides_bthd)
        del q_proj, norm1_bf16
        attended = scaled_dot_product_attention_bthd(q_chunk, k, v)
        del q_chunk
        finish_block_inplace(block, tokens[chunk], attended, compute_dtype)
        del attended


def encode_vit_images_fused(
    image_encoder: nn.Module,
    images: Tensor,
    compute_dtype: torch.dtype = torch.bfloat16,
) -> Tensor:
    """Run DINOv3 ViT-L patch encoding with fused Triton blocks."""
    batch_size, num_frames, num_channels, height, width = images.shape
    patch_size = image_encoder.patch_size
    if num_channels != 3:
        raise ValueError(f"Expected 3 input channels, got {num_channels}")
    if height <= 0 or width <= 0 or height % patch_size or width % patch_size:
        raise ValueError(
            f"Image size {height}x{width} must be positive and a multiple of "
            f"the patch size {patch_size}; resize the images first "
            "(e.g. loopmap.inference.load_images)."
        )
    normalized = (images - image_encoder._image_mean) / image_encoder._image_std
    normalized = normalized.reshape(
        batch_size * num_frames, num_channels, height, width
    )
    vit = image_encoder.patch_embed
    with torch.autocast(
        device_type=images.device.type,
        dtype=compute_dtype,
        enabled=images.device.type in ("cuda", "xpu"),
        cache_enabled=False,
    ):
        x, (h_grid, w_grid) = vit.prepare_tokens_with_masks(normalized, None)
    x = x.float().contiguous()
    rope = (
        vit.rope_embed(H=h_grid, W=w_grid)
        if vit.rope_embed is not None
        else None
    )
    for blk in vit.blocks:
        run_dense_block_inplace(blk, x, rope, compute_dtype)
    n_prefix = vit.n_storage_tokens + 1
    patch_x = x[:, n_prefix:].contiguous()
    return F.layer_norm(
        patch_x,
        (vit.embed_dim,),
        vit.norm.weight.float(),
        vit.norm.bias.float(),
        vit.norm.eps,
    )


def build_aggregator_input(
    token_fusion: nn.Linear,
    original_tokens: Tensor,
    latent_state: Tensor | None,
    config: MemoryEfficientInference,
    device: torch.device,
) -> Tensor:
    """Assemble FP32 aggregator input ``(B, F, T, C)`` without ``torch.cat``."""
    batch_size, num_frames, tokens_per_frame, embed_dim = original_tokens.shape
    if latent_state is None and original_tokens.device == device:
        return original_tokens.float().clone()

    tokens = torch.empty(
        (batch_size, num_frames, tokens_per_frame, embed_dim),
        dtype=torch.float32,
        device=device,
    )
    weight = token_fusion.weight.float()
    w0_t = weight[:, :embed_dim].t()
    w1_t = weight[:, embed_dim:].t()
    bias = token_fusion.bias.float()

    for batches, frames in _frame_tiles(
        batch_size, num_frames, config.frames_per_chunk(tokens_per_frame)
    ):
        x0 = original_tokens[batches, frames].to(
            device=device, dtype=torch.float32
        )
        dst = tokens[batches, frames]
        if latent_state is None:
            dst.copy_(x0)
        else:
            z = latent_state[batches, frames].to(
                device=device, dtype=torch.float32
            )
            dst_2d = dst.view(-1, embed_dim)
            torch.addmm(bias, x0.reshape(-1, embed_dim), w0_t, out=dst_2d)
            dst_2d.addmm_(z.reshape(-1, embed_dim), w1_t)
    return tokens


@triton.jit
def _latent_rmse_kernel(
    PREV,
    CURR,
    OUT,
    num_rows,
    stride_prev,
    stride_curr,
    inv_c,
    C: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    is_row = rows < num_rows
    cols = tl.arange(0, C)
    p = tl.load(
        PREV + rows[:, None].to(tl.int64) * stride_prev + cols[None, :],
        mask=is_row[:, None],
        other=0.0,
    ).to(tl.float32)
    c = tl.load(
        CURR + rows[:, None].to(tl.int64) * stride_curr + cols[None, :],
        mask=is_row[:, None],
        other=0.0,
    ).to(tl.float32)
    diff = c - p
    rmse = tl.sqrt(tl.sum(diff * diff, 1) * inv_c)
    tl.store(OUT + rows, rmse, mask=is_row)


def compute_latent_token_rmse_fast(
    previous_latent: Tensor,
    current_latent: Tensor,
    patch_token_start: int,
    device: torch.device,
    *,
    sequence_parallel: object = None,
) -> tuple[Tensor, Tensor] | None:
    """Compute ``(camera_rmse, patch_rmse)`` via streaming Triton."""
    if device.type not in ("cuda", "xpu"):
        return None
    norm_dev = normalize_device(device)
    if (
        previous_latent.device != norm_dev
        or current_latent.device != norm_dev
        or not previous_latent.is_contiguous()
        or not current_latent.is_contiguous()
    ):
        return None
    batch_size, num_frames, num_tokens, channels = previous_latent.shape
    if not 0 < patch_token_start < num_tokens:
        return None
    if channels <= 0 or (channels & (channels - 1)) != 0 or channels > 4096:
        return None
    prev_2d = previous_latent.reshape(-1, channels)
    curr_2d = current_latent.reshape(-1, channels)
    num_rows = prev_2d.shape[0]
    with device_context(norm_dev):
        token_rmse = torch.empty(num_rows, device=norm_dev, dtype=torch.float32)
        _latent_rmse_kernel[(triton.cdiv(num_rows, 8),)](
            prev_2d,
            curr_2d,
            token_rmse,
            num_rows,
            prev_2d.stride(0),
            curr_2d.stride(0),
            1.0 / channels,
            C=channels,
            BLOCK_ROWS=8,
            num_warps=NUM_WARPS,
        )
    by_view = token_rmse.view(batch_size, num_frames, num_tokens)
    camera_per_view = by_view[:, :, 0]
    patch_per_view = by_view[:, :, patch_token_start:].mean(dim=2)
    if sequence_parallel is not None:
        camera_per_view = sequence_parallel.gather_views(camera_per_view)
        patch_per_view = sequence_parallel.gather_views(patch_per_view)
    return camera_per_view.mean(dim=1), patch_per_view.mean(dim=1)
