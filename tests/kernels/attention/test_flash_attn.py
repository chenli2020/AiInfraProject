# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# ============================================================================
# 测试文件：flash_attn_varlen_func 的分页 KV Cache 注意力正确性
#
# 功能：验证 vLLM 的 flash_attn_varlen_func（FA2/FA3 内核）在带分页 KV Cache
#       模式下的计算结果是否与 PyTorch 参考实现 ref_paged_attn 一致。
#
# 测试覆盖维度：
#   - 不同 head 配置：MHA (4,4) 和 GQA (8,2)
#   - 不同 head_size：40~256
#   - 不同序列长度组合：decode(1,N)、prefill(M,N)
#   - 滑动窗口注意力
#   - FP8 量化输入（FA3 only）
# ============================================================================

import pytest
import torch

from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_random_seed

# 尝试导入 flash-attn 的 Python 绑定
# flash_attn_varlen_func 是核心函数，支持变长序列 + 分页 KV Cache
try:
    from vllm.vllm_flash_attn import (
        fa_version_unsupported_reason,   # 返回某版本 FA 不支持的原因字符串
        flash_attn_varlen_func,          # 核心：变长序列 flash attention 前向
        is_fa_version_supported,         # 检查当前环境是否支持某版本 FA
    )
except ImportError:
    # ROCm（AMD GPU）平台不支持 vllm_flash_attn，跳过整个模块
    # allow_module_level=True 允许在模块级别（而非函数内）调用 pytest.skip
    if current_platform.is_rocm():
        pytest.skip(
            "vllm_flash_attn is not supported for vLLM on ROCm.",
            allow_module_level=True,
        )

# ============================================================================
# 参数空间定义 — pytest.parametrize 会用这些列表做笛卡尔积组合测试
# ============================================================================

# (num_query_heads, num_kv_heads)
# (4,4) = MHA（每个 query head 对应一个 KV head）
# (8,2) = GQA（8 个 query head 共享 2 个 KV head，比例 4:1）
NUM_HEADS = [(4, 4), (8, 2)]

# head_dim — 每个 attention head 的维度
# 40/72/80 是一些非标准模型用的，128 是最常见（Qwen3-4B = 128），256 用于大模型
HEAD_SIZES = [40, 72, 80, 128, 256]

# Paged KV Cache 的 block 大小（每个 block 能存多少个 token 的 KV）
BLOCK_SIZES = [16]

# KV Cache 的数据类型
DTYPES = [torch.bfloat16]

# Query 的数据类型：None 表示与 KV 相同（bf16），float8_e4m3fn 表示 FP8 量化
QDTYPES = [None, torch.float8_e4m3fn]

# KV Cache 的物理 block 总数
# 32768 足够大，测试索引计算是否溢出
# 2048 较小，测试 schema op 的边界检查
NUM_BLOCKS = [32768, 2048]

# soft_cap：logits soft capping 参数（Qwen3 等模型使用），None 表示不使用
SOFT_CAPS = [None]

# 滑动窗口大小：None 表示不限制（标准 causal），256 表示只看最近 256 个 token
SLIDING_WINDOWS = [None, 256]


def ref_paged_attn(
    query: torch.Tensor,       # [total_q_tokens, num_query_heads, head_dim] — 所有请求的 Q 拼接
    key_cache: torch.Tensor,   # [num_blocks, block_size, num_kv_heads, head_dim] — 分页 K Cache
    value_cache: torch.Tensor, # [num_blocks, block_size, num_kv_heads, head_dim] — 分页 V Cache
    query_lens: list[int],     # 每个请求的 query 长度（decode=1, prefill≥1）
    kv_lens: list[int],        # 每个请求的 KV 序列长度（历史+当前）
    block_tables: torch.Tensor,# [num_seqs, max_blocks_per_seq] — 每个请求的 block 映射表
    scale: float,              # softmax_scale = 1/sqrt(head_dim)
    sliding_window: int | None = None,  # 滑动窗口大小，None 表示不限制
    soft_cap: float | None = None,      # logits soft capping 值，None 表示不使用
) -> torch.Tensor:             # [total_q_tokens, num_query_heads, head_dim] — 所有请求的输出拼接
    """
    PyTorch 参考实现：分页 KV Cache 的注意力计算。
    逐请求处理，用于验证 flash_attn_varlen_func 内核输出的正确性。
    """
    num_seqs = len(query_lens)
    # block_tables 转到 CPU numpy，因为后续用 numpy 数组做索引更方便
    block_tables = block_tables.cpu().numpy()
    # 从 key_cache 的 shape 中解析出 block_size, num_kv_heads, head_dim
    # shape: [num_blocks, block_size, num_kv_heads, head_dim]
    _, block_size, num_kv_heads, head_size = key_cache.shape

    outputs: list[torch.Tensor] = []
    start_idx = 0  # 当前请求的 query 在拼接 tensor 中的起始位置

    for i in range(num_seqs):
        query_len = query_lens[i]  # 当前请求的 Q 长度
        kv_len = kv_lens[i]        # 当前请求的 KV 序列长度

        # ---- 步骤 1：取出当前请求的 Q，并乘上 scale ----
        # query 是所有请求拼接的，用 start_idx 切片取出属于请求 i 的部分
        q = query[start_idx : start_idx + query_len]  # [query_len, num_heads, head_dim]
        q *= scale  # 等价于在 Q·K^T 后乘 scale，但提前乘在 Q 上更高效

        # ---- 步骤 2：分页 Gather — 从 Paged KV Cache 中收集完整的 K/V 序列 ----
        # 计算该请求占用了多少个 block（向上取整）
        num_kv_blocks = (kv_len + block_size - 1) // block_size
        # block_tables[i, :num_kv_blocks] 取出该请求对应的 block id 列表
        block_indices = block_tables[i, :num_kv_blocks]

        # key_cache[block_indices]: 按指定 block id 取出数据
        #   shape: [num_kv_blocks, block_size, num_kv_heads, head_dim]
        # .view(-1, num_kv_heads, head_size): 把 block 和 block_size 两个维度合并
        #   shape: [num_kv_blocks * block_size, num_kv_heads, head_dim]
        #   例: 7个block × 16 = 112 个位置
        # [:kv_len]: 截断到最后一个 block 可能没填满的部分
        #   例: kv_len=101 → 截取前 101 个，丢弃最后 11 个无效位置
        k = key_cache[block_indices].view(-1, num_kv_heads, head_size)
        k = k[:kv_len]  # [kv_len, num_kv_heads, head_dim]
        v = value_cache[block_indices].view(-1, num_kv_heads, head_size)
        v = v[:kv_len]  # [kv_len, num_kv_heads, head_dim]

        # ---- 步骤 3：GQA 处理 — 如果 num_heads > num_kv_heads，需要复制 KV ----
        # q.shape[1] = num_query_heads, k.shape[1] = num_kv_heads
        # 例: GQA (8,2) → 每个 KV head 需要重复 8//2=4 次
        if q.shape[1] != k.shape[1]:
            # repeat_interleave 沿 dim=1（head 维度）重复，每个 KV head 连续重复 ratio 次
            # 例: [kv_len, 2, head_dim] → [kv_len, 8, head_dim]
            k = torch.repeat_interleave(k, q.shape[1] // k.shape[1], dim=1)
            v = torch.repeat_interleave(v, q.shape[1] // v.shape[1], dim=1)

        # ---- 步骤 4：计算 Q·K^T ----
        # einsum "qhd,khd->hqk":
        #   q: [query_len, num_heads, head_dim]
        #   k: [kv_len, num_heads, head_dim]
        #   对 head_dim 做内积 → 输出 [num_heads, query_len, kv_len]
        # .float(): 转为 float32 做后续 softmax，避免 bf16 精度不够导致 softmax 溢出
        attn = torch.einsum("qhd,khd->hqk", q, k).float()

        # ---- 步骤 5：构建 Causal Mask ----
        # empty_mask 全 1 矩阵，shape [query_len, kv_len]
        # triu(diagonal=kv_len - query_len + 1) 取上三角，标记"未来"位置
        # decode 时 query_len=1, diagonal=kv_len → 无遮蔽（所有历史 token 都可见）
        # prefill 时 query_len>1, 遮蔽掉 query_i 对 position>i 的 KV 的注意力
        empty_mask = torch.ones(query_len, kv_len)
        mask = torch.triu(empty_mask, diagonal=kv_len - query_len + 1).bool()

        # 滑动窗口：只看最近 sliding_window 个 token，更早的也要遮蔽
        if sliding_window is not None:
            # 计算滑动窗口的左边界，之外的设为 True（遮蔽）
            sliding_window_mask = (
                torch.triu(
                    empty_mask, diagonal=kv_len - (query_len + sliding_window) + 1
                )
                .bool()
                .logical_not()  # 取反：窗口内=False（不遮蔽），窗口外=True（遮蔽）
            )
            mask |= sliding_window_mask  # 合并 causal mask 和滑动窗口 mask

        # Soft capping（Qwen3 等模型用）：把 logits 限制在 [-soft_cap, +soft_cap] 范围
        # 公式: cap * tanh(x / cap)，比 hard clip 梯度更好
        if soft_cap is not None:
            attn = soft_cap * torch.tanh(attn / soft_cap)

        # ---- 步骤 6：应用 mask → softmax → P·V ----
        attn.masked_fill_(mask, float("-inf"))  # 被遮蔽的位置填 -inf
        attn = torch.softmax(attn, dim=-1).to(v.dtype)  # 沿 KV 维度 softmax，转回 bf16
        # einsum "hqk,khd->qhd": 注意力权重 × V
        #   attn: [num_heads, query_len, kv_len] (attention weights)
        #   v: [kv_len, num_heads, head_dim]
        #   对 kv_len 维度做加权求和 → 输出 [query_len, num_heads, head_dim]
        out = torch.einsum("hqk,khd->qhd", attn, v)

        outputs.append(out)
        start_idx += query_len  # 移动到下一个请求的起始位置

    # 把所有请求的输出沿第 0 维拼接 → [total_q_tokens, num_heads, head_dim]
    return torch.cat(outputs, dim=0)


# ============================================================================
# 测试函数：test_varlen_with_paged_kv
#
# 功能：验证 flash_attn_varlen_func 的输出与 PyTorch 参考实现 ref_paged_attn 一致
#
# pytest.mark.parametrize 装饰器会将所有参数做笛卡尔积，每个组合生成一个独立测试用例
# 例如：2(seq_lens) × 2(num_heads) × 5(head_size) × ... = 大量测试组合
# ============================================================================

# use_out: 是否使用预分配的输出 buffer（测试 out= 参数路径）
@pytest.mark.parametrize("use_out", [True, False])
# seq_lens: 每个元素是 (query_len, kv_len)，代表一个请求的序列长度
# 第一组 [(1,1328),(5,18),(129,463)]: 混合 decode(1) + 短 prefill(5) + 长 prefill(129)
# 第二组 [(1,523),(1,37),(1,2011)]: 全部 decode，query_len 全为 1
@pytest.mark.parametrize(
    "seq_lens", [[(1, 1328), (5, 18), (129, 463)], [(1, 523), (1, 37), (1, 2011)]]
)
# num_heads: (num_query_heads, num_kv_heads)
@pytest.mark.parametrize("num_heads", NUM_HEADS)
@pytest.mark.parametrize("head_size", HEAD_SIZES)
@pytest.mark.parametrize("block_size", BLOCK_SIZES)
@pytest.mark.parametrize("sliding_window", SLIDING_WINDOWS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("soft_cap", SOFT_CAPS)
@pytest.mark.parametrize("num_blocks", NUM_BLOCKS)
# fa_version: Flash Attention 版本，2 或 3
@pytest.mark.parametrize("fa_version", [2, 3])
# q_dtype: Query 的数据类型，None=与 KV 相同，float8_e4m3fn=FP8 量化
@pytest.mark.parametrize("q_dtype", QDTYPES)
# @torch.inference_mode(): 禁用梯度计算和 autograd 追踪，减少内存开销
@torch.inference_mode()
def test_varlen_with_paged_kv(
    use_out: bool,
    seq_lens: list[tuple[int, int]],
    num_heads: tuple[int, int],
    head_size: int,
    sliding_window: int | None,
    dtype: torch.dtype,
    block_size: int,
    soft_cap: float | None,
    num_blocks: int,
    fa_version: int,
    q_dtype: torch.dtype | None,
) -> None:
    # 设置默认设备为 CUDA（之后创建的 tensor 默认在 GPU 上）
    torch.set_default_device("cuda")

    # ---- 前置检查 ----
    # 检查当前 GPU 驱动/硬件是否支持指定版本的 Flash Attention
    if not is_fa_version_supported(fa_version):
        pytest.skip(
            f"Flash attention version {fa_version} not supported due "
            f'to: "{fa_version_unsupported_reason(fa_version)}"'
        )
    # FP8 量化输入只在 FA3 + bf16 下支持
    if q_dtype is not None and (dtype != torch.bfloat16 or fa_version == 2):
        pytest.skip(
            "Flash attention with quantized inputs is only "
            "supported on version 3 with bfloat16 base type"
        )

    set_random_seed(0)  # 固定随机种子，保证测试可复现

    # ---- 从参数中提取信息 ----
    num_seqs = len(seq_lens)                         # 请求数（batch size）
    query_lens = [x[0] for x in seq_lens]            # 每个请求的 query 长度列表
    kv_lens = [x[1] for x in seq_lens]               # 每个请求的 KV 序列长度列表
    num_query_heads = num_heads[0]                    # query head 数
    num_kv_heads = num_heads[1]                       # KV head 数
    assert num_query_heads % num_kv_heads == 0        # GQA 要求 query_heads 是 kv_heads 的整数倍
    max_query_len = max(query_lens)                   # batch 中最大 query 长度
    max_kv_len = max(kv_lens)                         # batch 中最大 KV 长度
    # window_size: (-1,-1) 表示不限制（标准 causal）；(sw-1, 0) 表示滑动窗口
    window_size = (sliding_window - 1, 0) if sliding_window is not None else (-1, -1)
    scale = head_size**-0.5  # softmax_scale = 1/sqrt(head_dim)

    # ---- 构造测试数据 ----

    # query: 所有请求的 Q 拼接成一个连续 tensor
    # shape: [sum(query_lens), num_query_heads, head_size]
    # 例: query_lens=[1,5,129] → [135, num_heads, head_size]
    query = torch.randn(sum(query_lens), num_query_heads, head_size, dtype=dtype)

    # key_cache / value_cache: 分页 KV Cache，随机填充
    # shape: [num_blocks, block_size, num_kv_heads, head_size]
    # 注意：这里每个 block 的所有位置都有数据（包括未使用的），因为是随机生成的
    key_cache = torch.randn(
        num_blocks, block_size, num_kv_heads, head_size, dtype=dtype
    )
    value_cache = torch.randn_like(key_cache)

    # cu_query_lens: 累积 query 长度，shape [num_seqs+1]
    # 例: query_lens=[1,5,129] → [0, 1, 6, 135]
    # 用于 flash_attn 知道每个请求的 query 在拼接 tensor 中的范围
    cu_query_lens = torch.tensor([0] + query_lens, dtype=torch.int32).cumsum(
        dim=0, dtype=torch.int32
    )

    # kv_lens 转为 int32 tensor
    kv_lens = torch.tensor(kv_lens, dtype=torch.int32)

    # block_tables: 每个请求的 block 映射表
    # shape: [num_seqs, max_num_blocks_per_seq]
    # 用 randint 随机分配 block id（实际场景中由调度器分配）
    max_num_blocks_per_seq = (max_kv_len + block_size - 1) // block_size
    block_tables = torch.randint(
        0, num_blocks, (num_seqs, max_num_blocks_per_seq), dtype=torch.int32
    )

    # out: 可选的预分配输出 buffer
    out = torch.empty_like(query) if use_out else None

    # ---- FP8 量化路径（可选） ----
    maybe_quantized_query = query
    maybe_quantized_key_cache = key_cache
    maybe_quantized_value_cache = value_cache
    q_descale = None  # FP8 的反量化 scale（per (seq, head)）
    k_descale = None
    v_descale = None
    if q_dtype is not None:
        # 将 Q/KV 转为 FP8 类型（直接 cast，因为数据来自 N(0,1)，不需要额外的 scale）
        maybe_quantized_query = query.to(q_dtype)
        maybe_quantized_key_cache = key_cache.to(q_dtype)
        maybe_quantized_value_cache = value_cache.to(q_dtype)

        # descale = 1/scale，用于 FP8 反量化
        # shape: [num_seqs, num_kv_heads] — per (seq, head) 粒度
        scale_shape = (num_seqs, num_kv_heads)
        q_descale = torch.ones(scale_shape, dtype=torch.float32)
        k_descale = torch.ones(scale_shape, dtype=torch.float32)
        v_descale = torch.ones(scale_shape, dtype=torch.float32)

    # ---- 调用被测函数：flash_attn_varlen_func ----
    output = flash_attn_varlen_func(
        q=maybe_quantized_query,         # [total_q, num_heads, head_dim] — Q
        k=maybe_quantized_key_cache,     # [num_blocks, block_size, kv_heads, head_dim] — 分页 K
        v=maybe_quantized_value_cache,   # 同上 — 分页 V
        out=out,                         # 预分配输出 buffer（或 None）
        cu_seqlens_q=cu_query_lens,      # [num_seqs+1] — Q 的累积长度
        seqused_k=kv_lens,               # [num_seqs] — 每个请求的 KV 实际长度
        max_seqlen_q=max_query_len,      # 最大 query 长度（用于内存分配）
        max_seqlen_k=max_kv_len,         # 最大 KV 长度（用于内存分配）
        softmax_scale=scale,             # 1/sqrt(head_dim)
        causal=True,                     # 因果注意力（不能看未来的 token）
        window_size=window_size,         # 滑动窗口大小
        block_table=block_tables,        # [num_seqs, max_blocks] — 分页映射表
        softcap=soft_cap if soft_cap is not None else 0,  # soft capping 值
        fa_version=fa_version,           # Flash Attention 版本号
        q_descale=q_descale,             # FP8 Q 的反量化 scale
        k_descale=k_descale,             # FP8 K 的反量化 scale
        v_descale=v_descale,             # FP8 V 的反量化 scale
    )
    # 如果使用 out= 参数，输出直接写在 out 中，函数返回值可能不同
    output = output if not use_out else out

    # ---- 计算参考输出（PyTorch 实现的 ground truth） ----
    ref_output = ref_paged_attn(
        query=query,
        key_cache=key_cache,
        value_cache=value_cache,
        query_lens=query_lens,
        kv_lens=kv_lens,
        block_tables=block_tables,
        scale=scale,
        sliding_window=sliding_window,
        soft_cap=soft_cap,
    )

    # ---- 对比验证 ----
    # bf16 参考实现的容差：atol=1.5e-2, rtol=1e-2（浮点误差范围）
    # FP8 量化引入额外误差，容差放宽到 1.5e-1
    atol, rtol = 1.5e-2, 1e-2
    if q_dtype is not None:
        atol, rtol = 1.5e-1, 1.5e-1
    (
        torch.testing.assert_close(output, ref_output, atol=atol, rtol=rtol),
        f"{torch.max(torch.abs(output - ref_output))}",
    )
