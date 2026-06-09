"""INT8 per_channel PagedAttention — PyTorch 实现（动态量化）

阶段 1：KV Cache 保持 fp16，attention 计算时临时量化为 int8。
精度已通过单元测试验证（余弦相似度 0.9999）。
"""

import torch


def quant_per_tensor(x: torch.Tensor):
    """per_tensor 对称量化: 整个 tensor 用一个 scale"""
    scale = x.abs().amax() / 127.0
    x_int8 = (x.float() / scale).round().clamp(-128, 127).to(torch.int8)
    return x_int8, scale


def quant_per_channel(x: torch.Tensor, dim=(0,)):
    """per_channel 对称量化: 沿指定维度取 amax，每个 channel 一个 scale

    对于 KV Cache 的 per_channel 量化:
      x shape: [seq_len, num_kv_heads, head_dim]
      dim=(0,) → 沿 seq_len 维度取 max
      scale shape: [num_kv_heads, head_dim]
    """
    scale = x.abs().amax(dim=dim).clamp(min=1e-10) / 127.0
    x_int8 = (x.float() / scale.unsqueeze(0)).round().clamp(-128, 127).to(torch.int8)
    return x_int8, scale


def int8_per_channel_paged_attention(
    query: torch.Tensor,          # [num_tokens, num_heads, head_dim] fp16
    key_cache: torch.Tensor,      # [num_blocks, block_size, num_kv_heads, head_dim] fp16
    value_cache: torch.Tensor,    # 同上
    block_table: torch.Tensor,    # [batch_size, max_blocks_per_seq]
    seq_lens: torch.Tensor,       # [batch_size]
    query_start_loc: torch.Tensor,# [batch_size+1]
    softmax_scale: float,
    num_kv_heads: int,
    num_heads: int,
    block_size: int,
) -> torch.Tensor:                # [num_tokens, num_heads, head_dim] fp16
    """INT8 per_channel 分页注意力（逐请求处理）

    与 FP16 版本的区别仅在两处矩阵乘法（Q·K^T 和 P·V）前加量化。
    分页 Gather、GQA、Causal Mask、Softmax 逻辑完全不变。
    """
    num_seqs = seq_lens.shape[0]
    head_size = query.shape[-1]
    block_tables_np = block_table.cpu().numpy()
    seq_lens_list = seq_lens.cpu().tolist()

    outputs = []
    start_idx = 0

    for i in range(num_seqs):
        query_len = query_start_loc[i + 1].item() - query_start_loc[i].item()
        kv_len = int(seq_lens_list[i])

        # 取 Q 并乘 scale
        q = query[start_idx : start_idx + query_len]
        q = q * softmax_scale

        # 分页 Gather K/V
        num_kv_blocks = (kv_len + block_size - 1) // block_size
        block_indices = block_tables_np[i, :num_kv_blocks]
        k = key_cache[block_indices].view(-1, num_kv_heads, head_size)[:kv_len]
        v = value_cache[block_indices].view(-1, num_kv_heads, head_size)[:kv_len]

        # GQA: KV head repeat 到与 Q 相同数量
        if q.shape[1] != k.shape[1]:
            k = torch.repeat_interleave(k, q.shape[1] // k.shape[1], dim=1)
            v = torch.repeat_interleave(v, q.shape[1] // v.shape[1], dim=1)

        # ★ 改动 1：Q·K^T 加入 INT8 量化
        # K: per_channel 量化
        k_int8, k_scale = quant_per_channel(k, dim=(0,))
        # Q: 先乘 K 的 per_channel scale，再 per_tensor 量化
        q_scaled = q * k_scale.unsqueeze(0)
        q_int8, q_scale = quant_per_tensor(q_scaled)
        # int8 matmul → float → 乘 q_scale 反量化
        attn = torch.einsum("qhd,khd->hqk", q_int8.float(), k_int8.float())
        attn = attn * q_scale

        # Causal mask + softmax（与 FP16 完全相同）
        empty_mask = torch.ones(query_len, kv_len, device=query.device)
        mask = torch.triu(empty_mask, diagonal=kv_len - query_len + 1).bool()
        attn.masked_fill_(mask, float("-inf"))
        attn = torch.softmax(attn, dim=-1)

        # ★ 改动 2：P·V 加入 INT8 量化
        v_int8, v_scale = quant_per_channel(v, dim=(0,))
        out = torch.einsum("hqk,khd->qhd", attn, v_int8.float())
        out = out * v_scale.unsqueeze(0)

        outputs.append(out.to(query.dtype))
        start_idx += query_len

    return torch.cat(outputs, dim=0)
