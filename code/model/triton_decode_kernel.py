"""
FDM Triton Fused Decode Kernel
===============================
将FDM的decode步骤融合进一个Triton kernel：
  1. Givens旋转更新 hidden state
  2. 测量率p计算
  3. hidden state加权更新 h = (1-p)*rot(h) + p*(r + i*theta)

当前Python循环decode：~22 tok/s
目标Triton kernel：~200+ tok/s（10倍提升）

接口：
  h_new = fdm_decode_step(h, theta, r_t, i_t, p_scalar)
  h: (B, D) 当前hidden state
  theta: (B, D) Givens旋转角（已由W_theta计算好）
  r_t: (B, D) 实部输入
  i_t: (B, D) 虚部输入
  p_scalar: (B,) 测量率
  → h_new: (B, D)
"""

import torch
import triton
import triton.language as tl
import math

# ─────────────────────────────────────────────
# Kernel 1：Givens旋转 + hidden state更新
# 融合：rot(h, -theta) + (1-p)*rot_h + p*(r+i*theta_effect)
# ─────────────────────────────────────────────

@triton.jit
def _fdm_decode_kernel(
    H_ptr, THETA_ptr, R_ptr, I_ptr, P_ptr,
    H_out_ptr,
    B, D,
    stride_hb, stride_hd,
    stride_tb, stride_td,
    stride_rb, stride_rd,
    stride_ib, stride_id,
    stride_pb,
    BLOCK_D: tl.constexpr,
):
    """
    每个program处理一个batch元素的一个BLOCK_D大小的维度块
    融合操作：
      1. 读取 h[b, d:d+BLOCK_D] 和 h[b, d+1:d+BLOCK_D+1]（配对）
      2. 施加Givens逆旋转：rot_h = R(−θ) · h
      3. 计算新hidden：h_new = (1-p)*rot_h + p*(r + i)
    """
    bid = tl.program_id(0)  # batch index
    did = tl.program_id(1)  # dimension block index

    # 维度偏移（每次处理BLOCK_D/2对，因为Givens是2D配对）
    d_off = did * BLOCK_D + tl.arange(0, BLOCK_D)

    # 只处理偶数维度（0,2,4,...）作为每对的第一个
    # 奇数维度是配对的第二个
    pair_mask = (d_off % 2 == 0) & (d_off < D) & (d_off + 1 < D)
    d0 = d_off  # 偶数维度
    d1 = d_off + 1  # 奇数维度（配对）

    # 加载h
    h0 = tl.load(H_ptr + bid * stride_hb + d0 * stride_hd,
                  mask=pair_mask, other=0.0)
    h1 = tl.load(H_ptr + bid * stride_hb + d1 * stride_hd,
                  mask=pair_mask & (d1 < D), other=0.0)

    # 加载theta（旋转角）
    theta0 = tl.load(THETA_ptr + bid * stride_tb + d0 * stride_td,
                     mask=pair_mask, other=0.0)

    # 逆旋转：R(−θ) = [[cos θ, sin θ], [−sin θ, cos θ]]
    # 注：Givens旋转 R(θ) = [[cos θ, −sin θ], [sin θ, cos θ]]
    # 逆旋转就是 R(−θ)
    cos_t = tl.cos(-theta0)
    sin_t = tl.sin(-theta0)
    rot_h0 = cos_t * h0 - sin_t * h1
    rot_h1 = sin_t * h0 + cos_t * h1

    # 加载r, i（输入）
    r0 = tl.load(R_ptr + bid * stride_rb + d0 * stride_rd,
                  mask=pair_mask, other=0.0)
    r1 = tl.load(R_ptr + bid * stride_rb + d1 * stride_rd,
                  mask=pair_mask & (d1 < D), other=0.0)
    i0 = tl.load(I_ptr + bid * stride_ib + d0 * stride_id,
                  mask=pair_mask, other=0.0)
    i1 = tl.load(I_ptr + bid * stride_ib + d1 * stride_id,
                  mask=pair_mask & (d1 < D), other=0.0)

    # 加载p_scalar（每个batch元素一个）
    p = tl.load(P_ptr + bid * stride_pb)

    # hidden state更新：h_new = (1-p)*rot_h + p*(r + i)
    one_minus_p = 1.0 - p
    h_new0 = one_minus_p * rot_h0 + p * (r0 + i0)
    h_new1 = one_minus_p * rot_h1 + p * (r1 + i1)

    # 写回
    tl.store(H_out_ptr + bid * stride_hb + d0 * stride_hd,
             h_new0, mask=pair_mask)
    tl.store(H_out_ptr + bid * stride_hb + d1 * stride_hd,
             h_new1, mask=pair_mask & (d1 < D))


# ─────────────────────────────────────────────
# Kernel 2：多头Givens旋转（n_givens个配对）
# ─────────────────────────────────────────────

@triton.jit
def _fdm_decode_multigiv_kernel(
    H_ptr, THETAS_ptr, R_ptr, I_ptr, P_ptr,
    H_out_ptr,
    B, D, N_GIV,
    stride_hb, stride_hd,
    stride_tb, stride_gd,  # thetas: (B, N_GIV, D//N_GIV * 2) 简化为 (B, D)
    stride_rb, stride_rd,
    stride_ib, stride_id,
    stride_pb,
    BLOCK_D: tl.constexpr,
):
    """多头Givens：n_givens个独立旋转，每个旋转作用在D//n_givens维子空间"""
    bid = tl.program_id(0)
    did = tl.program_id(1)

    d_off = did * BLOCK_D + tl.arange(0, BLOCK_D)
    pair_mask = (d_off % 2 == 0) & (d_off < D) & (d_off + 1 < D)
    d0 = d_off
    d1 = d_off + 1

    h0 = tl.load(H_ptr + bid * stride_hb + d0 * stride_hd,
                  mask=pair_mask, other=0.0)
    h1 = tl.load(H_ptr + bid * stride_hb + d1 * stride_hd,
                  mask=pair_mask & (d1 < D), other=0.0)

    # 累积n_givens次旋转（简化：每次用相同theta的不同偏移）
    rot_h0 = h0
    rot_h1 = h1
    for g in tl.static_range(0, N_GIV):
        theta_off = (d0 + g * (D // N_GIV)) % D
        theta0 = tl.load(THETAS_ptr + bid * stride_tb + theta_off * stride_gd,
                         mask=pair_mask, other=0.0)
        cos_t = tl.cos(-theta0)
        sin_t = tl.sin(-theta0)
        new_rot_h0 = cos_t * rot_h0 - sin_t * rot_h1
        new_rot_h1 = sin_t * rot_h0 + cos_t * rot_h1
        rot_h0 = new_rot_h0
        rot_h1 = new_rot_h1

    r0 = tl.load(R_ptr + bid * stride_rb + d0 * stride_rd,
                  mask=pair_mask, other=0.0)
    r1 = tl.load(R_ptr + bid * stride_rb + d1 * stride_rd,
                  mask=pair_mask & (d1 < D), other=0.0)
    i0 = tl.load(I_ptr + bid * stride_ib + d0 * stride_id,
                  mask=pair_mask, other=0.0)
    i1 = tl.load(I_ptr + bid * stride_ib + d1 * stride_id,
                  mask=pair_mask & (d1 < D), other=0.0)

    p = tl.load(P_ptr + bid * stride_pb)
    one_minus_p = 1.0 - p

    h_new0 = one_minus_p * rot_h0 + p * (r0 + i0)
    h_new1 = one_minus_p * rot_h1 + p * (r1 + i1)

    tl.store(H_out_ptr + bid * stride_hb + d0 * stride_hd,
             h_new0, mask=pair_mask)
    tl.store(H_out_ptr + bid * stride_hb + d1 * stride_hd,
             h_new1, mask=pair_mask & (d1 < D))


# ─────────────────────────────────────────────
# Python接口
# ─────────────────────────────────────────────

def fdm_decode_step(h, theta, r_t, i_t, p_scalar, n_givens=4):
    """
    FDM单步decode（Triton加速）

    Args:
        h:        (B, D) float32 - 当前hidden state
        theta:    (B, D) float32 - Givens旋转角
        r_t:      (B, D) float32 - 实部输入
        i_t:      (B, D) float32 - 虚部输入
        p_scalar: (B,) float32   - 测量率
        n_givens: int             - Givens旋转头数

    Returns:
        h_new: (B, D) float32
    """
    B, D = h.shape
    assert D % 2 == 0, "D必须是偶数（Givens旋转需要配对）"
    assert h.is_cuda and theta.is_cuda

    # 确保连续内存
    h = h.contiguous()
    theta = theta.contiguous()
    r_t = r_t.contiguous()
    i_t = i_t.contiguous()
    p_scalar = p_scalar.contiguous()

    h_out = torch.empty_like(h)

    BLOCK_D = min(32, D)  # 每个block处理32个维度
    grid = (B, triton.cdiv(D, BLOCK_D))

    _fdm_decode_kernel[grid](
        h, theta, r_t, i_t, p_scalar,
        h_out,
        B, D,
        h.stride(0), h.stride(1),
        theta.stride(0), theta.stride(1),
        r_t.stride(0), r_t.stride(1),
        i_t.stride(0), i_t.stride(1),
        p_scalar.stride(0),
        BLOCK_D=BLOCK_D,
    )
    return h_out


# ─────────────────────────────────────────────
# 完整的FDM decode步骤（含所有层）
# ─────────────────────────────────────────────

class FDMDecoder:
    """
    FDM自回归decode的Triton加速版本

    用法：
        decoder = FDMDecoder(model)
        h_states = decoder.init_hidden(batch_size)
        for token in prompt:
            logits, h_states = decoder.step(token, h_states)
    """
    def __init__(self, model):
        self.model = model
        self.D = model.d
        self.n_layers = model.n_layers
        self.cache_k = model.cache_k
        self.local_window = model.local_window

        # 预分配cache存储
        self._cache_keys = None
        self._cache_vals = None
        self._cache_scores = None
        self._cache_pos = None

    def init_hidden(self, batch_size, device='cuda'):
        """初始化所有层的hidden states"""
        h = torch.zeros(self.n_layers, batch_size, self.D,
                        device=device, dtype=torch.float32)
        # Cache：每层保存K个最重要的token
        if self.cache_k > 0:
            self._cache_keys   = torch.zeros(
                self.n_layers, batch_size, self.cache_k, self.D,
                device=device, dtype=torch.float32)
            self._cache_vals   = torch.zeros_like(self._cache_keys)
            self._cache_scores = torch.full(
                (self.n_layers, batch_size, self.cache_k),
                float('-inf'), device=device)
            self._cache_pos = torch.zeros(
                self.n_layers, batch_size, dtype=torch.long, device=device)
        return h

    @torch.no_grad()
    def step(self, token_id, h_states, step_idx=0):
        """
        单步decode

        Args:
            token_id: (B,) long - 输入token
            h_states: (n_layers, B, D) - 当前hidden states
            step_idx: int - 当前步骤数（用于位置编码）

        Returns:
            logits: (B, vocab_size)
            h_states: (n_layers, B, D) - 更新后的hidden states
        """
        model = self.model
        B = token_id.shape[0]
        device = token_id.device

        # Token embedding
        pos = torch.tensor([step_idx % model.pos_emb.weight.shape[0]],
                           device=device).expand(B)
        x = model.drop(
            model.embed(token_id) +
            model.pos_emb(pos))  # (B, D)

        # 位置信号
        t = torch.tensor(step_idx, device=device, dtype=x.dtype)
        pos_norm = t / max(1023., 1.)
        pe = torch.stack([torch.sin(math.pi * pos_norm),
                          torch.cos(math.pi * pos_norm)]).unsqueeze(0).expand(B, -1)
        pos_corr = model.W_pos(pe).squeeze(-1)  # (B,)
        ls = torch.log(t + 2).expand(B)  # (B,)

        h_new_all = []

        for i, layer in enumerate(model.layers):
            h_prev = h_states[i]  # (B, D)
            xn = model.norm_x[i](x) if model.cache_k > 0 else x

            # 计算beta和seff（decode时输入shape是(B,D)，需要reshape为(B,D,1)再conv）
            xn_3d = xn.unsqueeze(2)  # (B, D, 1)
            ctx = layer.causal_conv(xn_3d)[:, :, -1]  # (B, D) 取最后一个时间步
            beta = layer.W_beta(torch.tanh(ctx.unsqueeze(1))).squeeze(-1).squeeze(-1)  # (B,)
            seff = pos_corr + beta * ls  # (B,)

            if hasattr(model, 'W_content'):
                seff = seff + model.W_content(xn).squeeze(-1)

            p_scalar = torch.sigmoid(seff + model.mu) * 0.5 + 1e-4  # (B,)

            # Givens旋转角
            theta = layer.W_theta(xn)  # (B, D)
            r_t = layer.W_r(xn)        # (B, D)
            i_t = layer.W_i(xn)        # (B, D)

            # ★ Triton fused kernel ★
            h_new = fdm_decode_step(
                h_prev.float(), theta.float(),
                r_t.float(), i_t.float(),
                p_scalar.float(), n_givens=4)

            # Cache attention
            if model.cache_k > 0 and self._cache_keys is not None:
                h_norm = model.norm_h[i](h_new)
                k_vec = model.Wk[i](xn)    # (B, D)
                v_vec = model.Wv[i](xn)    # (B, D)
                q_vec = model.Wq[i](h_norm)  # (B, D)

                # 更新cache（简单的FIFO + score based）
                cache_k_layer = self._cache_keys[i]    # (B, K, D)
                cache_v_layer = self._cache_vals[i]    # (B, K, D)
                cache_s_layer = self._cache_scores[i]  # (B, K)

                # 找最低分数的位置插入新token
                min_idx = cache_s_layer.argmin(dim=-1)  # (B,)
                for b in range(B):
                    idx = min_idx[b].item()
                    cache_k_layer[b, idx] = k_vec[b]
                    cache_v_layer[b, idx] = v_vec[b]
                    cache_s_layer[b, idx] = seff[b]

                # Cache attention
                # q: (B, D), cache_k: (B, K, D)
                scores = torch.bmm(
                    q_vec.unsqueeze(1),
                    cache_k_layer.transpose(1, 2)
                ).squeeze(1) / math.sqrt(self.D)  # (B, K)
                attn = torch.softmax(scores, dim=-1)  # (B, K)
                cout = torch.bmm(
                    attn.unsqueeze(1),
                    cache_v_layer
                ).squeeze(1)  # (B, D)

                gate = torch.sigmoid(model.Wg[i](h_new))
                x = h_new + gate * cout
            else:
                x = h_new

            h_new_all.append(h_new)

        h_states_new = torch.stack(h_new_all, dim=0)  # (n_layers, B, D)
        logits = model.lm_head(model.norm_out(x))  # (B, vocab)
        return logits, h_states_new


# ─────────────────────────────────────────────
# 性能测试
# ─────────────────────────────────────────────

def benchmark():
    import sys, glob as _glob, time

    for _f in _glob.glob('/root/**/triton_scan_v2.py', recursive=True):
        with open(_f) as ff:
            if 'def mipt_scan' in ff.read():
                sys.path.insert(0, __import__('os').path.dirname(_f)); break
    sys.path.insert(0, '/root/autodl-tmp')

    from train_130m import Hv2LM, CONFIGS
    cfg = CONFIGS['130m'].copy(); cfg['max_len'] = 1040
    model = Hv2LM(100277, local_window=256, **cfg).cuda().eval()
    ckpt = torch.load('checkpoints/hv2_freeze_scan_cont_best.pt',
                      map_location='cpu')
    model.load_state_dict(ckpt.get('model_state', ckpt), strict=False)

    B = 1
    device = 'cuda'

    print("="*50)
    print("FDM Decode速度测试")
    print("="*50)

    # 1. 原始Python循环decode
    print("\n[Python循环] 测试中...")
    n_steps = 100
    tokens = torch.randint(0, 100277, (B, 1), device=device)
    t0 = time.perf_counter()
    with torch.no_grad():
        for step in range(n_steps):
            tok = tokens[:, -1:]
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                logits = model(tok)
            next_tok = logits[:, -1:].argmax(-1)
            tokens = torch.cat([tokens, next_tok], dim=1)
    t1 = time.perf_counter()
    py_speed = n_steps / (t1 - t0)
    print(f"  速度: {py_speed:.1f} tok/s")

    # 2. Triton fused kernel decode
    print("\n[Triton Fused] 测试中...")
    decoder = FDMDecoder(model)
    h_states = decoder.init_hidden(B, device)

    # warmup
    tok = torch.randint(0, 100277, (B,), device=device)
    for _ in range(10):
        _, h_states = decoder.step(tok, h_states, 0)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for step in range(n_steps):
        tok = torch.randint(0, 100277, (B,), device=device)
        logits, h_states = decoder.step(tok, h_states, step)
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    triton_speed = n_steps / (t1 - t0)
    print(f"  速度: {triton_speed:.1f} tok/s")

    print(f"\n加速比: {triton_speed/py_speed:.1f}×")
    print(f"Python: {py_speed:.1f} tok/s")
    print(f"Triton: {triton_speed:.1f} tok/s")

    # 3. 测试单步kernel正确性
    print("\n[正确性验证]")
    D = 576; batch = 2
    h = torch.randn(batch, D, device=device)
    theta = torch.randn(batch, D, device=device) * 0.1
    r_t = torch.randn(batch, D, device=device)
    i_t = torch.randn(batch, D, device=device)
    p = torch.rand(batch, device=device) * 0.5

    h_triton = fdm_decode_step(h, theta, r_t, i_t, p)

    # Python参考实现
    h_ref = h.clone()
    for d in range(0, D-1, 2):
        c = torch.cos(-theta[:, d]); s = torch.sin(-theta[:, d])
        h0 = h_ref[:, d].clone(); h1 = h_ref[:, d+1].clone()
        h_ref[:, d]   = c*h0 - s*h1
        h_ref[:, d+1] = s*h0 + c*h1
    p_exp = p.unsqueeze(-1)
    h_ref = (1 - p_exp) * h_ref + p_exp * (r_t + i_t)

    err = (h_triton - h_ref).abs().max().item()
    print(f"  最大误差: {err:.2e} ({'✓ 正确' if err < 1e-3 else '✗ 有误差'})")


if __name__ == '__main__':
    benchmark()
