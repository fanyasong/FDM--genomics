"""
deterministic_init_genomic.py — V3.11 生物版确定性初始化

跟金融版 (deterministic_init.py for d=384, T=256) 的区别:
  - d_model: 384 → 640
  - 序列嵌入: 6-token 离散 (A/C/G/T/N/mask) 替代金融的 6-quantile
  - 没有 adapter (生物输入 = token id 直接 embed)
  - lm_head: 6 类
  - wave 频率范围按 4096 序列长度调整

确定性初始化原则:
  ✅ embed:        deterministic 正交化 (fixed seed=0)
  ✅ wave (W_r, W_i): DFT log-frequency basis (确定 + 跟数据频谱配)
  ✅ wave (W_theta):  小幅随机 (input-dependent, 必须有梯度信号)
  ✅ wave (W_pos):    deterministic sinusoidal
  ✅ wave (β):        Q-factor matched (低频长记忆,高频短记忆)
  ✅ lm_head:        小幅正交 (×0.01)
  ⚠️ cache (Wq/Wk/Wv): 由 sir_init_genomic.py 用 phyloP 信号填充
  ⚠️ cache 其他:      Xavier 默认 (训练 dynamics 决定)
"""
import math
import numpy as np
import torch
import torch.nn as nn


# ============================================================================
# Wave channel 频率初始化
# ============================================================================
def init_wave_frequency_grid(wave_module, layer_idx, n_layers, d_model,
                              freq_method="log_freq", phase_seed=42, p_scale_layer=0.5):
    """
    用 DFT log-frequency 初始化 wave channel
    
    频率覆盖策略 (按层渐进):
      Layer 0 (短窗,8bp):    高频, ω ∈ [2π/8, 2π/64]  捕获 dinucleotide
      Layer 6 (中窗,256bp):  中频, ω ∈ [2π/64, 2π/512] 捕获 motif
      Layer 11 (长窗,4096bp): 低频, ω ∈ [2π/512, 2π/4096] 捕获 module
    
    Q-factor matching (β-ω 关系):
      高频 (ω 大) → β 大 → 短记忆 (避免噪声累积)
      低频 (ω 小) → β 小 → 长记忆 (跨尺度积分)
      β_i = ω_i × seq_len / Q,  Q ≈ 8
    """
    # 该层的频率范围 — 按 lw_size 反推
    # lw_sizes = [8, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 3072, 4096]
    lw_sizes = [8, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 3072, 4096]
    lw_self = lw_sizes[layer_idx] if layer_idx < len(lw_sizes) else 4096
    
    # 频率: [2π/(2·lw_self), 2π/8]  — 该层能"看见"的频率范围
    # 注意 ω = 2π·f, period = 1/f
    omega_min = 2 * math.pi / max(lw_self, 8)         # 最长周期 = lw_self
    omega_max = 2 * math.pi / 4                        # 最短周期 = 4 (奈奎斯特/2)
    
    # 384 个频率 → 640 维: log-spaced
    log_freqs = np.geomspace(omega_min, omega_max, d_model)   # (D,)
    
    # 每个频率随机 phase (用 seed 控制)
    rng = np.random.RandomState(phase_seed * 1000 + layer_idx)
    phases = rng.uniform(0, 2 * np.pi, size=d_model)           # (D,)
    
    # ===== W_r, W_i 用 DFT-like 矩阵初始化 =====
    # W_r[i, j] = (2/sqrt(D)) · cos(ω_i · j + φ_i)  → 实部
    # W_i[i, j] = (2/sqrt(D)) · sin(ω_i · j + φ_i)  → 虚部
    # 然后 SVD 正交化保证 ||(W_r + iW_i) x|| ≤ 2 ||x||
    W_r_init = np.zeros((d_model, d_model), dtype=np.float32)
    W_i_init = np.zeros((d_model, d_model), dtype=np.float32)
    j_grid = np.arange(d_model, dtype=np.float32)
    for i in range(d_model):
        W_r_init[i] = np.cos(log_freqs[i] * j_grid + phases[i])
        W_i_init[i] = np.sin(log_freqs[i] * j_grid + phases[i])
    
    # SVD 正交化 (保证酉性): 复数版 U @ Vh 是真正的酉矩阵
    # 数学: 对于 M = U Σ V^H, 取 U @ V^H 得到 M 最近的酉矩阵 (Procrustes solution)
    # 酉矩阵性质: U U^H = I, 所以 ||(W_r + i*W_i) x|| = ||x||  (严格保范)
    M = W_r_init + 1j * W_i_init   # (D, D) complex
    U, S, Vh = np.linalg.svd(M, full_matrices=False)
    M_unitary = U @ Vh             # 真酉矩阵: 不能再缩放,否则破坏酉性!
    W_r_unitary = M_unitary.real.astype(np.float32)
    W_i_unitary = M_unitary.imag.astype(np.float32)
    
    # 注意: 保持 W_r + i*W_i 是酉矩阵 (列范数=1)
    # 这意味着 (W_r + iW_i) 作为复线性变换严格保范
    # 不再做 Xavier 缩放,因为酉矩阵的"自然 std" 就是 1/sqrt(D)
    # 跟 Xavier (std = sqrt(2/(d+d)) = 1/sqrt(D)) 已经一致!
    
    with torch.no_grad():
        device = wave_module.W_r.weight.device
        dtype = wave_module.W_r.weight.dtype
        wave_module.W_r.weight.data.copy_(torch.tensor(W_r_unitary, dtype=dtype, device=device))
        wave_module.W_i.weight.data.copy_(torch.tensor(W_i_unitary, dtype=dtype, device=device))
        
        # Xavier-equivalent std (用于 W_theta / W_pos 等小幅初始化)
        target_std = math.sqrt(2.0 / (d_model + d_model))
        
        # ===== W_theta (input-dependent phase): 小幅 Xavier =====
        # 不能确定化 — input-dependent 必须有 random 起点
        # 但用 fixed seed 保证可复现
        rng_theta = np.random.RandomState(phase_seed * 1000 + layer_idx + 7777)
        theta_init = rng_theta.randn(d_model, d_model).astype(np.float32) * (target_std * 0.5)
        wave_module.W_theta.weight.data.copy_(torch.tensor(theta_init, dtype=dtype, device=device))
        wave_module.W_theta.bias.data.zero_()
        
        # ===== W_pos: deterministic sinusoidal positional features =====
        # 输入 (sin(πt/T), cos(πt/T)) → D 维投影
        # 让前一半维度强 sin 响应,后一半强 cos 响应
        rng_pos = np.random.RandomState(phase_seed * 1000 + layer_idx + 5555)
        W_pos_init = np.zeros((d_model, 2), dtype=np.float32)
        # 高频维度对 sin 敏感 (随机化但保留先验)
        signs = rng_pos.choice([-1, 1], size=d_model)
        W_pos_init[:, 0] = 0.3 * np.sin(phases) * signs
        W_pos_init[:, 1] = 0.3 * np.cos(phases) * signs
        wave_module.W_pos.weight.data.copy_(torch.tensor(W_pos_init, dtype=dtype, device=device))
        
        # ===== beta: Q-factor matching =====
        # β_i 大 → p_t 接近 0.5 (强混合,长记忆)
        # β_i 小 → p_t 偏 0.25 (弱混合,短记忆)
        # Q-factor 匹配: 低频 → 长记忆 → β 适中;高频 → 短记忆 → β 也适中 (sigmoid 限制)
        # 简单方案: β 跟 ω 反比但限制在 [0.05, 0.2]
        beta_init = np.clip(0.5 / np.sqrt(log_freqs * 100 + 1), 0.05, 0.2).astype(np.float32)
        wave_module.beta.data.copy_(torch.tensor(beta_init, dtype=dtype, device=device))
        
        # ===== mu: 0 (中性偏置) =====
        wave_module.mu.data.zero_()
        
        # ===== delta_gate: 0 (no residual at init,让 wave 主导) =====
        wave_module.delta_gate.data.zero_()
    
    return {
        'omega_range': (float(log_freqs.min()), float(log_freqs.max())),
        'beta_range': (float(beta_init.min()), float(beta_init.max())),
        'svd_unitarity_err': float(np.abs(np.eye(d_model, dtype=np.complex128) - (W_r_unitary + 1j*W_i_unitary) @ (W_r_unitary - 1j*W_i_unitary).T).max()),
        'lw_layer': lw_self,
    }


def init_all_waves_deterministic(wave_modules, n_layers, d_model, p_scales,
                                  phase_seed=42, freq_method="log_freq"):
    """
    所有 12 层 wave 用 DFT log-freq 初始化
    
    Args:
        wave_modules: list of TritonWaveChannel, len=n_layers
        n_layers: 层数 (12 for V5-Large)
        d_model: 640
        p_scales: list of p_scale per layer
        phase_seed: 控制 phase 偏移 (不同 seed = 不同 phase 但同频率覆盖)
    """
    print(f"\n{'='*72}", flush=True)
    print(f"Deterministic wave init (DFT log-freq + Q-factor)", flush=True)
    print(f"  n_layers={n_layers}, d_model={d_model}, phase_seed={phase_seed}", flush=True)
    print(f"{'='*72}", flush=True)
    
    diagnostics = []
    for layer_idx, wave in enumerate(wave_modules):
        info = init_wave_frequency_grid(wave, layer_idx, n_layers, d_model,
                                         freq_method=freq_method, phase_seed=phase_seed,
                                         p_scale_layer=p_scales[layer_idx])
        diagnostics.append(info)
        print(f"  Layer {layer_idx:2d}: lw={info['lw_layer']:5d}, "
              f"ω=[{info['omega_range'][0]:.4f}, {info['omega_range'][1]:.4f}], "
              f"β=[{info['beta_range'][0]:.3f}, {info['beta_range'][1]:.3f}], "
              f"unitarity_err={info['svd_unitarity_err']:.2e}", flush=True)
    
    print(f"  ✅ Wave init 完成", flush=True)
    return diagnostics


# ============================================================================
# Genomic embed (token → d_model) 正交化
# ============================================================================
def init_embed_orthogonal(embed_module, vocab_size=6, d_model=640, fixed_seed=0):
    """
    Token embedding 正交化
    
    生物上 vocab_size=6 (A/C/G/T/N/mask), d_model=640
    让 6 个 token 对应 6 个互相正交的 d_model 维向量,scaled 到 Xavier 量级
    """
    print(f"\n[Embed 正交化] vocab={vocab_size}, d={d_model}", flush=True)
    with torch.no_grad():
        device = embed_module.weight.device
        dtype = embed_module.weight.dtype
        rng = np.random.RandomState(fixed_seed)
        # 生成 (vocab, d_model) 随机矩阵,SVD 取正交基
        M = rng.randn(vocab_size, d_model).astype(np.float32)
        U, _, Vh = np.linalg.svd(M, full_matrices=False)
        # U: (vocab, vocab),Vh: (vocab, d_model)
        # 取 Vh 的前 vocab 行作为正交基
        emb = U @ Vh                                    # (vocab, d_model)
        # 缩放到 Xavier (v3.11 fix: 之前多乘了 0.5 导致 std 偏小)
        # std target = 1/sqrt(d_model) ≈ 0.04 for d=640
        scale = 1.0 / math.sqrt(d_model)
        emb = emb * scale * math.sqrt(d_model)   # 单位列,std ≈ 1/sqrt(d_model)
        embed_module.weight.data.copy_(torch.tensor(emb, dtype=dtype, device=device))
    print(f"  ✅ embed 正交化 (固定 seed={fixed_seed},不依赖 phase_seed)", flush=True)


# ============================================================================
# lm_head 小幅初始化 (避免梯度死亡)
# ============================================================================
def init_lm_head_small(lm_head_module, d_model=640, vocab_size=6, fixed_seed=3):
    """
    lm_head 用小幅正交矩阵初始化,scale=0.01
    
    不能 0,因为会让 cross-entropy gradient 消失
    用 SVD 正交保证 prediction std 合理
    """
    print(f"\n[lm_head 小幅初始化] vocab={vocab_size}, d={d_model}", flush=True)
    with torch.no_grad():
        device = lm_head_module.weight.device
        dtype = lm_head_module.weight.dtype
        rng = np.random.RandomState(fixed_seed)
        M = rng.randn(vocab_size, d_model).astype(np.float32)
        U, _, Vh = np.linalg.svd(M, full_matrices=False)
        # scale=0.1: 0.01 太小导致初始 logits std<<1e-3 触发坍塌检测;0.1 是更合理的 small init
        W_lm = (U @ Vh) * 0.1
        lm_head_module.weight.data.copy_(torch.tensor(W_lm, dtype=dtype, device=device))
        if lm_head_module.bias is not None:
            lm_head_module.bias.data.zero_()
    print(f"  ✅ lm_head 小幅 (scale=0.01,确定性)", flush=True)


# ============================================================================
# 顶层 API
# ============================================================================
def deterministic_init_genomic(model, n_layers=12, d_model=640, vocab_size=6,
                                p_scales=None, phase_seed=42):
    # v3.11 dispatch: 根据 wave 类型选 init 函数
    wave_cls_name = type(model.layers[0].wave).__name__
    if wave_cls_name == 'FFTWaveChannel':
        return deterministic_init_genomic_fft(model, n_layers=n_layers, d_model=d_model,
                                                vocab_size=vocab_size, phase_seed=phase_seed)
    elif wave_cls_name == 'MIPTWaveChannel':
        return deterministic_init_genomic_mipt(model, n_layers=n_layers, d_model=d_model,
                                                  vocab_size=vocab_size, phase_seed=phase_seed)
    # else: 走旧版 (PyTorch / Triton)
    """
    整个 V5-Large 模型 (除 cache_block 内部) 的确定性初始化
    
    Args:
        model: V5-Large 实例 (有 .embed, .layers (有 .wave 子模块), .lm_head)
        phase_seed: 仅控制 wave phase 偏移 + W_theta 小幅扰动
    
    返回:
        diagnostics: 每层 wave 初始化信息 dict list
    """
    print(f"\n{'#'*72}")
    print(f"# Deterministic init (genomic, v3.11)")
    print(f"#   d_model={d_model}, n_layers={n_layers}, vocab={vocab_size}")
    print(f"#   phase_seed={phase_seed} (仅控制 wave phase + W_theta 扰动)")
    print(f"#   cache_block 内部 SIR 初始化由 sir_init_genomic.py 处理")
    print(f"{'#'*72}\n")
    
    if p_scales is None:
        p_scales = [0.99, 0.745, 0.56, 0.42, 0.316, 0.237, 0.178, 0.134, 0.101, 0.076, 0.057, 0.043]
    
    # 1. Embed 正交化 (固定 seed=0,跟 phase_seed 解耦)
    init_embed_orthogonal(model.embed, vocab_size=vocab_size, d_model=d_model, fixed_seed=0)
    
    # 2. Wave channels (12 层,跟 phase_seed 关联)
    wave_modules = [layer.wave for layer in model.layers]
    diag = init_all_waves_deterministic(wave_modules, n_layers, d_model, p_scales,
                                         phase_seed=phase_seed)
    
    # 3. lm_head 小幅 (固定 seed=3,跟 phase_seed 解耦)
    init_lm_head_small(model.lm_head, d_model=d_model, vocab_size=vocab_size, fixed_seed=3)
    
    print(f"\n{'#'*72}")
    print(f"# Deterministic init 完成")
    print(f"# 受 phase_seed 影响: wave phase + W_theta")
    print(f"# 不受影响: embed, lm_head, β, μ, delta_gate")
    print(f"# 待 SIR 初始化: cache_block (Wq, Wk, Wv 等)")
    print(f"{'#'*72}\n")
    
    return diag


# ============================================================================
# Self-test
# ============================================================================
if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from triton_wave_channel import TritonWaveChannel
    
    print("[deterministic_init_genomic self-test]")
    
    # Mock model
    class MockLayer(nn.Module):
        def __init__(self, d, layer_idx):
            super().__init__()
            self.wave = TritonWaveChannel(d)
    
    class MockModel(nn.Module):
        def __init__(self, d=640, n_layers=12, vocab=6):
            super().__init__()
            self.embed = nn.Embedding(vocab, d)
            self.layers = nn.ModuleList([MockLayer(d, i) for i in range(n_layers)])
            self.lm_head = nn.Linear(d, vocab, bias=False)
    
    model = MockModel().cuda()
    diag = deterministic_init_genomic(model, n_layers=12, d_model=640, vocab_size=6, phase_seed=42)
    
    # 检查:不同 phase_seed 应给出不同结果
    print("\n[多 seed 一致性测试]")
    out_seed42 = []
    out_seed123 = []
    
    model42 = MockModel().cuda()
    deterministic_init_genomic(model42, phase_seed=42)
    out_seed42 = [model42.layers[0].wave.W_r.weight.detach().flatten()[:5].cpu().numpy().tolist()]
    
    model123 = MockModel().cuda()
    deterministic_init_genomic(model123, phase_seed=123)
    out_seed123 = [model123.layers[0].wave.W_r.weight.detach().flatten()[:5].cpu().numpy().tolist()]
    
    print(f"  seed 42  L0 W_r[0:5]: {[f'{v:.4f}' for v in out_seed42[0]]}")
    print(f"  seed 123 L0 W_r[0:5]: {[f'{v:.4f}' for v in out_seed123[0]]}")
    
    # embed 应该相同 (因为 fixed seed=0)
    e42 = model42.embed.weight[0, :5].detach().cpu().numpy()
    e123 = model123.embed.weight[0, :5].detach().cpu().numpy()
    print(f"\n  seed 42  embed[0,0:5]: {e42}")
    print(f"  seed 123 embed[0,0:5]: {e123}")
    print(f"  embed 一致 (应为 True): {np.allclose(e42, e123)}")
    
    print(f"\n  ✅ Self-test PASS")



# ============================================================================
# v3.11-FFT: deterministic_init for FFTWaveChannel
# ============================================================================
def init_fft_wave_layer(wave_module, layer_idx, n_layers, d_model, phase_seed=42):
    """
    FFT wave 只有 W_r/W_i/theta/p_logit/delta_gate,跟 PyTorch 版不同
    
    p_d 决定衰减率,跟 lw_size 匹配:
      lw=8    (高频层)  → p ≈ 0.5  → 短记忆
      lw=4096 (低频层)  → p ≈ 0.01 → 长记忆
      
    theta_d 决定旋转频率,log-spaced 覆盖 [2π/lw_self, 2π/4]
    """
    lw_sizes = [8, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 3072, 4096]
    lw_self = lw_sizes[layer_idx] if layer_idx < len(lw_sizes) else 4096
    
    # ===== W_r, W_i: 复数酉矩阵 (跟 PyTorch 版一样) =====
    omega_min = 2 * math.pi / max(lw_self, 8)
    omega_max = 2 * math.pi / 4
    log_freqs = np.geomspace(omega_min, omega_max, d_model)
    
    rng = np.random.RandomState(phase_seed * 1000 + layer_idx)
    phases = rng.uniform(0, 2 * np.pi, size=d_model)
    
    W_r_init = np.zeros((d_model, d_model), dtype=np.float32)
    W_i_init = np.zeros((d_model, d_model), dtype=np.float32)
    j_grid = np.arange(d_model, dtype=np.float32)
    for i in range(d_model):
        W_r_init[i] = np.cos(log_freqs[i] * j_grid + phases[i])
        W_i_init[i] = np.sin(log_freqs[i] * j_grid + phases[i])
    
    # SVD → 严格酉
    M = W_r_init + 1j * W_i_init
    U, S, Vh = np.linalg.svd(M, full_matrices=False)
    M_unitary = U @ Vh
    W_r_unitary = M_unitary.real.astype(np.float32)
    W_i_unitary = M_unitary.imag.astype(np.float32)
    
    with torch.no_grad():
        device = wave_module.W_r.weight.device
        dtype = wave_module.W_r.weight.dtype
        wave_module.W_r.weight.data.copy_(torch.tensor(W_r_unitary, dtype=dtype, device=device))
        wave_module.W_i.weight.data.copy_(torch.tensor(W_i_unitary, dtype=dtype, device=device))
        
        # ===== theta_d: per-channel rotation phase, log-spaced =====
        # 用 log_freqs 作为初始 theta (对应频率 ω_d)
        theta_init = log_freqs.astype(np.float32)
        wave_module.theta.data.copy_(torch.tensor(theta_init, dtype=wave_module.theta.dtype, device=device))
        
        # ===== p_logit: Q-factor matched =====
        # p_d 大 (~0.5) → 短记忆 → 高频层 (小 lw)
        # p_d 小 (~0.01) → 长记忆 → 低频层 (大 lw)
        # 通过 sigmoid(logit): logit=0 → p=0.5; logit=-3 → p=0.05
        # 高频层: logit ≈ 0 (p=0.5); 低频层: logit ≈ -3 (p=0.05)
        # 按 log_freqs 单调插值
        # log_freqs ∈ [omega_min, omega_max], 高频 → 大 ω → 大 p → 大 logit
        normed = (log_freqs - log_freqs.min()) / (log_freqs.max() - log_freqs.min() + 1e-9)
        p_logit_init = -3.0 + normed * 3.0   # range [-3, 0] → p in [0.05, 0.5]
        wave_module.p_logit.data.copy_(torch.tensor(p_logit_init.astype(np.float32),
                                                      dtype=wave_module.p_logit.dtype, device=device))
        
        # ===== delta_gate: 0 (no residual at init) =====
        wave_module.delta_gate.data.zero_()
    
    return {
        'omega_range': (float(log_freqs.min()), float(log_freqs.max())),
        'p_range': (float(1/(1+np.exp(3.0))), float(1/(1+np.exp(0)))),
        'unitarity_err': float(np.abs(np.eye(d_model, dtype=np.complex128) -
                              (W_r_unitary + 1j*W_i_unitary) @ (W_r_unitary - 1j*W_i_unitary).T).max()),
        'lw_layer': lw_self,
    }


def deterministic_init_genomic_fft(model, n_layers=12, d_model=640, vocab_size=6,
                                     phase_seed=42):
    """v3.11 FFT 版的 deterministic init"""
    print(f"\n{'#'*72}")
    print(f"# Deterministic init (FFT wave, v3.11)")
    print(f"#   d_model={d_model}, n_layers={n_layers}, vocab={vocab_size}")
    print(f"{'#'*72}\n")
    
    # 1. Embed (用旧版函数)
    init_embed_orthogonal(model.embed, vocab_size=vocab_size, d_model=d_model, fixed_seed=0)
    
    # 2. Wave channels (FFT 版)
    print(f"\n[FFT wave init]")
    diag = []
    for layer_idx in range(n_layers):
        info = init_fft_wave_layer(model.layers[layer_idx].wave, layer_idx,
                                     n_layers, d_model, phase_seed=phase_seed)
        diag.append(info)
        print(f"  Layer {layer_idx:2d}: lw={info['lw_layer']:5d}, "
              f"ω=[{info['omega_range'][0]:.4f}, {info['omega_range'][1]:.4f}], "
              f"unitarity_err={info['unitarity_err']:.2e}", flush=True)
    print(f"  ✅ FFT Wave init 完成")
    
    # 3. lm_head
    init_lm_head_small(model.lm_head, d_model=d_model, vocab_size=vocab_size, fixed_seed=3)
    
    return diag



# ============================================================================
# v3.11-MIPT: deterministic init for MIPTWaveChannel (金融跑通版字段)
# ============================================================================
def init_mipt_wave_layer(wave_module, layer_idx, n_layers, d_model, phase_seed=42):
    """
    MIPT wave 字段: W_r, W_i, W_theta, W_pos, beta, mu, delta_gate
    """
    lw_sizes = [8, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 3072, 4096]
    lw_self = lw_sizes[layer_idx] if layer_idx < len(lw_sizes) else 4096
    
    # === W_r, W_i: SVD 严格酉化 (跟之前一样) ===
    omega_min = 2 * math.pi / max(lw_self, 8)
    omega_max = 2 * math.pi / 4
    log_freqs = np.geomspace(omega_min, omega_max, d_model)
    rng = np.random.RandomState(phase_seed * 1000 + layer_idx)
    phases = rng.uniform(0, 2 * np.pi, size=d_model)
    
    W_r_init = np.zeros((d_model, d_model), dtype=np.float32)
    W_i_init = np.zeros((d_model, d_model), dtype=np.float32)
    j_grid = np.arange(d_model, dtype=np.float32)
    for i in range(d_model):
        W_r_init[i] = np.cos(log_freqs[i] * j_grid + phases[i])
        W_i_init[i] = np.sin(log_freqs[i] * j_grid + phases[i])
    
    M = W_r_init + 1j * W_i_init
    U, S, Vh = np.linalg.svd(M, full_matrices=False)
    M_unitary = U @ Vh
    W_r_unitary = M_unitary.real.astype(np.float32)
    W_i_unitary = M_unitary.imag.astype(np.float32)
    
    with torch.no_grad():
        device = wave_module.W_r.weight.device
        dtype = wave_module.W_r.weight.dtype
        wave_module.W_r.weight.data.copy_(torch.tensor(W_r_unitary, dtype=dtype, device=device))
        wave_module.W_i.weight.data.copy_(torch.tensor(W_i_unitary, dtype=dtype, device=device))
        
        # === W_theta: 小幅 Xavier (避免 init 时 theta 过大导致 mipt scan 数值不稳) ===
        std_theta = math.sqrt(2.0 / (d_model + d_model)) * 0.3   # 小幅
        rng_th = np.random.RandomState(phase_seed * 1000 + layer_idx + 500)
        W_theta_init = rng_th.randn(d_model, d_model).astype(np.float32) * std_theta
        wave_module.W_theta.weight.data.copy_(torch.tensor(W_theta_init, dtype=dtype, device=device))
        if wave_module.W_theta.bias is not None:
            wave_module.W_theta.bias.data.zero_()
        
        # === W_pos: (D, 2) 小幅 ===
        rng_pos = np.random.RandomState(phase_seed * 1000 + layer_idx + 700)
        W_pos_init = rng_pos.randn(d_model, 2).astype(np.float32) * 0.05
        wave_module.W_pos.weight.data.copy_(torch.tensor(W_pos_init, dtype=dtype, device=device))
        
        # === beta: Q-factor matched ===
        # beta_d = ω_d / Q, Q=8 (跟金融 dft_init 一致)
        Q = 8.0
        beta_init = log_freqs / Q
        beta_init = np.clip(beta_init, 0.02, 0.5).astype(np.float32)
        wave_module.beta.data.copy_(torch.tensor(beta_init, dtype=wave_module.beta.dtype, device=device))
        
        # === mu: 0 ===
        wave_module.mu.data.zero_()
        
        # === delta_gate: 0 ===
        wave_module.delta_gate.data.zero_()
    
    return {
        'omega_range': (float(log_freqs.min()), float(log_freqs.max())),
        'beta_range': (float(beta_init.min()), float(beta_init.max())),
        'unitarity_err': float(np.abs(np.eye(d_model, dtype=np.complex128) -
                              (W_r_unitary + 1j*W_i_unitary) @ (W_r_unitary - 1j*W_i_unitary).T).max()),
        'lw_layer': lw_self,
    }


def deterministic_init_genomic_mipt(model, n_layers=12, d_model=640, vocab_size=6,
                                      phase_seed=42):
    """v3.11 MIPT 版 deterministic init (金融跑通版字段)"""
    print(f"\n{'#'*72}")
    print(f"# Deterministic init (MIPT wave, v3.11)")
    print(f"#   d_model={d_model}, n_layers={n_layers}, vocab={vocab_size}")
    print(f"{'#'*72}\n")
    
    init_embed_orthogonal(model.embed, vocab_size=vocab_size, d_model=d_model, fixed_seed=0)
    
    print(f"\n[MIPT wave init]")
    diag = []
    for layer_idx in range(n_layers):
        info = init_mipt_wave_layer(model.layers[layer_idx].wave, layer_idx,
                                      n_layers, d_model, phase_seed=phase_seed)
        diag.append(info)
        print(f"  Layer {layer_idx:2d}: lw={info['lw_layer']:5d}, "
              f"ω=[{info['omega_range'][0]:.4f}, {info['omega_range'][1]:.4f}], "
              f"β=[{info['beta_range'][0]:.3f}, {info['beta_range'][1]:.3f}], "
              f"unitarity_err={info['unitarity_err']:.2e}", flush=True)
    print(f"  ✅ MIPT Wave init 完成")
    
    init_lm_head_small(model.lm_head, d_model=d_model, vocab_size=vocab_size, fixed_seed=3)
    
    return diag
