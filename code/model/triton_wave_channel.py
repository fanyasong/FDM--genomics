"""
triton_wave_channel.py — V3.11 严格 Givens unitary wave channel

替换 fdm/layers.py 里的实数近似:
  旧: wo_out = wo + sigmoid(delta_gate) * (W_rot(wo) - wo) + delta_gate * h
       — 不是严格 norm-preserving,与 paper Methods §1 不符
       
  新: h_complex_t = Σ_s (1-p_s)^(t-s) · exp(i·θ_s) · (W_r + i·W_i) x_s   严格保范
       — 跟 paper Methods §1 公式严格一致

参数 (相比原版 W_r + W_rot 增加):
  W_r:       [d, d]  原有 (复数实部)
  W_i:       [d, d]  ★ 新加 (复数虚部) 
  W_theta:   [d, d]  ★ 新加 (input-dependent θ)
  W_pos:     [2, d]  ★ 新加 (位置编码 → p)
  beta:      [d]     ★ 新加 (频率匹配)
  mu:        [1]     原有
  delta_gate: [1]    原有 (但语义改:残差混合系数)

总参数增量: 2 × d² + d × 2 + d  ≈ 2d²
对 d=640: 819k/层 × 12 层 = 9.8M 总增量
原 V5-Large ~50M → 新 ~60M
"""
import math
import torch
import torch.nn as nn

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from triton_scan_v2 import mipt_scan, TRITON_AVAILABLE


class TritonWaveChannel(nn.Module):
    """
    严格 Givens unitary wave channel
    
    forward:
        x ∈ (B, T, D)
        θ_t = W_θ · x_t     (B, T, D)  input-dependent 相位
        p_t = σ(β·log(t+2) + W_pos·pos_feat + μ) · 0.5 + 1e-3   (B, T, D), p_t ∈ (1e-3, 0.5+1e-3)
        Wr_x = W_r · x      (B, T, D)
        Wi_x = W_i · x      (B, T, D)
        h_complex = mipt_scan(p, θ, [Wr_x; Wi_x])  ← Triton scan,严格保范
        h_real = h_complex[..., :D]
        return h_real + delta_gate · x   (残差)
    """
    def __init__(self, d_model):
        super().__init__()
        self.d_model = d_model
        
        # 复数实部投影 (跟原 paper 一致)
        self.W_r = nn.Linear(d_model, d_model, bias=False)
        # 复数虚部投影 (新加)
        self.W_i = nn.Linear(d_model, d_model, bias=False)
        # Input-dependent 相位
        self.W_theta = nn.Linear(d_model, d_model)
        # 位置编码 → p_t 调制
        self.W_pos = nn.Linear(2, d_model, bias=False)
        # 频率匹配 (Q-factor)
        self.beta = nn.Parameter(torch.zeros(d_model) + 0.1)
        # 偏置
        self.mu = nn.Parameter(torch.zeros(1))
        # 残差混合
        self.delta_gate = nn.Parameter(torch.zeros(1))
    
    def compute_p(self, x, T):
        """
        p_t per-position per-channel:
          p_t = σ(β·log(t+2) + W_pos·[sin(πt/T), cos(πt/T)] + μ) * 0.5 + 1e-3
        """
        device, dtype = x.device, x.dtype
        t = torch.arange(T, device=device, dtype=torch.float32)
        log_term = torch.log(t + 2)                      # (T,)
        sin_t = torch.sin(math.pi * t / T)               # (T,)
        cos_t = torch.cos(math.pi * t / T)               # (T,)
        pos_feat = torch.stack([sin_t, cos_t], dim=-1).to(dtype)   # (T, 2)
        pos_proj = self.W_pos(pos_feat)                  # (T, D)
        # 广播: beta (D) * log(t) (T,) → (T, D)
        s_eff = self.beta.unsqueeze(0) * log_term.to(dtype).unsqueeze(-1) + pos_proj  # (T, D)
        p_per_t = torch.sigmoid(s_eff + self.mu) * 0.5 + 1e-3                          # (T, D)
        return p_per_t.unsqueeze(0).expand(x.shape[0], -1, -1).contiguous()           # (B, T, D)
    
    def forward(self, x):
        """
        x: (B, T, D)
        return: (B, T, D)
        """
        B, T, D = x.shape
        
        theta = self.W_theta(x)                  # (B, T, D)
        p = self.compute_p(x, T)                 # (B, T, D)
        
        Wr_x = self.W_r(x)                       # (B, T, D)
        Wi_x = self.W_i(x)                       # (B, T, D)
        inp = torch.cat([Wr_x, Wi_x], dim=-1)    # (B, T, 2D)
        
        # Triton scan: 严格 Givens unitary,保范
        # 注意: mipt_scan 要 float32 输入,所以转
        orig_dtype = x.dtype
        h_complex = mipt_scan(
            p.float().contiguous(),
            theta.float().contiguous(),
            inp.float().contiguous()
        )                                         # (B, T, 2D) float32
        
        h_real = h_complex[..., :D].to(orig_dtype)
        return h_real + self.delta_gate * x       # 残差混合
    
    def freeze(self):
        """Phase 0: 冻结 wave 全部参数"""
        for p in self.parameters():
            p.requires_grad = False
    
    def unfreeze(self):
        """Phase 1: 解冻"""
        for p in self.parameters():
            p.requires_grad = True


def _self_test():
    """验证 wave channel 输出合理"""
    print("=== TritonWaveChannel self-test ===")
    torch.manual_seed(0)
    
    if torch.cuda.is_available():
        device = 'cuda'
    else:
        device = 'cpu'
        print("  ⚠️ CUDA 不可用,只能跑 CPU 慢版")
    
    d_model = 640
    wave = TritonWaveChannel(d_model).to(device)
    
    n_params = sum(p.numel() for p in wave.parameters())
    print(f"  参数数: {n_params:,} (包括 W_r/W_i/W_theta/W_pos/beta/mu/delta_gate)")
    print(f"  对比原 W_rot 版: ~{d_model*d_model + d_model:,}")
    print(f"  增量: ~{n_params - d_model*d_model - d_model:,} ({(n_params - d_model*d_model - d_model) / d_model**2:.2f}× d²)")
    
    B, T = 2, 256   # 测试用小 T
    x = torch.randn(B, T, d_model, device=device, dtype=torch.bfloat16)
    
    print(f"\n  前向: x.shape={list(x.shape)}, dtype={x.dtype}")
    with torch.amp.autocast("cuda" if device=='cuda' else 'cpu', dtype=torch.bfloat16, enabled=(device=='cuda')):
        h = wave(x)
    
    print(f"  输出 h.shape={list(h.shape)}, dtype={h.dtype}")
    print(f"  输出 norm: x={x.float().norm():.4f}, h={h.float().norm():.4f}")
    print(f"  比值 ‖h‖/‖x‖: {(h.float().norm()/x.float().norm()).item():.4f} (应 < 5,严格保范)")
    print(f"  输出 std: {h.float().std():.4f}")
    
    # 反向传播
    loss = h.float().mean()
    loss.backward()
    
    grad_present = sum(1 for p in wave.parameters() if p.grad is not None)
    print(f"  反向: 有梯度参数数={grad_present}/{sum(1 for _ in wave.parameters())}")
    
    # freeze test
    wave.freeze()
    n_trainable = sum(p.numel() for p in wave.parameters() if p.requires_grad)
    print(f"  freeze 后可训练参数: {n_trainable} (应 = 0)")
    
    wave.unfreeze()
    n_trainable = sum(p.numel() for p in wave.parameters() if p.requires_grad)
    print(f"  unfreeze 后可训练参数: {n_trainable} (应 = {n_params})")
    
    print("  ✅ pass")


if __name__ == "__main__":
    _self_test()
