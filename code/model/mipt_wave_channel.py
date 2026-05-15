"""mipt_wave_channel.py — wave channel with autograd-correct mipt_scan"""
import os, sys, math
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from triton_scan_v2 import mipt_scan


class MIPTWaveChannel(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.d_model = d_model
        self.W_r = nn.Linear(d_model, d_model, bias=False)
        self.W_i = nn.Linear(d_model, d_model, bias=False)
        self.W_theta = nn.Linear(d_model, d_model)
        self.W_pos = nn.Linear(2, d_model, bias=False)
        self.beta = nn.Parameter(torch.full((d_model,), 0.1))
        self.mu = nn.Parameter(torch.zeros(d_model))
        self.delta_gate = nn.Parameter(torch.zeros(1))   # ★ 单标量
    
    def forward(self, x):
        B, T, D = x.shape
        device = x.device
        x_in_dtype = x.dtype
        
        # 全程 fp32, 关闭 outer autocast 让 wave 参数自然参与图
        with torch.amp.autocast("cuda", enabled=False):
            x_fp32 = x.float() if x.dtype != torch.float32 else x
            
            t_idx = torch.arange(T, device=device, dtype=torch.float32)
            pos_feat = torch.stack([
                torch.sin(t_idx / T), torch.cos(t_idx / T)
            ], dim=-1).unsqueeze(0).expand(B, -1, -1)
            
            log_t = torch.log(t_idx + 2).unsqueeze(0).unsqueeze(-1)
            beta_log_t = self.beta.unsqueeze(0).unsqueeze(0) * log_t
            pos_term = self.W_pos(pos_feat)
            mu_term = self.mu.unsqueeze(0).unsqueeze(0)
            p = torch.sigmoid(beta_log_t + pos_term + mu_term).clamp(1e-3, 1 - 1e-3)
            
            theta = self.W_theta(x_fp32)
            inp_re = self.W_r(x_fp32); inp_im = self.W_i(x_fp32)
            inp = torch.cat([inp_re, inp_im], dim=-1)
            
            out_complex = mipt_scan(p, theta, inp)
            h_real = out_complex[:, :, :D]
            
            out_fp32 = h_real + self.delta_gate * x_fp32
        
        return out_fp32.to(x_in_dtype)


if __name__ == "__main__":
    """单测 wave 梯度"""
    torch.manual_seed(42)
    wave = MIPTWaveChannel(640).cuda()
    x = torch.randn(2, 256, 640, device='cuda', dtype=torch.bfloat16)
    
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y = wave(x)
    loss = y.float().sum()
    loss.backward()
    
    grads = {}
    for name in ['W_r', 'W_i', 'W_theta', 'W_pos']:
        g = getattr(wave, name).weight.grad
        grads[name] = g.norm().item() if g is not None else None
    grads['beta'] = wave.beta.grad.norm().item() if wave.beta.grad is not None else None
    grads['mu'] = wave.mu.grad.norm().item() if wave.mu.grad is not None else None
    grads['delta_gate'] = wave.delta_gate.grad.norm().item() if wave.delta_gate.grad is not None else None
    
    print("Wave 梯度 audit (bf16 autocast):")
    for k, v in grads.items():
        marker = "✅" if (v is not None and v > 0) else "❌"
        print(f"  {marker} {k}: {v}")
    
    if all(v is not None and v > 0 for v in grads.values()):
        print("\n✅✅✅ Wave 所有参数都有梯度!")
    else:
        print("\n❌ 有参数没收到梯度")
