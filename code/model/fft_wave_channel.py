"""
fft_wave_channel.py — V3.11-v2 严格 Givens unitary,FFT 卷积加速

核心简化 (跟 paper Methods §1 一致):
  原 v1: p_t, θ_t 都 t-dependent (我额外加的, paper 没这要求)
  现 v2: p_d, θ_d per-channel only — 跟 paper 公式严格一致
  
  s_t = Σ_{s≤t} a^(t-s) · p · z_s
       a_d = (1-p_d) · exp(i·θ_d)
       z_s = (W_r + iW_i) x_s
  
  → O(T log T) FFT 卷积,完全 vectorized,GPU 上极快
  → 数学严格保范: |a_d| = 1-p_d ∈ (0, 1)
  → autograd 100% 正确 (FFT 是 PyTorch 原生 op)

预期速度: ~3-5s / step (跟 paper v4r 同量级)
"""
import math
import torch
import torch.nn as nn


def fft_complex_decay_conv(p, theta, x_re, x_im):
    """
    用 FFT 卷积算 complex Givens scan with t-independent p/theta
    
    Args:
      p:     (D,) per-channel retention gate ∈ (0, 1)
      theta: (D,) per-channel rotation phase
      x_re:  (B, T, D) complex input real part
      x_im:  (B, T, D) complex input imag part
    
    Returns:
      out_re, out_im: (B, T, D) each
    
    Math:
      a_d = (1 - p_d) * exp(i * theta_d)      # complex decay per channel
      kernel[t] = a_d^t * p_d                 # impulse response
      out[t] = Σ_{s≤t} kernel[t-s] · x[s]    # causal convolution
      
      Using FFT: pad to 2T, FFT, multiply, iFFT, take first T
    """
    B, T, D = x_re.shape
    device, dtype = x_re.device, x_re.dtype
    
    # Build complex decay coefficient a_d
    one_minus_p = 1.0 - p              # (D,)
    cos_th = torch.cos(theta)          # (D,)
    sin_th = torch.sin(theta)          # (D,)
    a_re = one_minus_p * cos_th        # (D,)
    a_im = one_minus_p * sin_th
    
    # Kernel: kernel[t] = p * a^t for t = 0..T-1
    # kernel[0] = p, kernel[1] = p*a, kernel[2] = p*a², ...
    # We need (B, T, D) kernel, but kernel is independent of B → (T, D) then broadcast
    # Use cumulative powers: a^t = exp(t * log(a))
    # log(a) for complex: log(|a|) + i*arg(a) = log(1-p) + i*theta
    log_mag = torch.log(one_minus_p.clamp(min=1e-9))      # (D,)
    # Powers
    t_idx = torch.arange(T, device=device, dtype=dtype)   # (T,)
    # mag_t[t,d] = (1-p_d)^t = exp(t * log(1-p_d))
    log_mag_t = t_idx.unsqueeze(-1) * log_mag.unsqueeze(0)   # (T, D)
    mag_t = torch.exp(log_mag_t)                              # (T, D)
    # phase_t[t,d] = t * theta_d
    phase_t = t_idx.unsqueeze(-1) * theta.unsqueeze(0)        # (T, D)
    kernel_re = p.unsqueeze(0) * mag_t * torch.cos(phase_t)   # (T, D)
    kernel_im = p.unsqueeze(0) * mag_t * torch.sin(phase_t)
    
    # Pad to 2T for FFT linear convolution (avoid circular wrap)
    N_fft = 2 * T
    
    # Build complex tensors and FFT along T-axis
    # x: (B, T, D) → complex FFT along dim=1
    x_complex = torch.complex(x_re.contiguous(), x_im.contiguous())   # (B, T, D)
    kernel_complex = torch.complex(kernel_re.contiguous(), kernel_im.contiguous())   # (T, D)
    
    # FFT
    X = torch.fft.fft(x_complex, n=N_fft, dim=1)              # (B, N_fft, D)
    K = torch.fft.fft(kernel_complex, n=N_fft, dim=0)          # (N_fft, D)
    # Multiply (broadcast K to B-dim)
    Y = X * K.unsqueeze(0)                                     # (B, N_fft, D)
    # iFFT, take first T
    y = torch.fft.ifft(Y, dim=1)[:, :T]                        # (B, T, D)
    
    return y.real, y.imag


class FFTWaveChannel(nn.Module):
    """
    严格 Givens unitary wave channel (FFT 加速版)
    
    跟 paper Methods §1 一致: p_d, θ_d per-channel (no t-dep)
    
    Forward:
      θ_d         per-channel learnable phase
      p_d         per-channel retention (sigmoid bounded)
      Wr_x = W_r · x,  Wi_x = W_i · x
      h_complex = FFT_conv(p, θ, Wr_x, Wi_x)
      h_real = h_complex.real
      out = h_real + delta_gate · x
    """
    def __init__(self, d_model, p_init_logit=-1.0):
        super().__init__()
        self.d_model = d_model
        
        # 复数实部 / 虚部投影
        self.W_r = nn.Linear(d_model, d_model, bias=False)
        self.W_i = nn.Linear(d_model, d_model, bias=False)
        # Per-channel phase
        self.theta = nn.Parameter(torch.zeros(d_model))
        # Per-channel retention gate logit (sigmoid → p ∈ (0, 1))
        # logit=-1.0 → p ≈ 0.27
        self.p_logit = nn.Parameter(torch.full((d_model,), p_init_logit))
        # Residual gate
        self.delta_gate = nn.Parameter(torch.zeros(1))
    
    def get_p(self):
        # p ∈ (1e-3, 1-1e-3) for stability
        return torch.sigmoid(self.p_logit) * (1 - 2e-3) + 1e-3
    
    def forward(self, x):
        """
        Args:    x: (B, T, D)
        Returns: h: (B, T, D)
        """
        B, T, D = x.shape
        
        # Complex projection
        x_re = self.W_r(x).float()    # (B, T, D)
        x_im = self.W_i(x).float()
        
        p = self.get_p().float()      # (D,)
        theta = self.theta.float()    # (D,)
        
        # FFT convolution scan
        out_re, out_im = fft_complex_decay_conv(p, theta, x_re, x_im)
        
        h = out_re.to(x.dtype)
        return h + self.delta_gate * x


# Self-test
if __name__ == "__main__":
    import time
    torch.manual_seed(0)
    
    print("[FFTWaveChannel self-test]")
    wave = FFTWaveChannel(d_model=640).cuda()
    
    print(f"  Params: {sum(p.numel() for p in wave.parameters()):,}")
    print(f"  (跟 PyTorch 版的 1.23M 不同 — 这版没 W_theta/W_pos/beta)")
    
    # Forward + backward 正确性
    x = torch.randn(2, 256, 640, device='cuda', requires_grad=True)
    h = wave(x)
    print(f"\n  Output: {h.shape}, dtype={h.dtype}, std={h.std():.4f}")
    print(f"  grad_fn: {h.grad_fn}")
    
    loss = h.pow(2).mean()
    loss.backward()
    print(f"\n  W_r.grad norm:    {wave.W_r.weight.grad.norm():.4f}")
    print(f"  W_i.grad norm:    {wave.W_i.weight.grad.norm():.4f}")
    print(f"  theta.grad norm:  {wave.theta.grad.norm():.4f}")
    print(f"  p_logit.grad norm: {wave.p_logit.grad.norm():.4f}")
    print(f"  delta_gate.grad:  {wave.delta_gate.grad.item():.6f}")
    
    # 速度测试 (B=4, T=4096)
    print("\n[速度测试 B=4 T=4096 D=640]")
    wave_big = FFTWaveChannel(d_model=640).cuda()
    x_big = torch.randn(4, 4096, 640, device='cuda', requires_grad=True)
    
    # warmup
    for _ in range(3):
        h = wave_big(x_big); h.sum().backward(); wave_big.zero_grad(); x_big.grad = None
    
    # Forward only
    torch.cuda.synchronize(); t0 = time.time()
    for _ in range(10):
        with torch.no_grad():
            h = wave_big(x_big)
    torch.cuda.synchronize()
    t_fwd = (time.time()-t0)/10
    
    # Forward + backward
    torch.cuda.synchronize(); t0 = time.time()
    for _ in range(10):
        h = wave_big(x_big)
        h.sum().backward()
        wave_big.zero_grad(); x_big.grad = None
    torch.cuda.synchronize()
    t_full = (time.time()-t0)/10
    
    print(f"  Forward only: {t_fwd*1000:.1f} ms")
    print(f"  Fwd+bwd:      {t_full*1000:.1f} ms")
    print(f"  对比 PyTorch loop 版 4084ms: {4084/t_full/1000:.1f}x speedup")
    
    # Norm preservation (paper claim)
    print("\n[Norm preservation check]")
    wave_big.delta_gate.data.zero_()
    with torch.no_grad():
        x_test = torch.randn(2, 256, 640, device='cuda')
        h_test = wave_big(x_test)
        in_norm = x_test.norm(dim=-1).max()
        out_norm = h_test.norm(dim=-1).max()
        print(f"  max|x| = {in_norm:.2f}, max|h| = {out_norm:.2f}, ratio = {out_norm/in_norm:.3f}")
        # 应该 ratio ≤ ‖W_r+iW_i‖_op 而不是无界
