"""测试 torch.compile 能不能加速 PyTorch wave"""
import sys, time
sys.path.insert(0, '/root/autodl-fs/FDM_NM_v311/code/fdm_core')
import torch
from pytorch_wave_channel import PyTorchWaveChannel

torch.manual_seed(0)
wave = PyTorchWaveChannel(d_model=640).cuda()
x = torch.randn(4, 4096, 640, device='cuda', requires_grad=True)

# Baseline
print("[Baseline 没 compile]")
for _ in range(3): h = wave(x); h.sum().backward(); wave.zero_grad(); x.grad=None
torch.cuda.synchronize(); t0=time.time()
for _ in range(3): h = wave(x); h.sum().backward(); wave.zero_grad(); x.grad=None
torch.cuda.synchronize()
t_baseline = (time.time()-t0)/3
print(f"  fwd+bwd: {t_baseline*1000:.0f} ms")

# torch.compile
print("\n[torch.compile mode='reduce-overhead']")
try:
    wave_c = torch.compile(wave, mode='reduce-overhead')
    for _ in range(3):  # warmup compile
        h = wave_c(x); h.sum().backward(); wave_c.zero_grad(); x.grad=None
    torch.cuda.synchronize(); t0=time.time()
    for _ in range(3): h = wave_c(x); h.sum().backward(); wave_c.zero_grad(); x.grad=None
    torch.cuda.synchronize()
    t_compile = (time.time()-t0)/3
    print(f"  fwd+bwd: {t_compile*1000:.0f} ms ({t_baseline/t_compile:.2f}x speedup)")
except Exception as e:
    print(f"  ❌ compile failed: {e}")
