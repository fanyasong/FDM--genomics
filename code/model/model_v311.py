"""
model_v311.py — V5-Large v3.11 (金融 MIPT wave 外置 + SDPA cache)

架构:
  外置 MIPTWaveChannel (金融跑通过): W_r / W_i / W_theta / W_pos / beta / mu / delta_gate
                                     真 t-dep Givens unitary, Triton scan
  ECB 只用其 cache 部分: norm1/2/3 / Wq/Wk/Wv/Wg / W_content / ffn / mul_gate_coef
                        attention 改 SDPA (10-20x 加速, 数学等价)
  
  原 ECB 内部的 W_r/W_rot/_wave_scan 完全不用 (paper 实数版, 我们用复数严格版替代)
"""
import os, sys
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

FDM_LIB = "/root/autodl-fs/FDM-v2/code/FDM-v2"
if FDM_LIB not in sys.path:
    sys.path.insert(0, FDM_LIB)
from fdm.layers import EntropyCollapseBlock
from fdm.rope import get_rope_freqs, apply_rope

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mipt_wave_channel import MIPTWaveChannel


class WaveCacheBlock(nn.Module):
    """
    单层: MIPTWave (严格 Givens) → ECB cache (SDPA 加速)
    """
    def __init__(self, d_model, p_scale, win_size, top_k, vocab_size=6,
                 layer_idx=0, theta_hierarchy=False):
        super().__init__()
        self.d_model = d_model
        self.layer_idx = layer_idx
        
        # === 1. Wave: 金融 MIPT (严格 Givens unitary) ===
        self.wave = MIPTWaveChannel(d_model)
        
        # === 2. ECB: 只用其 cache 部分参数 ===
        self.cache_block = EntropyCollapseBlock(
            d_model=d_model, p_scale=p_scale, win_size=win_size,
            top_k=top_k, vocab_size=vocab_size, layer_idx=layer_idx,
            theta_hierarchy=theta_hierarchy,
        )
        # 关 experimental
        for attr in ['_m12_K', '_s_flow_coef']:
            if hasattr(self.cache_block, attr):
                setattr(self.cache_block, attr, 0)
        # ★ 关所有 paper ECB 的 Triton 开关 (它们要 fp32, 跟 autocast bf16 冲突) ★
        for attr in ['_m13_enabled', '_m14_enabled', 'use_v6', 'use_v7', 'use_v8', 'use_v9',
                       'surprise_cache', 'content_cache']:
            if hasattr(self.cache_block, attr):
                setattr(self.cache_block, attr, False)
        
        # === 3. 外层 gate ===
        self.gate_proj = nn.Linear(d_model, d_model)
        nn.init.zeros_(self.gate_proj.weight)
        nn.init.zeros_(self.gate_proj.bias)
        
        self.win_size = win_size
        self.top_k = top_k
    
    def forward(self, x, tokens, rope_cos, rope_sin):
        """
        x: (B, T, D)
        Returns: (B, T, D)
        """
        # 1) Wave: 金融 MIPT (严格 t-dep Givens)
        h_wave = self.wave(x)
        
        # 2) Cache: 只跑 ECB 的 cache 部分 (Wq/Wk/Wv + SDPA + Wg + mul_gate + FFN)
        ecb = self.cache_block
        
        if ecb.top_k <= 0:
            h_cache_attn = h_wave
        else:
            B, T, D = h_wave.shape
            xn = ecb.norm1(h_wave)
            
            q = ecb.Wq(ecb.norm2(h_wave))
            k = ecb.Wk(xn)
            v = ecb.Wv(xn)
            q, k = apply_rope(q, k, rope_cos, rope_sin)
            
            # Sparse mask (paper content-based路径)
            content_scores = ecb.W_content(xn).squeeze(-1)
            # NaN fix: init 时 W_content ≈ 0, 加扰动打破 ties
            if self.training:
                content_scores = content_scores + torch.randn_like(content_scores) * 1e-3
            mask = ecb._build_sparse_mask(content_scores, T, h_wave.device)
            
            # SDPA: 数学等价 manual bmm+softmax, GPU fused
            q_h = q.unsqueeze(1).contiguous()
            k_h = k.unsqueeze(1).contiguous()
            v_h = v.unsqueeze(1).contiguous()
            attn_mask = mask.unsqueeze(1)
            
            cache_out = F.scaled_dot_product_attention(
                q_h, k_h, v_h, attn_mask=attn_mask, dropout_p=0.0, is_causal=False,
            )
            cache_out = cache_out.squeeze(1)
            cache_out = torch.nan_to_num(cache_out, nan=0.0, posinf=10.0, neginf=-10.0)
            
            # Wave × cache 纠缠 (paper PHASE8_M8 严肃保留)
            gate = torch.sigmoid(ecb.Wg(h_wave))
            h_cache_attn = h_wave + gate * cache_out + torch.tanh(ecb.mul_gate_coef) * (h_wave * cache_out)
            h_cache_attn = torch.nan_to_num(h_cache_attn, nan=0.0).clamp(-50.0, 50.0)
        
        # FFN
        h_cache = h_cache_attn + ecb.ffn(ecb.norm3(h_cache_attn))
        
        # Outer gate fusion
        g = torch.sigmoid(self.gate_proj(h_wave))
        out = h_wave + g * (h_cache - h_wave)
        return out


class FDMv311(nn.Module):
    def __init__(self, d_model=640, n_layers=12, vocab_size=6,
                 p_scales=None, lw_sizes=None, k_sizes=None,
                 dropout=0.1, theta_hierarchy=False, max_seq_len=4096):
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        
        if p_scales is None:
            p_scales = [0.99, 0.745, 0.56, 0.42, 0.316, 0.237, 0.178, 0.134, 0.101, 0.076, 0.057, 0.043]
        if lw_sizes is None:
            lw_sizes = [8, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 3072, 4096]
        if k_sizes is None:
            k_sizes = [256, 191, 142, 106, 79, 59, 44, 33, 24, 18, 13, 8]
        
        self.embed = nn.Embedding(vocab_size, d_model)
        self.dropout = nn.Dropout(dropout)
        self.layers = nn.ModuleList([
            WaveCacheBlock(d_model=d_model, p_scale=p_scales[i], win_size=lw_sizes[i],
                            top_k=k_sizes[i], vocab_size=vocab_size, layer_idx=i,
                            theta_hierarchy=theta_hierarchy,)
            for i in range(n_layers)
        ])
        self.norm_out = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self._rope_cache_T = 0
    
    def _get_rope(self, T, device):
        if self._rope_cache_T < T:
            cos, sin = get_rope_freqs(self.d_model, max(T, 4096))
            self._rope_cos = cos.to(device); self._rope_sin = sin.to(device)
            self._rope_cache_T = max(T, 4096)
        return self._rope_cos[:T], self._rope_sin[:T]
    
    def forward(self, x, return_hiddens=False, hidden_layer_indices=None):
        B, T = x.shape
        h = self.dropout(self.embed(x))
        rope_cos, rope_sin = self._get_rope(T, x.device)
        hiddens = {}
        for i, layer in enumerate(self.layers):
            h = layer(h, x, rope_cos, rope_sin)
            if return_hiddens and (hidden_layer_indices is None or i in hidden_layer_indices):
                hiddens[i] = h
        h = self.norm_out(h)
        logits = self.lm_head(h)
        if return_hiddens:
            return logits, hiddens
        return logits
    
    def get_wave_modules(self):
        return [layer.wave for layer in self.layers]
    
    def get_cache_blocks(self):
        return [layer.cache_block for layer in self.layers]
    
    def freeze_wave(self, freeze=True):
        for layer in self.layers:
            for p in layer.wave.parameters():
                p.requires_grad = not freeze
    
    def freeze_cache(self, freeze=True):
        for layer in self.layers:
            for p in layer.cache_block.parameters():
                p.requires_grad = not freeze
            for p in layer.gate_proj.parameters():
                p.requires_grad = not freeze
    
    def n_trainable_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    def n_total_params(self):
        return sum(p.numel() for p in self.parameters())


if __name__ == "__main__":
    import time
    print("[v3.11 self-test: 外置 MIPT wave + SDPA cache]")
    model = FDMv311(d_model=640, n_layers=12, vocab_size=6, max_seq_len=4096).cuda()
    print(f"  Params: {model.n_total_params()/1e6:.2f}M")
    
    B, T = 4, 4096
    x = torch.randint(0, 6, (B, T), device='cuda', dtype=torch.long)
    
    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for _ in range(3): model(x)
    
    torch.cuda.synchronize(); t0 = time.time()
    for _ in range(5):
        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
    torch.cuda.synchronize()
    fwd = (time.time()-t0)/5*1000
    print(f"  Forward: {fwd:.1f} ms")
    
    model.train()
    torch.cuda.synchronize(); t0 = time.time()
    for _ in range(5):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
        loss = logits.float().mean()
        loss.backward()
        model.zero_grad()
    torch.cuda.synchronize()
    fb = (time.time()-t0)/5*1000
    print(f"  Fwd+bwd: {fb:.1f} ms ({fb/1000:.2f}s/step)")
    print(f"  100k 步: {fb/1000*100000/86400:.2f} 天")
