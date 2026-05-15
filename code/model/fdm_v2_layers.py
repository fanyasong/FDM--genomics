# PHASE2B_CONTENT_CACHE_V1
# PHASE2A_THETA_HIERARCHY_V2
# PHASE1_LAYERS_V1
"""
EntropyCollapseBlock (ECB) — core layer of FDM_Entropy_LM.

Each ECB implements:
  1. Per-token surprisal computation s_t = -log P(x_t | x_{<t})
  2. Surprise-conditioned gating parameter p_t
  3. Wave channel: Givens-rotation recurrent scan (norm-preserving)
  4. Cache channel: sparse attention over W local + K global slots

The gating formula (Eq. 3 in paper):
  p_t = [sigma(W_p(x_t + f(s_t)) + mu) * 0.5 * p_scale
        + sigma(10 * s_t) * 0.5 * p_scale
        + 1e-4]  clamped to [1e-4, 0.99]

Cross-layer normalisation for regulatory analysis:
  p_norm_t^l = p_t^l / mean_l(p_t^l)
This removes GC-content confound shared across all layers.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .rope import apply_rope


class EntropyCollapseBlock(nn.Module):
    """
    Single layer of FDM_Entropy_LM.

    Args:
        d_model (int): Hidden dimension.
        p_scale (float): Maximum p_t value for this layer.
            Layer 1 (lw=8bp):   p_scale=0.99
            Layer 8 (lw=512bp): p_scale=0.004
        win_size (int): Local attention window width W.
        top_k (int): Number of global attention slots K.
        vocab_size (int): Vocabulary size for per-layer LM head.
    """

    def __init__(
        self,
        d_model:    int,
        p_scale:    float,
        win_size:   int,
        top_k:      int,
        vocab_size: int = 6,
        mu_init:    float = 0.0,
        theta_hierarchy: bool = False,
        layer_idx:       int  = 0,
    ):
        super().__init__()
        self.d_model   = d_model
        self.p_scale   = p_scale
        self.win_size  = win_size
        self.top_k     = top_k

        # Normalisation
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

        # Wave channel
        self.W_r          = nn.Linear(d_model, d_model)
        self.W_rot        = nn.Linear(d_model, d_model)
        self.delta_gate   = nn.Parameter(torch.zeros(d_model))

        # Entropy-conditioned p_t gate
        self.surprise_proj = nn.Linear(1, d_model)
        self.W_p           = nn.Linear(d_model, 1)
        self.mu = nn.Parameter(torch.full((1,), float(mu_init)))  # PHASE1
        self.layer_idx = layer_idx           # PHASE2A_V2
        self.theta_hierarchy = theta_hierarchy
        self.content_cache = False  # PHASE2B_V1, set via CLI flag at model level
        self.surprise_cache = False  # PHASE_SURPRISE: K from surprisal
        
        # PHASE_V6_4COMP: 4-component K mixture (informativeness, content, abs_pos, rel_pos)
        # Learnable absolute position embedding (max 8192 positions)
        self._v6_abspos = nn.Embedding(8192, 1)
        nn.init.normal_(self._v6_abspos.weight, std=0.02)
        # Learnable mixture weights (softmax-normalized) [w_inform, w_content, w_abspos, w_relpos]
        self._v6_mix_logits = nn.Parameter(torch.zeros(4))
        
        # PHASE_V7_DISENTANGLED: separate top-K per component, union mask
        # Each component selects top_k/4 positions independently
        self._v7_fusion_logits = nn.Parameter(torch.zeros(4))
        
        # PHASE_V9_LAYER_SPECIFIC_SURPRISE: layer-specific surprise-driven cache K
        # Each layer uses different components AND a single layer-specific surprise gate
        # LAYER_MODES set externally based on layer_idx
        self._v9_fusion_logits = nn.Parameter(torch.zeros(4))
        # All 3 possible surprise gates, but only ONE is active per layer (layer_idx decides)
        self._v9_c_gate = nn.Linear(1, 1, bias=True)  # content gate (浅层 use)
        self._v9_r_gate = nn.Linear(1, 1, bias=True)  # relpos decay (中层 use)
        self._v9_a_gate = nn.Linear(1, 1, bias=True)  # abspos gate (深层 use)
        for m in [self._v9_c_gate, self._v9_r_gate, self._v9_a_gate]:
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)
        
        # PHASE_V8_SURPRISE_DRIVEN: surprise-driven everything
        # Six surprise-modulated gates: Q, V, content, relpos, abspos, fusion
        self._v8_q_gate = nn.Linear(1, 1, bias=True)        # Q gate
        self._v8_v_gate = nn.Linear(1, 1, bias=True)        # V gate
        self._v8_c_gate = nn.Linear(1, 1, bias=True)        # Content gate
        self._v8_r_gate = nn.Linear(1, 1, bias=True)        # RelPos decay
        self._v8_a_gate = nn.Linear(1, 1, bias=True)        # AbsPos gate
        self._v8_f_proj = nn.Linear(1, 4, bias=True)        # Fusion logits modulator
        # Init: gates start near 1.0 (no modulation), so model trains stable
        for m in [self._v8_q_gate, self._v8_v_gate, self._v8_c_gate, 
                  self._v8_r_gate, self._v8_a_gate]:
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)  # sigmoid(0) = 0.5, OK init
        nn.init.zeros_(self._v8_f_proj.weight)
        nn.init.zeros_(self._v8_f_proj.bias)
        self._v8_fusion_logits = nn.Parameter(torch.zeros(4))

        # Per-layer LM head for surprisal computation
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        # Cache channel (sparse attention)
        self.Wq         = nn.Linear(d_model, d_model)
        self.Wk         = nn.Linear(d_model, d_model)
        self.Wv         = nn.Linear(d_model, d_model)
        self.W_content  = nn.Linear(d_model, 1)   # content score for global slot selection
        self.Wg         = nn.Linear(d_model, d_model)

        # FFN
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Linear(d_model * 4, d_model),
        )

        # PHASE2A_V2: block-diagonal rotation init (theta hierarchy)
        if theta_hierarchy:
            import math
            with torch.no_grad():
                D = d_model
                assert D % 2 == 0, 'd_model must be even'
                n_blocks = D // 2
                base_freq = math.pi / (2 ** (layer_idx + 1))
                W = torch.zeros(D, D)
                for b in range(n_blocks):
                    sub_band = (b % 8) / 8.0
                    theta = base_freq * (2 ** (-sub_band))
                    c, s = math.cos(theta), math.sin(theta)
                    i, j = 2 * b, 2 * b + 1
                    W[i, i] =  c
                    W[i, j] = -s
                    W[j, i] =  s
                    W[j, j] =  c
                self.W_rot.weight.copy_(W)
                if self.W_rot.bias is not None:
                    self.W_rot.bias.zero_()
                self.register_buffer('_W_rot_init', W.clone())

        # Storage for regulatory analysis hooks
        self._last_p: torch.Tensor = None
        self._last_p_grad: torch.Tensor = None  # PHASE1: keeps grad for precision_reg
        # PHASE5_SCALE_COLLAPSE: cache per-token hidden and surprise for SSC aggregator
        self._last_s: torch.Tensor = None   # (B, T) surprise scalar
        self._last_h: torch.Tensor = None   # (B, T, D) layer output hidden
        self._prev_layer_s: torch.Tensor = None  # PHASE6_M5 RG flow input
        self._s_flow_coef: float = 0.0           # PHASE6_M5 coefficient
        # PHASE8_M8: multiplicative gate (wave × cache entanglement), learnable, init=0
        self.mul_gate_coef = nn.Parameter(torch.zeros(1))
        # PHASE_M12: surprise-gated orthogonal basis projection (lazy instantiate)
        self._m12_K: int = 0               # 0 = disabled, >0 = K basis vectors
        self._m12_ortho_proj = None        # nn.Linear(d_model, K) with orthogonal parametrization
        self._m12_gate_from_s = None       # nn.Sequential for surprise -> K-dim gate
        # PHASE_M13: relational structure between basis (A -> B -> C rules)
        self._m13_enabled = False
        self._m13_rel_matrix = None
        self._m13_mask_prob = 0.0
        # PHASE_M14: bilinear relational inference
        self._m14_enabled = False
        self._m14_R = 16
        self._m14_u = None
        self._m14_v = None
        self._m14_w = None
        self._m14_clip = 5.0
        self._m13_mask = None
        self._m13_actual = None
        self._m13_inferred = None
        # PHASE_M13: relational structure between basis (A→B→C rules)
        self._m13_enabled = False
        self._m13_rel_matrix = None        # (K, K) matrix, diagonal zeroed
        self._m13_mask_prob = 0.0          # training-time basis dropout for self-consistency
        # PHASE8_M9: multiplicative binding coefficient (wave × cache entanglement)
        self._mul_gate_coef: float = 0.0

    def _compute_surprisal(
        self,
        xn: torch.Tensor,
        tokens: torch.LongTensor,
    ) -> torch.Tensor:
        """
        Compute per-token surprisal s_t = -log P(x_t | x_{<t}).

        Args:
            xn: normalised hidden states (B, T, D)
            tokens: input token ids (B, T)
        Returns:
            sn: surprisal, mean-subtracted, shape (B, T, 1)
        """
        B, T, D = xn.shape
        with torch.no_grad():
            logits = self.lm_head(xn)                        # (B, T, V)
            log_p  = F.log_softmax(logits[:, :-1, :], dim=-1)  # (B, T-1, V)
            tgt    = tokens[:, 1:].clamp(0, logits.size(-1) - 1)  # (B, T-1)
            s = torch.zeros(B, T, device=xn.device)
            s[:, 1:] = -log_p.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            # CAUSAL FIX: use cumulative mean (past only), not full-sequence mean.
            # Original: sn = s - s.mean(1)  leaks future via mean.
            # Fixed: sn[t] = s[t] - mean(s[0..t])  (causal cumulative)
            cumsum = s.cumsum(dim=1)  # (B, T)
            counts = torch.arange(1, s.size(1) + 1, device=s.device, dtype=s.dtype).unsqueeze(0)
            cummean = cumsum / counts  # (B, T)
            sn = (s - cummean).unsqueeze(-1)  # (B, T, 1) — strictly causal
        return sn

    def _compute_p(
        self,
        xn: torch.Tensor,
        sn: torch.Tensor,
        feedback_enabled: bool = True,
    ) -> torch.Tensor:
        """Compute p_t gate with surprisal modulation.

        PHASE1: if feedback_enabled=False, s_t gradient is detached,
        making p_t an open-loop function of x_t (feedback curriculum).
        """
        sn_used = sn if feedback_enabled else sn.detach()
        sf = self.surprise_proj(sn_used)                     # (B, T, D)
        p = (
            torch.sigmoid(self.W_p(xn + sf) + self.mu) * 0.5 * self.p_scale
            + torch.sigmoid(sn_used * 10)                    * 0.5 * self.p_scale
            + 1e-4
        )
        return p.clamp(1e-4, 0.99)
    def _wave_scan(
        self,
        h: torch.Tensor,
        p: torch.Tensor,
        xn: torch.Tensor,
    ) -> torch.Tensor:
        """
        Wave channel: norm-preserving recurrent scan.
        Uses the fixed Triton kernel (ops_v2.mipt_scan) with autograd.
        Falls back to _wave_scan_sequential if Triton unavailable.

        Contract:
            state_t = (1 - p_t) * state_{t-1} + p_t * W_r(x_t)
            state_{-1} = 0
            Output[:, t, :] = state_t  for t = 0..T-1
        """
        x_proj = self.W_r(xn)   # (B, T, D)

        try:
            from .ops_v2 import mipt_scan as mipt_scan_v2
            wo = mipt_scan_v2(p, x_proj)
        except (ImportError, AssertionError):
            # Sequential fallback (slower but always correct)
            wo = self._wave_scan_sequential(h, p, xn)

        wo_out = wo + torch.sigmoid(self.delta_gate) * (self.W_rot(wo) - wo) + self.delta_gate * h
        return torch.clamp(wo_out, -50.0, 50.0)  # safety clamp

    def _wave_scan_sequential(self, h, p, xn):
        """Sequential fallback for wave scan (no Triton required)."""
        B, T, D = h.shape
        state = torch.zeros(B, D, device=h.device, dtype=h.dtype)
        out = []
        x_proj = self.W_r(xn)
        for t in range(T):
            pt = p[:, t, 0:1]  # (B, 1)
            state = (1 - pt) * state + pt * x_proj[:, t, :]
            out.append(state)
        return torch.stack(out, dim=1)

    def _cache_attention(
        self,
        hw: torch.Tensor,
        xn: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
    ) -> torch.Tensor:
        """
        Cache channel: sparse local + global attention.

        Local window W: attends to previous W positions.
        Global K slots: selected by content score s_eff, reusing W_content.
        """
        if self.top_k <= 0:
            return hw

        B, T, D = hw.shape
        q = self.Wq(self.norm2(hw))
        k = self.Wk(xn)
        v = self.Wv(xn)
        q, k = apply_rope(q, k, rope_cos, rope_sin)

        # Build causal local+global mask
        content_scores = self.W_content(xn).squeeze(-1)  # (B, T)
        # PHASE2B_V1: content-based global slot selection
        v6_bias = None
        v7_bias = None
        v8_bias = None
        v9_bias = None
        if getattr(self, 'use_v9', False) and hasattr(self, '_cached_surprisal'):
            mask, v9_bias = self._build_sparse_mask_v9(self._cached_surprisal, T, hw.device, q=q, k=k)
        elif getattr(self, 'use_v8', False) and hasattr(self, '_cached_surprisal'):
            # PHASE_V8_SURPRISE_DRIVEN: surprise drives everything
            mask, v8_bias = self._build_sparse_mask_v8(self._cached_surprisal, T, hw.device, q=q, k=k)
            # V8: surprise-modulated Q and V
            s_in = self._cached_surprisal.unsqueeze(-1)  # (B, T, 1)
            gate_q = torch.sigmoid(self._v8_q_gate(s_in))  # (B, T, 1)
            gate_v = torch.sigmoid(self._v8_v_gate(s_in))  # (B, T, 1)
            q = q * gate_q
            v = v * gate_v
        elif getattr(self, 'use_v7', False) and hasattr(self, '_cached_surprisal'):
            # PHASE_V7_DISENTANGLED: union of 4 component top-K masks
            mask, v7_bias = self._build_sparse_mask_v7(self._cached_surprisal, T, hw.device, q=q, k=k)
        elif getattr(self, 'surprise_cache', False) and hasattr(self, '_cached_surprisal'):
            # PHASE_SURPRISE / V6_4COMP: K from learned mixture
            mask, v6_bias = self._build_sparse_mask_surprise(self._cached_surprisal, T, hw.device, q=q, k=k)
        elif getattr(self, 'content_cache', False):
            with torch.no_grad():
                D_head = q.shape[-1]
                qk_scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(D_head)
            mask = self._build_sparse_mask_qk(qk_scores, T, hw.device)
        else:
            mask = self._build_sparse_mask(content_scores, T, hw.device)

        # Masked attention
        scale = math.sqrt(D)
        attn = torch.bmm(q, k.transpose(1, 2)) / scale    # (B, T, T)
        # PHASE_V6_4COMP: add v6 bias if available (differentiable path for v6 params)
        if v6_bias is not None:
            v6_bias_coef = getattr(self, 'v6_bias_coef', 1.0)
            attn = attn + v6_bias_coef * v6_bias
        # PHASE_V7_DISENTANGLED: add v7 fusion bias for fusion_logits gradient
        if v7_bias is not None:
            v7_bias_coef = getattr(self, 'v7_bias_coef', 1.0)
            attn = attn + v7_bias_coef * v7_bias
        # PHASE_V8_SURPRISE_DRIVEN: add v8 fusion bias
        if v8_bias is not None:
            v8_bias_coef = getattr(self, 'v8_bias_coef', 1.0)
            attn = attn + v8_bias_coef * v8_bias
        # PHASE_V9_LAYER_SPECIFIC_SURPRISE
        if v9_bias is not None:
            v9_bias_coef = getattr(self, 'v9_bias_coef', 1.0)
            attn = attn + v9_bias_coef * v9_bias
        attn = attn.masked_fill(~mask, float("-inf"))
        attn = torch.where(
            mask.any(-1, keepdim=True),
            F.softmax(attn, dim=-1).nan_to_num(0.0),
            torch.zeros_like(attn),
        )
        # PHASE8_M8: wave × cache entanglement
        cache_out = torch.bmm(attn, v)
        gate = torch.sigmoid(self.Wg(hw))
        out = hw + gate * cache_out + torch.tanh(self.mul_gate_coef) * (hw * cache_out)
        return torch.clamp(out.nan_to_num(0.0), -50.0, 50.0)  # hotfix

    def _build_sparse_mask(
        self,
        content_scores: torch.Tensor,
        T: int,
        device: torch.device,
    ) -> torch.Tensor:
        """
        Causal mask = local window union top-K global slots.

        Vectorised: no Python for-loop over T. ~25x faster than the
        original version for T=512.

        Shape: (B, T, T) bool. mask[b, i, j] = True iff position i
        attends to position j.
        """
        B = content_scores.size(0)

        # Always define row and col at top (fixes scope bug in earlier version).
        row = torch.arange(T, device=device).unsqueeze(1)   # (T, 1)
        col = torch.arange(T, device=device).unsqueeze(0)   # (1, T)

        # -- Local window mask (causal, windowed). Cached per (T, win_size). --
        cache_key = (T, int(self.win_size), str(device))
        if not hasattr(self, "_local_mask_cache"):
            self._local_mask_cache = {}
        if cache_key not in self._local_mask_cache:
            local = (col >= (row - self.win_size)) & (col < row)
            self._local_mask_cache[cache_key] = local           # (T, T)
        local_mask = self._local_mask_cache[cache_key].unsqueeze(0).expand(B, -1, -1)

        # -- Global top-K mask (content-addressed, causal). --
        if self.top_k > 0:
            causal = col < row                                   # (T, T)
            scores_bij = content_scores.unsqueeze(1).expand(B, T, T)  # (B, T, T)
            scores_masked = scores_bij.masked_fill(~causal.unsqueeze(0), float("-inf"))

            k_eff = min(self.top_k, T)
            topk_idx = scores_masked.topk(k_eff, dim=-1).indices  # (B, T, k_eff)

            global_mask = torch.zeros(B, T, T, dtype=torch.bool, device=device)
            global_mask.scatter_(2, topk_idx, True)
            # Remove entries that got picked from the -inf padding for positions
            # with fewer than top_k causal predecessors (e.g. row 0).
            global_mask = global_mask & causal.unsqueeze(0)
        else:
            global_mask = torch.zeros(B, T, T, dtype=torch.bool, device=device)

        return local_mask | global_mask

    def _build_sparse_mask_surprise(self, surprisal, T, device, q=None, k=None):
        """PHASE_V6_4COMP: K selects top-K by 4-component learnable mixture.
        
        Returns (mask, v6_bias):
          mask: (B, T, T) bool — local + top-K global
          v6_bias: (B, T, T) float — additive attention bias (DIFFERENTIABLE path for v6 params)
        
        score(i,j) = w_inform·info(j) + w_content·QK[i,j] + w_abspos·abs(j) + w_relpos·rel(i-j)
        """
        B = surprisal.size(0)
        # Local window
        cache_key = (T, self.win_size, device)
        if not hasattr(self, '_local_mask_cache'):
            self._local_mask_cache = {}
        if cache_key not in self._local_mask_cache:
            row_l = torch.arange(T, device=device).unsqueeze(1)
            col_l = torch.arange(T, device=device).unsqueeze(0)
            local = (col_l >= (row_l - self.win_size)) & (col_l < row_l)
            self._local_mask_cache[cache_key] = local
        local_mask = self._local_mask_cache[cache_key].unsqueeze(0).expand(B, T, T)
        mask = local_mask.clone()
        
        v6_bias = torch.zeros(B, T, T, device=device)  # default zero bias
        
        if self.top_k > 0:
            row = torch.arange(T, device=device).unsqueeze(1)
            col = torch.arange(T, device=device).unsqueeze(0)
            causal = col < row
            
            # 1. Informativeness
            score_inform = surprisal.unsqueeze(1).expand(B, T, T)
            
            # 2. Content
            if q is not None and k is not None:
                D_head = q.shape[-1]
                score_content = torch.matmul(q, k.transpose(-1, -2)) / (D_head ** 0.5)
            else:
                score_content = torch.zeros(B, T, T, device=device)
            
            # 3. Absolute position (learned)
            ids = torch.arange(T, device=device).clamp(max=8191)
            abs_per_pos = self._v6_abspos(ids).squeeze(-1)
            score_abspos = abs_per_pos.unsqueeze(0).unsqueeze(0).expand(B, T, T)
            
            # 4. Relative position
            dist = (row - col).clamp(min=1).float()
            score_relpos = -torch.log(dist).unsqueeze(0).expand(B, T, T)
            
            def znorm(x, eps=1e-6):
                m_x = x.mean(dim=-1, keepdim=True)
                s_x = x.std(dim=-1, keepdim=True) + eps
                return (x - m_x) / s_x
            
            n_inform = znorm(score_inform)
            n_content = znorm(score_content) if q is not None else torch.zeros_like(score_content)
            n_abspos = znorm(score_abspos)
            n_relpos = znorm(score_relpos)
            
            # Mixture weights
            mix_w = torch.softmax(self._v6_mix_logits, dim=0)
            
            # CRITICAL: differentiable combined score (for both mask & bias)
            scores_bij = (mix_w[0] * n_inform
                        + mix_w[1] * n_content
                        + mix_w[2] * n_abspos
                        + mix_w[3] * n_relpos)
            
            # Top-K selection (NON-differentiable, for mask only)
            with torch.no_grad():
                scores_for_topk = scores_bij.detach().masked_fill(~causal.unsqueeze(0), float('-inf'))
                k_eff = min(self.top_k, T)
                topk_idx = scores_for_topk.topk(k_eff, dim=-1).indices
                global_mask = torch.zeros(B, T, T, dtype=torch.bool, device=device)
                global_mask.scatter_(2, topk_idx, True)
                global_mask = global_mask & causal.unsqueeze(0)
            
            mask = mask | global_mask
            
            # CRITICAL: bias = scores_bij masked to mask region (so bias is 0 outside mask)
            # This makes v6 params receive gradient via attn scores
            v6_bias = scores_bij  # (B, T, T) DIFFERENTIABLE
        
        return mask, v6_bias

    def _build_sparse_mask_qk(self, qk_scores, T, device):
        """PHASE2B_V1: content-addressable global slot via Q-K similarity.

        qk_scores: (B, T, T) similarity of each query with each historical key.
        Returns mask (B, T, T) with True at local-window positions AND at the
        top-K highest-scoring causal historical positions.
        """
        B = qk_scores.size(0)

        # Local window (cache-friendly, same as position-based path)
        cache_key = (T, self.win_size, device)
        if not hasattr(self, '_local_mask_cache'):
            self._local_mask_cache = {}
        if cache_key not in self._local_mask_cache:
            row = torch.arange(T, device=device).unsqueeze(1)
            col = torch.arange(T, device=device).unsqueeze(0)
            local = (col >= (row - self.win_size)) & (col < row)
            self._local_mask_cache[cache_key] = local
        local_mask = self._local_mask_cache[cache_key].unsqueeze(0).expand(B, T, T)

        mask = local_mask.clone()

        if self.top_k > 0:
            # Causal mask: can only attend to j < i
            row = torch.arange(T, device=device).unsqueeze(1)
            col = torch.arange(T, device=device).unsqueeze(0)
            causal = col < row                              # (T, T)
            # Mask qk_scores: non-causal positions get -inf
            scores_masked = qk_scores.masked_fill(
                ~causal.unsqueeze(0), float('-inf')
            )
            k_eff = min(self.top_k, T)
            topk_idx = scores_masked.topk(k_eff, dim=-1).indices   # (B, T, k_eff)
            global_mask = torch.zeros(B, T, T, dtype=torch.bool, device=device)
            global_mask.scatter_(2, topk_idx, True)
            # Keep only causal ones (safety: topk on -inf can return arbitrary idx)
            global_mask = global_mask & causal.unsqueeze(0)
            mask = mask | global_mask

        return mask

    def _build_sparse_mask_v7(self, surprisal, T, device, q=None, k=None):
        """PHASE_V7_DISENTANGLED: union of 4 component-specific top-K masks.
        
        Each component selects K/4 positions independently:
          - Inform: top-K/4 by surprisal
          - Content: top-K/4 by Q·K
          - AbsPos: top-K/4 by learned abspos embedding
          - RelPos: top-K/4 by -log(distance)
        Final K = union (set ∪) → up to top_k positions (with overlap reducing actual)
        
        Returns: (mask, v7_bias)
          mask: union of 4 top-K masks + local window
          v7_bias: weighted sum of 4 z-normalized scores (for fusion gradient)
        """
        B = surprisal.size(0)
        # Local window
        cache_key = (T, self.win_size, device)
        if not hasattr(self, '_local_mask_cache'):
            self._local_mask_cache = {}
        if cache_key not in self._local_mask_cache:
            row_l = torch.arange(T, device=device).unsqueeze(1)
            col_l = torch.arange(T, device=device).unsqueeze(0)
            local = (col_l >= (row_l - self.win_size)) & (col_l < row_l)
            self._local_mask_cache[cache_key] = local
        local_mask = self._local_mask_cache[cache_key].unsqueeze(0).expand(B, T, T)
        mask = local_mask.clone()
        
        v7_bias = torch.zeros(B, T, T, device=device)
        
        if self.top_k > 0:
            row = torch.arange(T, device=device).unsqueeze(1)
            col = torch.arange(T, device=device).unsqueeze(0)
            causal = col < row
            
            # Per-component top-K size: total K split 4 ways
            k_per_component = max(1, self.top_k // 4)
            k_per_component = min(k_per_component, T)
            
            # ============ 4 Components ============
            # 1. Informativeness
            score_inform = surprisal.unsqueeze(1).expand(B, T, T)
            
            # 2. Content (Q·K)
            if q is not None and k is not None:
                D_head = q.shape[-1]
                score_content = torch.matmul(q, k.transpose(-1, -2)) / (D_head ** 0.5)
            else:
                score_content = torch.zeros(B, T, T, device=device)
            
            # 3. Absolute position (learned)
            ids = torch.arange(T, device=device).clamp(max=8191)
            abs_per_pos = self._v6_abspos(ids).squeeze(-1)
            score_abspos = abs_per_pos.unsqueeze(0).unsqueeze(0).expand(B, T, T)
            
            # 4. Relative position
            dist = (row - col).clamp(min=1).float()
            score_relpos = -torch.log(dist).unsqueeze(0).expand(B, T, T)
            
            # Z-normalize each (per query, last dim)
            def znorm(x, eps=1e-6):
                m_x = x.mean(dim=-1, keepdim=True)
                s_x = x.std(dim=-1, keepdim=True) + eps
                return (x - m_x) / s_x
            
            n_inform = znorm(score_inform)
            n_content = znorm(score_content) if q is not None else torch.zeros_like(score_content)
            n_abspos = znorm(score_abspos)
            n_relpos = znorm(score_relpos)
            
            # ============ Independent top-K per component ============
            scores_list = [n_inform, n_content, n_abspos, n_relpos]
            for s_comp in scores_list:
                s_masked = s_comp.masked_fill(~causal.unsqueeze(0), float('-inf'))
                topk_idx = s_masked.topk(k_per_component, dim=-1).indices
                comp_mask = torch.zeros(B, T, T, dtype=torch.bool, device=device)
                comp_mask.scatter_(2, topk_idx, True)
                comp_mask = comp_mask & causal.unsqueeze(0)
                # UNION: 加入 final mask
                mask = mask | comp_mask
            
            # ============ Fusion bias for gradient flow ============
            # softmax-weighted sum of 4 z-normalized scores
            fusion_w = torch.softmax(self._v7_fusion_logits, dim=0)
            v7_bias = (fusion_w[0] * n_inform 
                     + fusion_w[1] * n_content 
                     + fusion_w[2] * n_abspos 
                     + fusion_w[3] * n_relpos)
        
        return mask, v7_bias

    def _build_sparse_mask_v8(self, surprisal, T, device, q=None, k=None):
        """PHASE_V8_SURPRISE_DRIVEN: surprise drives everything.
        
        - Score components are surprise-modulated (content, abspos, relpos)
        - Per-batch fusion weights modulated by surprise
        - Returns (mask, v8_bias) similar to v7
        """
        B = surprisal.size(0)
        # Local window
        cache_key = (T, self.win_size, device)
        if not hasattr(self, '_local_mask_cache'):
            self._local_mask_cache = {}
        if cache_key not in self._local_mask_cache:
            row_l = torch.arange(T, device=device).unsqueeze(1)
            col_l = torch.arange(T, device=device).unsqueeze(0)
            local = (col_l >= (row_l - self.win_size)) & (col_l < row_l)
            self._local_mask_cache[cache_key] = local
        local_mask = self._local_mask_cache[cache_key].unsqueeze(0).expand(B, T, T)
        mask = local_mask.clone()
        
        v8_bias = torch.zeros(B, T, T, device=device)
        
        if self.top_k > 0:
            row = torch.arange(T, device=device).unsqueeze(1)
            col = torch.arange(T, device=device).unsqueeze(0)
            causal = col < row
            
            k_per_component = max(1, self.top_k // 4)
            k_per_component = min(k_per_component, T)
            
            # Surprise as input: (B, T, 1)
            s_in = surprisal.unsqueeze(-1)  # (B, T, 1)
            
            # ============ 4 Components, all surprise-modulated ============
            # 1. Inform (no change, surprise IS the score)
            score_inform = surprisal.unsqueeze(1).expand(B, T, T)
            
            # 2. Content (surprise-gated Q·K)
            if q is not None and k is not None:
                D_head = q.shape[-1]
                qk = torch.matmul(q, k.transpose(-1, -2)) / (D_head ** 0.5)
                # Per-query gate: high-surprise queries do stronger content matching
                gate_c = torch.sigmoid(self._v8_c_gate(s_in)).squeeze(-1)  # (B, T)
                # Apply gate as outer product (per query)
                score_content = qk * gate_c.unsqueeze(-1)
            else:
                score_content = torch.zeros(B, T, T, device=device)
            
            # 3. AbsPos (surprise-modulated)
            ids = torch.arange(T, device=device).clamp(max=8191)
            abs_per_pos = self._v6_abspos(ids).squeeze(-1)  # (T,)
            # Per-key gate: high-surprise keys have stronger abspos signal
            gate_a = torch.sigmoid(self._v8_a_gate(s_in)).squeeze(-1)  # (B, T)
            score_abspos = abs_per_pos.unsqueeze(0).unsqueeze(0).expand(B, T, T) * gate_a.unsqueeze(1)
            
            # 4. RelPos (surprise-modulated decay)
            dist = (row - col).clamp(min=1).float()
            log_dist = torch.log(dist)  # (T, T)
            # Per-query decay rate: high-surprise queries decay slower (attend further)
            beta = torch.sigmoid(self._v8_r_gate(s_in)).squeeze(-1)  # (B, T) in [0,1]
            # beta in [0,1]: attend pattern from -log(dist) to 0 based on surprise
            score_relpos = -beta.unsqueeze(-1) * log_dist.unsqueeze(0)  # (B, T, T)
            
            # Z-normalize each
            def znorm(x, eps=1e-6):
                m_x = x.mean(dim=-1, keepdim=True)
                s_x = x.std(dim=-1, keepdim=True) + eps
                return (x - m_x) / s_x
            
            n_inform = znorm(score_inform)
            n_content = znorm(score_content) if q is not None else torch.zeros_like(score_content)
            n_abspos = znorm(score_abspos)
            n_relpos = znorm(score_relpos)
            
            # ============ Independent top-K per component ============
            scores_list = [n_inform, n_content, n_abspos, n_relpos]
            for s_comp in scores_list:
                s_masked = s_comp.masked_fill(~causal.unsqueeze(0), float('-inf'))
                topk_idx = s_masked.topk(k_per_component, dim=-1).indices
                comp_mask = torch.zeros(B, T, T, dtype=torch.bool, device=device)
                comp_mask.scatter_(2, topk_idx, True)
                comp_mask = comp_mask & causal.unsqueeze(0)
                mask = mask | comp_mask
            
            # ============ Surprise-conditioned fusion ============
            # Per-batch fusion logits modulated by mean surprise
            s_mean = surprisal.mean(dim=1, keepdim=True)  # (B, 1)
            fusion_dynamic = self._v8_f_proj(s_mean)  # (B, 4)
            fusion_w = torch.softmax(self._v8_fusion_logits.unsqueeze(0) + fusion_dynamic, dim=-1)  # (B, 4)
            # Apply per-batch weights: (B, 4, 1, 1) × (4, B, T, T)
            v8_bias = (fusion_w[:, 0:1, None] * n_inform 
                     + fusion_w[:, 1:2, None] * n_content 
                     + fusion_w[:, 2:3, None] * n_abspos 
                     + fusion_w[:, 3:4, None] * n_relpos)
        
        return mask, v8_bias

    def _build_sparse_mask_v9(self, surprisal, T, device, q=None, k=None):
        """PHASE_V9_LAYER_SPECIFIC_SURPRISE: surprise-driven + layer-specific.
        
        Each layer:
          - uses 2 specific components (based on its receptive field scale)
          - has 1 surprise gate that modulates its scale-relevant component
        
        Component idx: 0=inform, 1=content, 2=abspos, 3=relpos
        """
        # (active_components, surprise_gate_target)
        # gate_target: 'c'=content, 'r'=relpos, 'a'=abspos, None=no gate
        LAYER_MODES = {
            0: ([1, 0], 'c'),  # 8bp:    content + inform, surprise → content
            1: ([1, 0], 'c'),  # 16bp:   content + inform
            2: ([0, 1], 'c'),  # 32bp:   inform + content
            3: ([0, 3], 'r'),  # 64bp:   inform + relpos, surprise → relpos decay
            4: ([3, 1], 'r'),  # 128bp:  relpos + content
            5: ([3, 2], 'a'),  # 256bp:  relpos + abspos, surprise → abspos
            6: ([2, 0], 'a'),  # 512bp:  abspos + inform
            7: ([2, 0], 'a'),  # 1024bp: abspos + inform
        }
        layer_idx = getattr(self, 'layer_idx', 0)
        active_components, gate_target = LAYER_MODES.get(layer_idx, ([0, 1], None))
        n_active = len(active_components)
        
        B = surprisal.size(0)
        cache_key = (T, self.win_size, device)
        if not hasattr(self, '_local_mask_cache'):
            self._local_mask_cache = {}
        if cache_key not in self._local_mask_cache:
            row_l = torch.arange(T, device=device).unsqueeze(1)
            col_l = torch.arange(T, device=device).unsqueeze(0)
            local = (col_l >= (row_l - self.win_size)) & (col_l < row_l)
            self._local_mask_cache[cache_key] = local
        local_mask = self._local_mask_cache[cache_key].unsqueeze(0).expand(B, T, T)
        mask = local_mask.clone()
        v9_bias = torch.zeros(B, T, T, device=device)
        
        if self.top_k > 0 and n_active > 0:
            row = torch.arange(T, device=device).unsqueeze(1)
            col = torch.arange(T, device=device).unsqueeze(0)
            causal = col < row
            
            k_per_component = max(1, self.top_k // n_active)
            k_per_component = min(k_per_component, T)
            
            # Surprise input
            s_in = surprisal.unsqueeze(-1)  # (B, T, 1)
            
            # Build 4 component scores (only active ones)
            scores = {}
            
            if 0 in active_components:  # inform
                scores[0] = surprisal.unsqueeze(1).expand(B, T, T)
            
            if 1 in active_components and q is not None:  # content
                D_head = q.shape[-1]
                qk = torch.matmul(q, k.transpose(-1, -2)) / (D_head ** 0.5)
                if gate_target == 'c':
                    # surprise-modulated content
                    gate_c = torch.sigmoid(self._v9_c_gate(s_in)).squeeze(-1)  # (B, T)
                    scores[1] = qk * gate_c.unsqueeze(-1)
                else:
                    scores[1] = qk
            
            if 2 in active_components:  # abspos
                ids = torch.arange(T, device=device).clamp(max=8191)
                abs_per_pos = self._v6_abspos(ids).squeeze(-1)
                if gate_target == 'a':
                    # surprise-modulated abspos
                    gate_a = torch.sigmoid(self._v9_a_gate(s_in)).squeeze(-1)  # (B, T)
                    scores[2] = abs_per_pos.unsqueeze(0).unsqueeze(0).expand(B, T, T) * gate_a.unsqueeze(1)
                else:
                    scores[2] = abs_per_pos.unsqueeze(0).unsqueeze(0).expand(B, T, T)
            
            if 3 in active_components:  # relpos
                dist = (row - col).clamp(min=1).float()
                log_dist = torch.log(dist)
                if gate_target == 'r':
                    # surprise-modulated decay
                    beta = torch.sigmoid(self._v9_r_gate(s_in)).squeeze(-1)  # (B, T)
                    scores[3] = -beta.unsqueeze(-1) * log_dist.unsqueeze(0)
                else:
                    scores[3] = -log_dist.unsqueeze(0).expand(B, T, T)
            
            # Z-normalize
            def znorm(x, eps=1e-6):
                m_x = x.mean(dim=-1, keepdim=True)
                s_x = x.std(dim=-1, keepdim=True) + eps
                return (x - m_x) / s_x
            
            for ci in scores:
                scores[ci] = znorm(scores[ci])
            
            # Independent top-K per active component, union
            for ci in active_components:
                if ci not in scores: continue
                s_masked = scores[ci].masked_fill(~causal.unsqueeze(0), float('-inf'))
                topk_idx = s_masked.topk(k_per_component, dim=-1).indices
                comp_mask = torch.zeros(B, T, T, dtype=torch.bool, device=device)
                comp_mask.scatter_(2, topk_idx, True)
                comp_mask = comp_mask & causal.unsqueeze(0)
                mask = mask | comp_mask
            
            # Fusion bias
            fusion_w_full = torch.softmax(self._v9_fusion_logits, dim=0)
            for ci in active_components:
                if ci not in scores: continue
                v9_bias = v9_bias + fusion_w_full[ci] * scores[ci]
        
        return mask, v9_bias

    def forward(
        self,
        h: torch.Tensor,
        tokens: torch.LongTensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            h: hidden states (B, T, D)
            tokens: input ids (B, T)
            rope_cos, rope_sin: RoPE buffers from parent model
        Returns:
            h: updated hidden states (B, T, D)
        """
        xn = self.norm1(h)

        # Surprisal and p_t
        sn = self._compute_surprisal(xn, tokens)
        
        # PHASE6_M5: cross-layer surprise flow (RG flow)
        sn_eff = sn
        _prev_s = getattr(self, '_prev_layer_s', None)
        _flow_coef = getattr(self, '_s_flow_coef', 0.0)
        if _prev_s is not None and _flow_coef != 0.0:
            delta_s = sn - _prev_s.unsqueeze(-1)
            sn_eff = sn + _flow_coef * delta_s
        
        p = self._compute_p(xn, sn_eff, feedback_enabled=getattr(self, '_feedback_enabled', True))

        # Store for regulatory analysis hooks
        self._last_p = p.detach().squeeze(-1)  # no grad, diagnostics
        self._last_p_grad = p.squeeze(-1)      # PHASE1: keeps grad  # (B, T)

        # Wave channel
        hw = self._wave_scan(h, p, xn)

        # Cache channel
        hw = self._cache_attention(hw, xn, rope_cos, rope_sin)

        # FFN
        h_out = hw + self.ffn(self.norm3(hw))
        # PHASE5_SCALE_COLLAPSE: cache for SurpriseCollapseAggregator (0 FLOPs, O(1) memory per layer)
        # sn shape: (B, T, 1) → squeeze to (B, T)
        if self.training:
            self._last_s = sn.squeeze(-1)    # keep grad for SSC learning
            self._last_h = h_out             # keep grad
        else:
            self._last_s = sn.detach().squeeze(-1)
            self._last_h = h_out.detach()

        # PHASE_M12: surprise-gated orthogonal basis projection
        # PHASE_M13: + relational rules between basis (A→B→C inference)
        if self._m12_K > 0 and self._m12_ortho_proj is not None:
            s_in = sn if sn.dim() == 3 else sn.unsqueeze(-1)    # (B, T, 1)
            coeffs = self._m12_ortho_proj(h_out)                 # (B, T, K)
            gate = self._m12_gate_from_s(s_in)                   # (B, T, K)

            # PHASE_M13: relational inference
            if self._m13_enabled and self._m13_rel_matrix is not None:
                # zero out diagonal of rel matrix (no self-loops)
                A = self._m13_rel_matrix - torch.diag(torch.diag(self._m13_rel_matrix))
                # PHASE_M14 bilinear branch (supersedes linear if enabled)
                if getattr(self, '_m14_enabled', False) and self._m14_u is not None:
                    ci = coeffs @ self._m14_u            # (B, T, R)
                    cj = coeffs @ self._m14_v            # (B, T, R)
                    cij = ci * cj                         # (B, T, R)
                    coeffs_inferred = cij @ self._m14_w.T  # (B, T, K)
                    coeffs_inferred = torch.clamp(coeffs_inferred, -self._m14_clip, self._m14_clip)
                    _s_c = coeffs.abs().mean().detach().clamp(min=1e-4)
                    _s_i = coeffs_inferred.abs().mean().detach().clamp(min=1e-4)
                    coeffs_inferred = coeffs_inferred * (_s_c / _s_i)
                else:
                    coeffs_inferred = coeffs @ A   # M13 linear fallback

                if self.training and self._m13_mask_prob > 0.0:
                    # training trick: mask 30% basis, use inferred to fill
                    mask = (torch.rand(coeffs.shape[-1], device=coeffs.device) > self._m13_mask_prob).float()
                    coeffs_filled = coeffs * mask + coeffs_inferred * (1.0 - mask)
                    # store for consistency loss
                    self._m13_actual = coeffs.detach()
                    self._m13_inferred = coeffs_inferred
                    self._m13_mask = mask
                    coeffs_use = coeffs_filled
                else:
                    coeffs_use = coeffs
            else:
                coeffs_use = coeffs

            h_ortho = (coeffs_use * gate) @ self._m12_ortho_proj.weight
            h_out = h_out + h_ortho
            if self.training:
                self._last_h = h_out
            else:
                self._last_h = h_out.detach()
        return h_out
