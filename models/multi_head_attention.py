# models/multi_head_attention.py
# ─────────────────────────────────────────────
# پیاده‌سازی Multi-Head Attention از صفر
# ─────────────────────────────────────────────

import torch
import torch.nn as nn
import math


class MultiHeadAttention(nn.Module):
    """
    Multi-Head Attention.

    ایده اصلی:
        به جای یک attention بزرگ، h attention موازی کوچک‌تر داریم.
        هر head روی یک زیرفضای متفاوت از embedding تمرکز می‌کند.

    فرمول:
        head_i = Attention(Q·W_qi, K·W_ki, V·W_vi)
        MHA(Q,K,V) = Concat(head_1,...,head_h) · W_o

    پارامترها:
        d_model:   بعد کلی
        num_heads: تعداد head (باید d_model % num_heads == 0)
        dropout:   نرخ dropout
    """

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()

        assert d_model % num_heads == 0, (
            f"d_model ({d_model})  most num_heads ({num_heads})  can divide"
        )

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads   # بعد هر head

        # ماتریس‌های projection برای Q, K, V و خروجی
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)

        self.dropout = nn.Dropout(dropout)

        # ذخیره میانی برای visualization
        self.cache = {}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [N, d_model]

        Returns:
            out: [N, d_model]
        """
        N = x.size(0)
        h = self.num_heads
        d_k = self.d_k

        # ─── Step 1: Project به Q, K, V ───
        Q = self.W_q(x)   # [N, d_model]
        K = self.W_k(x)   # [N, d_model]
        V = self.W_v(x)   # [N, d_model]

        # ─── Step 2: تقسیم به h head ───
        # [N, d_model] → [N, h, d_k] → [h, N, d_k]
        Q = Q.view(N, h, d_k).transpose(0, 1)   # [h, N, d_k]
        K = K.view(N, h, d_k).transpose(0, 1)   # [h, N, d_k]
        V = V.view(N, h, d_k).transpose(0, 1)   # [h, N, d_k]

        # ─── Step 3: Scaled Dot-Product Attention برای هر head ───
        scale = math.sqrt(d_k)
        scores = torch.bmm(Q, K.transpose(1, 2)) / scale   # [h, N, N]
        attn_weights = torch.softmax(scores, dim=-1)         # [h, N, N]
        attn_weights_dropped = self.dropout(attn_weights)

        # ─── Step 4: Weighted sum of V ───
        head_outputs = torch.bmm(attn_weights_dropped, V)   # [h, N, d_k]

        # ─── Step 5: Concat + project ───
        # [h, N, d_k] → [N, h, d_k] → [N, d_model]
        concat = head_outputs.transpose(0, 1).contiguous().view(N, self.d_model)
        out = self.W_o(concat)   # [N, d_model]

        # ذخیره برای visualization
        self.cache = {
            "Q_heads": Q.detach(),                    # [h, N, d_k]
            "K_heads": K.detach(),                    # [h, N, d_k]
            "V_heads": V.detach(),                    # [h, N, d_k]
            "scores":  scores.detach(),               # [h, N, N]
            "attn_weights": attn_weights.detach(),    # [h, N, N]
            "head_outputs": head_outputs.detach(),    # [h, N, d_k]
            "output": out.detach(),                   # [N, d_model]
        }

        return out

    def get_complexity_info(self, n: int) -> dict:
        """اطلاعات پیچیدگی برای num_heads head."""
        d = self.d_model
        h = self.num_heads
        dk = self.d_k
        return {
            "time_QKV":      f"O(N·d²) = O({n}·{d}²) = {n*d*d:,}",
            "time_per_head": f"O(N²·d_k) per head = O({n}²·{dk}) = {n*n*dk:,}",
            "time_all_heads":f"O(h·N²·d_k) = O({n}²·{d}) = {n*n*d:,}  [it's single-head]",
            "time_concat":   f"O(N·d²) = {n*d*d:,}",
            "space_scores":  f"O(h·N²) = O({h}·{n}²) = {h*n*n:,}  [h = single-head]",
            "total_time":    f"O(N²·d + N·d²)  [same Single-Head]",
            "advantage":     f"each head learn a difrent subspace (more )",
            "disadvantage":  f"memoery: h={h} more for the attention matrix",
        }
