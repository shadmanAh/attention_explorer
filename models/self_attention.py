# models/self_attention.py
# ─────────────────────────────────────────────
# پیاده‌سازی Self-Attention از صفر با ذخیره ماتریس‌های میانی
# ─────────────────────────────────────────────

import torch
import torch.nn as nn
import math


class SelfAttention(nn.Module):
    """
    Self-Attention ساده (single-head).

    فرمول اصلی:
        Attention(Q, K, V) = softmax(Q @ K^T / sqrt(d_k)) @ V

    پارامترها:
        d_model:  بعد ورودی و خروجی
        dropout:  نرخ dropout روی attention weights
    """

    def __init__(self, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.d_k = d_model  # در single-head، d_k = d_model

        # ماتریس‌های وزن برای Q, K, V
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)

        self.dropout = nn.Dropout(dropout)

        # ذخیره ماتریس‌های میانی برای visualization
        self.cache = {}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [N, d_model]  (N = تعداد نودها)

        Returns:
            out: [N, d_model]
        """
        # ─── محاسبه Q, K, V ───
        Q = self.W_q(x)   # [N, d_model]
        K = self.W_k(x)   # [N, d_model]
        V = self.W_v(x)   # [N, d_model]

        # ─── محاسبه Attention Score ───
        # scores[i, j] = سازگاری نود i با نود j
        scale = math.sqrt(self.d_k)
        scores = (Q @ K.T) / scale          # [N, N]

        # ─── Softmax → Attention Weights ───
        attn_weights = torch.softmax(scores, dim=-1)   # [N, N]
        attn_weights = self.dropout(attn_weights)

        # ─── ضرب در V ───
        out = attn_weights @ V              # [N, d_model]

        # ذخیره برای بعد
        self.cache = {
            "Q": Q.detach(),
            "K": K.detach(),
            "V": V.detach(),
            "scores": scores.detach(),
            "attn_weights": attn_weights.detach(),
            "output": out.detach(),
        }

        return out

    def get_complexity_info(self, n: int) -> dict:
        """
        اطلاعات پیچیدگی محاسباتی.

        Args:
            n: تعداد نودها

        Returns:
            dict با پیچیدگی زمانی و مکانی
        """
        d = self.d_model
        return {
            "time_QKV":    f"O(N·d²) = O({n}·{d}²) = {n * d * d:,}",
            "time_scores": f"O(N²·d) = O({n}²·{d}) = {n * n * d:,}",
            "time_output": f"O(N²·d) = O({n}²·{d}) = {n * n * d:,}",
            "space_scores": f"O(N²) = O({n}²) = {n * n:,}",
            "total_time":  f"O(N²·d + N·d²)",
            "bottleneck":  " N×N matrix's need the more memory",
        }
