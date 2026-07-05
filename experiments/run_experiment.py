# experiments/run_experiment.py
# ─────────────────────────────────────────────
# اجرای یک آزمایش کامل روی یک دیتاست
# ─────────────────────────────────────────────

import torch
import os
from config import ATTENTION_CONFIG, RESULTS_DIR
from data.loader import load_dataset
from models import SelfAttention, MultiHeadAttention
from visualization import (
    print_matrix_ascii,
    print_complexity_matrix,
    plot_self_attention,
    plot_multi_head_attention,
    plot_attention_comparison,
)


def run(
    dataset_name: str,
    d_model: int = None,
    num_heads: int = None,
    show_plots: bool = True,
    verbose: bool = True,
):
    """
    اجرای کامل آزمایش Self-Attention و Multi-Head Attention روی یک دیتاست.

    Args:
        dataset_name:  نام دیتاست (مثلاً 'pubmed')
        d_model:       بعد embedding (پیش‌فرض از config)
        num_heads:     تعداد head (پیش‌فرض از config)
        show_plots:    آیا نمودار نمایش داده شود؟
        verbose:       چاپ جزئیات در ترمینال
    """
    d_model   = d_model   or ATTENTION_CONFIG["d_model"]
    num_heads = num_heads or ATTENTION_CONFIG["num_heads"]
    max_disp  = ATTENTION_CONFIG["max_nodes_display"]
    max_comp  = ATTENTION_CONFIG["max_nodes_compute"]

    save_dir = os.path.join(RESULTS_DIR, dataset_name)

    # ─── 1. لود دیتاست ───
    data, meta = load_dataset(dataset_name)
    n_feat = meta["num_features"]

    # ─── 2. آماده‌سازی ورودی ───
    x = data.x.float()   # [N, F]
    N = x.size(0)

    # برای دیتاست‌های بزرگ، فقط روی زیرمجموعه‌ای از نودها اجرا می‌شود
    # برای تست این محدودیت را ایجاد کردیم که بعدا میتوان آن را برای اجراهای واقعی برداشت
    if N > max_comp:
        print(f"\n  data set is huge  ({N:,} node). just {max_comp:,} first nodes are used")
        x = x[:max_comp]
        N = max_comp

    # پروجکشن اولیه از F به d_model
    proj = torch.nn.Linear(n_feat, d_model, bias=False)
    with torch.no_grad():
        x_proj = proj(x)   # [N, d_model]

    print(f"\n  Input ready: shape = {list(x_proj.shape)}")

    # ─── 3. Self-Attention ───
    print(f"\n{'━'*50}")
    print(f"   RUN Self-Attention  (d_model={d_model})")
    print(f"{'━'*50}")

    sa_model = SelfAttention(d_model=d_model, dropout=0.0)
    sa_model.eval()
    with torch.no_grad():
        sa_out = sa_model(x_proj)

    if verbose:
        _print_sa_matrices(sa_model.cache, max_disp)

    # ─── 4. Multi-Head Attention ───
    print(f"\n{'━'*50}")
    print(f"   Run Multi-Head Attention  (d_model={d_model}, heads={num_heads})")
    print(f"{'━'*50}")

    mha_model = MultiHeadAttention(d_model=d_model, num_heads=num_heads, dropout=0.0)
    mha_model.eval()
    with torch.no_grad():
        mha_out = mha_model(x_proj)

    if verbose:
        _print_mha_matrices(mha_model.cache, max_disp, num_heads)

    # ─── 5. ماتریس پیچیدگی ───
    print_complexity_matrix(N, d_model, num_heads)

    # ─── 6. آمار خروجی ───
    _print_output_stats(sa_out, mha_out)

    # ─── 7. نمودارها ───
    if show_plots:
        print(f"\n   drow the plot...")
        plot_self_attention(sa_model.cache, dataset_name, save_dir, max_disp)
        plot_multi_head_attention(mha_model.cache, dataset_name, save_dir, max_disp)
        plot_attention_comparison(sa_model.cache, mha_model.cache, dataset_name, save_dir, max_disp)

    return {
        "sa_output":  sa_out,
        "mha_output": mha_out,
        "sa_cache":   sa_model.cache,
        "mha_cache":  mha_model.cache,
        "meta":       meta,
    }


# ─────────────────────────────────────────────
# توابع کمکی چاپ
# ─────────────────────────────────────────────

def _print_sa_matrices(cache: dict, max_size: int):
    print_matrix_ascii(cache["Q"],            "Q  (Query Matrix)",           max_size)
    print_matrix_ascii(cache["K"],            "K  (Key Matrix)",             max_size)
    print_matrix_ascii(cache["V"],            "V  (Value Matrix)",           max_size)
    print_matrix_ascii(cache["scores"],       "Scores = Q·Kᵀ / √d",         max_size)
    print_matrix_ascii(cache["attn_weights"], "Attention Weights (softmax)", max_size)
    print_matrix_ascii(cache["output"],       "Output = Attn·V",             max_size)


def _print_mha_matrices(cache: dict, max_size: int, num_heads: int):
    # فقط head اول را نمایش می‌دهیم
    print_matrix_ascii(cache["Q_heads"][0], "Q  Head-1",                   max_size)
    print_matrix_ascii(cache["K_heads"][0], "K  Head-1",                   max_size)
    print_matrix_ascii(cache["V_heads"][0], "V  Head-1",                   max_size)
    print_matrix_ascii(cache["scores"][0],  "Scores Head-1",               max_size)
    print_matrix_ascii(cache["attn_weights"][0], "Attn Weights Head-1",    max_size)
    if num_heads > 1:
        print_matrix_ascii(cache["attn_weights"][1], "Attn Weights Head-2",max_size)
    print_matrix_ascii(cache["output"],     "Final Output (all heads concat)", max_size)


def _print_output_stats(sa_out: torch.Tensor, mha_out: torch.Tensor):
    print(f"\n{'━'*50}")
    print(f"  Final stocastic's")
    print(f"{'━'*50}")
    for name, out in [("Self-Attention", sa_out), ("Multi-Head", mha_out)]:
        print(f"\n  {name}:")
        print(f"     shape:  {list(out.shape)}")
        print(f"     mean:   {out.mean().item():+.4f}")
        print(f"     std:    {out.std().item():.4f}")
        print(f"     min:    {out.min().item():+.4f}")
        print(f"     max:    {out.max().item():+.4f}")
