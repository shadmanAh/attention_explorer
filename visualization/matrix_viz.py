# visualization/matrix_viz.py
# ─────────────────────────────────────────────
# توابع نمایش ماتریس‌ها و پیچیدگی
# ─────────────────────────────────────────────

import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import os
from config import ATTENTION_CONFIG


def _to_np(tensor: torch.Tensor, max_size: int) -> np.ndarray:
    """برش و تبدیل tensor به numpy."""
    t = tensor.detach().float().cpu()
    if t.dim() == 2:
        t = t[:max_size, :max_size]
    return t.numpy()


# ─────────────────────────────────────────────
# نمایش ماتریس در ترمینال (ASCII)
# ─────────────────────────────────────────────

def print_matrix_ascii(matrix: torch.Tensor, title: str, max_size: int = 6, decimals: int = 3):
    """چاپ بخشی از یک ماتریس در ترمینال."""
    n = min(max_size, matrix.shape[0])
    m = min(max_size, matrix.shape[1] if matrix.dim() > 1 else 1)

    arr = matrix.detach().float().cpu().numpy()[:n, :m] if matrix.dim() > 1 else matrix.detach().float().cpu().numpy()[:n]

    total_rows, total_cols = matrix.shape[0], (matrix.shape[1] if matrix.dim() > 1 else 1)

    print(f"\n  ┌─ {title} ─ shape: {list(matrix.shape)} ─ show {n}×{m} از {total_rows}×{total_cols} ─┐")

    # header ستون
    header = "         " + "  ".join([f"col{j:<3}" for j in range(m)])
    if m < total_cols:
        header += "  ..."
    print(f"  │ {header}")
    print(f"  │ " + "─" * (len(header) + 2))

    for i in range(n):
        row_str = f"  │ row{i:<3}  "
        for j in range(m):
            val = arr[i, j] if matrix.dim() > 1 else arr[i]
            row_str += f"{val:+.{decimals}f}  "
        if m < total_cols:
            row_str += "..."
        print(row_str)

    if n < total_rows:
        print(f"  │  ...")

    print(f"  └{'─' * (len(header) + 4)}┘")


def print_complexity_matrix(n: int, d_model: int, num_heads: int):
    """چاپ جدول پیچیدگی مقایسه‌ای."""
    d_k = d_model // num_heads

    print(f"\n{'━'*70}")
    print(f" complexity matrix (N={n}, d={d_model}, h={num_heads}, d_k={d_k})")
    print(f"{'━'*70}")
    print(f"  {'operation':<30} {'Single-Head':>18} {'Multi-Head':>18}")
    print(f"  {'─'*28} {'─'*18} {'─'*18}")

    rows = [
        ("compute Q,K,V",      f"O(N·d²)",              f"O(N·d²)"),
        ("matrix scores",      f"O(N²·d)",              f"O(h·N²·d_k)=O(N²·d)"),
        ("Softmax",            f"O(N²)",                f"O(h·N²)"),
        ("Weighted sum V",     f"O(N²·d)",              f"O(N²·d)"),
        ("Output projection",  f"O(N·d²)",              f"O(N·d²)"),
        ("", "", ""),
        ("all time",            f"O(N²d + Nd²)",         f"O(N²d + Nd²)"),
        ("memory scores",       f"O(N²)",                f"O(h·N²)"),
        ("", "", ""),
        (f"real value N={n}","",""),
        ("  N² (scores)",      f"{n*n:>15,}",           f"{num_heads*n*n:>15,} (×h)"),
        ("  N·d² (QKV)",       f"{n*d_model*d_model:>15,}", f"{n*d_model*d_model:>15,}"),
    ]

    for op, sh, mh in rows:
        if op == "":
            print()
        elif mh == "":
            print(f"\n  {op}")
        else:
            print(f"  {op:<30} {sh:>18} {mh:>18}")

    print(f"{'━'*70}")
    print(f"\n  Note: the Complexity of Single and Multi-Head are same!")
    print(f"    the difrent is in representation (vority head).")
    print(f"     bottleneck :  N×N that for  N>{int(1e4):,}  be deficult.")


# ─────────────────────────────────────────────
# نمایش گرافیکی با matplotlib
# ─────────────────────────────────────────────

def plot_self_attention(cache: dict, dataset_name: str, save_dir: str, max_size: int = None):
    """
    نمایش و ذخیره ماتریس‌های Self-Attention.
    شامل: Q, K, V, Scores, Attention Weights
    """
    if max_size is None:
        max_size = ATTENTION_CONFIG["max_nodes_display"]

    fig = plt.figure(figsize=(18, 12))
    fig.suptitle(f"Self-Attention — Dataset: {dataset_name}\n(show {max_size}  first node)", fontsize=14, y=0.98)

    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

    matrices = [
        (cache["Q"],            "Q  (Query)",           "Blues",    gs[0, 0]),
        (cache["K"],            "K  (Key)",             "Greens",   gs[0, 1]),
        (cache["V"],            "V  (Value)",           "Oranges",  gs[0, 2]),
        (cache["scores"],       "Scores = Q·Kᵀ/√d",    "RdBu_r",   gs[1, 0]),
        (cache["attn_weights"], "Attention Weights\n(softmax of scores)", "YlOrRd", gs[1, 1]),
        (cache["output"],       "Output = Attn·V",      "Purples",  gs[1, 2]),
    ]

    for tensor, title, cmap, pos in matrices:
        ax = fig.add_subplot(pos)
        data = _to_np(tensor, max_size)
        sns.heatmap(data, ax=ax, cmap=cmap, cbar=True, xticklabels=False, yticklabels=False)
        ax.set_title(title, fontsize=10, pad=8)
        ax.set_xlabel(f"shape: {list(tensor.shape)}", fontsize=8)

    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, f"{dataset_name}_self_attention.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"\n  image saved  : {path}")


def plot_multi_head_attention(cache: dict, dataset_name: str, save_dir: str,
                               max_size: int = None, heads_to_show: int = 4):
    """
    نمایش ماتریس Attention Weights برای هر head جداگانه.
    """
    if max_size is None:
        max_size = ATTENTION_CONFIG["max_nodes_display"]

    attn = cache["attn_weights"]   # [h, N, N]
    num_heads = attn.shape[0]
    heads_to_show = min(heads_to_show, num_heads)

    cols = min(heads_to_show, 4)
    rows = (heads_to_show + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows))
    fig.suptitle(
        f"Multi-Head Attention Weights — Dataset: {dataset_name}\n"
        f"({num_heads} heads, show {max_size} first node)",
        fontsize=13
    )

    if rows == 1 and cols == 1:
        axes = np.array([[axes]])
    elif rows == 1:
        axes = axes.reshape(1, -1)
    elif cols == 1:
        axes = axes.reshape(-1, 1)

    import numpy as np
    for h in range(heads_to_show):
        r, c = h // cols, h % cols
        ax = axes[r, c]
        data = _to_np(attn[h], max_size)
        sns.heatmap(data, ax=ax, cmap="YlOrRd", cbar=True, xticklabels=False, yticklabels=False)
        ax.set_title(f"Head {h+1}", fontsize=11)

    # مخفی کردن subplot های اضافه
    for h in range(heads_to_show, rows * cols):
        r, c = h // cols, h % cols
        axes[r, c].set_visible(False)

    plt.tight_layout()
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, f"{dataset_name}_multi_head_attention.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"\n   image saved: {path}")


def plot_attention_comparison(sa_cache: dict, mha_cache: dict,
                               dataset_name: str, save_dir: str, max_size: int = None):
    """مقایسه side-by-side بین Self-Attention و Multi-Head Attention."""
    if max_size is None:
        max_size = ATTENTION_CONFIG["max_nodes_display"]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle(f"مقایسه Self-Attention vs Multi-Head — {dataset_name}", fontsize=13)

    # Self-Attention weights
    sa_data = _to_np(sa_cache["attn_weights"], max_size)
    sns.heatmap(sa_data, ax=axes[0], cmap="Blues", cbar=True, xticklabels=False, yticklabels=False)
    axes[0].set_title("Self-Attention\nAttn Weights", fontsize=11)

    # MHA head 0
    mha_h0 = _to_np(mha_cache["attn_weights"][0], max_size)
    sns.heatmap(mha_h0, ax=axes[1], cmap="Oranges", cbar=True, xticklabels=False, yticklabels=False)
    axes[1].set_title("Multi-Head\nHead 1 Weights", fontsize=11)

    # MHA average over heads
    mha_avg = _to_np(mha_cache["attn_weights"].mean(0), max_size)
    sns.heatmap(mha_avg, ax=axes[2], cmap="Greens", cbar=True, xticklabels=False, yticklabels=False)
    axes[2].set_title("Multi-Head\nMean over all Heads", fontsize=11)

    plt.tight_layout()
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, f"{dataset_name}_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"\n  image saved: {path}")
