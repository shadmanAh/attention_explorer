# config.py
# ─────────────────────────────────────────────
# تنظیمات مرکزی پروژه
# ─────────────────────────────────────────────

DATASET_CONFIGS = {
    "pubmed": {
        "loader": "planetoid",
        "name": "PubMed.pt",
        "description": "Citation network - 3 classes",
    },
    "cora_full": {
        "loader": "corafull",
        "name": "CoraFull.pt",
        "description": "Full Cora citation network",
    },
    "computer": {
        "loader": "amazon",
        "name": "Computer.pt",
        "description": "Amazon co-purchase - Computers",
    },
    "photo": {
        "loader": "amazon",
        "name": "Photo.pt",
        "description": "Amazon co-purchase - Photo",
    },
    "cs": {
        "loader": "coauthor",
        "name": "CS.pt",
        "description": "Coauthor CS network",
    },
    "physics": {
        "loader": "coauthor",
        "name": "Physics.pt",
        "description": "Coauthor Physics network",
    },
    "ogbn-arxiv": {
        "loader": "ogb",
        "name": "OgbnArxiv.pt",
        "description": "OGB arxiv citation network",
    },
    "ogbn-products": {
        "loader": "ogb",
        "name": "OgbnProducts.pt",
        "description": "OGB Amazon products",
    },
}

# تنظیمات Attention
ATTENTION_CONFIG = {
    "d_model": 64,           # بعد فضای embedding
    "num_heads": 4,          # تعداد head در Multi-Head Attention
    "dropout": 0.1,
    "max_nodes_display": 8,  # حداکثر نودهای نمایش در ماتریس
    "max_nodes_compute": 512, # حداکثر نود برای محاسبه (برای دیتاست‌های بزرگ)
}

# مسیرها
DATA_ROOT = "C:/SHADMAN/AI/Theses/graph/DatasetDownloader/data/processed"
RESULTS_DIR = "./results"
