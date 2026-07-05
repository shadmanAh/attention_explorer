# data/loader.py
# ─────────────────────────────────────────────
# لودر یکپارچه برای همه دیتاست‌ها
# ─────────────────────────────────────────────

import torch
# from torch_geometric.datasets import Planetoid, CoraFull, Amazon, Coauthor
from config import DATASET_CONFIGS, DATA_ROOT


def load_dataset(dataset_name: str):
    """
    دیتاست را لود کرده و اطلاعات اولیه را نمایش می‌دهد.

    Returns:
        data: PyG Data object
        meta: dict با اطلاعات دیتاست
    """
    dataset_name = dataset_name.lower()

    if dataset_name not in DATASET_CONFIGS:
        raise ValueError(
            f"Data set '{dataset_name}' not support\n"
            f"Not Found: {list(DATASET_CONFIGS.keys())}"
        )

    cfg = DATASET_CONFIGS[dataset_name]
    # loader_type = cfg["loader"]

    print(f"\n{'='*50}")
    print(f"Loading dataset : {cfg['name']}")
    print(f"description: {cfg['description']}")
    print(f"{'='*50}")

    try:

        dataset = f"{DATA_ROOT}/{cfg['name']}"
        print("Path is: " + dataset)
        data = torch.load(dataset, weights_only=False)

        # if loader_type == "planetoid":
        #     dataset = Planetoid(root=DATA_ROOT, name=cfg["name"])
        #     data = dataset[0]

        # elif loader_type == "corafull":
        #     dataset = CoraFull(root=f"{DATA_ROOT}/CoraFull")
        #     data = dataset[0]

        # elif loader_type == "amazon":
        #     dataset = Amazon(root=DATA_ROOT, name=cfg["name"])
        #     data = dataset[0]

        # elif loader_type == "coauthor":
        #     dataset = Coauthor(root=DATA_ROOT, name=cfg["name"])
        #     data = dataset[0]

        # elif loader_type == "ogb":
        #     from ogb.nodeproppred import PygNodePropPredDataset
        #     dataset = PygNodePropPredDataset(name=dataset_name, root=DATA_ROOT)
        #     data = dataset[0]

        # else:
        #     raise ValueError(f"نوع لودر ناشناخته: {loader_type}")

    except Exception as e:
        print(f"\n[Error] Data set '{dataset_name}' not loaded: {e}")
        print("Be sure that data set path is correct")
        raise

    meta = {
        "name": cfg["name"],
        "num_nodes": data.num_nodes,
        "num_edges": data.num_edges,
        "num_features": data.num_node_features,
        "num_classes": _get_num_classes(data),
    }

    _print_dataset_info(meta)
    return data, meta


def _get_num_classes(data):
    if hasattr(data, "y") and data.y is not None:
        return int(data.y.max().item()) + 1
    return None


def _print_dataset_info(meta):
    print(f"\n Data set's info :")
    print(f"      num_nodes:       {meta['num_nodes']:,}")
    print(f"      num_edges:       {meta['num_edges']:,}")
    print(f"      num_features:   {meta['num_features']}")
    print(f"      num_classes:      {meta['num_classes']}")
