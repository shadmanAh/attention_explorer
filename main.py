import argparse
from config import DATASET_CONFIGS, ATTENTION_CONFIG
from experiments import run


def parse_args():
    parser = argparse.ArgumentParser(
        description="Do Self-Attention and Multi-Head Attention on graph data sets",
        formatter_class=argparse.RawTextHelpFormatter,
    )

    parser.add_argument(
        "--dataset", "-d",
        type=str,
        default="pubmed",
        choices=list(DATASET_CONFIGS.keys()),
        help=" Data set name (by defult: pubmed)",
    )

    parser.add_argument(
        "--all_datasets",
        action="store_true",
        help="Run on all data sets",
    )

    parser.add_argument(
        "--d_model",
        type=int,
        default=ATTENTION_CONFIG["d_model"],
        help=f"d embedding (defult: {ATTENTION_CONFIG['d_model']})",
    )

    parser.add_argument(
        "--heads",
        type=int,
        default=ATTENTION_CONFIG["num_heads"],
        help=f"num of head in MHA (defult: {ATTENTION_CONFIG['num_heads']})",
    )

    parser.add_argument(
        "--no_plots",
        action="store_true",
        help="Desactive show the plot(chart)",
    )

    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Delete matrix details in terminal show",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    print("\n" + "█" * 60)
    print("  Attention Explorer — Self vs Multi-Head Attention")
    print("  PyTorch Geometric")
    print("█" * 60)

    datasets = list(DATASET_CONFIGS.keys()) if args.all_datasets else [args.dataset]

    for ds in datasets:
        try:
            run(
                dataset_name=ds,
                d_model=args.d_model,
                num_heads=args.heads,
                show_plots=not args.no_plots,
                verbose=not args.quiet,
            )
        except Exception as e:
            print(f"\n  [Error] Data set '{ds}': {e}\n")
            continue

        if len(datasets) > 1:
            input("\n   Press Enter to go to next data set...")

    print("\n  All Don")


if __name__ == "__main__":
    main()
