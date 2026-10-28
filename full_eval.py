import argparse
import os
from collections import defaultdict

import torch
import wandb
from moviad.utilities.evaluation.evaluator import Evaluator
from moviad.utilities.evaluation.metrics import F1, AvgPrec, MetricLvl, ProAuc, RocAuc

from data.dataloader import build_test_loader
from model import AdapTS

METRICS = [
    RocAuc(MetricLvl.IMAGE),
    RocAuc(MetricLvl.PIXEL),
    ProAuc(MetricLvl.PIXEL),
    AvgPrec(MetricLvl.PIXEL),
    F1(MetricLvl.PIXEL),
    F1(MetricLvl.IMAGE),
]

CATEGORIES = [
    "bottle",
    "cable",
    "capsule",
    "carpet",
    "grid",
    "hazelnut",
    "leather",
    "metal_nut",
    "pill",
    "screw",
    "tile",
    "toothbrush",
    "transistor",
    "wood",
    "zipper",
]


@torch.no_grad()
def evaluate(model: AdapTS, test_loader, device) -> dict:
    was_training = model.training
    report = Evaluator.evaluate(model, test_loader, METRICS, device)
    model.train(was_training)
    return report


def log_metric_charts(run, results: dict[str, list[tuple[str, float]]]) -> None:
    """One bar chart + table per metric, categories on the x-axis."""
    for metric_name, rows in results.items():
        table = wandb.Table(
            columns=["category", "value"],
            data=[[category, value] for category, value in rows],
        )
        run.log(
            {
                metric_name: wandb.plot.bar(
                    table, "category", "value", title=metric_name
                ),
                f"{metric_name}_table": table,
            }
        )
        run.summary[f"{metric_name}/mean"] = sum(v for _, v in rows) / len(rows)


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate an AdapTS checkpoint on MVTec"
    )
    parser.add_argument("--checkpoints")
    parser.add_argument("--data-root", default="data_samples")
    parser.add_argument("--img-size", type=int, default=256)
    parser.add_argument("--bs", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--logging", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results: dict[str, list[tuple[str, float]]] = defaultdict(list)

    run = None
    if args.logging:
        run = wandb.init(
            project="adapts_eval",
            name=f"{args.img_size}_eval",
            config=vars(args),
        )

    for category in CATEGORIES:
        print("=" * 100)
        print(f"Evaluating {category}")
        chkpt = os.path.join(args.checkpoints, category, "best.pt")
        model = AdapTS.from_checkpoint(chkpt, map_location=device).to(device)
        loader = build_test_loader(
            args.data_root,
            category,
            (args.img_size, args.img_size),
            args.bs,
            args.workers,
        )
        for name, value in evaluate(model, loader, device).items():
            print(f"{name}: {value:.4f}")
            results[name].append((category, value))

    if run is not None:
        log_metric_charts(run, results)
        run.finish()


if __name__ == "__main__":
    main()
