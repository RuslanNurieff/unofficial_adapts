import argparse
import gc
import json
import math
import os

import numpy as np
import optuna
import torch

from data.dataloader import build_test_loader, build_train_loader
from evaluate import METRICS, evaluate
from main import DATA_ROOT
from modules.adapters import LORA_INITS
from modules.backbone import BACKBONES
from train import train

# Search space. Optuna stores categorical choices as strings, so layer and target
# sets are comma-separated.
LAYER_CHOICES = [
    "1,2", "1,3", "2,3", "3,4",
    "1,2,3", "1,2,4", "1,3,4", "2,3,4",
    "1,2,3,4",
]
RANK_CHOICES = [2, 4, 8, 16, 32]
ALPHA_CHOICES = [4, 8, 16, 32, 64]
TARGET_CHOICES = ["qkv", "proj", "proj,qkv", "proj,qkv,fc1,fc2"]
INIT_A_CHOICES = list(LORA_INITS)
# B is rescaled to init_b_std, so only its distribution shape matters:
# uniform, Gaussian or orthogonal
INIT_B_CHOICES = ["kaiming_uniform", "normal", "orthogonal"]
INIT_B_STD_RANGE = (0.005, 0.3)
LR_RANGE = (1e-5, 1e-2)
WEIGHT_DECAY_CHOICES = [0.0, 1e-3, 1e-2, 1e-1]

# current defaults, tried first as a reference
BASELINE = {
    "layers": "1,2,3",
    "lora_rank": 8,
    "lora_alpha": 16,
    "lora_targets": "proj,qkv",
    "init_a": "kaiming_uniform",
    "init_b": "normal",
    "init_b_std": 0.02,
    "lr": 1e-3,
    "weight_decay": 0.0,
}


def suggest(trial, layer_choices=LAYER_CHOICES):
    """Sample one configuration, keyed like the arguments of main.py."""
    layers = trial.suggest_categorical("layers", layer_choices)
    targets = trial.suggest_categorical("lora_targets", TARGET_CHOICES)
    return {
        "layers": [int(i) for i in layers.split(",")],
        "lora_rank": trial.suggest_categorical("lora_rank", RANK_CHOICES),
        "lora_alpha": trial.suggest_categorical("lora_alpha", ALPHA_CHOICES),
        "lora_targets": targets.split(","),
        "init_a": trial.suggest_categorical("init_a", INIT_A_CHOICES),
        "init_b": trial.suggest_categorical("init_b", INIT_B_CHOICES),
        "init_b_std": trial.suggest_float("init_b_std", *INIT_B_STD_RANGE, log=True),
        "lr": trial.suggest_float("lr", *LR_RANGE, log=True),
        "weight_decay": trial.suggest_categorical("weight_decay", WEIGHT_DECAY_CHOICES),
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Tune AdapTS LoRA with Optuna")
    parser.add_argument("--data-root", default=DATA_ROOT)
    parser.add_argument("--category", nargs="+", default=["bottle", "screw"])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--n-trials", type=int, default=50)
    parser.add_argument("--timeout", type=float, help="stop after this many seconds")
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=["img_roc_auc", "pxl_roc_auc"],
        choices=[m.name for m in METRICS],
        help="the objective is their mean over all categories",
    )
    parser.add_argument(
        "--layer-choices",
        nargs="+",
        default=LAYER_CHOICES,
        help="candidate layer sets, e.g. 1,2,3 2,3 2,3,4",
    )
    parser.add_argument("--img-size", type=int, default=256)
    parser.add_argument(
        "--backbone", default="hiera_tiny_224", choices=list(BACKBONES)
    )
    parser.add_argument("--bs", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--prune",
        action="store_true",
        help="stop trials that look weak after the first category",
    )
    parser.add_argument("--study-name", default="lora")
    parser.add_argument(
        "--out-dir",
        default="tuning",
        help="holds the study database; rerunning resumes the same study",
    )
    return parser.parse_args()


def run_category(config, loaders, metrics, args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    train_loader, test_loader = loaders
    model_kwargs = dict(config)
    layers = model_kwargs.pop("layers")
    lr = model_kwargs.pop("lr")
    weight_decay = model_kwargs.pop("weight_decay")

    result = {}

    def eval_fn(model, device):
        if not all(torch.isfinite(p).all() for p in model.trainable_parameters()):
            raise optuna.TrialPruned("training diverged")
        result.update(evaluate(model, test_loader, device, metrics))
        return result

    train(
        train_loader,
        adapter_layers=layers,
        backbone=args.backbone,
        lr=lr,
        weight_decay=weight_decay,
        epochs=args.epochs,
        eval_fn=eval_fn,
        eval_every=args.epochs,
        eval_key=metrics[0].name,
        out_dir=None,
        model_kwargs=model_kwargs,
    )
    return {k: float(v) for k, v in result.items()}


def export(study, out_dir, args):
    prefix = os.path.join(out_dir, args.study_name)
    study.trials_dataframe().to_csv(f"{prefix}_trials.csv", index=False)
    done = study.get_trials(deepcopy=False, states=[optuna.trial.TrialState.COMPLETE])
    if done:
        best = study.best_trial
        with open(f"{prefix}_best.json", "w") as f:
            json.dump(
                {
                    "trial": best.number,
                    "value": best.value,
                    "metrics": best.user_attrs,
                    "config": {
                        "backbone": args.backbone,
                        **suggest(optuna.trial.FixedTrial(best.params)),
                    },
                },
                f,
                indent=2,
            )


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    metrics = [m for m in METRICS if m.name in args.metrics]

    img_size = (args.img_size, args.img_size)
    loader_kwargs = {"batch_size": args.bs, "num_workers": args.workers}
    loaders = {
        c: (
            build_train_loader(args.data_root, c, img_size, **loader_kwargs),
            build_test_loader(args.data_root, c, img_size, **loader_kwargs),
        )
        for c in args.category
    }

    def objective(trial):
        config = suggest(trial, args.layer_choices)
        print(f"Trial {trial.number}: {config}")
        scores = []
        for step, (category, pair) in enumerate(loaders.items()):
            print(f"--- {category} ---")
            try:
                report = run_category(config, pair, metrics, args)
            except torch.OutOfMemoryError:
                report = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if report is None:
                raise optuna.TrialPruned("out of GPU memory")

            for name, value in report.items():
                trial.set_user_attr(f"{category}/{name}", value)
            score = float(np.mean(list(report.values())))
            if not math.isfinite(score):
                raise optuna.TrialPruned("non-finite score")
            scores.append(score)

            if step < len(loaders) - 1:
                trial.report(float(np.mean(scores)), step)
                if trial.should_prune():
                    raise optuna.TrialPruned()
        return float(np.mean(scores))

    storage = f"sqlite:///{os.path.join(args.out_dir, 'studies.db')}"
    study = optuna.create_study(
        study_name=args.study_name,
        storage=storage,
        direction="maximize",
        load_if_exists=True,
        pruner=(
            optuna.pruners.MedianPruner(n_startup_trials=10)
            if args.prune
            else optuna.pruners.NopPruner()
        ),
    )
    # shift the seed on resume so the sampler does not repeat earlier draws
    study.sampler = optuna.samplers.TPESampler(seed=args.seed + len(study.trials))

    # trials are only comparable under the same evaluation setup
    setup = {
        k: getattr(args, k)
        for k in ("category", "epochs", "metrics", "img_size", "backbone", "bs")
    }
    if study.user_attrs.get("setup", setup) != setup:
        raise SystemExit(
            f"study {args.study_name!r} used {study.user_attrs['setup']}; "
            "pass another --study-name"
        )
    study.set_user_attr("setup", setup)

    if not study.trials and BASELINE["layers"] in args.layer_choices:
        study.enqueue_trial(BASELINE)

    study.optimize(
        objective,
        n_trials=args.n_trials,
        timeout=args.timeout,
        callbacks=[lambda study, _: export(study, args.out_dir, args)],
    )

    if study.get_trials(states=[optuna.trial.TrialState.COMPLETE]):
        print(f"Best trial {study.best_trial.number}: {study.best_value:.4f}")
        print(json.dumps(study.best_params, indent=2))


if __name__ == "__main__":
    main()
