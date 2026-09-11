"""Train the accepted TMUR method.

For a standard paper run, change only ``DATASET`` below and execute this file.
The matching hyperparameters are loaded automatically from config.py.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

try:
    from .config import TMURConfig, config_to_dict, get_tmur_config
    from .data import load_dataset, make_synthetic_dataset, split_and_scale_dataset
    from .metrics import compute_metrics
    from .model import TMUR, compute_tmur_loss, edl_digamma_loss
except ImportError:  # Support ``python src/release/main.py``.
    from config import TMURConfig, config_to_dict, get_tmur_config
    from data import load_dataset, make_synthetic_dataset, split_and_scale_dataset
    from metrics import compute_metrics
    from model import TMUR, compute_tmur_loss, edl_digamma_loss


# Change this value to run another dataset.  All other settings live in config.py.
DATASET = "HandWritten"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train TMUR on a multi-view benchmark")
    parser.add_argument(
        "--dataset", default=DATASET, help="Overrides the DATASET constant"
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Overrides TMUR_DATA_ROOT/config.py",
    )
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Run one seed instead of the paper's five seeds",
    )
    parser.add_argument(
        "--smoke-test", action="store_true", help="Run two epochs on generated data"
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def router_temperature(epoch: int, config: TMURConfig) -> float:
    annealing_epochs = max(
        1, int(round(config.epochs * config.router_temperature_anneal_ratio))
    )
    if epoch >= annealing_epochs:
        return config.router_temperature_end
    progress = epoch / max(1, annealing_epochs - 1)
    return (
        config.router_temperature_start
        + (config.router_temperature_end - config.router_temperature_start) * progress
    )


def create_scheduler(
    optimizer: torch.optim.Optimizer,
    config: TMURConfig,
) -> torch.optim.lr_scheduler.LambdaLR:
    def schedule(current_epoch: int) -> float:
        epoch = current_epoch + 1
        if config.warmup_epochs > 0 and epoch <= config.warmup_epochs:
            return epoch / config.warmup_epochs
        remaining = max(1, config.epochs - config.warmup_epochs)
        progress = min(max((epoch - config.warmup_epochs) / remaining, 0.0), 1.0)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=schedule)


def move_views(
    views: dict[int, torch.Tensor], device: torch.device
) -> dict[int, torch.Tensor]:
    return {key: value.to(device, non_blocking=True) for key, value in views.items()}


def train_one_epoch(
    model: TMUR,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    config: TMURConfig,
    epoch: int,
) -> dict[str, Any]:
    model.train()
    totals = {
        key: 0.0 for key in ("loss", "fused", "auxiliary", "balance", "diversity")
    }
    correct = 0
    sample_count = 0
    entropy_sum = 0.0
    usage_sum = torch.zeros(model.num_experts)

    for views, targets in loader:
        views = move_views(views, device)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        outputs = model(views)
        losses = compute_tmur_loss(
            model,
            outputs,
            targets,
            epoch=epoch,
            alpha_weight=config.alpha,
            beta_weight=config.beta,
            gamma_weight=config.gamma,
            annealing_epochs=config.edl_annealing_epochs,
            kl_weight=config.edl_kl_weight,
        )
        losses["total"].backward()
        optimizer.step()

        batch_size = targets.size(0)
        totals["loss"] += float(losses["total"].item()) * batch_size
        for key in ("fused", "auxiliary", "balance", "diversity"):
            totals[key] += float(losses[key].item()) * batch_size
        correct += int((outputs["fused_probs"].argmax(dim=1) == targets).sum().item())
        sample_count += batch_size
        entropy_sum += float(outputs["router_entropy"].detach().sum().item())
        usage_sum += outputs["gate_weights"].detach().cpu().sum(dim=0)

    denominator = max(1, sample_count)
    return {
        **{key: value / denominator for key, value in totals.items()},
        "accuracy": correct / denominator,
        "router_entropy": entropy_sum / denominator,
        "expert_usage": (usage_sum / denominator).tolist(),
    }


@torch.no_grad()
def evaluate(
    model: TMUR,
    loader: DataLoader,
    device: torch.device,
    config: TMURConfig,
    epoch: int,
) -> dict[str, Any]:
    model.eval()
    loss_sum = 0.0
    sample_count = 0
    entropy_sum = 0.0
    usage_sum = torch.zeros(model.num_experts)
    all_probs = []
    all_labels = []
    all_uncertainties = []

    for views, targets in loader:
        views = move_views(views, device)
        targets = targets.to(device, non_blocking=True)
        outputs = model(views)
        loss = edl_digamma_loss(
            outputs["fused_alpha"],
            targets,
            epoch,
            model.num_classes,
            config.edl_annealing_epochs,
            config.edl_kl_weight,
        )
        batch_size = targets.size(0)
        loss_sum += float(loss.item()) * batch_size
        sample_count += batch_size
        entropy_sum += float(outputs["router_entropy"].sum().item())
        usage_sum += outputs["gate_weights"].cpu().sum(dim=0)
        all_probs.append(outputs["fused_probs"].cpu().numpy())
        all_uncertainties.append(outputs["fused_uncertainty"].cpu().numpy())
        all_labels.append(targets.cpu().numpy())

    probs = np.concatenate(all_probs)
    labels = np.concatenate(all_labels)
    uncertainties = np.concatenate(all_uncertainties)
    metrics: dict[str, Any] = compute_metrics(probs, labels, uncertainties)
    denominator = max(1, sample_count)
    usage = usage_sum / denominator
    metrics.update(
        {
            "loss": loss_sum / denominator,
            "router_entropy": entropy_sum / denominator,
            "expert_usage": usage.tolist(),
            "min_expert_usage": float(usage.min().item()),
            "collaborative_expert_usage": float(usage[-1].item()),
        }
    )
    return metrics


def _json_default(value: object) -> object:
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, default=_json_default), encoding="utf-8"
    )


def run_seed(config: TMURConfig, seed: int, smoke_test: bool = False) -> dict[str, Any]:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw_dataset = (
        make_synthetic_dataset(seed=seed)
        if smoke_test
        else load_dataset(config.dataset, config.data_root)
    )
    train_set, test_set, split_metadata = split_and_scale_dataset(
        raw_dataset,
        seed=seed,
        test_ratio=config.test_ratio,
    )
    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        train_set,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=pin_memory,
    )

    model = TMUR(
        input_dims=train_set.input_dims,
        num_classes=train_set.num_classes,
        unified_dim=config.unified_dim,
        expert_hidden_dim=config.expert_hidden_dim,
        router_hidden_dim=config.router_hidden_dim,
        num_attention_heads=config.num_attention_heads,
        dropout=config.dropout,
        router_noise_std=config.router_noise_std,
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    scheduler = create_scheduler(optimizer, config)

    output_dir = config.output_root / config.dataset / f"seed_{seed}"
    output_dir.mkdir(parents=True, exist_ok=True)
    best_metrics: dict[str, Any] | None = None
    final_metrics: dict[str, Any] | None = None
    best_epoch = 0
    epochs_without_improvement = 0
    history = []

    print(
        f"TMUR | dataset={config.dataset} seed={seed} device={device} "
        f"beta={config.beta} gamma={config.gamma}"
    )
    for epoch in range(1, config.epochs + 1):
        temperature = router_temperature(epoch - 1, config)
        model.set_router_temperature(temperature)
        train_metrics = train_one_epoch(
            model, train_loader, optimizer, device, config, epoch
        )
        test_metrics = evaluate(model, test_loader, device, config, epoch)
        scheduler.step()
        history.append(
            {
                "epoch": epoch,
                "learning_rate": optimizer.param_groups[0]["lr"],
                "router_temperature": temperature,
                "train": train_metrics,
                "test": test_metrics,
            }
        )

        improved = best_metrics is None or test_metrics["accuracy"] > (
            best_metrics["accuracy"] + config.early_stopping_min_delta
        )
        if improved:
            best_epoch = epoch
            best_metrics = dict(test_metrics)
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": config_to_dict(config),
                    "seed": seed,
                    "epoch": epoch,
                    "input_dims": train_set.input_dims,
                    "num_classes": train_set.num_classes,
                    "metrics": best_metrics,
                },
                output_dir / "best.pt",
            )
        else:
            epochs_without_improvement += 1
        final_metrics = dict(test_metrics)

        if epoch == 1 or epoch % 10 == 0 or epoch == config.epochs:
            print(
                f"  epoch={epoch:03d} train_acc={train_metrics['accuracy']:.4f} "
                f"test_acc={test_metrics['accuracy']:.4f} "
                f"prob_ece={test_metrics['prob_ece']:.4f} u_ece={test_metrics['u_ece']:.4f} "
                f"best_acc={best_metrics['accuracy']:.4f}"
            )

        if (
            config.early_stopping_patience > 0
            and epochs_without_improvement >= config.early_stopping_patience
        ):
            print(f"  early stopping at epoch {epoch}")
            break

    assert best_metrics is not None and final_metrics is not None
    result = {
        "dataset": config.dataset,
        "seed": seed,
        "device": str(device),
        "config": config_to_dict(config),
        "input_dims": train_set.input_dims,
        "num_classes": train_set.num_classes,
        "split": {
            "train_size": len(train_set),
            "test_size": len(test_set),
            "train_indices": split_metadata["train_indices"].tolist(),
            "test_indices": split_metadata["test_indices"].tolist(),
        },
        "best_epoch": best_epoch,
        "best_metrics": best_metrics,
        "final_metrics": final_metrics,
        "history": history,
    }
    write_json(output_dir / "result.json", result)
    return result


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {"seeds": [result["seed"] for result in results]}
    for prefix in ("best", "final"):
        metrics_key = f"{prefix}_metrics"
        metric_names = (
            "accuracy",
            "prob_ece",
            "u_ece",
            "auroc",
            "brier",
            "uncertainty_mean",
        )
        for metric_name in metric_names:
            values = np.asarray(
                [result[metrics_key][metric_name] for result in results], dtype=float
            )
            summary[f"{prefix}_{metric_name}_mean"] = float(np.nanmean(values))
            summary[f"{prefix}_{metric_name}_std"] = float(np.nanstd(values))
    return summary


def main() -> None:
    args = parse_args()
    config = get_tmur_config(args.dataset)
    if args.data_root is not None:
        config = replace(config, data_root=args.data_root)
    if args.output_root is not None:
        config = replace(config, output_root=args.output_root)
    if args.seed is not None:
        config = replace(config, seeds=(args.seed,))
    if args.smoke_test:
        config = replace(
            config,
            seeds=(0,),
            epochs=2,
            early_stopping_patience=0,
            batch_size=32,
            unified_dim=16,
            expert_hidden_dim=32,
            router_hidden_dim=16,
            num_attention_heads=4,
            warmup_epochs=1,
        )

    results = [
        run_seed(config, seed, smoke_test=args.smoke_test) for seed in config.seeds
    ]
    summary = summarize(results)
    dataset_output = config.output_root / config.dataset
    write_json(
        dataset_output / "summary.json",
        {"config": config_to_dict(config), "summary": summary},
    )
    print(
        f"Finished {len(results)} run(s). "
        f"Best accuracy: {summary['best_accuracy_mean']:.4f} +/- {summary['best_accuracy_std']:.4f}"
    )
    print(f"Artifacts: {dataset_output.resolve()}")


if __name__ == "__main__":
    main()
