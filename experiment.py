"""ReplayLab v1: a small, reproducible continual-learning experiment.

Three conditions:
  1. no_replay: current-task examples only during consolidation
  2. random_replay: randomly sampled examples from stored past/current tasks
  3. prioritized_replay: a mix of high-loss and randomly sampled stored examples

This is a computational analogy inspired by memory replay, not a biological
simulation or a model of human sleep.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
import random
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

CLASSES = 6
TASKS = ((0, 1), (2, 3), (4, 5))
IMAGE_SIDE = 8
TRAIN_PER_CLASS = 120
TEST_PER_CLASS = 60
MEMORY_PER_CLASS = 20
BATCH_SIZE = 32
REPLAY_BATCH = 16
EPOCHS_PER_TASK = 6


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def prototypes() -> np.ndarray:
    p = np.zeros((CLASSES, IMAGE_SIDE, IMAGE_SIDE), dtype=np.float32)
    p[0, :, 3:5] = 1                         # vertical bars
    p[1, 3:5, :] = 1                         # horizontal bars
    for i in range(IMAGE_SIDE):              # diagonal cross
        p[2, i, i] = 1
        p[2, i, IMAGE_SIDE - 1 - i] = 1
    p[3, 3:5, :] = 1                         # plus sign
    p[3, :, 3:5] = 1
    p[4, 1, 1:7] = p[4, 6, 1:7] = 1        # square outline
    p[4, 1:7, 1] = p[4, 1:7, 6] = 1
    p[5, 1:7, 2] = 1                        # two separated bars
    p[5, 1:7, 5] = 1
    return p


def shift_without_wrap(image: np.ndarray, dy: int, dx: int) -> np.ndarray:
    out = np.zeros_like(image)
    src_y0, src_y1 = max(0, -dy), min(IMAGE_SIDE, IMAGE_SIDE - dy)
    src_x0, src_x1 = max(0, -dx), min(IMAGE_SIDE, IMAGE_SIDE - dx)
    dst_y0, dst_y1 = max(0, dy), min(IMAGE_SIDE, IMAGE_SIDE + dy)
    dst_x0, dst_x1 = max(0, dx), min(IMAGE_SIDE, IMAGE_SIDE + dx)
    out[dst_y0:dst_y1, dst_x0:dst_x1] = image[src_y0:src_y1, src_x0:src_x1]
    return out


def make_split(seed: int, per_class: int) -> tuple[torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(seed)
    base = prototypes()
    xs, ys = [], []
    for label in range(CLASSES):
        for _ in range(per_class):
            dy, dx = rng.integers(-1, 2, size=2)
            image = shift_without_wrap(base[label], int(dy), int(dx)).copy()
            # Small independent pixel flips create controlled variation.
            flips = rng.random(image.shape) < 0.045
            image[flips] = 1.0 - image[flips]
            xs.append(image.reshape(-1))
            ys.append(label)
    order = rng.permutation(len(ys))
    x = torch.tensor(np.asarray(xs)[order], dtype=torch.float32)
    y = torch.tensor(np.asarray(ys)[order], dtype=torch.long)
    return x, y


class SmallMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(IMAGE_SIDE * IMAGE_SIDE, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, CLASSES),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def accuracy_by_task(model: nn.Module, x_test: torch.Tensor, y_test: torch.Tensor,
                     seen_task_count: int) -> list[float]:
    model.eval()
    scores = []
    with torch.no_grad():
        logits = model(x_test)
        pred = logits.argmax(dim=1)
        for task_id in range(seen_task_count):
            labels = list(TASKS[task_id])
            mask = torch.zeros_like(y_test, dtype=torch.bool)
            for label in labels:
                mask |= y_test == label
            scores.append(float((pred[mask] == y_test[mask]).float().mean().item()))
    return scores


def evaluate_task_incremental(model: nn.Module, x_test: torch.Tensor,
                              y_test: torch.Tensor, seen_task_count: int) -> list[float]:
    """Score each seen task with its task ID known (only its two outputs compete)."""
    model.eval()
    scores = []
    with torch.no_grad():
        logits = model(x_test)
        for task_id in range(seen_task_count):
            labels = list(TASKS[task_id])
            mask = torch.zeros_like(y_test, dtype=torch.bool)
            for label in labels:
                mask |= y_test == label
            pred = logits[mask][:, labels].argmax(dim=1)
            target = y_test[mask]
            scores.append(float((pred == (target - labels[0])).float().mean().item()))
    return scores


def evaluate_class_incremental(model: nn.Module, x_test: torch.Tensor,
                               y_test: torch.Tensor, seen_task_count: int) -> list[float]:
    """Score each seen task while allowing predictions among all classes seen so far."""
    model.eval()
    scores = []
    seen_labels = list(range(seen_task_count * len(TASKS[0])))
    with torch.no_grad():
        logits = model(x_test)
        pred = logits[:, seen_labels].argmax(dim=1)
        for task_id in range(seen_task_count):
            labels = list(TASKS[task_id])
            mask = torch.zeros_like(y_test, dtype=torch.bool)
            for label in labels:
                mask |= y_test == label
            scores.append(float((pred[mask] == y_test[mask]).float().mean().item()))
    return scores


def update_class_balanced_memory(memory_x: dict[int, torch.Tensor],
                                 memory_y: dict[int, torch.Tensor],
                                 x: torch.Tensor, y: torch.Tensor,
                                 labels: tuple[int, ...], seed: int) -> None:
    gen = torch.Generator().manual_seed(seed)
    for label in labels:
        candidates = torch.where(y == label)[0]
        chosen = candidates[torch.randperm(len(candidates), generator=gen)[:MEMORY_PER_CLASS]]
        memory_x[label] = x[chosen].clone()
        memory_y[label] = y[chosen].clone()


def get_memory(memory_x: dict[int, torch.Tensor], memory_y: dict[int, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    xs, ys = [], []
    for label in sorted(memory_x):
        xs.append(memory_x[label])
        ys.append(memory_y[label])
    return torch.cat(xs), torch.cat(ys)


def choose_replay(model: nn.Module, memory_x: torch.Tensor, memory_y: torch.Tensor,
                  method: str, gen: torch.Generator,
                  task_index: int) -> tuple[torch.Tensor, torch.Tensor, Optional[float]]:
    batch = BATCH_SIZE + REPLAY_BATCH
    if method == "random_replay":
        idx = torch.randint(len(memory_y), (batch,), generator=gen)
        earlier_fraction = None
    elif method == "class_balanced_replay":
        labels = torch.unique(memory_y, sorted=True)
        per_class, remainder = divmod(batch, len(labels))
        indices = []
        for class_index, label in enumerate(labels):
            candidates = torch.where(memory_y == label)[0]
            count = per_class + (1 if class_index < remainder else 0)
            draw = torch.randint(len(candidates), (count,), generator=gen)
            indices.append(candidates[draw])
        idx = torch.cat(indices)
        idx = idx[torch.randperm(len(idx), generator=gen)]
        earlier_fraction = None
    elif method == "prioritized_replay":
        # Hybrid prioritization: half high-loss examples, half random examples.
        # Both halves sample with replacement; the random half may overlap the first.
        model.eval()
        with torch.no_grad():
            losses = nn.functional.cross_entropy(model(memory_x), memory_y, reduction="none")
        hard_n = batch // 2
        random_n = batch - hard_n
        hard_pool = torch.argsort(losses, descending=True)[:hard_n]
        hard_idx = hard_pool[torch.randint(len(hard_pool), (hard_n,), generator=gen)]
        random_idx = torch.randint(len(memory_y), (random_n,), generator=gen)
        idx = torch.cat([hard_idx, random_idx])
        earlier_fraction = float((memory_y[hard_idx] < task_index * len(TASKS[0])).float().mean().item())
    else:
        raise ValueError(f"Unknown replay method: {method}")
    return memory_x[idx], memory_y[idx], earlier_fraction


def run_condition(method: str, seed: int, x_train: torch.Tensor, y_train: torch.Tensor,
                  x_test: torch.Tensor, y_test: torch.Tensor,
                  initial_state: dict[str, torch.Tensor]) -> dict:
    set_seed(seed)
    model = SmallMLP()
    model.load_state_dict(initial_state)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    memory_x: dict[int, torch.Tensor] = {}
    memory_y: dict[int, torch.Tensor] = {}
    history: list[list[float]] = []
    evaluation_history: list[dict[str, list[float]]] = []
    high_loss_earlier_fraction_per_update: list[float] = []
    high_loss_earlier_fraction_by_task: list[float] = []
    # Keep task-order shuffling independent from consolidation sampling.
    task_gen = torch.Generator().manual_seed(seed + 1000)
    replay_gen = torch.Generator().manual_seed(seed + 2000)

    for task_index, labels in enumerate(TASKS):
        mask = torch.zeros_like(y_train, dtype=torch.bool)
        for label in labels:
            mask |= y_train == label
        current_x, current_y = x_train[mask], y_train[mask]

        # Phase 1: acquire the new task. Identical training procedure for all methods.
        for _epoch in range(EPOCHS_PER_TASK):
            order = torch.randperm(len(current_y), generator=task_gen)
            for start in range(0, len(order), BATCH_SIZE):
                idx = order[start:start + BATCH_SIZE]
                if len(idx) < BATCH_SIZE:
                    continue
                model.train()
                optimizer.zero_grad()
                loss = nn.functional.cross_entropy(model(current_x[idx]), current_y[idx])
                loss.backward()
                optimizer.step()

        # Store 20 class-balanced examples per newly introduced class.
        update_class_balanced_memory(memory_x, memory_y, current_x, current_y,
                                     labels, seed + task_index + 50)

        # Phase 2: all methods receive the same number of optimizer updates
        # and exactly 48 examples per update. Prioritized replay additionally
        # scores and sorts the full memory to find high-loss examples.
        task_high_loss_fractions = []
        for _step in range(40):
            if method == "no_replay":
                # No prior-task replay: sample only the current task's memory.
                current_memory_x = torch.cat([memory_x[label] for label in labels])
                current_memory_y = torch.cat([memory_y[label] for label in labels])
                idx = torch.randint(len(current_memory_y), (BATCH_SIZE + REPLAY_BATCH,), generator=replay_gen)
                batch_x, batch_y = current_memory_x[idx], current_memory_y[idx]
                earlier_fraction = None
            else:
                mx, my = get_memory(memory_x, memory_y)
                batch_x, batch_y, earlier_fraction = choose_replay(
                    model, mx, my, method, replay_gen, task_index)
            if earlier_fraction is not None:
                task_high_loss_fractions.append(earlier_fraction)
                high_loss_earlier_fraction_per_update.append(earlier_fraction)
            model.train()
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()

        history.append(accuracy_by_task(model, x_test, y_test, task_index + 1))
        evaluation_history.append({
            "task_incremental": evaluate_task_incremental(model, x_test, y_test, task_index + 1),
            "class_incremental": evaluate_class_incremental(model, x_test, y_test, task_index + 1),
        })
        high_loss_earlier_fraction_by_task.append(
            float(np.mean(task_high_loss_fractions)) if task_high_loss_fractions else None)

    final_scores = history[-1]
    forgetting_values = []
    for prior_task in range(len(TASKS) - 1):
        best_previous = max(history[k][prior_task] for k in range(prior_task, len(TASKS) - 1))
        forgetting_values.append(best_previous - history[-1][prior_task])
    forgetting = float(np.mean(forgetting_values)) if forgetting_values else 0.0
    incremental_forgetting = {}
    for metric in ("task_incremental", "class_incremental"):
        metric_values = []
        for prior_task in range(len(TASKS)):
            if prior_task == len(TASKS) - 1:
                # The final task has no later checkpoint at which to forget it.
                metric_values.append(0.0)
                continue
            best_previous = max(
                evaluation_history[k][metric][prior_task]
                for k in range(prior_task, len(TASKS) - 1))
            metric_values.append(best_previous - evaluation_history[-1][metric][prior_task])
        incremental_forgetting[metric] = metric_values
    final_task_incremental = evaluation_history[-1]["task_incremental"]
    final_class_incremental = evaluation_history[-1]["class_incremental"]
    return {"method": method, "seed": seed, "history": history,
            "final_task_accuracies": final_scores,
            "final_average_accuracy": float(np.mean(final_scores)),
            "average_forgetting": forgetting,
            "evaluation_history": evaluation_history,
            "final_task_incremental_task_accuracies": final_task_incremental,
            "task_incremental_average_accuracy": float(np.mean(final_task_incremental)),
            "task_incremental_forgetting_by_task": incremental_forgetting["task_incremental"],
            "task_incremental_average_forgetting": float(np.mean(incremental_forgetting["task_incremental"][:-1])),
            "final_class_incremental_task_accuracies": final_class_incremental,
            "class_incremental_average_accuracy": float(np.mean(final_class_incremental)),
            "class_incremental_forgetting_by_task": incremental_forgetting["class_incremental"],
            "class_incremental_average_forgetting": float(np.mean(incremental_forgetting["class_incremental"][:-1])),
            "high_loss_earlier_fraction_by_task": high_loss_earlier_fraction_by_task,
            "high_loss_earlier_fraction_per_update": high_loss_earlier_fraction_per_update}


T_CRITICAL_95 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
    7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179,
    13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101,
    19: 2.093, 20: 2.086, 21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064,
    25: 2.060, 26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042,
}


def paired_mean_ci95(values: list[float]) -> Optional[list[float]]:
    """Student-t 95% CI for the mean of paired seed differences."""
    if len(values) < 2:
        return None
    mean = float(np.mean(values))
    standard_error = float(np.std(values, ddof=1)) / math.sqrt(len(values))
    critical = T_CRITICAL_95.get(len(values) - 1, 1.96)
    margin = critical * standard_error
    return [mean - margin, mean + margin]

def main() -> None:
    parser = argparse.ArgumentParser(description="Run the ReplayLab continual-learning experiment.")
    parser.add_argument("--seeds", type=int, default=5, help="Number of independent runs (default: 5).")
    parser.add_argument("--output", type=str, default="results", help="Output directory.")
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("--seeds must be a positive integer")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    methods = ("no_replay", "random_replay", "class_balanced_replay", "prioritized_replay")
    all_results = []
    for seed in range(args.seeds):
        x_train, y_train = make_split(100 + seed, TRAIN_PER_CLASS)
        x_test, y_test = make_split(500 + seed, TEST_PER_CLASS)
        set_seed(seed)
        template = SmallMLP()
        initial_state = {k: v.detach().clone() for k, v in template.state_dict().items()}
        for method in methods:
            result = run_condition(method, seed, x_train, y_train, x_test, y_test, initial_state)
            all_results.append(result)
            high_fraction = result["high_loss_earlier_fraction_per_update"]
            high_detail = (f" high_loss_earlier_mean={np.mean(high_fraction):.3f}"
                           if high_fraction else "")
            print(f"seed={seed} method={method:22s} "
                  f"task_inc_acc={result['task_incremental_average_accuracy']:.3f} "
                  f"class_inc_acc={result['class_incremental_average_accuracy']:.3f}"
                  f"{high_detail}")

    with (out / "runs.json").open("w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        run_fields = ["method", "seed", "final_average_accuracy", "average_forgetting",
                      "task_incremental_average_accuracy", "task_incremental_average_forgetting",
                      "class_incremental_average_accuracy", "class_incremental_average_forgetting",
                      "mean_high_loss_earlier_fraction"]
        writer = csv.DictWriter(f, fieldnames=run_fields)
        writer.writeheader()
        for r in all_results:
            row = {k: r[k] for k in writer.fieldnames if k != "mean_high_loss_earlier_fraction"}
            fractions = r["high_loss_earlier_fraction_per_update"]
            row["mean_high_loss_earlier_fraction"] = float(np.mean(fractions)) if fractions else None
            writer.writerow(row)

    summary = {}
    for method in methods:
        rows = [r for r in all_results if r["method"] == method]
        summary[method] = {
            "mean_final_accuracy": float(np.mean([r["final_average_accuracy"] for r in rows])),
            "std_final_accuracy": float(np.std([r["final_average_accuracy"] for r in rows], ddof=1)) if len(rows) > 1 else None,
            "mean_forgetting": float(np.mean([r["average_forgetting"] for r in rows])),
            "std_forgetting": float(np.std([r["average_forgetting"] for r in rows], ddof=1)) if len(rows) > 1 else None,
            "mean_task_incremental_accuracy": float(np.mean([r["task_incremental_average_accuracy"] for r in rows])),
            "std_task_incremental_accuracy": float(np.std([r["task_incremental_average_accuracy"] for r in rows], ddof=1)) if len(rows) > 1 else None,
            "mean_task_incremental_forgetting": float(np.mean([r["task_incremental_average_forgetting"] for r in rows])),
            "std_task_incremental_forgetting": float(np.std([r["task_incremental_average_forgetting"] for r in rows], ddof=1)) if len(rows) > 1 else None,
            "mean_class_incremental_accuracy": float(np.mean([r["class_incremental_average_accuracy"] for r in rows])),
            "std_class_incremental_accuracy": float(np.std([r["class_incremental_average_accuracy"] for r in rows], ddof=1)) if len(rows) > 1 else None,
            "mean_class_incremental_forgetting": float(np.mean([r["class_incremental_average_forgetting"] for r in rows])),
            "std_class_incremental_forgetting": float(np.std([r["class_incremental_average_forgetting"] for r in rows], ddof=1)) if len(rows) > 1 else None,
            "mean_high_loss_earlier_fraction": (
                float(np.mean([value for r in rows for value in r["high_loss_earlier_fraction_per_update"]]))
                if any(r["high_loss_earlier_fraction_per_update"] for r in rows) else None),
        }

    # Paired comparisons use the same seed's data and starting weights.
    paired = {}
    paired_rows = []
    for i, method_a in enumerate(methods):
        for method_b in methods[i + 1:]:
            rows_a = {r["seed"]: r for r in all_results if r["method"] == method_a}
            rows_b = {r["seed"]: r for r in all_results if r["method"] == method_b}
            per_seed = {"final_average_accuracy": [], "average_forgetting": [],
                        "task_incremental_average_accuracy": [],
                        "task_incremental_average_forgetting": [],
                        "class_incremental_average_accuracy": [],
                        "class_incremental_average_forgetting": []}
            for seed in sorted(rows_a):
                a, b = rows_a[seed], rows_b[seed]
                row = {"method_a": method_a, "method_b": method_b, "seed": seed}
                for metric in per_seed:
                    diff = a[metric] - b[metric]
                    per_seed[metric].append(diff)
                    row[f"{metric}_difference_a_minus_b"] = diff
                paired_rows.append(row)
            metrics = {}
            higher_is_better = {"final_average_accuracy": True, "average_forgetting": False,
                                "task_incremental_average_accuracy": True,
                                "task_incremental_average_forgetting": False,
                                "class_incremental_average_accuracy": True,
                                "class_incremental_average_forgetting": False}
            for metric, differences in per_seed.items():
                wins_a = sum(d > 0 if higher_is_better[metric] else d < 0 for d in differences)
                wins_b = sum(d < 0 if higher_is_better[metric] else d > 0 for d in differences)
                metrics[metric] = {
                    "per_seed_difference_a_minus_b": differences,
                    "mean_difference_a_minus_b": float(np.mean(differences)),
                    "std_difference": float(np.std(differences, ddof=1)) if len(differences) > 1 else None,
                    "ci95_mean_difference": paired_mean_ci95(differences),
                    "wins_a": wins_a,
                    "wins_b": wins_b,
                    "ties": sum(d == 0 for d in differences),
                }
            paired[f"{method_a}_minus_{method_b}"] = {"metrics": metrics}
    summary["paired_comparisons"] = paired

    with (out / "paired_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["method_a", "method_b", "seed"] + [
            f"{metric}_difference_a_minus_b" for metric in per_seed]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(paired_rows)

    with (out / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nPlain-text summary across {args.seeds} seeds")
    def show_sd(value: Optional[float]) -> str:
        return f"{value:.3f}" if value is not None else "unavailable"

    for method in methods:
        row = summary[method]
        print(f"{method}: task-incremental accuracy {row['mean_task_incremental_accuracy']:.3f} "
              f"(SD {show_sd(row['std_task_incremental_accuracy'])}); "
              f"forgetting {row['mean_task_incremental_forgetting']:.3f} "
              f"(SD {show_sd(row['std_task_incremental_forgetting'])}); "
              f"class-incremental accuracy {row['mean_class_incremental_accuracy']:.3f} "
              f"(SD {show_sd(row['std_class_incremental_accuracy'])}); "
              f"forgetting {row['mean_class_incremental_forgetting']:.3f} "
              f"(SD {show_sd(row['std_class_incremental_forgetting'])})")
        if row["mean_high_loss_earlier_fraction"] is not None:
            print(f"  high-loss draws from earlier tasks: {row['mean_high_loss_earlier_fraction']:.3f}")

    print("Paired mean differences (A minus B), 95% t intervals; wins are A/B/ties")
    for pair_name, pair_data in paired.items():
        for metric, stats in pair_data["metrics"].items():
            interval = stats["ci95_mean_difference"]
            interval_text = (f"[{interval[0]:.3f}, {interval[1]:.3f}]" if interval else "unavailable")
            print(f"  {pair_name} | {metric}: {stats['mean_difference_a_minus_b']:.3f} "
                  f"CI {interval_text}; wins {stats['wins_a']}/{stats['wins_b']}/{stats['ties']}")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    names = ["No prior replay", "Random replay", "Class-balanced", "Prioritized"]
    keys = list(methods)
    acc = [summary[k]["mean_final_accuracy"] * 100 for k in keys]
    forget = [summary[k]["mean_forgetting"] * 100 for k in keys]
    axes[0].bar(names, acc)
    axes[0].set_title("Final accuracy (all six outputs)")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_ylim(0, 100)
    axes[1].bar(names, forget)
    axes[1].set_title("Forgetting (all six outputs)")
    axes[1].set_ylabel("Forgetting (percentage points)")
    for axis in axes:
        axis.tick_params(axis="x", labelsize=10)
        plt.setp(axis.get_xticklabels(), rotation=25, ha="right")
    fig.suptitle(f"memory replay — mean across {args.seeds} seeds")
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.savefig(out / "comparison.png", dpi=160)
    print(f"\nSaved results to: {out.resolve()}")


if __name__ == "__main__":
    main()
