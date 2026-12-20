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
import random
from pathlib import Path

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
                  method: str, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    batch = BATCH_SIZE + REPLAY_BATCH
    if method == "random_replay":
        if len(memory_y) >= batch:
            idx = torch.randperm(len(memory_y), generator=gen)[:batch]
        else:
            idx = torch.randint(len(memory_y), (batch,), generator=gen)
    else:
        # Hybrid prioritization: half high-loss examples, half random examples.
        # Random selection may overlap the high-loss half to keep the batch full.
        model.eval()
        with torch.no_grad():
            losses = nn.functional.cross_entropy(model(memory_x), memory_y, reduction="none")
        hard_n = batch // 2
        random_n = batch - hard_n
        hard_idx = torch.argsort(losses, descending=True)[:hard_n]
        random_idx = torch.randint(len(memory_y), (random_n,), generator=gen)
        idx = torch.cat([hard_idx, random_idx])
    return memory_x[idx], memory_y[idx]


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
        for _step in range(40):
            if method == "no_replay":
                # No prior-task replay: sample only the current task's memory.
                current_memory_x = torch.cat([memory_x[label] for label in labels])
                current_memory_y = torch.cat([memory_y[label] for label in labels])
                idx = torch.randint(len(current_memory_y), (BATCH_SIZE + REPLAY_BATCH,), generator=replay_gen)
                batch_x, batch_y = current_memory_x[idx], current_memory_y[idx]
            else:
                mx, my = get_memory(memory_x, memory_y)
                batch_x, batch_y = choose_replay(model, mx, my, method, replay_gen)
            model.train()
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()

        history.append(accuracy_by_task(model, x_test, y_test, task_index + 1))

    final_scores = history[-1]
    forgetting_values = []
    for prior_task in range(len(TASKS) - 1):
        best_previous = max(history[k][prior_task] for k in range(prior_task, len(TASKS) - 1))
        forgetting_values.append(best_previous - history[-1][prior_task])
    forgetting = float(np.mean(forgetting_values)) if forgetting_values else 0.0
    return {"method": method, "seed": seed, "history": history,
            "final_task_accuracies": final_scores,
            "final_average_accuracy": float(np.mean(final_scores)),
            "average_forgetting": forgetting}

def main() -> None:
    parser = argparse.ArgumentParser(description="Run the ReplayLab continual-learning experiment.")
    parser.add_argument("--seeds", type=int, default=5, help="Number of independent runs (default: 5).")
    parser.add_argument("--output", type=str, default="results", help="Output directory.")
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("--seeds must be a positive integer")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    methods = ("no_replay", "random_replay", "prioritized_replay")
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
            print(f"seed={seed} method={method:16s} final_accuracy={result['final_average_accuracy']:.3f} "
                  f"forgetting={result['average_forgetting']:.3f}")

    with (out / "runs.json").open("w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["method", "seed", "final_average_accuracy", "average_forgetting"])
        writer.writeheader()
        for r in all_results:
            writer.writerow({k: r[k] for k in writer.fieldnames})

    summary = {}
    for method in methods:
        rows = [r for r in all_results if r["method"] == method]
        summary[method] = {
            "mean_final_accuracy": float(np.mean([r["final_average_accuracy"] for r in rows])),
            "std_final_accuracy": float(np.std([r["final_average_accuracy"] for r in rows], ddof=1)) if len(rows) > 1 else None,
            "mean_forgetting": float(np.mean([r["average_forgetting"] for r in rows])),
            "std_forgetting": float(np.std([r["average_forgetting"] for r in rows], ddof=1)) if len(rows) > 1 else None,
        }

    # Paired comparisons use the same seed's data and starting weights.
    paired = {}
    paired_rows = []
    for i, method_a in enumerate(methods):
        for method_b in methods[i + 1:]:
            rows_a = {r["seed"]: r for r in all_results if r["method"] == method_a}
            rows_b = {r["seed"]: r for r in all_results if r["method"] == method_b}
            differences = []
            for seed in sorted(rows_a):
                a, b = rows_a[seed], rows_b[seed]
                acc_diff = a["final_average_accuracy"] - b["final_average_accuracy"]
                forget_diff = a["average_forgetting"] - b["average_forgetting"]
                difference = {"seed": seed, "accuracy_difference_a_minus_b": acc_diff,
                              "forgetting_difference_a_minus_b": forget_diff}
                differences.append(difference)
                paired_rows.append({"method_a": method_a, "method_b": method_b, **difference})
            accuracy_diffs = [d["accuracy_difference_a_minus_b"] for d in differences]
            forgetting_diffs = [d["forgetting_difference_a_minus_b"] for d in differences]
            paired[f"{method_a}_minus_{method_b}"] = {
                "per_seed": differences,
                "mean_accuracy_difference_a_minus_b": float(np.mean(accuracy_diffs)),
                "std_accuracy_difference_a_minus_b": float(np.std(accuracy_diffs, ddof=1)) if len(accuracy_diffs) > 1 else None,
                "accuracy_wins_a": sum(d > 0 for d in accuracy_diffs),
                "accuracy_wins_b": sum(d < 0 for d in accuracy_diffs),
                "accuracy_ties": sum(d == 0 for d in accuracy_diffs),
                "mean_forgetting_difference_a_minus_b": float(np.mean(forgetting_diffs)),
                "std_forgetting_difference_a_minus_b": float(np.std(forgetting_diffs, ddof=1)) if len(forgetting_diffs) > 1 else None,
                "lower_forgetting_wins_a": sum(d < 0 for d in forgetting_diffs),
                "lower_forgetting_wins_b": sum(d > 0 for d in forgetting_diffs),
                "forgetting_ties": sum(d == 0 for d in forgetting_diffs),
            }
    summary["paired_comparisons"] = paired

    with (out / "paired_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["method_a", "method_b", "seed", "accuracy_difference_a_minus_b",
                  "forgetting_difference_a_minus_b"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(paired_rows)

    with (out / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    names = ["No prior-task replay", "Random replay", "Prioritized replay"]
    keys = list(methods)
    acc = [summary[k]["mean_final_accuracy"] * 100 for k in keys]
    forget = [summary[k]["mean_forgetting"] * 100 for k in keys]
    axes[0].bar(names, acc)
    axes[0].set_title("Final average accuracy")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_ylim(0, 100)
    axes[1].bar(names, forget)
    axes[1].set_title("Average forgetting")
    axes[1].set_ylabel("Forgetting (percentage points)")
    axes[1].tick_params(axis="x", rotation=15)
    fig.suptitle(f"ReplayLab — mean across {args.seeds} seeds")
    fig.tight_layout()
    fig.savefig(out / "comparison.png", dpi=160)
    print(f"\nSaved results to: {out.resolve()}")


if __name__ == "__main__":
    main()
