# ReplayLab v1 — starter experiment

ReplayLab tests whether replaying previously learned examples can help a small artificial neural network avoid forgetting earlier tasks.

## What the experiment compares

The network learns six simple black-and-white pattern classes in three stages. After each stage, we compare three approaches:

1. **No prior-task replay:** during a short extra practice phase, the network practises only examples for the current task, sampled from its stored examples.
2. **Random replay:** it practises examples sampled randomly from a small memory of examples seen so far.
3. **Prioritized replay:** it practises a mixture of examples it currently finds difficult and randomly selected examples.

Each method receives 40 consolidation updates per task, with exactly 48 examples in every update. Task-training shuffles use a separate random generator from replay sampling, so the same seed gives all methods the same task-training examples in the same order. Random replay samples from the full memory. Prioritized replay uses 24 currently high-loss memory examples and 24 randomly sampled memory examples; the random half can overlap the high-loss half.

The number of optimizer updates and training batch sizes are matched. Prioritized replay does extra work at each consolidation update to calculate losses over the full memory and sort examples by loss. This experiment therefore does not match total computation time.

Memory stores 20 training examples per class. Its total size grows as new classes are introduced: 40 examples after the first task, 80 after the second, and 120 after the third. This is a fixed per-class limit, not a fixed total memory budget.

## Important scientific distinction

This is a small engineering experiment inspired by neuroscience memory replay. It does **not** simulate human sleep, the hippocampus, or the full human brain. It is not evidence that the same method works in people.

## Windows 10 setup

The coding agent should guide the student through setup. The student should not need to write or edit Python code manually.

If setting up manually in PowerShell, these are the commands:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, the script can be run directly with `.\.venv\Scripts\python.exe`, or Command Prompt can use `.venv\Scripts\activate.bat`.

## Run

```powershell
python experiment.py --seeds 1
```

Use multiple seeds only after the one-seed test runs successfully:

```powershell
python experiment.py --seeds 5
```

Results are written to the `results` folder: individual run data (`runs.json`), method summaries (`summary.csv` and `summary.json`), paired per-seed differences (`paired_comparison.csv` and `summary.json`), and a comparison chart. Paired summaries include average differences, standard deviations, and win/tie counts for accuracy and forgetting. A positive accuracy difference means method A scored higher than method B; a negative forgetting difference means method A forgot less. Standard deviation is unavailable with one seed and is recorded as `null` in JSON.

## Research question

With the same per-class memory limit and matched optimizer updates, does combining difficult stored examples with random stored examples improve retention of previously learned pattern classes compared with random replay and no prior-task replay?

## Evaluation note

The current accuracy calculation chooses among all six output classes at every stage, including classes not introduced yet. Early scores can be lowered when the model predicts a future class, and the forgetting calculation compares those early scores with final scores made across all six classes. This can understate forgetting or make it appear negative. The current metric is retained for this version so results remain comparable to the original experiment. A scientifically clearer task-incremental evaluation would restrict predictions to the two classes of the task being measured at every checkpoint (with task identity known), then calculate retention using that same two-class choice set. That measures within-task retention and should be reported as a different evaluation protocol if added later.

## Current limitations

- The dataset is synthetic and deliberately small; results may not generalize to real-world tasks.
- The model is a small classifier, not a model of the hippocampus or human sleep.
- The prioritized-replay approach is a candidate heuristic, not a claim of biological accuracy or novelty.
- Accuracy currently includes not-yet-introduced classes in its choice set; see the evaluation note.
- Results must be repeated and carefully interpreted. Paired differences help compare methods on the same seeds, but five seeds are still a small sample. Do not assume prioritized replay will win.
