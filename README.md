# ReplayLab v1 — starter experiment

ReplayLab tests whether replaying previously learned examples can help a small artificial neural network avoid forgetting earlier tasks.

## What the experiment compares

The network learns six simple black-and-white pattern classes in three stages. After each stage, we compare four approaches:

1. **No prior-task replay:** during a short extra practice phase, the network practises only examples for the current task, sampled from its stored examples.
2. **Random replay:** it practises examples sampled randomly from a small memory of examples seen so far.
3. **Class-balanced replay:** it samples equally from each class currently in memory.
4. **Prioritized replay:** it practises a mixture of examples it currently finds difficult and randomly selected examples.

Each method receives 40 consolidation updates per task, with exactly 48 examples in every update. All consolidation sampling is with replacement. Task-training shuffles use a separate random generator from replay sampling, so the same seed gives all methods the same task-training examples in the same order. Random replay samples from the full memory. Class-balanced replay gives each stored class the same number of draws. Prioritized replay draws 24 examples from its 24 highest-loss stored examples and 24 random memory examples; either half can contain duplicate examples. For each update, the results record what fraction of those 24 high-loss draws came from earlier tasks.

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

Run 30 seeds for a more stable comparison:

```powershell
python experiment.py --seeds 30
```

Results are written to the `results` folder: individual run data (`runs.json`), method summaries (`summary.csv` and `summary.json`), paired per-seed differences (`paired_comparison.csv` and `summary.json`), and a comparison chart. The summaries include the existing all-six-output score, task-incremental and class-incremental accuracy and forgetting, plus paired differences and their 95% confidence intervals. Per-task forgetting is recorded for all three tasks; the final task is zero because there is no later checkpoint where it could be forgotten. Task-incremental evaluation knows which task an example belongs to and compares only that task's two outputs. Class-incremental evaluation allows all classes introduced so far to compete. Paired confidence intervals use a Student-t interval across per-seed differences; the standard deviation and interval are unavailable with one seed.

## Research question

With the same per-class memory limit and matched optimizer updates, does combining difficult stored examples with random stored examples improve retention of previously learned pattern classes compared with random replay and no prior-task replay?

## Evaluation note

The original all-six-output score still chooses among all six outputs at every stage, including classes not introduced yet. Early scores can be lowered when the model predicts a future class. The new task-incremental metric uses the task's two outputs at every checkpoint, which measures within-task retention when the task ID is known. The class-incremental metric restricts choices to classes introduced so far at each stage. Its forgetting values include the effect of new classes entering the choice set, which is part of class-incremental performance. Compare the two forgetting measures as answers to different evaluation questions.

## Current limitations

- The dataset is synthetic and deliberately small; results may not generalize to real-world tasks.
- The model is a small classifier, not a model of the hippocampus or human sleep.
- The prioritized-replay approach is a candidate heuristic, not a claim of biological accuracy or novelty.
- The original all-six-output metric includes not-yet-introduced classes; use the two new protocols to interpret retention from different perspectives.
- Results must be repeated and carefully interpreted. Paired differences compare methods on the same seeds. Do not assume prioritized replay will win.
