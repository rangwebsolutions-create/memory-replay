# ReplayLab v1 — starter experiment

ReplayLab tests whether replaying previously learned examples can help a small artificial neural network avoid forgetting earlier tasks.

## What the experiment compares

The network learns six simple black-and-white pattern classes in three stages. After each stage, we compare three approaches:

1. **No replay:** during a short extra practice phase, the network practises only the current task.
2. **Random replay:** it practises examples sampled randomly from a small memory of examples seen so far.
3. **Prioritized replay:** it practises a mixture of examples it currently finds difficult and randomly selected examples.

All approaches receive the same number of extra training updates and the same batch size. The project must still be independently audited for methodological weaknesses before results are treated as final.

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

Results are written to the `results` folder: individual run data, summary tables, and a comparison chart.

## Research question

Under a fixed memory budget and matched extra training updates, does combining difficult stored examples with random stored examples improve retention of previously learned pattern classes compared with random replay and no replay?

## Current limitations

- The dataset is synthetic and deliberately small; results may not generalize to real-world tasks.
- The model is a small classifier, not a model of the hippocampus or human sleep.
- The prioritized-replay approach is a candidate heuristic, not a claim of biological accuracy or novelty.
- Results must be repeated and carefully interpreted. Do not assume prioritized replay will win.
