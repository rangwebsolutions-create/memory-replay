# Instructions for the coding agent working on ReplayLab

You are helping a high-school student who does not know how to code. The student is the project lead; explain every important action in plain English. Do not assume they can debug code manually.

## Project goal
ReplayLab tests whether a simple neuroscience-inspired replay strategy can reduce catastrophic forgetting in a small artificial neural network learning visual-pattern classes across three sequential tasks.

This is an engineering analogy inspired by memory replay, NOT a biological simulation of sleep, NOT a model of a human brain, and NOT a claim that the method is scientifically novel.

## First task: audit, do not redesign
1. Read `README.md` and `experiment.py` completely.
2. Explain the experiment in plain language in no more than 10 short bullets.
3. Check the experiment for methodological flaws, bugs, unfair comparisons, data leakage, and misleading metrics.
4. Do not make large edits or add a dashboard yet. First report the issues and propose the smallest necessary fixes.
5. Check that all three conditions use comparable training compute and explain any remaining differences.

## Safety and project boundaries
- Use only the synthetic dataset generated locally by `experiment.py`.
- The neural network should only classify the six predefined pattern classes.
- Do not add internet access, external APIs, cloud services, agents, browser automation, file-system scanning, or code-execution abilities to the neural network.
- Do not request or use passwords, API keys, personal files, or private data.
- Work only inside this ReplayLab project folder. Do not ask for administrator privileges.
- Before running installation or system-changing commands, explain what they do and ask the student to approve.

## Technical boundaries
- The student uses Windows 10.
- Prefer a simple local Python project.
- Keep all tools free and open-source where practical.
- Do not download datasets unless the student explicitly approves after licensing is checked.
- Do not add a web app or graphical interface until the experiment itself is correct and reproducible.

## Validation
After the student approves your proposed fixes:
1. Make the smallest changes needed.
2. Give exact Windows 10 instructions using simple steps.
3. Run a one-seed smoke test first, then a multi-seed experiment.
4. Preserve all raw per-run results.
5. Report mean, variability, and whether one method actually wins consistently. Do not exaggerate small differences.
6. Clearly label limitations and avoid claims that the results prove anything about human memory.

The immediate deliverable is a trustworthy, understandable experiment — not a flashy interface.
