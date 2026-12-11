# Current release checklist

**Disposition: experimental, trusted-local, supervised use. Unattended coding release remains no-go.**

## Release gates

| Gate | Current state | Evidence needed to close it |
|---|---|---|
| G0: Candidate mechanics | Revalidate on each candidate | Offline `pytest -m 'not live'`, `ruff check`, `ruff format --check`, `mypy`, both scripted eval matrices, and clean wheel install. |
| G1: Agreed scope | Initial task sets defined | Freeze task, model, settings, and budget selection before any live evaluation run. |
| G2: Client & recovery workflow | Offline CLI/API/panel suites passing | Confirm live CLI/panel submission, review, cancellation, restart, continuation, and reversal preserve pre-existing work. |
| G3: Useful coding envelope | Unmet (latest full 10-task follow-up: 2/10 vs 8/10 target) | >= 8/10 agreed bounded real tasks accepted without manual patch repair within explicit budgets. |
| G4: Repeatable quality | Unmet | Repeated same-model baseline comparisons under comparable budgets, held-out task coverage, and >= 2 models with raw counts. |
| G5: Distribution & release | Open | Reconcile open gates, verify wheel/onboarding on the candidate, and obtain Jorge's release decision. |

## Recorded real-model highlights

- **Ten-task project follow-up:** 2/10 accepted and completed-and-accepted.
- **Public 3-task pilot (Gemma4:12b, 6 cells):** 4/6 accepted (`divide_zero` 2/2, `extract_label_normalizer` 2/2, `paginate_items` 0/2).
- **Visible-check contrast on `paginate_items` (Gemma4:12b, 8 cells):** control 0/4 vs explicit bool check 4/4 (known-task development evidence only).

See [evals/BASELINES.md](evals/BASELINES.md) and [roadmap.md](roadmap.md).
