# Application timeline simulation

Monte Carlo simulation of sequential documentation and passport-processing timelines when an applicant plans to relocate before the process is complete.

The public example uses relative days, no personal identifiers, and no actual case dates. Its timing geometry and duration assumptions reproduce an illustrative planning baseline, not an empirical forecast or legal conclusion.

## Run

Requires Python 3.10+ and Poetry 2.x.

```bash
poetry install
poetry run python simulation.py
poetry run python -m unittest -v
```

Dependencies are declared in `pyproject.toml` and pinned in the committed `poetry.lock`. This is a non-package Poetry project, so the simulation remains a standalone script. Use `poetry install` for reproducible environments; regenerate the lockfile only when intentionally changing dependencies.

The CLI prints milestone probabilities and writes two sets of results:

- `outputs/cdf.csv` and `outputs/cdf.png`: transcription, origin (SF) passport issuance, destination (Berlin) passport issuance, and their combined probability under the fixed relocation policy.
- `outputs/scenario_cdf.csv` and `outputs/scenario_cdf.png`: separate passport CDFs for continuing in SF without a departure cutoff or applying in Berlin after the move. Both approach 100%; the CSV extends through the last simulated completion, while the default plot focuses on at least the first 99.9% of both distributions. Use `--scenario-full-tail` to display every simulated completion in the plot.

Customize the model by copying the example to an ignored local configuration:

```bash
cp config.example.json config.local.json
poetry run python simulation.py --config config.local.json --output outputs
```

For actual calendar-date labels, optionally provide `--anchor-date YYYY-MM-DD` locally. This labels both plots and adds a date column to the scenario CSV. Day zero is the earliest possible receipt by the issuing authority, not the court judgment date. Do not commit private configuration, case documents, actual dates, or generated outputs.

## Model

All stage durations are in days. The default is 250,000 independent trials (seed 42), with conditional sampling to reflect evidence that transcription is still pending. Each trial represents the relevant passport documentation being ready for the applicant group, not independent per-person passport timings.

For stage duration \(T\), the model uses a lognormal distribution parameterized by \(P50\) and \(P75\):

- \(\mu=\log(P50)\)
- \(\sigma=\log(P75/P50)/\Phi^{-1}(0.75)\)

Where an elicited P90 was available instead of P75, the example converts it under the same lognormal assumption: \(P75=P50(P90/P50)^{\Phi^{-1}(0.75)/\Phi^{-1}(0.90)}\). The configuration contains the resulting P75s.

### Transcription

1. Draw a receipt date uniformly from the receipt window.
2. Draw the original processing duration from the pre-intervention distribution.
3. If the original duration exceeds the intervention threshold, replace it with the threshold plus a newly drawn post-intervention duration. This is an assumed intervention response, not a guaranteed resolution time.
4. Reject samples in which transcription would have occurred on or before the as-of date if it remains pending.

This piecewise model gives the initial duration a long right tail, then changes its tail after escalation. The P50/P75 of the initial duration are *not* the quantiles of the final conditional transcription distribution.

### Passport pathways

Both routes depend on the **same** transcription and document-availability draws.

- Origin: documents become available, AIRE processes, appointment wait occurs subject to a minimum interval since AIRE submission, then passport delivery.
- If the passport is issued by the fixed departure day, the trial is assigned to the origin route.
- Otherwise the trial switches to the destination route. Destination AIRE starts after both document availability and local address registration. If origin AIRE was complete by departure, use the transfer-duration distribution; otherwise use initial registration. Destination issuance is assumed to occur at the appointment once prerequisites are met.

The original route-specific curves are cumulative incidences under that move policy, rather than two unconditional CDFs. They sum to the combined passport probability at each time. The origin curve is flat after departure. The model does not include an origin return trip, issuance in Italy, or multiple attempts in parallel.

The scenario-comparison curves use the same simulation draws before applying the route-selection masks. SF assumes the applicant continues that route without a departure cutoff. Berlin assumes the applicant applies there after moving and registering locally, transferring any origin AIRE already completed by departure. Berlin includes all trials, even ones that would have finished in SF before departure. Both CDFs therefore reach 100% in the finite simulation, but cannot be added together; they compare alternative scenarios rather than the outcomes of a single relocation strategy.

### Example parameters and their status

| Stage | P50 (days) | P75 (days) |
|---|---:|---:|
| Initial transcription duration | 169.71 | 203.66 |
| After intervention | 45 | 75 |
| Document availability | 7 | 14 |
| Origin AIRE | 50 | 70 |
| Origin appointment | 21 | 36.49 |
| Origin passport delivery | 7 | 12.48 |
| Destination initial AIRE | 50 | 72.01 |
| Destination AIRE transfer | 21 | 36.49 |
| Destination appointment | 21 | 33.15 |

The revised initial transcription duration treats a 4–8 month planning range as P10–P90 (120–240 days, using 30-day months). Fitting the existing lognormal gives P50 = 169.71 days and P75 = 203.66 days. This percentile interpretation is an assumption, not an observed distribution or a hard minimum/maximum. The 180-day intervention policy and post-intervention duration assumptions are unchanged.

These are provisional planning inputs, not measured process distributions. Stage durations are independently sampled conditional on route, but shared prerequisites correlate the completion times. The configuration also includes the receipt window, as-of day, move day, registration day/target, planning deadline, and intervention threshold.

### Updating as information arrives

For an anonymized baseline update, edit `config.example.json`, then run `poetry run python simulation.py` and review the updated curves. Use an ignored local config for actual case details. If an agreed baseline changes, update the documented results and the statistical regression test alongside the configuration.

- Narrow the receipt window when the official receipt is confirmed.
- While transcription is pending, advance the as-of day; rejection sampling automatically updates the conditional distribution.
- Once transcription is confirmed, enter its day in `known_transcription_day` and advance the as-of day to at least that date. The model then uses the known completion instead of sampling it.
- Revise document availability, AIRE, transfer, appointment, delivery, or post-intervention duration quantiles when better evidence becomes available.
- Revise the fixed move and registration milestones if the plan changes.

Unresolved inputs include the exact receipt date, whether documents are released electronically upon transcription, how origin AIRE and appointments are sequenced in practice, whether the completed origin AIRE can transfer after relocation, destination appointment access, and the time to completion following escalation. The model currently conditions only on transcription evidence; observed downstream milestones would require extending the evidence conditioning rather than merely advancing the as-of day.

## Example baseline

With the supplied example configuration and seed:

| Event by planning deadline | Probability |
|---|---:|
| Transcription | 97.19% |
| Origin passport | 20.50% |
| Destination passport | 43.35% |
| Either passport route | 63.85% |
| Passport still pending | 36.15% |

The earlier baseline with initial transcription P50 = 180 and P75 = 270 gave 63.42% combined and 27.36% via the origin route. Narrowing the initial distribution reduces the probability of very early transcription, so the origin route becomes less likely despite a slightly higher combined completion probability. The regression test allows a 0.4 percentage-point tolerance.

**Passport pending does not mean a person must leave a country.** Legal citizenship, right of residence, documentary proof and lawful-stay deadlines are distinct questions that are outside the model. This is a planning simulation, not immigration or legal advice.
