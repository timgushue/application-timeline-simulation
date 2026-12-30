"""Monte Carlo model of time to documentation and passport issuance.

All dates are represented as day offsets; the model is not a legal-status model.
"""
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np

Z75 = 0.6744897501960817
STAGES = (
    "transcription_pre_intervention",
    "transcription_after_intervention",
    "document_availability",
    "aire_origin",
    "appointment_origin",
    "passport_delivery_origin",
    "aire_destination_initial",
    "aire_destination_transfer",
    "appointment_destination",
)


@dataclass(frozen=True)
class Lognormal:
    """Lognormal duration parameterized by median and 75th percentile."""

    p50: float
    p75: float

    def __post_init__(self):
        if not (np.isfinite(self.p50) and np.isfinite(self.p75)
                and 0 < self.p50 <= self.p75):
            raise ValueError("Expected finite 0 < p50 <= p75")

    def sample(self, rng: np.random.Generator, size: int) -> np.ndarray:
        sigma = np.log(self.p75 / self.p50) / Z75
        return rng.lognormal(np.log(self.p50), sigma, size=size)


@dataclass
class Simulation:
    transcription: np.ndarray
    documents: np.ndarray
    aire_origin: np.ndarray
    origin_uncapped: np.ndarray
    destination_uncapped: np.ndarray
    origin_passport: np.ndarray
    destination_passport: np.ndarray

    @property
    def either_passport(self) -> np.ndarray:
        return np.minimum(self.origin_passport, self.destination_passport)

    def probabilities(self, day: float) -> dict[str, float]:
        origin = float(np.mean(self.origin_passport <= day))
        destination = float(np.mean(self.destination_passport <= day))
        return {
            "transcription": float(np.mean(self.transcription <= day)),
            "origin_passport": origin,
            "destination_passport": destination,
            "either_passport": origin + destination,
            "passport_pending": 1 - origin - destination,
        }

    def curves(self, days: np.ndarray) -> dict[str, np.ndarray]:
        # Search sorted event times rather than constructing draws x dates.
        result = {}
        for key in ("transcription", "origin_passport", "destination_passport"):
            events = np.sort(getattr(self, key))
            result[key] = np.searchsorted(events, days, side="right") / len(events)
        result["either_passport"] = (
            result["origin_passport"] + result["destination_passport"]
        )
        result["passport_pending"] = 1 - result["either_passport"]
        return result

    def scenario_curves(self, days: np.ndarray) -> dict[str, np.ndarray]:
        """Unconditional CDFs for the two alternative passport routes."""
        return {
            label: np.searchsorted(np.sort(events), days, side="right") / len(events)
            for label, events in (("origin_scenario", self.origin_uncapped),
                                  ("destination_scenario", self.destination_uncapped))
        }


def load_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def simulate(config: dict) -> Simulation:
    """Simulate mutually exclusive origin and destination passport pathways."""
    rng = np.random.default_rng(config["seed"])
    n = config["draws"]
    if not isinstance(n, int) or n <= 0:
        raise ValueError("draws must be a positive integer")
    t = config["timeline"]
    p = config["policy"]
    durations = {stage: Lognormal(**config["durations"][stage]) for stage in STAGES}

    receipt_min, receipt_max = t["receipt_day_min"], t["receipt_day_max"]
    observed_day = t.get("known_transcription_day")
    as_of, move, registration = t["as_of_day"], t["move_day"], t["registration_day"]
    target, deadline = t["registration_target_day"], t["planning_deadline_day"]
    intervention = p["intervention_after_days"]
    minimum_wait = p["origin_min_days_since_aire_submission"]

    if not receipt_min <= receipt_max <= as_of:
        raise ValueError("Receipt window must be ordered and end by the as-of day")
    if not move <= registration <= target <= deadline:
        raise ValueError("Expected move <= registration <= target <= deadline")
    if intervention <= 0 or minimum_wait < 0:
        raise ValueError("Invalid policy durations")
    if observed_day is not None and not receipt_min <= observed_day <= as_of:
        raise ValueError("Known transcription must be between receipt and as-of day")

    def sample(stage: str, size: int = n) -> np.ndarray:
        return durations[stage].sample(rng, size)

    if observed_day is not None:
        transcription = np.full(n, observed_day, dtype=float)
    else:
        # Conditional on transcription still pending at the as-of day.
        # Rejection samples the joint distribution of receipt and processing time.
        transcription = np.empty(n)
        remaining = np.arange(n)
        for _ in range(1000):
            if remaining.size == 0:
                break
            size = remaining.size
            receipt = rng.uniform(receipt_min, receipt_max, size)
            initial = sample("transcription_pre_intervention", size)
            late = initial > intervention
            initial[late] = intervention + sample(
                "transcription_after_intervention", int(late.sum())
            )
            completion = receipt + initial
            accepted = completion > as_of
            transcription[remaining[accepted]] = completion[accepted]
            remaining = remaining[~accepted]
        if remaining.size:
            raise RuntimeError("Too few draws survive the as-of condition; revise assumptions")

    documents = transcription + sample("document_availability")
    aire_origin = documents + sample("aire_origin")
    origin_appointment = np.maximum(
        aire_origin + sample("appointment_origin"), documents + minimum_wait
    )
    origin_uncapped = origin_appointment + sample("passport_delivery_origin")

    # When origin AIRE is ready by departure, transfer it instead of starting over.
    transferable = aire_origin <= move
    destination_aire = np.maximum(documents, registration) + np.where(
        transferable,
        sample("aire_destination_transfer"),
        sample("aire_destination_initial"),
    )
    # Baseline destination issuance occurs at the appointment once all prerequisites
    # are met. It does not add a separate delivery delay.
    destination_uncapped = destination_aire + sample("appointment_destination")

    # Competing paths: origin issuance must occur by departure. Otherwise use
    # destination processing after moving, never double-counting both pathways.
    origin_success = origin_uncapped <= move
    return Simulation(
        transcription=transcription,
        documents=documents,
        aire_origin=aire_origin,
        origin_uncapped=origin_uncapped,
        destination_uncapped=destination_uncapped,
        origin_passport=np.where(origin_success, origin_uncapped, np.inf),
        destination_passport=np.where(origin_success, np.inf, destination_uncapped),
    )


def plot_curves(days, curves, config, path, anchor: date | None = None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    t, labels = config["timeline"], config["labels"]
    x = [anchor + timedelta(days=int(d)) for d in days] if anchor else days

    def point(day):
        return anchor + timedelta(days=day) if anchor else day

    fig, ax = plt.subplots(figsize=(11, 6), constrained_layout=True)
    ax.plot(x, curves["transcription"], label="Transcription complete", color="#2563eb", lw=2.5)
    ax.plot(x, curves["origin_passport"], label=f'{labels["origin"]} passport issued',
            color="#d97706", lw=2.5)
    ax.plot(x, curves["destination_passport"], label=f'{labels["destination"]} passport issued',
            color="#0d9488", lw=2.5)
    ax.plot(x, curves["either_passport"], label="Either passport route",
            color="#374151", lw=2, linestyle="--")
    for key, label in (("move_day", "Move"), ("registration_target_day", "Registration target"),
                       ("planning_deadline_day", "Planning deadline")):
        xpos = point(t[key])
        if days[0] <= t[key] <= days[-1]:
            ax.axvline(xpos, color="#9ca3af", lw=1, linestyle=":")
            ax.text(xpos, 0.98, label, rotation=90, va="top", ha="right", fontsize=9)
    ax.set(xlabel="Date" if anchor else "Days since first possible receipt",
           ylabel="Cumulative probability", ylim=(0, 1),
           title="Application timeline: cumulative completion probabilities")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="y", alpha=0.2)
    ax.legend(loc="upper left")
    if anchor:
        fig.autofmt_xdate()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_scenario_curves(days, curves, config, path, anchor: date | None = None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.dates import AutoDateLocator, ConciseDateFormatter
    from matplotlib.ticker import PercentFormatter

    t, labels = config["timeline"], config["labels"]
    x = [anchor + timedelta(days=int(d)) for d in days] if anchor else days
    fig, ax = plt.subplots(figsize=(11, 6), constrained_layout=True)
    ax.plot(x, curves["origin_scenario"], label=f'{labels["origin"]} (no departure cutoff)',
            color="#d97706", lw=2.5)
    ax.plot(x, curves["destination_scenario"], label=f'{labels["destination"]} (after move)',
            color="#0d9488", lw=2.5)
    for key, label in (("move_day", "Move"), ("planning_deadline_day", "Planning deadline")):
        day = t[key]
        if days[0] <= day <= days[-1]:
            xpos = anchor + timedelta(days=day) if anchor else day
            ax.axvline(xpos, color="#9ca3af", lw=1, linestyle=":")
            ax.text(xpos, 0.97, label, rotation=90, va="top", ha="right", fontsize=9)
    ax.set(xlabel="Date" if anchor else "Days since first possible receipt",
           ylabel="Probability of passport issuance", ylim=(0, 1),
           title="Passport completion by application route")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="y", alpha=0.2)
    ax.legend(loc="lower right")
    if anchor:
        locator = AutoDateLocator()
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(ConciseDateFormatter(locator))
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.example.json", type=Path)
    parser.add_argument("--output", default="outputs", type=Path)
    parser.add_argument("--anchor-date", type=date.fromisoformat,
                        help="Optional local date corresponding to day zero (YYYY-MM-DD)")
    parser.add_argument("--scenario-full-tail", action="store_true",
                        help="Plot the scenario CDFs through the last simulated completion")
    args = parser.parse_args()
    config = load_config(args.config)
    simulation = simulate(config)
    t = config["timeline"]
    args.output.mkdir(parents=True, exist_ok=True)
    days = np.arange(min(t["receipt_day_min"], t["as_of_day"]),
                     max(t["planning_deadline_day"] + 90, t["as_of_day"] + 90) + 1)
    curves = simulation.curves(days)
    with open(args.output / "cdf.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        keys = list(curves)
        writer.writerow(["day", *keys])
        writer.writerows([int(d), *(float(curves[k][i]) for k in keys)]
                         for i, d in enumerate(days))
    plot_curves(days, curves, config, args.output / "cdf.png", args.anchor_date)

    # Keep the full empirical CDF in the CSV, but focus the default plot on the
    # main distribution rather than compressing it for a few extreme tail draws.
    scenario_events = (simulation.origin_uncapped, simulation.destination_uncapped)
    last_day = int(np.ceil(max(np.max(events) for events in scenario_events)))
    scenario_days = np.arange(days[0], max(last_day, days[-1]) + 1)
    scenario_curves = simulation.scenario_curves(scenario_days)
    with open(args.output / "scenario_cdf.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        keys = list(scenario_curves)
        writer.writerow(["day", *(["date"] if args.anchor_date else []), *keys])
        for i, day in enumerate(scenario_days):
            date_column = [(args.anchor_date + timedelta(days=int(day))).isoformat()] if args.anchor_date else []
            writer.writerow([int(day), *date_column, *(float(scenario_curves[k][i]) for k in keys)])
    plot_end = scenario_days[-1] if args.scenario_full_tail else max(
        days[-1], int(np.ceil(max(np.quantile(events, 0.999) for events in scenario_events)))
    )
    visible = scenario_days <= plot_end
    plot_scenario_curves(scenario_days[visible],
                         {key: values[visible] for key, values in scenario_curves.items()},
                         config, args.output / "scenario_cdf.png", args.anchor_date)

    for label, day in (("Move", t["move_day"]), ("Registration target", t["registration_target_day"]),
                       ("Planning deadline", t["planning_deadline_day"])):
        print(f"{label} (day {day})")
        for name, value in simulation.probabilities(day).items():
            print(f"  {name:22s} {value:7.2%}")
    print(f"Results written to {args.output}")


if __name__ == "__main__":
    main()
