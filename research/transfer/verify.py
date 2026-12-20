"""Read-only aggregate reproduction, standard library only. No training environment needed."""
import json
from statistics import mean, median
from pathlib import Path

DATA = json.loads(Path(__file__).with_name("numbers.json").read_text(encoding="utf-8"))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def interval(summary):
    """Recompute linear-interpolation percentiles from anonymized, rounded draw counts."""
    scale = summary["scale"]
    counts = sorted((int(x), n) for x, n in summary["bins"].items())
    check(all(n > 0 for _, n in counts), "Nonpositive count")
    draws = [x / scale for x, n in counts for _ in range(n)]
    check(len(draws) == DATA["draws"] == 10000, "Draw count")
    def quantile(p):
        position = (len(draws) - 1) * p
        i = int(position)
        return draws[i] + (position-i)*(draws[i+1]-draws[i])
    rounded = [quantile(p) for p in (.025, .975)]
    reported = summary["exact_interval"]
    check(all(abs(a - b) <= .5 / scale + 1e-6 for a, b in zip(rounded, reported)), "Interval mismatch")
    return rounded


def main():
    d = DATA
    seeds = d["seeds"]
    check(seeds == [1301, 2407, 3509, 4621, 5743] and d["n"] == 41 and d["n_groups"] == 8, "Design")
    schedule = list(range(10, 100, 10)) + list(range(100, 801, 25))
    methods = ["scratch", "transfer"]
    steps = {k: [] for k in methods}
    picks = []
    for trial in d["validation_trace"]:
        values = trial["values"]
        check([row[0] for row in values] == schedule, "Checkpoint schedule")
        step, loss = min(values, key=lambda x: x[1])
        check(step == trial["step"], "Selection")
        picks.append((trial["seed"], trial["method"]))
        steps[trial["method"]].append(step)
    check(picks == [(s, m) for s in seeds for m in methods], "Missing trial")
    for j, m in enumerate(methods):
        cpu = mean(r[j] for r in d["validation_seed_primary"])
        check(abs(cpu - d["validation_primary"][m]) < 1e-7, "Validation mean")
        print(m, "steps", steps[m], "median", median(steps[m]), "CPU val", round(cpu, 5))
    metrics = d["mean_metrics"]
    check(len(d["seed_primary"]) == len(seeds), "Seed count")
    mixed = lambda name: mean(metrics[name][v]["envelope_db"] for v in ("record", "source"))
    for name in ["prototype", *methods]:
        print(name, "primary dB", round(mixed(name), 6))
        if name in methods:
            for j, key in enumerate(("record", "source")):
                val = mean(row[name][j] for row in d["seed_primary"])
                check(abs(val - metrics[name][key]["envelope_db"]) < 1e-6, "Arm mean")
    changes = [mean(row["transfer"]) - mean(row["scratch"]) for row in d["seed_primary"]]
    print("Primary change by seed", [round(x, 4) for x in changes])
    for metric in metrics["scratch"]["record"]:
        deltas = [metrics["transfer"][k][metric] - metrics["scratch"][k][metric] for k in ("record", "source")]
        print(metric, "record/source", *[round(v, 4) for v in deltas])
    bounds = {key: interval(e) for key, e in d["intervals"].items()}
    print("Rounded mixed-weight bootstrap intervals", bounds)
    checks = [mean(changes) < 0, sum(x < 0 for x in changes) >= 4,
              all(metrics["transfer"][k]["envelope_db"] < metrics["scratch"][k]["envelope_db"]
                  for k in ("source", "record")),
              max(d["leave_one_out_range"]) < 0, bounds["envelope_db"][1] < 0]
    print("Passes all predeclared robustness criteria:", all(checks))
    check(checks == [True, True, True, True, False], "Unexpected conclusion")


if __name__ == "__main__":
    main()
