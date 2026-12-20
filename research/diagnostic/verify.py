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
    n = d["n"]
    check(seeds == [3721, 5573, 8933] and n == 430, "Design changed")
    checkpoints = list(range(150, 2000, 150)) + [2000]
    picks = []
    for trial in d["validation_trace"]:
        rows = trial["values"]
        check([r[0] for r in rows] == checkpoints, "Checkpoint schedule")
        # step, four components, stop, joint. max keeps the first tie.
        winner = max(rows, key=lambda row: sum(row[1:6]))
        check(winner[0] == trial["step"], "Selection rule mismatch")
        picks.append((trial["seed"], trial["method"]))
        print(*picks[-1], "step", winner[0], "joint validation", winner[-1], "/ 534")
    check(picks == [(s, m) for s in seeds for m in ("classic", "aligned")], "Unpaired seeds")
    keys = d["histogram_columns"][2:]
    totals = d["spelling_histogram"]
    check(sum(row[0] for row in totals) == d["base_count"] == 206, "Base count")
    check(sum(row[0]*row[1] for row in totals) == n, "Recording count")
    print("Percentages", *d["metric_names"])
    joint = {}
    for j, key in enumerate(keys):
        counts = d["counts"][key]
        check(len(counts) == len(seeds) and all(len(r) == 7 for r in counts), "Score shape")
        for onset, nucleus, coda, tone, segment, both, stop in counts:
            check(0 <= both <= min(segment,tone) and segment <= min(onset,nucleus,coda)
                  and max(onset,nucleus,coda,tone) <= n and 0 <= stop <= d["n_stop"], "Invalid count")
        rates = [100 * mean(col) / (d["n_stop"] if k == 6 else n)
                 for k, col in enumerate(zip(*counts))]
        grouped = sum(row[0]*row[j+2] for row in totals)
        check(grouped == sum(row[5] for row in counts), "Spelling histogram disagrees with totals")
        joint[key] = rates[5]
        print(key, *[f"{p:.3f}" for p in rates])
    intervals = {}
    for name, entry in d["intervals"].items():
        a, b = name.split("_minus_")
        bounds = interval(entry)
        intervals[name] = bounds
        print(name, f"{joint[a]-joint[b]:+.3f} pp", "rounded interval", bounds)
    checks = [intervals["calibrated_minus_classic"][0] > 0,
              d["n_groups_improved"] == d["source_groups"],
              joint["kt_aligned"] - joint["kt_classic"] >= -3]
    print("Meets comparison checks:", all(checks), "meets 70% screen:", joint["calibrated"] >= 70)
    check(all(checks) and joint["calibrated"] < 70, "Unexpected conclusion")


if __name__ == "__main__":
    main()
