import argparse
import csv
import itertools
from pathlib import Path

def quantile(records, p):
    values = sorted(records)
    i = p * (len(values) - 1)
    lower = int(i)
    fraction = i - lower
    return (1 - fraction) * values[lower] + fraction * values[min(lower + 1, len(values) - 1)]

def main():
    parser = argparse.ArgumentParser(description="Paired empirical resampling of the four held-out speaker clusters.")
    parser.add_argument("metrics", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.metrics.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    fields = ["tp", "fp", "fn"]
    lookup = {(r["scope"], r["configuration"], r["test_speaker"]): tuple(int(r[k]) for k in fields) for r in rows}
    speakers = sorted({r["test_speaker"] for r in rows})
    assert len(speakers) == 4

    def f1(scope, system, sample):
        tp, fp, fn = (sum(lookup[scope, system, speaker][i] for speaker in sample) for i in range(3))
        return 2 * tp / (2 * tp + fp + fn)

    output = []
    for scope in ("all_target_phones", "consonants"):
        for system in ("C0", "C1", "C2"):
            def paired_difference(sample):
                return 100 * (f1(scope, "C3", sample) - f1(scope, system, sample))
            samples = list(itertools.product(speakers, repeat=len(speakers)))
            boot = [paired_difference(sample) for sample in samples]
            omissions = [paired_difference([s for s in speakers if s != removed]) for removed in speakers]
            output.append({
                "scope": scope, "contrast": f"C3 minus {system}", "speakers": len(speakers),
                "point_pp": paired_difference(speakers), "draws": len(boot),
                "percentile_2.5_pp": quantile(boot, .025), "percentile_97.5_pp": quantile(boot, .975),
                "leave_one_speaker_out_min_pp": min(omissions), "leave_one_speaker_out_max_pp": max(omissions),
            })
    with args.output.open("w", encoding="utf-8", newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    for row in output:
        print(row["scope"],row["contrast"],*(f'{row[x]:.3f}' for x in ('point_pp','percentile_2.5_pp','percentile_97.5_pp')))

if __name__ == "__main__":
    main()
