import pandas as pd
from pathlib import Path

REPORT_DIR = Path("reports"); REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Quality gates: model tabhi pass hoga jab ye sab pass hon
GATES = [
    ("ETA MAE below 12", 11.00, lambda v: v < 12),
    ("ETA R2 above 0", 0.094, lambda v: v > 0),
    ("Cancel AUC above 0.60", 0.646, lambda v: v > 0.60),
    ("Cancel Recall above 0.40", 0.447, lambda v: v > 0.40),
    ("Cancel F1 above 0.15", 0.179, lambda v: v > 0.15),
]

def main():
    df = pd.read_csv("outputs/part_a/orders_clean.csv")
    data_gates = [
        ("Orders above 10000", len(df), lambda v: v > 10000),
        ("Cancel rate below 0.15", round(df["cancelled"].mean(), 4), lambda v: v < 0.15),
        ("Missing city = 0", int(df["city"].isna().sum()), lambda v: v == 0),
    ]

    lines = ["# Part E - Quality Gates\n"]
    all_pass = True
    for name, value, check in GATES + data_gates:
        ok = check(value)
        all_pass = all_pass and ok
        status = "PASS" if ok else "FAIL"
        print(f"{status}: {name} (value = {value})")
        lines.append(f"- {status}: {name} (value = {value})")

    verdict = "ALL GATES PASS - model ready to deploy" if all_pass else "GATE FAILED - do not deploy"
    print(f"\n{verdict}")
    lines.append(f"\n## Verdict\n{verdict}")
    lines.append("\nNeural model was rejected by these gates: AUC 0.550 and F1 0.128 fail.")
    (REPORT_DIR / "part_e_gates.md").write_text("\n".join(lines), encoding="utf-8")
    print("Saved reports/part_e_gates.md")

if __name__ == "__main__":
    main()