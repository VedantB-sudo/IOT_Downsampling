from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

pamap_file = Path("benchmark_results/pamap2/pid_comparison.csv")
intel_file = Path("benchmark_results/intel/pid_comparison.csv")

if not pamap_file.exists():
    raise SystemExit(f"Missing {pamap_file}. Run benchmark_pid.py first.")
if not intel_file.exists():
    raise SystemExit(f"Missing {intel_file}. Run benchmark_intel_pid.py first.")

datasets = [
    ("PAMAP2", pamap_file),
    ("Intel Berkeley", intel_file),
]

preferred_order = ["uniform", "std_dev", "hp_pe", "hp_energy", "hybrid", "spaced_hybrid"]

fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), sharey=False)

for ax, (label, path) in zip(axes, datasets):
    df = pd.read_csv(path)
    pivoted = df.pivot_table(
        index="Algorithm",
        columns="Mode",
        values="PRDN %",
        aggfunc="mean",
    )

    ordered_idx = [a for a in preferred_order if a in pivoted.index] + [
        a for a in pivoted.index if a not in preferred_order
    ]
    pivoted = pivoted.loc[ordered_idx]

    pivoted.plot(kind="bar", ax=ax, width=0.75)
    ax.set_title(f"{label}: PID vs Fixed Retention")
    ax.set_ylabel("PRDN (%) - Lower is better")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=25)
    for tick in ax.get_xticklabels():
        tick.set_ha("right")
    ax.legend(title="Mode")
    ax.grid(axis="y", linestyle="--", alpha=0.4)

fig.suptitle("PID vs Fixed Retention Across PAMAP2 and Intel Berkeley", fontsize=13, fontweight="bold")
plt.tight_layout()

out_path = Path("benchmark_results/pid_comparison_both_datasets.png")
plt.savefig(out_path, dpi=200)
plt.show()

print(f"Combined comparison graph saved successfully to {out_path}")