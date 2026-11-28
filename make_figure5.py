import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("latency_results.csv")

summary = df.groupby("threads").agg(
    mean_total_ms=("total_ms", "mean"),
    mean_fps=("fps", "mean"),
    mean_alert_logic_ms=("alert_logic_ms", "mean")
).reset_index()

fig, axes = plt.subplots(1, 2, figsize=(10, 4.8))

threads = summary["threads"].astype(str)

bars = axes[0].bar(threads, summary["mean_total_ms"])
axes[0].set_title("Mean Pipeline Latency")
axes[0].set_xlabel("CPU threads")
axes[0].set_ylabel("Latency (ms)")
axes[0].grid(axis="y", alpha=0.25)

for bar, value in zip(bars, summary["mean_total_ms"]):
    axes[0].text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.3,
        f"{value:.2f}",
        ha="center",
        fontsize=9
    )

bars = axes[1].bar(threads, summary["mean_fps"])
axes[1].set_title("Mean Processing Throughput")
axes[1].set_xlabel("CPU threads")
axes[1].set_ylabel("Frames per second")
axes[1].grid(axis="y", alpha=0.25)

for bar, value in zip(bars, summary["mean_fps"]):
    axes[1].text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.2,
        f"{value:.2f}",
        ha="center",
        fontsize=9
    )

fig.suptitle(
    "Runtime Performance Under Different CPU Thread Configurations",
    fontsize=13,
    fontweight="bold"
)

fig.tight_layout()
fig.savefig("Figure5_runtime_performance.png", dpi=300, bbox_inches="tight")
fig.savefig("Figure5_runtime_performance.pdf", bbox_inches="tight")
plt.close(fig)

print(summary.to_string(index=False))
print("\nFigure 5 saved successfully.")
