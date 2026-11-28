import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

df = pd.read_csv("results_alerts_test_final.csv")

systems = [
    "baseline_all",
    "baseline_nearest",
    "proposed",
    "proposed_calibrated"
]
labels = ["All detections", "Nearest object", "Proposed", "Proposed calibrated"]
definitions = ["A8", "A6", "A10", "B"]

fig, axes = plt.subplots(2, 2, figsize=(13, 9))
fig.suptitle(
    "Held-out Test Performance Across Hazard Definitions",
    fontsize=15, fontweight="bold"
)

colors = ["#9E9E9E", "#E69F00", "#0072B2", "#009E73"]
x = np.arange(len(definitions))
width = 0.19

def get_value(system, definition, metric):
    row = df[
        (df.system == system) &
        (df.definition == definition) &
        (df.metric == metric)
    ]
    return float(row.iloc[0].value)

# Recall with existing confidence intervals
ax = axes[0, 0]
for i, (system, label, color) in enumerate(zip(systems, labels, colors)):
    values, lower, upper = [], [], []
    for definition in definitions:
        row = df[
            (df.system == system) &
            (df.definition == definition) &
            (df.metric == "recall")
        ].iloc[0]
        values.append(float(row.value) * 100)
        lower.append((float(row.value) - float(row.ci_lo)) * 100)
        upper.append((float(row.ci_hi) - float(row.value)) * 100)

    ax.bar(
        x + (i - 1.5) * width, values, width,
        label=label, color=color,
        yerr=[lower, upper], capsize=3
    )

ax.set_title("Event Recall")
ax.set_ylabel("Recall (%)")
ax.set_xticks(x, definitions)
ax.set_ylim(0, 110)
ax.grid(axis="y", alpha=0.25)

# Median lead time
ax = axes[0, 1]
for i, (system, label, color) in enumerate(zip(systems, labels, colors)):
    values = [get_value(system, d, "median_lead_s") for d in definitions]
    ax.bar(x + (i - 1.5) * width, values, width, color=color, label=label)

ax.set_title("Median Alert Lead Time")
ax.set_ylabel("Lead time (seconds)")
ax.set_xticks(x, definitions)
ax.grid(axis="y", alpha=0.25)

# False alerts per minute
ax = axes[1, 0]
for i, (system, label, color) in enumerate(zip(systems, labels, colors)):
    values = [get_value(system, d, "false_per_min") for d in definitions]
    ax.bar(x + (i - 1.5) * width, values, width, color=color, label=label)

ax.set_title("False Alerts")
ax.set_ylabel("False alerts per minute")
ax.set_xticks(x, definitions)
ax.grid(axis="y", alpha=0.25)

# Words per minute: system-level, not repeated as definition-specific data
ax = axes[1, 1]
values = [
    get_value(system, "A8", "words_per_min")
    for system in systems
]
bars = ax.bar(labels, values, color=colors, width=0.65)
ax.set_title("Speech Burden")
ax.set_ylabel("Words per minute")
ax.tick_params(axis="x", rotation=15)
ax.grid(axis="y", alpha=0.25)

for bar, value in zip(bars, values):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 3,
        f"{value:.1f}",
        ha="center", fontsize=9
    )

handles, legend_labels = axes[0, 0].get_legend_handles_labels()
fig.legend(
    handles, legend_labels,
    loc="lower center", ncol=4, frameon=False
)

fig.tight_layout(rect=[0, 0.08, 1, 0.94])
fig.savefig("Figure1_test_performance.png", dpi=300, bbox_inches="tight")
fig.savefig("Figure1_test_performance.pdf", bbox_inches="tight")
plt.close(fig)

print("Figure 1 saved:")
print("Figure1_test_performance.png")
print("Figure1_test_performance.pdf")
