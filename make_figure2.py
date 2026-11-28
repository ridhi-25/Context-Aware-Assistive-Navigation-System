import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("detector_results.csv")
df = df[df["range"] == "ALL"].copy()

groups = ["Pedestrian+Cyclist", "Vehicles"]

fig, axes = plt.subplots(1, 2, figsize=(14, 7), sharex=True)

for ax, group in zip(axes, groups):
    data = df[df["group"] == group].sort_values("MAE_m", ascending=True)

    ax.barh(data["cue"], data["MAE_m"])
    ax.set_title(group)
    ax.set_xlabel("Mean Absolute Error (m)")
    ax.set_ylabel("Distance-estimation cue")
    ax.grid(axis="x", alpha=0.25)

    for i, value in enumerate(data["MAE_m"]):
        ax.text(value + 0.05, i, f"{value:.2f}", va="center", fontsize=8)

fig.suptitle(
    "Overall Distance-Estimation Error Across Cues",
    fontsize=15,
    fontweight="bold"
)

fig.tight_layout()
fig.savefig("Figure2_distance_accuracy.png", dpi=300, bbox_inches="tight")
fig.savefig("Figure2_distance_accuracy.pdf", bbox_inches="tight")
plt.close(fig)

print("Figure 2 saved successfully.")
