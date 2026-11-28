import matplotlib.pyplot as plt
import numpy as np

ranges = ["5–10 m", "10–20 m", "20–40 m"]

groups = {
    "Pedestrian + Cyclist": {
        "mae": [0.5673, 0.9204, 1.8802],
        "cue": ["B pinhole", "B pinhole", "B+C weighted"],
        "n": [101, 144, 52]
    },
    "Vehicles": {
        "mae": [0.5867, 0.7365, 1.2796],
        "cue": ["A p10", "A+B weighted", "A+B weighted"],
        "n": [22, 101, 168]
    }
}

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for ax, (group, data) in zip(axes, groups.items()):
    x = np.arange(len(ranges))
    bars = ax.bar(x, data["mae"], width=0.58)

    ax.set_title(group)
    ax.set_ylabel("Mean Absolute Error (m)")
    ax.set_xticks(x, ranges)
    ax.grid(axis="y", alpha=0.25)

    for i, bar in enumerate(bars):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.035,
            f'{data["mae"][i]:.2f} m\n{data["cue"][i]}\nn={data["n"][i]}',
            ha="center",
            va="bottom",
            fontsize=8
        )

fig.suptitle(
    "Best Distance-Estimation Cue by Range",
    fontsize=14,
    fontweight="bold"
)

fig.tight_layout()
fig.savefig("Figure3_range_wise_accuracy.png", dpi=300, bbox_inches="tight")
fig.savefig("Figure3_range_wise_accuracy.pdf", bbox_inches="tight")
plt.close(fig)

print("Figure 3 saved successfully.")
