import matplotlib.pyplot as plt
import numpy as np

sequences = ["0011", "0015", "0017", "0019"]
timely = [1, 0, 6, 10]
missed = [0, 1, 0, 2]

x = np.arange(len(sequences))

fig, ax = plt.subplots(figsize=(8, 5))

ax.bar(x, timely, label="Timely detected", color="#009E73")
ax.bar(x, missed, bottom=timely, label="Missed", color="#D55E00")

for i in range(len(sequences)):
    total = timely[i] + missed[i]
    ax.text(x[i], total + 0.12, str(total), ha="center", fontsize=9)

ax.set_title("Sequence-wise A8 Hazard Event Performance")
ax.set_xlabel("KITTI sequence")
ax.set_ylabel("Number of ground-truth events")
ax.set_xticks(x, sequences)
ax.legend(frameon=False)
ax.grid(axis="y", alpha=0.25)

fig.tight_layout()
fig.savefig("Figure4_sequence_performance.png", dpi=300, bbox_inches="tight")
fig.savefig("Figure4_sequence_performance.pdf", bbox_inches="tight")
plt.close(fig)

print("Figure 4 saved successfully.")
print("Total events:", sum(timely) + sum(missed))
print("Timely detections:", sum(timely))
print("Missed events:", sum(missed))
