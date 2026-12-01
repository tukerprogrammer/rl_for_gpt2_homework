
import json
import pandas as pd
import matplotlib.pyplot as plt

# 1. Read SFT result
sft_df = pd.read_csv("training_metrics.csv")
sft_score = sft_df["dev_chrf"].max()

# 2. Read PPO result
with open("summary(1).json", "r") as f:
    ppo_data = json.load(f)

ppo_score = ppo_data["best_dev_metrics"]["dev_chrf"]

# 3. Read GRPO result
with open("summary.json", "r") as f:
    grpo_data = json.load(f)

grpo_score = grpo_data["best_dev_metrics"]["dev_chrf"]

# 4. Prepare results
algorithms = ["SFT", "PPO", "GRPO"]
scores = [sft_score, ppo_score, grpo_score]

# 5. Plot
plt.figure(figsize=(7, 5))

bars = plt.bar(algorithms, scores, width=0.5)

# Display only three values
for bar, score in zip(bars, scores):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.15,
        f"{score:.2f}",
        ha="center",
        va="bottom",
        fontsize=12
    )

plt.ylabel("Dev chrF")
plt.title("Comparison of SFT, PPO and GRPO")
plt.ylim(0, max(scores) + 5)

plt.tight_layout()
plt.savefig("sft_ppo_grpo_comparison.png", dpi=300)
plt.show()

print(dict(zip(algorithms, scores)))
