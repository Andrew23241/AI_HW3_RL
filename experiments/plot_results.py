import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("./results/evaluation_results.csv")

# =====================================================
# Average Reward Bar Plot
# =====================================================

plt.figure(figsize=(10, 6))

plt.bar(
    df["experiment"],
    df["avg_reward"],
)

plt.xticks(rotation=45)

plt.ylabel("Average Reward")

plt.title("RL Experiment Comparison")

plt.tight_layout()

plt.savefig("./results/reward_comparison.png")

plt.show()