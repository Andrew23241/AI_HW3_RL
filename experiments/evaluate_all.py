import os
import gymnasium as gym
import ale_py
import pandas as pd
import numpy as np

from stable_baselines3 import DQN, PPO
from stable_baselines3.common.atari_wrappers import AtariWrapper

from configs.experiment_config import EXPERIMENTS

gym.register_envs(ale_py)

os.makedirs("./results/", exist_ok=True)


def make_env(env_id, atari=False):

    env = gym.make(env_id)

    if atari:
        env = AtariWrapper(env)

    return env


results = []

for exp in EXPERIMENTS:

    print(f"\nEvaluating {exp['name']}")

    env = make_env(
        exp["env"],
        exp["atari"],
    )

    model_path = f"./logs/models/{exp['name']}.zip"

    if exp["algo"] == "DQN":
        model = DQN.load(model_path)

    else:
        model = PPO.load(model_path)

    rewards = []

    for ep in range(10):

        obs, _ = env.reset()

        done = False

        total_reward = 0

        while not done:

            action, _ = model.predict(
                obs,
                deterministic=True,
            )

            obs, reward, terminated, truncated, _ = env.step(action)

            done = terminated or truncated

            total_reward += reward

        rewards.append(total_reward)

    avg_reward = np.mean(rewards)
    std_reward = np.std(rewards)

    results.append({
        "experiment": exp["name"],
        "algorithm": exp["algo"],
        "environment": exp["env"],
        "avg_reward": avg_reward,
        "std_reward": std_reward,
    })

    env.close()


df = pd.DataFrame(results)

df.to_csv(
    "./results/evaluation_results.csv",
    index=False,
)

print("\nSaved results to CSV")
print(df)