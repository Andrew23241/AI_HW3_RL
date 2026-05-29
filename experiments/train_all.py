import os
import gymnasium as gym
import ale_py

from stable_baselines3.common.atari_wrappers import AtariWrapper

from configs.experiment_config import EXPERIMENTS

from trainers.train_dqn import create_dqn
from trainers.train_ppo import create_ppo

gym.register_envs(ale_py)

os.makedirs("./logs/models/", exist_ok=True)
os.makedirs("./logs/tensorboard/", exist_ok=True)


# =====================================================
# Environment Factory
# =====================================================

def make_env(env_id, atari=False):
    env = gym.make(env_id)

    if atari:
        env = AtariWrapper(env)

    return env


# =====================================================
# Main Experiment Loop
# =====================================================

for exp in EXPERIMENTS:

    print("\n====================================")
    print("Running:", exp["name"])
    print("====================================\n")

    env = make_env(
        exp["env"],
        exp["atari"],
    )

    tb_log = f"./logs/tensorboard/{exp['name']}/"

    # -------------------------------------------------
    # Step 1: Extract all extra hyperparameters
    # -------------------------------------------------
    # This ensures functionality for new experiments like 
    # buffer_size, clip_range, ent_coef, etc.
    metadata_keys = ["name", "algo", "env", "timesteps", "atari", "seed", "learning_rate"]
    extra_params = {k: v for k, v in exp.items() if k not in metadata_keys}

    # -------------------------------------------------
    # Step 2: Create Model
    # -------------------------------------------------

    if exp["algo"] == "DQN":
        # Note: 'extra_params' now automatically includes 'exploration_fraction' 
        # if it's in the dict, satisfying your previous requirement.
        model = create_dqn(
            env=env,
            atari=exp["atari"],
            learning_rate=exp["learning_rate"],
            seed=exp["seed"],
            tensorboard_log=tb_log,
            extra_params=extra_params
        )

    elif exp["algo"] == "PPO":
        # Added extra_params here to support entropy and clipping experiments
        model = create_ppo(
            env=env,
            atari=exp["atari"],
            learning_rate=exp["learning_rate"],
            seed=exp["seed"],
            tensorboard_log=tb_log,
            extra_params=extra_params
        )

    else:
        raise ValueError(
            f"Unknown algorithm: {exp['algo']}"
        )

    # -------------------------------------------------
    # Train
    # -------------------------------------------------

    model.learn(
        total_timesteps=exp["timesteps"],
        tb_log_name=exp["name"],
    )

    # -------------------------------------------------
    # Save Model
    # -------------------------------------------------

    save_path = f"./logs/models/{exp['name']}"

    model.save(save_path)

    env.close()


print("\nALL EXPERIMENTS FINISHED")