from stable_baselines3 import DQN

def create_dqn(env, atari=False, learning_rate=1e-4, seed=0, tensorboard_log=None, extra_params=None):
    extra_params = extra_params or {}

    # Standard project defaults
    params = {
        "policy": "CnnPolicy" if atari else "MlpPolicy",
        "env": env,
        "learning_rate": learning_rate,
        "seed": seed,
        "tensorboard_log": tensorboard_log,
        "buffer_size": 100000,
        "learning_starts": 10000,
        "batch_size": 32,
        "gamma": 0.99,
        "train_freq": 4,
        "target_update_interval": 1000,
        "exploration_final_eps": 0.01,
        "verbose": 1,
    }

    # Overwrite defaults with anything passed from the experiment config
    # (e.g., buffer_size, target_update_interval, exploration_fraction)
    params.update(extra_params)

    return DQN(**params)