from stable_baselines3 import PPO

def create_ppo(env, atari=False, learning_rate=3e-4, seed=0, tensorboard_log=None, extra_params=None):
    extra_params = extra_params or {}

    params = {
        "policy": "CnnPolicy" if atari else "MlpPolicy",
        "env": env,
        "learning_rate": learning_rate,
        "n_steps": 2048,
        "batch_size": 64,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "clip_range": 0.2,
        "ent_coef": 0.01,
        "verbose": 1,
        "tensorboard_log": tensorboard_log,
        "seed": seed,
    }

    # Overwrite defaults (e.g., allow clip_range to change to 0.4)
    params.update(extra_params)

    return PPO(**params)