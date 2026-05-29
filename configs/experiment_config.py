EXPERIMENTS = [

# =====================================================
# 🧠 Architectural & Stability Stress Tests
# =====================================================

# -----------------------------------------------------
# DQN: Memory/Buffer Stress Test (LunarLander-v3)
# Goal: Test if the agent "forgets" old lessons with a small buffer.
# -----------------------------------------------------
{
    "name": "ll_dqn_small_buffer",
    "algo": "DQN",
    "env": "LunarLander-v3",
    "learning_rate": 1e-4,
    "buffer_size": 5_000,    # Default is usually 1,000,000
    "seed": 0,
    "timesteps": 200_000,
    "atari": False,
},

# -----------------------------------------------------
# DQN: Target Network Update Lag (LunarLander-v3)
# Goal: Test stability by updating the target network very rarely.
# -----------------------------------------------------
{
    "name": "ll_dqn_rare_update",
    "algo": "DQN",
    "env": "LunarLander-v3",
    "learning_rate": 1e-4,
    "target_update_interval": 20_000, # Very slow sync with policy network
    "seed": 0,
    "timesteps": 200_000,
    "atari": False,
},

# -----------------------------------------------------
# PPO: Clipping Range Aggression (PongNoFrameskip-v4)
# Goal: Test "Trust Region" safety—does a high clip range cause collapse?
# -----------------------------------------------------
{
    "name": "pong_ppo_aggressive_clip",
    "algo": "PPO",
    "env": "PongNoFrameskip-v4",
    "learning_rate": 2.5e-4,
    "clip_range": 0.4,       # Standard is 0.2; 0.4 allows more drastic policy changes
    "seed": 0,
    "timesteps": 500_000,
    "atari": True,
},

# -----------------------------------------------------
# PPO: Batch Size Impact (PongNoFrameskip-v4)
# Goal: Compare training stability with smaller gradient updates.
# -----------------------------------------------------
{
    "name": "pong_ppo_small_batch",
    "algo": "PPO",
    "env": "PongNoFrameskip-v4",
    "learning_rate": 2.5e-4,
    "batch_size": 32,        # Standard for Atari is often 128 or 256
    "seed": 0,
    "timesteps": 500_000,
    "atari": True,
},
    # =====================================================
    # 🌍 LunarLander-v3 (Low-dimensional control task)
    # =====================================================

    # -----------------------------------------------------
    # DQN baseline (seed robustness)
    # -----------------------------------------------------
    {
        "name": "ll_dqn_seed0",
        "algo": "DQN",
        "env": "LunarLander-v3",
        "learning_rate": 1e-4,
        "seed": 0,
        "timesteps": 200_000,
        "atari": False,
    },
    {
        "name": "ll_dqn_seed1",
        "algo": "DQN",
        "env": "LunarLander-v3",
        "learning_rate": 1e-4,
        "seed": 1,
        "timesteps": 200_000,
        "atari": False,
    },
    {
        "name": "ll_dqn_seed2",
        "algo": "DQN",
        "env": "LunarLander-v3",
        "learning_rate": 1e-4,
        "seed": 2,
        "timesteps": 200_000,
        "atari": False,
    },

    # -----------------------------------------------------
    # DQN learning rate sensitivity
    # -----------------------------------------------------
    {
        "name": "ll_dqn_lr1e4",
        "algo": "DQN",
        "env": "LunarLander-v3",
        "learning_rate": 1e-4,
        "seed": 0,
        "timesteps": 200_000,
        "atari": False,
    },
    {
        "name": "ll_dqn_lr5e4",
        "algo": "DQN",
        "env": "LunarLander-v3",
        "learning_rate": 5e-4,
        "seed": 0,
        "timesteps": 200_000,
        "atari": False,
    },
    {
        "name": "ll_dqn_lr1e3",
        "algo": "DQN",
        "env": "LunarLander-v3",
        "learning_rate": 1e-3,
        "seed": 0,
        "timesteps": 200_000,
        "atari": False,
    },

    # -----------------------------------------------------
    # PPO baseline (seed robustness)
    # -----------------------------------------------------
    {
        "name": "ll_ppo_seed0",
        "algo": "PPO",
        "env": "LunarLander-v3",
        "learning_rate": 3e-4,
        "seed": 0,
        "timesteps": 200_000,
        "atari": False,
    },
    {
        "name": "ll_ppo_seed1",
        "algo": "PPO",
        "env": "LunarLander-v3",
        "learning_rate": 3e-4,
        "seed": 1,
        "timesteps": 200_000,
        "atari": False,
    },
    {
        "name": "ll_ppo_seed2",
        "algo": "PPO",
        "env": "LunarLander-v3",
        "learning_rate": 3e-4,
        "seed": 2,
        "timesteps": 200_000,
        "atari": False,
    },

    # -----------------------------------------------------
    # PPO entropy sensitivity (exploration control)
    # -----------------------------------------------------
    {
        "name": "ll_ppo_ent0",
        "algo": "PPO",
        "env": "LunarLander-v3",
        "learning_rate": 3e-4,
        "seed": 0,
        "timesteps": 200_000,
        "atari": False,
        "ent_coef": 0.0,
    },
    {
        "name": "ll_ppo_ent0_01",
        "algo": "PPO",
        "env": "LunarLander-v3",
        "learning_rate": 3e-4,
        "seed": 0,
        "timesteps": 200_000,
        "atari": False,
        "ent_coef": 0.01,
    },
    {
        "name": "ll_ppo_ent0_05",
        "algo": "PPO",
        "env": "LunarLander-v3",
        "learning_rate": 3e-4,
        "seed": 0,
        "timesteps": 200_000,
        "atari": False,
        "ent_coef": 0.05,
    },

    # -----------------------------------------------------
    # DQN exploration sensitivity
    # -----------------------------------------------------
    {
        "name": "ll_dqn_exploration_fast",
        "algo": "DQN",
        "env": "LunarLander-v3",
        "learning_rate": 1e-4,
        "seed": 0,
        "timesteps": 200_000,
        "atari": False,
        "exploration_fraction": 0.05,
    },
    {
        "name": "ll_dqn_exploration_slow",
        "algo": "DQN",
        "env": "LunarLander-v3",
        "learning_rate": 1e-4,
        "seed": 0,
        "timesteps": 200_000,
        "atari": False,
        "exploration_fraction": 0.3,
    },

    # =====================================================
    # 🎮 PongNoFrameskip-v4 (Atari task)
    # =====================================================

    # -----------------------------------------------------
    # DQN baseline (seed robustness)
    # -----------------------------------------------------
    {
        "name": "pong_dqn_seed0",
        "algo": "DQN",
        "env": "PongNoFrameskip-v4",
        "learning_rate": 1e-4,
        "seed": 0,
        "timesteps": 300_000,
        "atari": True,
    },
    {
        "name": "pong_dqn_seed1",
        "algo": "DQN",
        "env": "PongNoFrameskip-v4",
        "learning_rate": 1e-4,
        "seed": 1,
        "timesteps": 300_000,
        "atari": True,
    },


    # -----------------------------------------------------
    # PPO baseline (seed robustness)
    # -----------------------------------------------------
    {
        "name": "pong_ppo_seed0",
        "algo": "PPO",
        "env": "PongNoFrameskip-v4",
        "learning_rate": 2.5e-4,
        "seed": 0,
        "timesteps": 300_000,
        "atari": True,
    },
    {
        "name": "pong_ppo_seed1",
        "algo": "PPO",
        "env": "PongNoFrameskip-v4",
        "learning_rate": 2.5e-4,
        "seed": 1,
        "timesteps": 300_000,
        "atari": True,
    },
    
    {
        "name": "pong_ppo_long_seed0",
        "algo": "PPO",
        "env": "PongNoFrameskip-v4",
        "learning_rate": 2.5e-4,
        "seed": 0,
        "timesteps": 1_000_000,
        "atari": True,
    },
    {
        "name": "pong_ppo_mid_seed0",
        "algo": "PPO",
        "env": "PongNoFrameskip-v4",
        "learning_rate": 2.5e-4,
        "seed": 0,
        "timesteps": 600_000,
        "atari": True,
    },
    
]