import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

# 1. Setup the Vectorized Environment (Faster training)
# Ant-v4 is the chosen agent for feasibility
env = make_vec_env("Ant-v4", n_envs=4) 

# 2. Initialize PPO
# Using MlpPolicy as per the RMA and project specifications
model = PPO(
    "MlpPolicy", 
    env, 
    verbose=1, 
    learning_rate=3e-4, 
    device="auto" # Will automatically use the M2 Pro GPU via MPS if available
)

# 3. Train the Agent
print("Starting Phase 2 Training: Baseline Ant...")
model.learn(total_timesteps=1_000_000)

# 4. Save the "Teacher" for later Distillation
model.save("expert_flat_terrain")
print("Training Complete. Model saved as expert_flat_terrain.zip")