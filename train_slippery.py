import os
os.environ['MUJOCO_GL'] = 'cgl'

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

# 1. Define a Wrapper for Slippery Terrain
class SlipperyAntWrapper(gym.Wrapper):
    def __init__(self, env, friction=0.1): # Default is usually 1.0 
        super().__init__(env)
        self.friction = friction

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        # Access the MuJoCo model to change ground friction 
        self.env.unwrapped.model.geom_friction[0] = [self.friction, 0.005, 0.0001]
        return obs, info

# 2. Create the Vectorized Environment with the wrapper
# We use a lambda to ensure every sub-env is slippery
def make_slippery_env():
    env = gym.make("Ant-v4")
    return SlipperyAntWrapper(env, friction=0.05) # Very slippery!

env = make_vec_env(make_slippery_env, n_envs=4)

# 3. Initialize and Train Teacher B
model = PPO("MlpPolicy", env, verbose=1, learning_rate=3e-4)

print("Starting Phase 3/4 Training: Slippery Teacher...")
model.learn(total_timesteps=1_000_000)

# 4. Save the Slippery Expert
model.save("expert_slippery_terrain")
print("Slippery Teacher trained and saved.")