import os
# No need for MUJOCO_GL setting if we aren't opening a window
import gymnasium as gym
import numpy as np

# 1. Create the Environment in HEADLESS mode
env = gym.make("Ant-v4", render_mode=None) 

# 2. Inspect the Spaces
print(f"Action Space: {env.action_space}") 
print(f"Observation Space Shape: {env.observation_space.shape}")

observation, info = env.reset()

print("\n--- Phase 1: Data Inspection ---")
for i in range(5):
    action = env.action_space.sample() 
    observation, reward, terminated, truncated, info = env.step(action)
    
    print(f"Step {i} - Reward: {reward:.4f}, Obs Mean: {np.mean(observation):.4f}")

env.close()
print("\nSuccess! Phase 1 data verification complete.")