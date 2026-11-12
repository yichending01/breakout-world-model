import os

import ale_py
import cv2
import gymnasium as gym
import torch

# (1) GPU
print("CUDA available:", torch.cuda.is_available())
print("GPU:", torch.cuda.get_device_name(0))

# (2) 100 random steps
gym.register_envs(ale_py)  # makes the ALE/... ids known to gymnasium
env = gym.make("ALE/Breakout-v5", repeat_action_probability=0)
obs, info = env.reset(seed=0)
for _ in range(100):
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    if terminated or truncated:
        obs, info = env.reset()
print("100 steps ok. Frame:", obs.shape, obs.dtype)
print("Actions:", env.unwrapped.get_action_meanings()) # pyright: ignore[reportAttributeAccessIssue]
env.close()

# (3) one raw frame and its 64x64 version
small = cv2.resize(obs, (64, 64), interpolation=cv2.INTER_AREA)
os.makedirs("data/check", exist_ok=True)
# the env gives RGB, cv2.imwrite expects BGR
cv2.imwrite("data/check/raw.png", cv2.cvtColor(obs, cv2.COLOR_RGB2BGR))
cv2.imwrite("data/check/small_64.png", cv2.cvtColor(small, cv2.COLOR_RGB2BGR))
print("Saved data/check/raw.png and data/check/small_64.png")