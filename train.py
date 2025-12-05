import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv

env = make_vec_env("CarRacing-v3", n_envs=4, vec_env_cls=DummyVecEnv)

model = PPO(
    "CnnPolicy", 
    env, 
    learning_rate=3e-4,
    n_steps=512,
    batch_size=64,
    n_epochs=10,
    gamma=0.99,
    verbose=1
)

model.learn(total_timesteps=100000)

model.save("car_racing_ppo")
