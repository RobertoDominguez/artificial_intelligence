from stable_baselines3 import PPO
import gymnasium as gym

# Cargar y probar el modelo entrenado
model = PPO.load("car_racing_ppo")

# Crear entorno de prueba
test_env = gym.make("CarRacing-v3", render_mode="human")

for episode in range(5):
    obs, _ = test_env.reset()
    total_reward = 0
    terminated = False
    truncated = False
    
    while not (terminated or truncated):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, _ = test_env.step(action)
        total_reward += reward
        
    if terminated:
        print(f"Test Episode {episode}, Total Reward: {total_reward} Terminated")
    if truncated:
        print(f"Test Episode {episode}, Total Reward: {total_reward} Truncated")

test_env.close()

