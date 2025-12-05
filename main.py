import os
import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback, EvalCallback
from stable_baselines3.common.logger import configure
import torch

CONFIGURATIONS = {
    "default": {
        "learning_rate": 3e-4,
        "n_steps": 2048,
        "batch_size": 64,
        "n_epochs": 10,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "clip_range": 0.2,
        "ent_coef": 0.01,
    },
    "high_performance": {
        "learning_rate": 2.5e-4,
        "n_steps": 4096,
        "batch_size": 128,
        "n_epochs": 20,
        "gamma": 0.995,
        "gae_lambda": 0.92,
        "clip_range": 0.15,
        "ent_coef": 0.005,
        "max_grad_norm": 0.8,
    },
    "fast_training": {
        "learning_rate": 5e-4,
        "n_steps": 1024,
        "batch_size": 32,
        "n_epochs": 5,
        "gamma": 0.98,
        "gae_lambda": 0.98,
        "clip_range": 0.3,
        "ent_coef": 0.02,
    },
    "conservative": {
        "learning_rate": 1e-4,
        "n_steps": 4096,
        "batch_size": 256,
        "n_epochs": 15,
        "gamma": 0.999,
        "gae_lambda": 0.9,
        "clip_range": 0.1,
        "ent_coef": 0.001,
    }
}


MAX_EPISODE_STEPS = 1400
TOTAL_TIMESTEPS = 500000


class TrainingProgressCallback(BaseCallback):
    """
    Callback for monitoring
    """
    def __init__(self, check_freq: int = 1000, verbose: int = 1):
        super(TrainingProgressCallback, self).__init__(verbose)
        self.check_freq = check_freq
        self.best_mean_reward = -np.inf
        
    def _on_step(self) -> bool:
        if self.n_calls % self.check_freq == 0:
            # Obtener recompensa media de los últimos 100 episodios
            if len(self.model.ep_info_buffer) > 0:
                mean_reward = np.mean([ep['r'] for ep in self.model.ep_info_buffer])
                self.logger.record('train/mean_reward', mean_reward)
                
                if mean_reward > self.best_mean_reward:
                    self.best_mean_reward = mean_reward
                    if self.verbose > 0:
                        print(f"New best mean reward: {self.best_mean_reward:.2f}")
                
                if self.verbose > 0:
                    print(f"Step {self.num_timesteps}: Mean Reward = {mean_reward:.2f}")
        
        return True

class SaveBestModelCallback(BaseCallback):
    """
    Save model whenever get new record of rewards
    """
    def __init__(self, save_path: str, check_freq: int = 5000, verbose: int = 1):
        super(SaveBestModelCallback, self).__init__(verbose)
        self.save_path = save_path
        self.check_freq = check_freq
        self.best_mean_reward = -np.inf
        
    def _on_step(self) -> bool:
        if self.n_calls % self.check_freq == 0:
            if len(self.model.ep_info_buffer) > 0:
                mean_reward = np.mean([ep['r'] for ep in self.model.ep_info_buffer])
                
                if mean_reward > self.best_mean_reward:
                    self.best_mean_reward = mean_reward
                    model_path = os.path.join(self.save_path, f"best_model_{self.num_timesteps}_steps")
                    self.model.save(model_path)
                    if self.verbose > 0:
                        print(f"New best model saved with mean reward: {mean_reward:.2f}")
        
        return True


def create_training_envs(n_envs=4, eval_env=False):
    """
    Create consistent environments for training and evaluation
    """
    def make_env(render_mode=None):
        env = gym.make("CarRacing-v3", render_mode=render_mode, continuous=True, max_episode_steps=MAX_EPISODE_STEPS)
        return env
    
    if eval_env:
        env = make_vec_env(
            lambda: make_env(render_mode=None), 
            n_envs=1,
            vec_env_cls=DummyVecEnv
        )
        log_dir = "./logs/eval/"
        os.makedirs(log_dir, exist_ok=True)
        env = VecMonitor(env, filename=log_dir)
    else:
        env = make_vec_env(
            lambda: make_env(render_mode=None), 
            n_envs=n_envs,
            vec_env_cls=DummyVecEnv
        )
        log_dir = "./logs/train/"
        os.makedirs(log_dir, exist_ok=True)
        env = VecMonitor(env, filename=log_dir)
    
    return env


def setup_logging(config_name):
    """
    Setup logging
    """
    log_path = f"./logs/{config_name}/"
    os.makedirs(log_path, exist_ok=True)
    
    # Configurar logger
    logger = configure(log_path, ["stdout", "csv", "tensorboard"])
    return logger, log_path

def train_model(config_name="default", total_timesteps=TOTAL_TIMESTEPS):
    """
    Main training function
    """
    print(f"Starting training with config: {config_name}")
    print(f"Hyperparameters: {CONFIGURATIONS[config_name]}")
    
    config = CONFIGURATIONS[config_name]
    
    print("Creating environments...")
    train_env = create_training_envs(n_envs=4)
    eval_env = create_training_envs(eval_env=True)
    
    logger, log_path = setup_logging(config_name)
    
    print("Creating model PPO...")
    model = PPO(
        "CnnPolicy",
        train_env,
        verbose=1,
        tensorboard_log=os.path.join(log_path, "tensorboard"),
        **config
    )
    
    model.set_logger(logger)
    
    print("Configurating callbacks...")
    checkpoint_callback = CheckpointCallback(
        save_freq=10000,
        save_path=os.path.join(log_path, "checkpoints"),
        name_prefix=f"ppo_carracing_{config_name}"
    )
    
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=os.path.join(log_path, "best_model"),
        log_path=os.path.join(log_path, "eval_logs"),
        eval_freq=5000,
        n_eval_episodes=3,
        deterministic=True,
        render=False,
        verbose=1
    )
    
    progress_callback = TrainingProgressCallback(check_freq=1000, verbose=1)
    save_best_callback = SaveBestModelCallback(save_path=log_path, check_freq=5000, verbose=1)
    
    callbacks = [checkpoint_callback, eval_callback, progress_callback, save_best_callback]
    
    print(f"Starting training for {total_timesteps} timesteps...")
    print("Monitoring progress with: tensorboard --logdir ./logs/")
    
    try:
        model.learn(
            total_timesteps=total_timesteps,
            callback=callbacks,
            progress_bar=True
        )
    except KeyboardInterrupt:
        print("Trained interrumped")
    finally:
        # Guardar modelo final
        final_model_path = os.path.join(log_path, "final_model")
        model.save(final_model_path)
        print(f"Final model stored in: {final_model_path}")
        
        # Cerrar entornos
        train_env.close()
        eval_env.close()
    
    return model

def test_model(model_path, episodes=5):
    """
    Test model trained
    """
    print(f"Testing model: {model_path}")
    
    model = PPO.load(model_path)
    
    env = gym.make("CarRacing-v3", render_mode="human", continuous=True, max_episode_steps=MAX_EPISODE_STEPS)
    
    for episode in range(episodes):
        obs, _ = env.reset()
        total_reward = 0
        terminated = False
        truncated = False
        steps = 0
        
        while not (terminated or truncated):
            action, _states = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            steps += 1
            
            if terminated or truncated:
                break
        
        print(f"Episode {episode + 1}: Reward = {total_reward:.2f}, Steps = {steps}")
    
    env.close()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train agent for CarRacing")
    parser.add_argument("--config", type=str, default="default", 
                       choices=["default", "high_performance", "fast_training", "conservative"],
                       help="Configuración de hiperparámetros")
    parser.add_argument("--timesteps", type=int, default=TOTAL_TIMESTEPS, 
                       help="Total number of timesteps for training")
    parser.add_argument("--test", type=str, default=None,
                       help="Model route for testing (no training)")
    parser.add_argument("--episodes", type=int, default=5,
                       help="Number episodes for testing")
    
    args = parser.parse_args()
    
    if args.test:
        test_model(args.test, args.episodes)
    else:
        train_model(args.config, args.timesteps)