import os
import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback, EvalCallback
import torch
from torch import cuda

# =============================================================================
# CONFIGURACIÓN GPU
# =============================================================================

def setup_gpu():
    """
    Configura y verifica la disponibilidad de GPU
    """
    print("🔍 Verificando disponibilidad de GPU...")
    
    if cuda.is_available():
        gpu_count = cuda.device_count()
        current_device = cuda.current_device()
        device_name = cuda.get_device_name(current_device)
        
        print(f"✅ GPU disponible: {device_name}")
        print(f"📊 Número de GPUs: {gpu_count}")
        print(f"🎯 Usando GPU: {current_device} - {device_name}")
        
        # Configurar PyTorch para usar GPU
        torch.set_default_tensor_type('torch.cuda.FloatTensor')
        
        return True, current_device
    else:
        print("❌ GPU no disponible, usando CPU")
        return False, None

def get_best_device():
    """
    Selecciona el mejor dispositivo disponible
    """
    if cuda.is_available():
        return 'cuda'
    else:
        return 'cpu'

# =============================================================================
# CONFIGURACIONES OPTIMIZADAS PARA GPU
# =============================================================================

CONFIGURATIONS = {
    "gpu_fast": {
        "learning_rate": 3e-4,
        "n_steps": 4096,  # Mayor para mejor uso de GPU
        "batch_size": 256,  # Mayor batch para paralelización GPU
        "n_epochs": 10,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "clip_range": 0.2,
        "ent_coef": 0.01,
        "max_grad_norm": 0.5,
        "vf_coef": 0.5,
        "device": "auto"  # Stable-Baselines3 elegirá automáticamente
    },
    "gpu_high_performance": {
        "learning_rate": 2.5e-4,
        "n_steps": 8192,  # Muy alto para máxima eficiencia GPU
        "batch_size": 512,
        "n_epochs": 10,
        "gamma": 0.995,
        "gae_lambda": 0.92,
        "clip_range": 0.15,
        "ent_coef": 0.005,
        "max_grad_norm": 0.5,
        "vf_coef": 0.5,
        "device": "auto"
    },
    "gpu_balanced": {
        "learning_rate": 3e-4,
        "n_steps": 2048,
        "batch_size": 128,
        "n_epochs": 10,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "clip_range": 0.2,
        "ent_coef": 0.01,
        "max_grad_norm": 0.5,
        "vf_coef": 0.5,
        "device": "auto"
    }
}

# =============================================================================
# CALLBACKS CON MONITOREO GPU
# =============================================================================

class GPUMonitoringCallback(BaseCallback):
    """
    Callback para monitorear el uso de GPU durante el entrenamiento
    """
    def __init__(self, check_freq: int = 1000, verbose: int = 1):
        super(GPUMonitoringCallback, self).__init__(verbose)
        self.check_freq = check_freq
        
    def _on_step(self) -> bool:
        if self.n_calls % self.check_freq == 0 and cuda.is_available():
            # Monitorear uso de GPU
            device = cuda.current_device()
            memory_allocated = cuda.memory_allocated(device) / 1024**3  # GB
            memory_cached = cuda.memory_reserved(device) / 1024**3  # GB
            
            self.logger.record('gpu/memory_allocated_gb', memory_allocated)
            self.logger.record('gpu/memory_cached_gb', memory_cached)
            
            if self.verbose > 0:
                print(f"💾 GPU Memory - Allocated: {memory_allocated:.2f}GB, Cached: {memory_cached:.2f}GB")
        
        return True

class CarRacingGPUTrainingCallback(BaseCallback):
    """
    Callback específico para CarRacing con monitoreo GPU
    """
    def __init__(self, check_freq: int = 1000, verbose: int = 1):
        super(CarRacingGPUTrainingCallback, self).__init__(verbose)
        self.check_freq = check_freq
        self.best_mean_reward = -np.inf
        
    def _on_step(self) -> bool:
        if self.n_calls % self.check_freq == 0:
            # Información de GPU
            if cuda.is_available():
                device = cuda.current_device()
                memory_used = cuda.memory_allocated(device) / 1024**3
                self.logger.record('gpu/memory_used_gb', memory_used)
            
            # Información de entrenamiento
            if len(self.model.ep_info_buffer) > 0:
                rewards = [ep['r'] for ep in self.model.ep_info_buffer]
                lengths = [ep['l'] for ep in self.model.ep_info_buffer]
                
                mean_reward = np.mean(rewards)
                mean_length = np.mean(lengths)
                
                self.logger.record('carracing/mean_reward', mean_reward)
                self.logger.record('carracing/mean_episode_length', mean_length)
                self.logger.record('carracing/num_episodes', len(rewards))
                
                if mean_reward > self.best_mean_reward:
                    self.best_mean_reward = mean_reward
                    if self.verbose > 0:
                        print(f"🎯 Nuevo mejor modelo! Recompensa: {mean_reward:.2f}")
                
                if self.verbose > 0:
                    gpu_info = ""
                    if cuda.is_available():
                        memory_used = cuda.memory_allocated() / 1024**3
                        gpu_info = f", GPU Memory: {memory_used:.2f}GB"
                    
                    print(f"📊 Step {self.num_timesteps}: "
                          f"Reward = {mean_reward:.2f}, "
                          f"Length = {mean_length:.1f}{gpu_info}")
        
        return True

# =============================================================================
# OPTIMIZACIONES ESPECÍFICAS PARA GPU
# =============================================================================

def optimize_for_gpu():
    """
    Aplicar optimizaciones específicas para GPU
    """
    if cuda.is_available():
        # Habilitar benchmarks de cuDNN para mejor rendimiento
        torch.backends.cudnn.benchmark = True
        
        # Configurar para mejor uso de memoria
        torch.backends.cudnn.deterministic = False
        
        # Limpiar caché de GPU al inicio
        cuda.empty_cache()
        
        print("⚡ Optimizaciones GPU aplicadas:")
        print("   - cuDNN benchmark habilitado")
        print("   - Caché GPU limpiado")

def create_car_racing_env_gpu(render_mode=None, n_envs=4, monitor_dir="./logs/train/"):
    """
    Crear entorno optimizado para GPU
    """
    def _make_env():
        env = gym.make("CarRacing-v2", 
                      render_mode=render_mode,
                      continuous=True)
        return env
    
    # Crear múltiples entornos (más entornos = mejor uso de GPU)
    env = make_vec_env(_make_env, n_envs=n_envs, vec_env_cls=DummyVecEnv)
    env = VecMonitor(env, filename=monitor_dir)
    
    return env

# =============================================================================
# ENTRENAMIENTO CON GPU
# =============================================================================

def train_car_racing_gpu(config_name="gpu_balanced", total_timesteps=500000):
    """
    Entrenamiento optimizado para GPU
    """
    print("🚀 INICIANDO ENTRENAMIENTO CON GPU")
    print("=" * 50)
    
    # Configuración GPU
    gpu_available, device_id = setup_gpu()
    optimize_for_gpu()
    
    # Configuración de hiperparámetros
    config = CONFIGURATIONS[config_name].copy()
    
    # Forzar dispositivo si se especifica
    if not gpu_available and config.get("device") == "auto":
        print("⚠️  GPU no disponible, forzando uso de CPU")
        config["device"] = "cpu"
    
    print(f"🔧 Configuración: {config_name}")
    print(f"📋 Hiperparámetros: {config}")
    
    # Crear directorios
    log_dir = f"./carracing_gpu_logs/{config_name}/"
    os.makedirs(log_dir, exist_ok=True)
    
    # Crear entornos (más entornos para mejor uso de GPU)
    print("📦 Creando entornos...")
    n_envs = 8 if gpu_available else 4  # Más entornos con GPU
    train_env = create_car_racing_env_gpu(n_envs=n_envs, monitor_dir=log_dir + "train/")
    eval_env = create_car_racing_env_gpu(n_envs=1, monitor_dir=log_dir + "eval/")
    
    print(f"🎮 Número de entornos paralelos: {n_envs}")
    
    # Crear modelo con configuración GPU
    print("🧠 Inicializando modelo PPO para GPU...")
    
    try:
        model = PPO(
            "CnnPolicy",
            train_env,
            verbose=1,
            tensorboard_log=log_dir + "tensorboard/",
            **config
        )
        
        # Verificar dispositivo del modelo
        print(f"💻 Modelo ejecutándose en: {model.device}")
        
    except RuntimeError as e:
        if "CUDA" in str(e):
            print(f"❌ Error CUDA: {e}")
            print("🔄 Reintentando con CPU...")
            config["device"] = "cpu"
            model = PPO(
                "CnnPolicy",
                train_env,
                verbose=1,
                tensorboard_log=log_dir + "tensorboard/",
                **config
            )
        else:
            raise e
    
    # Configurar callbacks
    print("⚙️ Configurando callbacks...")
    
    checkpoint_callback = CheckpointCallback(
        save_freq=20000,
        save_path=log_dir + "checkpoints/",
        name_prefix=f"carracing_gpu_{config_name}",
    )
    
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=log_dir + "best_model/",
        log_path=log_dir + "eval_logs/",
        eval_freq=10000,
        n_eval_episodes=3,
        deterministic=True,
        render=False,
        verbose=1
    )
    
    gpu_monitor_callback = GPUMonitoringCallback(check_freq=2000, verbose=1)
    training_callback = CarRacingGPUTrainingCallback(check_freq=5000, verbose=1)
    
    callbacks = [checkpoint_callback, eval_callback, gpu_monitor_callback, training_callback]
    
    # Entrenamiento
    print(f"🎯 Iniciando entrenamiento por {total_timesteps} timesteps...")
    print("📈 Monitorea con: tensorboard --logdir ./carracing_gpu_logs/")
    
    try:
        # Limpiar caché antes de entrenar
        if cuda.is_available():
            cuda.empty_cache()
        
        model.learn(
            total_timesteps=total_timesteps,
            callback=callbacks,
            progress_bar=True,
            tb_log_name=f"carracing_gpu_{config_name}"
        )
        
    except KeyboardInterrupt:
        print("⏹️ Entrenamiento interrumpido por el usuario")
    
    finally:
        # Guardar modelo final
        final_path = log_dir + "final_model.zip"
        model.save(final_path)
        print(f"💾 Modelo final guardado en: {final_path}")
        
        # Limpiar memoria GPU
        if cuda.is_available():
            cuda.empty_cache()
        
        # Cerrar entornos
        train_env.close()
        eval_env.close()
    
    return model

# =============================================================================
# UTILIDADES GPU
# =============================================================================

def gpu_status():
    """
    Mostrar estado completo de la GPU
    """
    if cuda.is_available():
        print("📊 ESTADO DE GPU:")
        print(f"   Disponible: ✅")
        print(f"   Dispositivos: {cuda.device_count()}")
        
        for i in range(cuda.device_count()):
            print(f"   GPU {i}: {cuda.get_device_name(i)}")
            print(f"     Memoria: {cuda.get_device_properties(i).total_memory / 1024**3:.1f} GB")
            
        current_device = cuda.current_device()
        memory_allocated = cuda.memory_allocated(current_device) / 1024**3
        memory_cached = cuda.memory_reserved(current_device) / 1024**3
        
        print(f"   Memoria usada: {memory_allocated:.2f} GB")
        print(f"   Memoria reservada: {memory_cached:.2f} GB")
    else:
        print("📊 ESTADO DE GPU: ❌ No disponible")

def clear_gpu_memory():
    """
    Limpiar memoria de GPU
    """
    if cuda.is_available():
        cuda.empty_cache()
        print("🧹 Memoria GPU limpiada")

# =============================================================================
# PRUEBA CON GPU
# =============================================================================

def test_car_racing_gpu(model_path, episodes=5, render=True):
    """
    Probar modelo con GPU
    """
    print("🧪 Probando modelo con GPU...")
    gpu_available, _ = setup_gpu()
    
    # Cargar modelo especificando dispositivo
    if gpu_available:
        model = PPO.load(model_path, device="auto")
    else:
        model = PPO.load(model_path, device="cpu")
    
    print(f"💻 Modelo cargado en: {model.device}")
    
    # Crear entorno
    render_mode = "human" if render else None
    env = create_car_racing_env_gpu(n_envs=1, render_mode=render_mode)
    
    rewards = []
    
    for episode in range(episodes):
        obs, _ = env.reset()
        total_reward = 0
        terminated = False
        truncated = False
        
        while not (terminated or truncated):
            action, _states = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
        
        rewards.append(total_reward)
        print(f"   Episodio {episode + 1}: Recompensa = {total_reward:+.2f}")
    
    env.close()
    
    print(f"\n📊 Resumen:")
    print(f"   Recompensa media: {np.mean(rewards):.2f} ± {np.std(rewards):.2f}")

# =============================================================================
# EJECUCIÓN PRINCIPAL
# =============================================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Entrenamiento CarRacing con GPU")
    parser.add_argument("--config", type=str, default="gpu_balanced", 
                       choices=list(CONFIGURATIONS.keys()),
                       help="Configuración de hiperparámetros")
    parser.add_argument("--timesteps", type=int, default=500000, 
                       help="Número total de timesteps")
    parser.add_argument("--test", type=str, default=None,
                       help="Ruta del modelo para probar")
    parser.add_argument("--gpu-status", action="store_true",
                       help="Mostrar estado de GPU")
    parser.add_argument("--clear-gpu", action="store_true",
                       help="Limpiar memoria GPU")
    
    args = parser.parse_args()
    
    if args.gpu_status:
        gpu_status()
    elif args.clear_gpu:
        clear_gpu_memory()
    elif args.test:
        test_car_racing_gpu(args.test)
    else:
        train_car_racing_gpu(args.config, args.timesteps)