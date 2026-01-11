import gymnasium as gym
import highway_env
import yaml
import torch
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import CheckpointCallback

conf_name = 'highway_best'

with open("proiect_rl/hyperparams.yml", "r") as file:
    all_params = yaml.safe_load(file)
    params = all_params[conf_name]

env = gym.make("highway-v0", render_mode=None)
env = gym.wrappers.FlattenObservation(env)

policy_kwargs = dict(net_arch=[params['hidden_layer_dim']])

model = DQN(
    "MlpPolicy",
    env,
    learning_rate=params['learning_rate'],
    buffer_size=params['replay_memory_size'],
    batch_size=params['batch_size'],
    gamma=params['discount_factor'],
    train_freq=1,
    gradient_steps=1,
    target_update_interval=params['network_sync_rate'], 
    exploration_initial_eps=params['epsilon_init'],
    exploration_fraction=0.5,
    exploration_final_eps=params['epsilon_min'],
    verbose=1,
    device="cuda" if torch.cuda.is_available() else "cpu",
    policy_kwargs=policy_kwargs
)

print(f"Antrenăm SB3 cu setul: {conf_name}")
model.learn(total_timesteps=50000, progress_bar=True)

model.save("runs/sb3_{conf_name}}")