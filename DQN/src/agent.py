import gymnasium as gym
import numpy as np

import matplotlib
import matplotlib.pyplot as plt

import random
import torch
from torch import nn
import yaml

from experience_replay import ReplayMemory
from dqn import DQN

from datetime import datetime, timedelta
import argparse
import itertools

import highway_env
import os

DATE_FORMAT = '%m-%d %H:%M:%S'
RUNS_DIR = "runs"
os.makedirs(RUNS_DIR, exist_ok=True)
matplotlib.use('Agg')

device = 'cuda' if torch.cuda.is_available() else 'cpu'

class Agent:
    def __init__(self, hyperparameter_set):
        with open("proiect_rl/hyperparams.yml", "r") as file:
            all_hyperparams_sets = yaml.safe_load(file)
            hyperparams = all_hyperparams_sets[hyperparameter_set]

        self.hyperparameter_set = hyperparameter_set

        self.replay_memory_size = hyperparams['replay_memory_size']
        self.batch_size = hyperparams['batch_size']
        self.epsilon_init = hyperparams['epsilon_init']
        self.epsilon_decay = hyperparams['epsilon_decay']
        self.epsilon_min = hyperparams['epsilon_min']
        self.learning_rate = hyperparams['learning_rate']
        self.discount_factor = hyperparams['discount_factor']
        self.network_sync_rate = hyperparams['network_sync_rate']
        self.hidden_layer_dim = hyperparams['hidden_layer_dim']

        self.loss_fn = nn.MSELoss()
        self.optimizer = None

        self.LOG_FILE   = os.path.join(RUNS_DIR, f'{self.hyperparameter_set}.log')
        self.MODEL_FILE = os.path.join(RUNS_DIR, f'{self.hyperparameter_set}.pt')
        self.GRAPH_FILE = os.path.join(RUNS_DIR, f'{self.hyperparameter_set}.png')

        self.config = {
            "observation": {
                "type": "Kinematics",
                "vehicles_count": 5,
                "features": ["presence", "x", "y", "vx", "vy"],
                "normalize": True,
                "absolute": False
            },
            "lanes_count": 4,
            "duration": 40,
            "high_speed_reward": 1.0,
            "collision_reward": -2.0,
            "reward_speed_range": [20, 30],
            "arrived_reward": 10.0
        }

        self.config2 = {
            "observation": {
                "type": "Kinematics",
                "vehicles_count": 10,
                "features": ["presence", "x", "y", "vx", "vy", "heading", "cos_h", "sin_h", "cos_d", "sin_d"],
                "normalize": True,
                "absolute": False
            },
            "lanes_count": 4,
            "duration": 40,
            "high_speed_reward": 1.0,
            "collision_reward": -2.0,
            "reward_speed_range": [20, 30],
            "arrived_reward": 10.0
        }

    def run(self, is_training=True, render=False):
        if is_training:
            start_time = datetime.now()
            last_graph_update_time = start_time

            log_message = f"{start_time.strftime(DATE_FORMAT)}: Training starting..."
            print(log_message)
            with open(self.LOG_FILE, 'w') as file:
                file.write(log_message + '\n')
        
        env = gym.make("highway-v0", render_mode='human' if render else None, config=self.config)

        num_states = np.prod(env.observation_space.shape)
        num_actions = env.action_space.n

        policy_dqn = DQN(num_states, num_actions, self.hidden_layer_dim).to(device)

        if is_training:
            epsilon = self.epsilon_init
            
            memory = ReplayMemory(self.replay_memory_size)
    
            target_dqn = DQN(num_states, num_actions, self.hidden_layer_dim).to(device)
            target_dqn.load_state_dict(policy_dqn.state_dict())

            self.optimizer = torch.optim.Adam(policy_dqn.parameters(), lr=self.learning_rate)

            epsilon_history = []
            step_count = 0
            best_reward = -9999999
        else:
            policy_dqn.load_state_dict(torch.load(self.MODEL_FILE))
            policy_dqn.eval()

        rewards_per_episode = []
        loss_history = []
        best_mean_reward = -float('inf')
        window_size = 50

        for episode in itertools.count():
            current_episode_losses = []
            state, _ = env.reset()
            state = torch.tensor(state, dtype=torch.float, device=device)

            done = truncated = False
            episode_reward = 0.0

            while not (done or truncated):
                if is_training and random.random() < epsilon:
                    action = env.action_space.sample()
                    action = torch.tensor(action, dtype=torch.int64, device=device)
                else:
                    with torch.no_grad():
                        action = policy_dqn(state.unsqueeze(dim=0)).squeeze().argmax()

                new_state, reward, done, truncated, info = env.step(action.item())
                episode_reward += reward

                new_state = torch.tensor(new_state, dtype=torch.float, device=device)
                reward_tensor = torch.tensor(reward, dtype=torch.float, device=device)

                if is_training:
                    memory.append((state, action, new_state, reward_tensor, done or truncated))
                    step_count += 1

                    if len(memory) > self.batch_size:
                        batch = memory.sample(self.batch_size)
                        loss_val = self.optimize(batch, policy_dqn, target_dqn)
                        current_episode_losses.append(loss_val)

                        if step_count >= self.network_sync_rate:
                            target_dqn.load_state_dict(policy_dqn.state_dict())
                            step_count = 0
                
                state = new_state

            if current_episode_losses:
                loss_history.append(np.mean(current_episode_losses))
            else:
                loss_history.append(0)

            rewards_per_episode.append(episode_reward)
                        
            if is_training and len(rewards_per_episode) >= window_size:
                current_mean = np.mean(rewards_per_episode[-window_size:])
                
                if current_mean > best_mean_reward:
                    best_mean_reward = current_mean
                    
                    torch.save(policy_dqn.state_dict(), self.MODEL_FILE)
                    
                    log_message = f"{datetime.now().strftime(DATE_FORMAT)}: New best MEAN reward {best_mean_reward:0.2f} (Window: {window_size}) - Model Saved!"
                    print(log_message)
                    with open(self.LOG_FILE, 'a') as file:
                        file.write(log_message + '\n')

            if is_training:
                epsilon = max(epsilon * self.epsilon_decay, self.epsilon_min)
                epsilon_history.append(epsilon)
                
                # if episode_reward > best_reward:
                #     log_message = f"{datetime.now().strftime(DATE_FORMAT)}: New best reward {episode_reward:0.1f} la episodul {episode}"
                #     print(log_message)
                #     with open(self.LOG_FILE, 'a') as file:
                #         file.write(log_message + '\n')
                #     torch.save(policy_dqn.state_dict(), self.MODEL_FILE)
                #     best_reward = episode_reward

                current_time = datetime.now()
                if current_time - last_graph_update_time > timedelta(seconds=10):
                    self.save_graph(rewards_per_episode, epsilon_history, loss_history)
                    last_graph_update_time = current_time

    def optimize(self, mini_batch, policy_dqn, target_dqn):
        states, actions, new_states, rewards, terminations = zip(*mini_batch)

        states = torch.stack(states)
        actions = torch.stack(actions)
        new_states = torch.stack(new_states)

        rewards = torch.stack(rewards)
        terminations = torch.tensor(terminations).float().to(device)

        with torch.no_grad():
            target_q = rewards + (1-terminations) * self.discount_factor * target_dqn(new_states).max(dim=1)[0]
        
        current_q = policy_dqn(states).gather(dim=1, index=actions.unsqueeze(dim=1)).squeeze()
        
        # Compute loss
        loss = self.loss_fn(current_q, target_q)

        # Optimize the model (backpropagation)
        self.optimizer.zero_grad()  # Clear gradients
        loss.backward()             # Compute gradients
        self.optimizer.step()       # Update network parameters i.e. weights and biases

        return loss.item()

    def save_graph(self, rewards_per_episode, epsilon_history, loss_history):
        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 15))

        ax1.set_title("Training Performance")
        ax1.set_ylabel("Reward")
        ax1.plot(rewards_per_episode, alpha=0.3, color='blue', label="Reward per Episode")
        
        if len(rewards_per_episode) >= 50:
            ma = np.convolve(rewards_per_episode, np.ones(50)/50, mode='valid')
            ax1.plot(range(49, len(rewards_per_episode)), ma, color='red', linewidth=2, label="Stability (MA 50)")
        ax1.legend()

        ax2.set_title("Network Convergence")
        ax2.set_ylabel("Mean Squared Error Loss")
        ax2.plot(loss_history, color='green', label="Loss")
        ax2.set_yscale('log')
        ax2.legend()

        ax3.set_title("Exploration Strategy")
        ax3.set_ylabel("Epsilon Value")
        ax3.set_xlabel("Episodes")
        ax3.plot(epsilon_history, color='orange', label="Epsilon")
        ax3.legend()

        plt.tight_layout()
        fig.savefig(self.GRAPH_FILE)
        plt.close(fig)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train or test model.')
    parser.add_argument('hyperparameters', help='')
    parser.add_argument('--train', help='Training mode', action='store_true')
    args = parser.parse_args()

    dqn = Agent(hyperparameter_set=args.hyperparameters)

    if args.train:
        dqn.run(is_training=True)
    else:
        dqn.run(is_training=False, render=True)