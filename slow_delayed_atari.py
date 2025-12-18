import collections
import gymnasium as gym
import numpy as np
import random
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import time
import gc # Import garbage collection module

# 1. Custom Gym Wrapper for Delays (No change needed here for memory)
class DelayedAtariWrapper(gym.Wrapper):
    def __init__(self, env, obs_delay_steps, action_delay_steps):
        super().__init__(env)
        self.obs_delay_steps = obs_delay_steps
        self.action_delay_steps = action_delay_steps

        self.observation_buffer = collections.deque(maxlen=self.obs_delay_steps + 1)
        self.action_queue = collections.deque(maxlen=self.action_delay_steps + 1)

        for _ in range(self.action_delay_steps + 1):
            self.action_queue.append(0)

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        self.observation_buffer.clear()
        for _ in range(self.obs_delay_steps + 1):
            self.observation_buffer.append(observation)
        self.action_queue.clear()
        for _ in range(self.action_delay_steps + 1):
            self.action_queue.append(0)
        return self.observation_buffer[0], info

    def step(self, action):
        self.action_queue.append(action)
        action_to_apply = self.action_queue.popleft()
        next_observation, reward, terminated, truncated, info = self.env.step(action_to_apply)
        self.observation_buffer.append(next_observation)
        delayed_observation = self.observation_buffer.popleft()
        return delayed_observation, reward, terminated, truncated, info

# 2. Simple Neural Network (DQN-like architecture)
class DQN(nn.Module):
    def __init__(self, input_shape, n_actions):
        super().__init__()
        self.conv = nn.Sequential(
            # Input channel should be input_shape[0]
            nn.Conv2d(input_shape[0], 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU()
        )
        conv_out_size = self._get_conv_out(input_shape)
        self.fc = nn.Sequential(
            nn.Linear(conv_out_size, 512),
            nn.ReLU(),
            nn.Linear(512, n_actions)
        )

    def _get_conv_out(self, shape):
        o = self.conv(torch.zeros(1, *shape))
        return int(np.prod(o.size()))

    def forward(self, x):
        # x is expected to be already normalized [0,1] or [0,255] and float32
        conv_out = self.conv(x).view(x.size()[0], -1)
        return self.fc(conv_out)

# 3. Experience Replay Buffer (Store raw uint8 frames to save memory)
class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def len(self):
        return len(self.buffer)

    def push(self, state, action, reward, next_state, done):
        # Store state as uint8 numpy array to save memory
        # state and next_state_for_buffer are already numpy arrays in train_agent
        # If they were float32 tensors, they'd need .cpu().numpy().astype(np.uint8)
        self.buffer.append((state.astype(np.uint8) if state is not None else None,
                            action,
                            reward,
                            next_state.astype(np.uint8) if next_state is not None else None,
                            done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states_list, dones = zip(*batch)

        # Convert back to numpy arrays. Note: states_np will be uint8.
        states_np = np.array(states)
        actions_np = np.array(actions)
        rewards_np = np.array(rewards, dtype=np.float32)
        dones_np = np.array(dones, dtype=bool)

        # next_states_list might contain None
        return states_np, actions_np, rewards_np, next_states_list, dones_np

# 4. Agent Training Loop (Enhanced Memory Management)
def train_agent(env, net, target_net, optimizer, replay_buffer, device,
                batch_size, gamma, epsilon_start, epsilon_end, epsilon_decay,
                num_episodes, sync_freq, render_during_training=False, render_sleep_time=0.01):

    epsilon = epsilon_start
    rewards_history = []
    episode_durations = []

    for episode in range(num_episodes):
        state, _ = env.reset()
        # Initial state needs to be transposed for CNN from (H, W, C) to (C, H, W)
        # Store as uint8 directly to match buffer push
        state = np.array(state).transpose(2, 0, 1).astype(np.uint8)
        total_reward = 0
        done = False
        steps = 0

        while not done:
            if render_during_training:
                env.render()
                time.sleep(render_sleep_time)

            # Epsilon-greedy action selection
            if random.random() < epsilon:
                action = env.action_space.sample()
            else:
                # Create a temporary tensor for action selection (no grad)
                with torch.no_grad():
                    # Convert numpy uint8 to float32 tensor and normalize here
                    state_t = torch.from_numpy(state).to(device).float() / 255.0
                    q_values = net(state_t)
                    action = q_values.argmax().item()
                # Explicitly delete temporary tensors to free memory
                del state_t, q_values
                if device.type == 'cuda':
                    torch.cuda.empty_cache()


            next_state_raw, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            if not done:
                # Transpose and convert to uint8 for storage
                next_state_for_buffer = np.array(next_state_raw).transpose(2, 0, 1).astype(np.uint8)
            else:
                next_state_for_buffer = None

            replay_buffer.push(state, action, reward, next_state_for_buffer, done)
            state = next_state_for_buffer # Update current state for the next step of the episode
            total_reward += reward
            steps += 1

            # Perform a training step if enough samples are in the replay buffer
            if replay_buffer.len() > batch_size:
                states_np, actions, rewards, next_states_list, dones = replay_buffer.sample(batch_size)

                # Convert sampled numpy arrays (uint8) to float32 tensors and normalize
                states_t = torch.from_numpy(states_np).to(device).float() / 255.0
                actions_t = torch.tensor(actions, dtype=torch.long).to(device)
                rewards_t = torch.tensor(rewards, dtype=torch.float32).to(device)
                dones_t = torch.tensor(dones, dtype=torch.bool).to(device)

                # Compute Q-values for current states
                q_values = net(states_t).gather(1, actions_t.unsqueeze(-1)).squeeze(-1)

                non_final_mask = ~dones_t
                # Only convert non-final next states to tensor
                non_final_next_states_np = np.array([ns for ns, done_flag in zip(next_states_list, dones) if not done_flag])

                next_q_values = torch.zeros(batch_size, device=device) # Initialize with zeros

                if non_final_next_states_np.shape[0] > 0:
                    with torch.no_grad(): # Target network calculations don't need gradients
                        # Convert numpy uint8 to float32 tensor and normalize
                        non_final_next_states_t = torch.from_numpy(non_final_next_states_np).to(device).float() / 255.0
                        next_q_values[non_final_mask] = target_net(non_final_next_states_t).max(1)[0]
                        # Explicitly delete temporary target tensor
                        del non_final_next_states_t
                # No detach() needed here explicitly, as it's within no_grad()

                expected_q_values = rewards_t + gamma * next_q_values

                loss = nn.functional.mse_loss(q_values, expected_q_values)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                # --- Aggressive Memory Deallocation ---
                # Delete all tensors and numpy arrays used in this batch step
                del states_np, actions, rewards, next_states_list, dones
                del states_t, actions_t, rewards_t, dones_t
                del q_values, non_final_mask, non_final_next_states_np, next_q_values, expected_q_values, loss

                # Clear CUDA cache if applicable
                if device.type == 'cuda':
                    torch.cuda.empty_cache()
                # Force Python's garbage collector
                gc.collect()

        # Decay epsilon
        epsilon = max(epsilon_end, epsilon - epsilon_decay)

        # Sync target network (less frequent, so memory impact is minimal here)
        if episode % sync_freq == 0:
            target_net.load_state_dict(net.state_dict())
            if device.type == 'cuda': # Also clear cache after target sync
                torch.cuda.empty_cache()

        rewards_history.append(total_reward)
        episode_durations.append(steps)
        print(f"Episode {episode + 1}: Total Reward = {total_reward}, Steps = {steps}, Epsilon = {epsilon:.4f}")

    return rewards_history, episode_durations

# Main execution
if __name__ == "__main__":
    # --- Configuration ---
    GAME_NAME = "PongNoFrameskip-v4"
    OBS_DELAY = 4
    ACTION_DELAY = 2
    REPLAY_BUFFER_CAPACITY = 10000 # Keep this reasonable. 10k raw frames is ~100MB.
    BATCH_SIZE = 32
    GAMMA = 0.99
    EPSILON_START = 1.0
    EPSILON_END = 0.01
    EPSILON_DECAY = 1e-5
    LEARNING_RATE = 1e-4
    NUM_EPISODES = 500
    TARGET_SYNC_FREQ = 10

    # --- Rendering Configuration ---
    RENDER_DURING_TRAINING = True
    RENDER_SLEEP_TIME = 0.02

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    base_env = gym.make(GAME_NAME, render_mode='human')
    env = DelayedAtariWrapper(base_env, obs_delay_steps=OBS_DELAY, action_delay_steps=ACTION_DELAY)

    # Input shape is (C, H, W) for CNN, with 3 channels for RGB
    input_shape = (3, 210, 160)
    n_actions = env.action_space.n

    net = DQN(input_shape, n_actions).to(device)
    target_net = DQN(input_shape, n_actions).to(device)
    target_net.load_state_dict(net.state_dict())
    target_net.eval()

    optimizer = optim.Adam(net.parameters(), lr=LEARNING_RATE)
    replay_buffer = ReplayBuffer(REPLAY_BUFFER_CAPACITY)

    print(f"Training agent on {GAME_NAME} with Observation Delay: {OBS_DELAY} steps, Action Delay: {ACTION_DELAY} steps")

    rewards, durations = train_agent(env, net, target_net, optimizer, replay_buffer, device,
                                     BATCH_SIZE, GAMMA, EPSILON_START, EPSILON_END, EPSILON_DECAY,
                                     NUM_EPISODES, TARGET_SYNC_FREQ,
                                     render_during_training=RENDER_DURING_TRAINING,
                                     render_sleep_time=RENDER_SLEEP_TIME)

    print("\nTraining complete!")
    print(f"Average reward over last 10 episodes: {np.mean(rewards[-10:]):.2f}")

    env.close()

    import matplotlib.pyplot as plt
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(rewards)
    plt.title('Total Reward per Episode')
    plt.xlabel('Episode')
    plt.ylabel('Total Reward')

    plt.subplot(1, 2, 2)
    plt.plot(durations)
    plt.title('Episode Duration (Steps)')
    plt.xlabel('Episode')
    plt.ylabel('Steps')
    plt.tight_layout()
    plt.show()
