
import collections
import gymnasium as gym
import numpy as np
import random
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import time

# 1. Custom Gym Wrapper for Delays
class DelayedAtariWrapper(gym.Wrapper):
    def __init__(self, env, obs_delay_steps, action_delay_steps):
        super().__init__(env)
        self.obs_delay_steps = obs_delay_steps
        self.action_delay_steps = action_delay_steps

        # Buffer for observations
        self.observation_buffer = collections.deque(maxlen=self.obs_delay_steps + 1)
        # Queue for actions
        self.action_queue = collections.deque(maxlen=self.action_delay_steps + 1)

        # Initialize action queue with no-op actions
        # Assuming action 0 is usually 'no-op' in Atari environments
        # You might need to adjust this based on the specific game's action space
        for _ in range(self.action_delay_steps + 1):
            self.action_queue.append(0) # Action 0 as a placeholder (e.g., no-op)

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)

        # Fill observation buffer with the initial observation
        self.observation_buffer.clear()
        for _ in range(self.obs_delay_steps + 1):
            self.observation_buffer.append(observation)

        # Reset action queue to all no-ops
        self.action_queue.clear()
        for _ in range(self.action_delay_steps + 1):
            self.action_queue.append(0)

        # Return the delayed observation (which is the initial observation at step 0)
        return self.observation_buffer[0], info # obs_delay_steps steps in the past

    def step(self, action):
        # Enqueue the current action
        self.action_queue.append(action)

        # Get the action to be applied to the environment (from action_delay_steps ago)
        action_to_apply = self.action_queue.popleft()

        # Step the actual environment
        next_observation, reward, terminated, truncated, info = self.env.step(action_to_apply)

        # Add the new observation to the buffer
        self.observation_buffer.append(next_observation)

        # Return the delayed observation (from obs_delay_steps ago)
        # Note: If obs_delay_steps is 0, this is equivalent to self.observation_buffer[-1]
        delayed_observation = self.observation_buffer.popleft()

        return delayed_observation, reward, terminated, truncated, info

# 2. Simple Neural Network (DQN-like architecture)
class DQN(nn.Module):
    def __init__(self, input_shape, n_actions):
        super().__init__()
        # Common CNN architecture for Atari from Mnih et al. (2013)
        self.conv = nn.Sequential(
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
        conv_out = self.conv(x).view(x.size()[0], -1)
        return self.fc(conv_out)

# 3. Experience Replay Buffer
class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def len(self):
        return len(self.buffer)

    def sample(self, batch_size):
        # Unpack the sampled experiences
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        # Convert to numpy arrays where possible
        states_np = np.array(states)
        actions_np = np.array(actions)
        rewards_np = np.array(rewards, dtype=np.float32)
        dones_np = np.array(dones, dtype=bool)

        # next_states might contain None, so we return it as a list/tuple
        # The training loop will handle filtering out None values
        return states_np, actions_np, rewards_np, next_states, dones_np # next_states is now a tuple of elements

# 4. Agent Training Loop (Simplified Q-learning)
def train_agent(env, net, target_net, optimizer, replay_buffer, device,
                batch_size, gamma, epsilon_start, epsilon_end, epsilon_decay,
                num_episodes, sync_freq, render_during_training=False, render_sleep_time=0.01):

    epsilon = epsilon_start
    rewards_history = []
    episode_durations = []

    for episode in range(num_episodes):
        # this sleep will avoid consuming all CPUs
        time.sleep(0.1)

        state, _ = env.reset()
        # Initial state needs to be transposed for CNN
        state = np.array(state).transpose(2, 0, 1)  # (H, W, C) to (C, H, W) for PyTorch CNN
        total_reward = 0
        done = False
        steps = 0

        while not done:
            # Render the environment if enabled
            if render_during_training:
                env.render()
                time.sleep(render_sleep_time) # Small delay to make rendering visible

            # Epsilon-greedy action selection
            if random.random() < epsilon:
                action = env.action_space.sample()
            else:
                state_t = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(device) / 255.0 # Ensure float32
                q_values = net(state_t)
                action = q_values.argmax().item()

            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            # Prepare next_state for storage: None if episode ended, otherwise transpose
            if not done:
                next_state_for_buffer = np.array(next_state).transpose(2, 0, 1)
            else:
                next_state_for_buffer = None # Store None if episode is done

            replay_buffer.push(state, action, reward, next_state_for_buffer, done)
            state = next_state_for_buffer # Update current state for the next step of the episode
            total_reward += reward
            steps += 1

            # Perform a training step if enough samples are in the replay buffer
            if replay_buffer.len() > batch_size:
                states, actions, rewards, next_states, dones = replay_buffer.sample(batch_size)

                states_t = torch.tensor(states, dtype=torch.float32).to(device) / 255.0 # Ensure float32
                actions_t = torch.tensor(actions, dtype=torch.long).to(device)
                rewards_t = torch.tensor(rewards, dtype=torch.float32).to(device)
                dones_t = torch.tensor(dones, dtype=torch.bool).to(device)

                # Compute Q-values for current states
                q_values = net(states_t).gather(1, actions_t.unsqueeze(-1)).squeeze(-1)

                # --- Handle next_states for target Q-value calculation ---
                # Filter out None values from next_states and get their indices
                non_final_mask = ~dones_t
                non_final_next_states = [ns for ns, done in zip(next_states, dones) if not done]

                next_q_values = torch.zeros(batch_size, device=device) # Initialize with zeros for terminal states

                if non_final_next_states: # Only compute if there are non-final next states
                    # Stack and convert non-final next states to tensor
                    non_final_next_states_t = torch.tensor(np.array(non_final_next_states), dtype=torch.float32).to(device) / 255.0
                    next_q_values[non_final_mask] = target_net(non_final_next_states_t).max(1)[0].detach() # Use detach()

                # Compute expected Q-values
                expected_q_values = rewards_t + gamma * next_q_values

                # Compute loss and update network
                loss = nn.functional.mse_loss(q_values, expected_q_values) # No detach here for q_values, it's the prediction
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        # Decay epsilon
        epsilon = max(epsilon_end, epsilon - epsilon_decay)

        # Sync target network
        if episode % sync_freq == 0:
            target_net.load_state_dict(net.state_dict())

        rewards_history.append(total_reward)
        episode_durations.append(steps)
        print(f"Episode {episode + 1}: Total Reward = {total_reward}, Steps = {steps}, Epsilon = {epsilon:.4f}")

    return rewards_history, episode_durations


# Main execution
if __name__ == "__main__":
    # --- Configuration ---
    GAME_NAME = "PongNoFrameskip-v4"  # Use NoFrameskip for precise control
    OBS_DELAY = 4  # Observation from 4 frames ago (typical for frame stacking, but here it's real delay)
    ACTION_DELAY = 2 # Action applied 2 frames later
    REPLAY_BUFFER_CAPACITY = 10000
    BATCH_SIZE = 32
    GAMMA = 0.99
    EPSILON_START = 1.0
    EPSILON_END = 0.01
    EPSILON_DECAY = 1e-5 # Decay per episode
    LEARNING_RATE = 1e-4
    NUM_EPISODES = 500
    TARGET_SYNC_FREQ = 10 # Update target network every N episodes
    RENDER_DURING_TRAINING = True
    RENDER_SLEEP_TIME = 0.02

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Create the base Atari environment
    #base_env = gym.make(GAME_NAME, render_mode='rgb_array')
    base_env = gym.make(GAME_NAME, render_mode='human')

    # Apply the delayed wrapper
    env = DelayedAtariWrapper(base_env, obs_delay_steps=OBS_DELAY, action_delay_steps=ACTION_DELAY)

    # Preprocess the observation space for the neural network
    # Atari observations are typically (210, 160, 3) or (105, 80, 3) after initial resize.
    # We'll assume a common preprocessing step: grayscale and resize to (84, 84).
    # Since the wrapper deals with the raw images, the CNN will handle the processing.
    # For simplicity, we'll assume the input to the NN will be (C, H, W).
    # If you were stacking frames, C would be 4, but for this example, we're taking one delayed frame.
    input_shape = (3, 210, 160) # Original Atari frame shape (C, H, W)
    n_actions = env.action_space.n

    # Initialize networks
    net = DQN(input_shape, n_actions).to(device)
    target_net = DQN(input_shape, n_actions).to(device)
    target_net.load_state_dict(net.state_dict())
    target_net.eval() # Target network is not trained directly

    optimizer = optim.Adam(net.parameters(), lr=LEARNING_RATE)
    replay_buffer = ReplayBuffer(REPLAY_BUFFER_CAPACITY)

    print(f"Training agent on {GAME_NAME} with Observation Delay: {OBS_DELAY} steps, Action Delay: {ACTION_DELAY} steps")

    # Run training
    rewards, durations = train_agent(env, net, target_net, optimizer, replay_buffer, device,
                                     BATCH_SIZE, GAMMA, EPSILON_START, EPSILON_END, EPSILON_DECAY,
                                     NUM_EPISODES, TARGET_SYNC_FREQ)

    print("\nTraining complete!")
    print(f"Average reward over last 10 episodes: {np.mean(rewards[-10:]):.2f}")

    # Optional: Visualize training progress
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

    env.close()
