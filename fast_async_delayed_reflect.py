import collections
import gymnasium as gym
import numpy as np
import random
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import time
import cv2 # For image processing
import matplotlib.pyplot as plt # For the final plots

# --- Visual Distortion Helper Functions (unchanged) ---
def add_static_noise(image_np, noise_intensity=10):
    """Adds random static noise to the image."""
    noisy_image = image_np.astype(np.float32)
    noise = np.random.normal(0, noise_intensity, image_np.shape).astype(np.float32)
    noisy_image = noisy_image + noise
    return np.clip(noisy_image, 0, 255).astype(np.uint8)

def add_rolling_shutter_effect(image_np, max_shift=5):
    """Simulates a basic rolling shutter by shifting rows."""
    distorted_image = np.copy(image_np)
    h, w, c = image_np.shape
    for i in range(h):
        shift = int(max_shift * (i / h))
        distorted_image[i, :] = np.roll(distorted_image[i, :], shift, axis=0)
    return distorted_image

def add_screen_glare(image_np, glare_intensity=0.5, glare_radius_factor=0.1):
    """Adds a subtle, localized bright spot to simulate screen glare/reflection."""
    glare_image = np.zeros_like(image_np, dtype=np.float32)
    h, w, c = image_np.shape

    center_x = random.randint(w // 4, 3 * w // 4)
    center_y = random.randint(h // 4, 3 * h // 4)
    radius = int(min(h, w) * glare_radius_factor)

    for y in range(max(0, center_y - radius), min(h, center_y + radius)):
        for x in range(max(0, center_x - radius), min(w, center_x + radius)):
            dist_sq = (x - center_x)**2 + (y - center_y)**2
            if dist_sq < radius**2:
                alpha = 1.0 - (dist_sq / (radius**2))
                glare_image[y, x, :] = 255.0 * alpha * glare_intensity

    blended_image = image_np.astype(np.float32) + glare_image
    return np.clip(blended_image, 0, 255).astype(np.uint8)

def apply_all_distortions_single_image(image_np_chw):
    """
    Applies a series of visual distortions to a single image.
    Expects input image to be in (C, H, W) format, converts to (H, W, C) for processing,
    and converts back to (C, H, W).
    """
    # Convert from (C, H, W) to (H, W, C) for OpenCV-like processing
    img_hwc = image_np_chw.transpose(1, 2, 0)

    # Apply distortions
    img_hwc = add_static_noise(img_hwc, noise_intensity=random.uniform(5, 15))
    img_hwc = add_rolling_shutter_effect(img_hwc, max_shift=random.randint(1, 3))
    img_hwc = add_screen_glare(img_hwc, glare_intensity=random.uniform(0.3, 0.7), glare_radius_factor=random.uniform(0.05, 0.15))

    # Convert back to (C, H, W) and return
    return img_hwc.transpose(2, 0, 1)

def apply_all_distortions_batch(images_batch_np):
    """
    Applies a series of visual distortions to a batch of images.
    Expects input images to be in (B, C, H, W) format, converts to (B, H, W, C) for processing,
    and converts back to (B, C, H, W).
    """
    distorted_batch = []
    # Convert from (B, C, H, W) to (B, H, W, C) for OpenCV-like processing
    images_batch_hwc = images_batch_np.transpose(0, 2, 3, 1)

    for img_hwc in images_batch_hwc:
        # Apply distortions sequentially
        img_hwc = add_static_noise(img_hwc, noise_intensity=random.uniform(5, 15))
        img_hwc = add_rolling_shutter_effect(img_hwc, max_shift=random.randint(1, 3))
        img_hwc = add_screen_glare(img_hwc, glare_intensity=random.uniform(0.3, 0.7), glare_radius_factor=random.uniform(0.05, 0.15))
        distorted_batch.append(img_hwc)

    # Convert back to (B, C, H, W) and return
    return np.array(distorted_batch).transpose(0, 3, 1, 2)

# 1. Custom Gym Wrapper for Delays and Asynchronous Environment Progression (unchanged)
class AsyncDelayedAtariWrapper(gym.Wrapper):
    def __init__(self, env, obs_delay_steps, action_delay_steps, agent_think_time_steps, no_op_action=0):
        super().__init__(env)
        self.obs_delay_steps = obs_delay_steps
        self.action_delay_steps = action_delay_steps
        self.agent_think_time_steps = agent_think_time_steps
        self.no_op_action = no_op_action

        self.observation_buffer = collections.deque(maxlen=self.obs_delay_steps + 1)
        self.action_queue = collections.deque(maxlen=self.action_delay_steps + 1)

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        self.observation_buffer.clear()
        for _ in range(self.obs_delay_steps + 1):
            self.observation_buffer.append(observation)
        self.action_queue.clear()
        for _ in range(self.action_queue.maxlen):
            self.action_queue.append(self.no_op_action)
        return self.observation_buffer[0], info

    def step(self, agent_action):
        self.action_queue.append(agent_action)
        total_reward = 0.0
        terminated = False
        truncated = False
        info = {}
        current_obs = None

        for _ in range(self.agent_think_time_steps):
            current_obs, reward, terminated, truncated, info = self.env.step(self.no_op_action)
            total_reward += reward
            self.observation_buffer.append(current_obs)
            if terminated or truncated:
                break

        if not (terminated or truncated):
            action_to_apply_from_queue = self.action_queue.popleft()
            current_obs, reward, terminated, truncated, info = self.env.step(action_to_apply_from_queue)
            total_reward += reward
            self.observation_buffer.append(current_obs)

        delayed_observation = self.observation_buffer[0] if self.observation_buffer else current_obs
        return delayed_observation, total_reward, terminated, truncated, info

# 2. Simple Neural Network (DQN-like architecture) (unchanged, with .contiguous() fix)
class DQN(nn.Module):
    def __init__(self, input_shape, n_actions):
        super().__init__()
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
        o = self.conv(torch.zeros(1, *shape)).contiguous()
        return int(np.prod(o.size()))

    def forward(self, x):
        conv_out = self.conv(x).contiguous().view(x.size()[0], -1)
        return self.fc(conv_out)

# 3. Experience Replay Buffer (unchanged)
class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def len(self):
        return len(self.buffer)

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        states_np = np.array(states)
        actions_np = np.array(actions)
        rewards_np = np.array(rewards, dtype=np.float32)
        dones_np = np.array(dones, dtype=bool)
        return states_np, actions_np, rewards_np, next_states, dones_np

# 4. Agent Training Loop (Modified for distorted rendering)
def train_agent(env, net, target_net, optimizer, replay_buffer, device,
                batch_size, gamma, epsilon_start, epsilon_end, epsilon_decay,
                num_episodes, sync_freq, render_during_training=False, render_sleep_time=0.01):

    epsilon = epsilon_start
    rewards_history = []
    episode_durations = []

    # Create a window for the distorted view
    if render_during_training:
        cv2.namedWindow("Agent's Distorted View", cv2.WINDOW_NORMAL)
        # Resize if default window is too large or too small
        cv2.resizeWindow("Agent's Distorted View", 320, 240) # Example size, adjust as needed

    for episode in range(num_episodes):
        state, _ = env.reset()
        state = np.array(state).transpose(2, 0, 1)  # (H, W, C) to (C, H, W) for PyTorch CNN
        total_reward = 0
        done = False
        steps = 0

        while not done:
            # Render the original environment view (what a human would see)
            # if render_during_training and env.render_mode == 'human':
            #     env.render()
            #     # No sleep here, sleep after distorted view to sync
            
            # --- Render Agent's Distorted View ---
            if render_during_training:
                # Apply distortions to the current state (C, H, W) for display
                # Note: `state` here is the *delayed* observation from the wrapper
                distorted_display_state = apply_all_distortions_single_image(state)
                
                # Convert from (C, H, W) to (H, W, C) for OpenCV display
                distorted_display_state_hwc = distorted_display_state.transpose(1, 2, 0)
                
                cv2.imshow("Agent's Distorted View", distorted_display_state_hwc)
                
                # Wait for a key press for a short duration
                key = cv2.waitKey(int(render_sleep_time * 1000)) # Convert seconds to ms
                if key == ord('q'): # Press 'q' to quit rendering (and the program)
                    print("Quitting rendering...")
                    render_during_training = False # Stop rendering for future steps
                    cv2.destroyAllWindows() # Close the window

            # Epsilon-greedy action selection
            if random.random() < epsilon:
                action = env.action_space.sample()
            else:
                state_t = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(device) / 255.0
                q_values = net(state_t)
                action = q_values.argmax().item()

            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            if not done:
                next_state_for_buffer = np.array(next_state).transpose(2, 0, 1)
            else:
                next_state_for_buffer = np.zeros_like(state) 

            replay_buffer.push(state, action, reward, next_state_for_buffer, done)
            state = next_state_for_buffer # Update state for next iteration
            total_reward += reward
            steps += 1

            if replay_buffer.len() > batch_size:
                states, actions, rewards, next_states_raw, dones = replay_buffer.sample(batch_size)

                # --- Apply distortions to states and next_states for agent's learning ---
                # `states` are already (B, C, H, W)
                distorted_states_np = apply_all_distortions_batch(states)

                non_final_next_states_indices = np.where(~dones)[0]
                non_final_next_states_filtered = np.array([next_states_raw[i] for i in non_final_next_states_indices])
                
                if non_final_next_states_filtered.shape[0] > 0:
                    distorted_non_final_next_states_np = apply_all_distortions_batch(non_final_next_states_filtered)
                else:
                    distorted_non_final_next_states_np = np.array([]) 

                states_t = torch.tensor(distorted_states_np, dtype=torch.float32).to(device) / 255.0
                actions_t = torch.tensor(actions, dtype=torch.long).to(device)
                rewards_t = torch.tensor(rewards, dtype=torch.float32).to(device)
                dones_t = torch.tensor(dones, dtype=torch.bool).to(device)

                q_values = net(states_t).gather(1, actions_t.unsqueeze(-1)).squeeze(-1)

                non_final_mask = ~dones_t
                next_q_values = torch.zeros(batch_size, device=device)

                if distorted_non_final_next_states_np.shape[0] > 0:
                    non_final_next_states_t = torch.tensor(distorted_non_final_next_states_np, dtype=torch.float32).to(device) / 255.0
                    next_q_values[non_final_mask] = target_net(non_final_next_states_t).max(1)[0].detach()

                expected_q_values = rewards_t + gamma * next_q_values
                loss = nn.functional.mse_loss(q_values, expected_q_values)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        epsilon = max(epsilon_end, epsilon - epsilon_decay)

        if episode % sync_freq == 0:
            target_net.load_state_dict(net.state_dict())

        rewards_history.append(total_reward)
        episode_durations.append(steps)
        print(f"Episode {episode + 1}: Total Reward = {total_reward}, Steps = {steps}, Epsilon = {epsilon:.4f}")
    
    if render_during_training: # Close window at end of training if still open
        cv2.destroyAllWindows()

    return rewards_history, episode_durations


# Main execution
if __name__ == "__main__":
    # --- Configuration ---
    GAME_NAME = "PongNoFrameskip-v4"
    OBS_DELAY = 4      # Observation from 4 frames ago
    ACTION_DELAY = 2   # Agent's action is applied 2 frames after it's decided
    AGENT_THINK_TIME_STEPS = 5 # Environment advances 5 steps with NO_OP while agent "thinks"
    NO_OP_ACTION = 0   # Action 0 is typically NO_OP in Atari

    REPLAY_BUFFER_CAPACITY = 10000
    BATCH_SIZE = 32
    GAMMA = 0.99
    EPSILON_START = 1.0
    EPSILON_END = 0.01
    EPSILON_DECAY = 1e-5
    LEARNING_RATE = 1e-4
    NUM_EPISODES = 500
    TARGET_SYNC_FREQ = 10
    RENDER_DURING_TRAINING = True # Set to True to see both normal and distorted views
    RENDER_SLEEP_TIME = 0.02 # Adjust if rendering is too fast/slow

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # obs_type = rgb makes it more realistic, returning the contents of the screen
    # render_mode='human' means a window will pop up
    base_env = gym.make(GAME_NAME, obs_type='rgb', render_mode='human') # Keep this for the human view

    # Apply the asynchronous delayed wrapper
    env = AsyncDelayedAtariWrapper(base_env,
                                   obs_delay_steps=OBS_DELAY,
                                   action_delay_steps=ACTION_DELAY,
                                   agent_think_time_steps=AGENT_THINK_TIME_STEPS,
                                   no_op_action=NO_OP_ACTION)

    input_shape = (env.observation_space.shape[2], # Channels
                   env.observation_space.shape[0], # Height
                   env.observation_space.shape[1]) # Width
    n_actions = env.action_space.n

    net = DQN(input_shape, n_actions).to(device)
    target_net = DQN(input_shape, n_actions).to(device)
    target_net.load_state_dict(net.state_dict())
    target_net.eval()

    optimizer = optim.Adam(net.parameters(), lr=LEARNING_RATE)
    replay_buffer = ReplayBuffer(REPLAY_BUFFER_CAPACITY)

    print(f"Training agent on {GAME_NAME} with:")
    print(f"  Observation Delay: {OBS_DELAY} steps")
    print(f"  Action Delay: {ACTION_DELAY} steps")
    print(f"  Agent Think Time (NO_OPs): {AGENT_THINK_TIME_STEPS} steps")
    print("  Visual distortions applied to agent's observations during training (and rendered).")

    rewards, durations = train_agent(env, net, target_net, optimizer, replay_buffer, device,
                                     BATCH_SIZE, GAMMA, EPSILON_START, EPSILON_END, EPSILON_DECAY,
                                     NUM_EPISODES, TARGET_SYNC_FREQ, RENDER_DURING_TRAINING, RENDER_SLEEP_TIME)

    print("\nTraining complete!")
    print(f"Average reward over last 10 episodes: {np.mean(rewards[-10:]):.2f}")

    # Ensure all OpenCV windows are destroyed after plots if they weren't explicitly closed by 'q'
    cv2.destroyAllWindows()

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