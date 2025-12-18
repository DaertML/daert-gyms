import collections
import gymnasium as gym
import numpy as np
import random
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import time

# 1. Custom Gym Wrapper for Delays and Asynchronous Environment Progression
class AsyncDelayedAtariWrapper(gym.Wrapper):
    def __init__(self, env, obs_delay_steps, action_delay_steps, agent_think_time_steps, no_op_action=0):
        super().__init__(env)
        self.obs_delay_steps = obs_delay_steps
        self.action_delay_steps = action_delay_steps
        self.agent_think_time_steps = agent_think_time_steps # New parameter
        self.no_op_action = no_op_action # Default NO_OP action

        # Buffer for observations
        self.observation_buffer = collections.deque(maxlen=self.obs_delay_steps + 1)
        # Queue for actions to be applied to the environment
        self.action_queue = collections.deque(maxlen=self.action_delay_steps + self.agent_think_time_steps + 1)

        # Initialize action queue with no-op actions
        for _ in range(self.action_queue.maxlen):
            self.action_queue.append(self.no_op_action)

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)

        # Fill observation buffer with the initial observation
        self.observation_buffer.clear()
        for _ in range(self.obs_delay_steps + 1):
            self.observation_buffer.append(observation)

        # Reset action queue to all no-ops
        self.action_queue.clear()
        for _ in range(self.action_queue.maxlen):
            self.action_queue.append(self.no_op_action)

        # Return the delayed observation (which is the initial observation at step 0)
        return self.observation_buffer[0], info

    def step(self, agent_action):
        # Enqueue the agent's chosen action. This action will be applied after the action_delay_steps
        # and after the agent_think_time_steps (during which NO_OPs are applied).
        self.action_queue.append(agent_action)
        self.action_queue.popleft() # Remove the oldest action

        # Simulate agent thinking time by applying NO_OPs to the environment
        # and then apply the delayed action.
        total_reward = 0.0
        terminated = False
        truncated = False
        info = {}
        next_observation = None

        # Apply NO_OPs for agent_think_time_steps
        # During this time, the environment progresses but the agent's action isn't yet applied.
        for _ in range(self.agent_think_time_steps):
            # We are always taking an action from the head of the queue
            # and replacing it with a NO_OP for the "thinking" frames.
            # However, the agent's action is *already* in the queue.
            # The correct way to think about this is: for `agent_think_time_steps`
            # the environment should take *some* action, and since the agent
            # hasn't provided a new action for this specific time yet,
            # it defaults to NO_OP, or whatever was already queued before.

            # Here, the simpler approach is to conceptualize that the environment
            # effectively 'skips' ahead by applying NO_OPs.
            # The agent_action supplied is meant for (current time + action_delay_steps + agent_think_time_steps).
            # So, for the immediate 'agent_think_time_steps', we use what's already in the queue,
            # or implicitly, the environment progresses with NO_OPs if the queue were shorter.

            # Let's refine: The agent provides `agent_action`.
            # This action is meant to be applied `action_delay_steps` *after* the current state is observed by the agent.
            # Additionally, during the `agent_think_time_steps`, the environment should run `NO_OP`.

            # This means the `action_to_apply` logic needs to be careful.
            # When `step` is called with `agent_action`, this `agent_action` *is*
            # the action the agent wants to perform. However, this action won't be
            # applied until `action_delay_steps` *future* frames, plus the `agent_think_time_steps`.

            # So, the immediate `step` in the environment should pop the oldest action from `self.action_queue`
            # and append the new `agent_action`.
            # The `agent_think_time_steps` effectively adds to the `action_delay_steps`
            # in terms of when the agent's decision truly impacts the environment.

            # Simplified logic for async:
            # When agent calls step(action), that action is enqueued.
            # We then fast-forward the environment by `agent_think_time_steps`
            # applying NO_OPs, then apply the action from `action_delay_steps` ago.

            # Let's adjust the action_queue logic for clarity
            # We enqueue the agent's new action.
            # The environment will then perform `agent_think_time_steps` of NO_OPs
            # and then `action_delay_steps` of whatever was in the queue (including the agent's action eventually).

            # The current action from the agent is put into the queue.
            # The oldest action is popped and applied.
            # The 'thinking time' means that for 'agent_think_time_steps' frames,
            # the agent *hasn't yet given a new action*.
            # So, the environment needs to run for these `think_time_steps` using NO_OPs.

            # Let's re-think the `step` method:
            # 1. Agent provides `agent_action`.
            # 2. This `agent_action` is meant to be executed after `action_delay_steps` *future* frames.
            # 3. Before that, the environment should run for `agent_think_time_steps` with `NO_OP`.

            # To achieve this:
            # The agent's action effectively gets inserted into the queue at
            # index `action_delay_steps + agent_think_time_steps` from the front.
            # The environment continuously pops from the front.

            # So, the action to be applied right now (for the current environment step)
            # is the one that was decided `action_delay_steps + agent_think_time_steps` frames ago.

            # My original `step` method actually handles this fairly well if we
            # adjust the `action_queue`'s `maxlen`.
            # The `agent_action` is appended, and the oldest is popped.
            # The oldest popped action *is* the one to apply.
            # The `agent_think_time_steps` effectively increases the total "delay"
            # before the agent's specific action is observed by the environment.

            # The `agent_think_time_steps` should mean that `agent_action`
            # is not applied for `agent_think_time_steps` after it's provided.
            # During these `agent_think_time_steps`, the environment applies `self.no_op_action`.

            # This implies multiple `env.step()` calls within our wrapper's `step`.

            # This is the crucial part for asynchronous behavior:
            # We take the agent's action and place it in the queue.
            # Then, we advance the environment for `agent_think_time_steps` using NO_OPs,
            # collecting observations/rewards.
            # After that, we take the action that was actually at the head of the queue
            # (which might be the agent's previous action, or the current one if delays are short)
            # and apply it, then proceed with the normal delay logic.

            # Let's try this refined `step` logic:
            # 1. Agent provides `agent_action`. This action will be used in the future.
            # 2. We first advance the environment `agent_think_time_steps` using `no_op_action`.
            #    During this time, the agent is "thinking".
            # 3. After these "thinking steps", we then take the action that should be
            #    applied from `action_delay_steps` ago from the `action_queue`.

            # This requires careful management of the action_queue and observations.

            # Let's simplify the `AsyncDelayedAtariWrapper`'s `step` method
            # to reflect the agent's action being enqueued, and *then*
            # the environment "fast-forwarding" with NO_OPs.

            # Add agent_action to the queue for future execution
            self.action_queue.append(agent_action)

            # Accumulate rewards and termination status over the "thinking time"
            # and the actual action application.
            total_reward = 0.0
            done = False
            current_obs = None # To store the latest observation from env.step

            # Simulate agent thinking time by applying NO_OPs
            for _ in range(self.agent_think_time_steps):
                action_to_apply_now = self.no_op_action # The environment runs with NO_OPs while agent thinks
                current_obs, reward, terminated, truncated, info = self.env.step(action_to_apply_now)
                total_reward += reward
                done = terminated or truncated
                self.observation_buffer.append(current_obs) # Keep buffer updated

                if done: # If environment terminates during thinking time, stop
                    # Clear out buffer and queue for next reset if episode ends
                    # The delayed obs will be the last one we put into the buffer before done.
                    break

            if not done: # If not done during thinking time, proceed with applying the actual delayed action
                # Get the action to be applied to the environment (from action_delay_steps ago)
                # This action was enqueued `action_delay_steps + agent_think_time_steps` steps ago by the agent.
                action_to_apply_from_queue = self.action_queue.popleft()

                # Step the actual environment with the delayed action
                current_obs, reward, terminated, truncated, info = self.env.step(action_to_apply_from_queue)
                total_reward += reward
                done = terminated or truncated
                self.observation_buffer.append(current_obs)

            # Return the delayed observation (from obs_delay_steps ago)
            # If done, this will be the last valid observation before termination.
            # Otherwise, it's the observation from `obs_delay_steps` frames in the past.
            delayed_observation = self.observation_buffer.popleft() if self.observation_buffer else current_obs

            return delayed_observation, total_reward, done, truncated, info

# 2. Simple Neural Network (DQN-like architecture) - No change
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
        o = self.conv(torch.zeros(1, *shape))
        return int(np.prod(o.size()))

    def forward(self, x):
        conv_out = self.conv(x).view(x.size()[0], -1)
        return self.fc(conv_out)

# 3. Experience Replay Buffer - No change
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

# 4. Agent Training Loop (Simplified Q-learning)
def train_agent(env, net, target_net, optimizer, replay_buffer, device,
                batch_size, gamma, epsilon_start, epsilon_end, epsilon_decay,
                num_episodes, sync_freq, render_during_training=False, render_sleep_time=0.01):

    epsilon = epsilon_start
    rewards_history = []
    episode_durations = []

    for episode in range(num_episodes):
        time.sleep(0.1) # Avoid consuming all CPUs

        state, _ = env.reset()
        state = np.array(state).transpose(2, 0, 1)  # (H, W, C) to (C, H, W) for PyTorch CNN
        total_reward = 0
        done = False
        steps = 0

        while not done:
            if render_during_training:
                env.render()
                time.sleep(render_sleep_time)

            # Epsilon-greedy action selection (agent "thinks" here)
            if random.random() < epsilon:
                action = env.action_space.sample()
            else:
                state_t = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(device) / 255.0
                q_values = net(state_t)
                action = q_values.argmax().item()

            # The `env.step(action)` call now incorporates the "thinking time"
            # where NO_OPs are applied internally by the wrapper.
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            if not done:
                next_state_for_buffer = np.array(next_state).transpose(2, 0, 1)
            else:
                next_state_for_buffer = None

            replay_buffer.push(state, action, reward, next_state_for_buffer, done)
            state = next_state_for_buffer
            total_reward += reward
            steps += 1

            if replay_buffer.len() > batch_size:
                states, actions, rewards, next_states, dones = replay_buffer.sample(batch_size)

                states_t = torch.tensor(states, dtype=torch.float32).to(device) / 255.0
                actions_t = torch.tensor(actions, dtype=torch.long).to(device)
                rewards_t = torch.tensor(rewards, dtype=torch.float32).to(device)
                dones_t = torch.tensor(dones, dtype=torch.bool).to(device)

                q_values = net(states_t).gather(1, actions_t.unsqueeze(-1)).squeeze(-1)

                non_final_mask = ~dones_t
                non_final_next_states = [ns for ns, done_val in zip(next_states, dones) if not done_val] # Use done_val

                next_q_values = torch.zeros(batch_size, device=device)

                if non_final_next_states:
                    non_final_next_states_t = torch.tensor(np.array(non_final_next_states), dtype=torch.float32).to(device) / 255.0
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
    RENDER_DURING_TRAINING = True
    RENDER_SLEEP_TIME = 0.02

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # obs_type = rgb makes it more realistic, returning the contents of the screen
    base_env = gym.make(GAME_NAME,obs_type='rgb', render_mode='human')

    # Apply the asynchronous delayed wrapper
    env = AsyncDelayedAtariWrapper(base_env,
                                   obs_delay_steps=OBS_DELAY,
                                   action_delay_steps=ACTION_DELAY,
                                   agent_think_time_steps=AGENT_THINK_TIME_STEPS,
                                   no_op_action=NO_OP_ACTION)

    input_shape = (3, 210, 160) # Original Atari frame shape (C, H, W)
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

    rewards, durations = train_agent(env, net, target_net, optimizer, replay_buffer, device,
                                     BATCH_SIZE, GAMMA, EPSILON_START, EPSILON_END, EPSILON_DECAY,
                                     NUM_EPISODES, TARGET_SYNC_FREQ, RENDER_DURING_TRAINING, RENDER_SLEEP_TIME)

    print("\nTraining complete!")
    print(f"Average reward over last 10 episodes: {np.mean(rewards[-10:]):.2f}")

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