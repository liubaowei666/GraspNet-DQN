# dqn_agent.py
import torch
import torch.nn as nn
import torch.optim as optim
import random
import math
from collections import namedtuple, deque

import config as cfg
from model import DQN_Model

# 定义经验回放池中的一个转换单元
Transition = namedtuple('Transition', ('state', 'action', 'next_state', 'reward'))

class ReplayMemory:
    """经验回放池"""
    def __init__(self, capacity):
        self.memory = deque([], maxlen=capacity)

    def push(self, *args):
        self.memory.append(Transition(*args))

    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)

    def __len__(self):
        return len(self.memory)

class DQNAgent:
    def __init__(self):
        # 初始化两个网络：策略网络和目标网络
        self.policy_net = DQN_Model().to(cfg.DEVICE)
        self.target_net = DQN_Model().to(cfg.DEVICE)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval() # 目标网络不进行训练

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=cfg.LEARNING_RATE)
        self.memory = ReplayMemory(cfg.MEMORY_CAPACITY)
        self.steps_done = 0

    def select_action(self, state):
        """根据Epsilon-greedy策略选择动作"""
        sample = random.random()
        # 计算当前的探索率
        eps_threshold = cfg.EPSILON_END + (cfg.EPSILON_START - cfg.EPSILON_END) * \
                        math.exp(-1. * self.steps_done / cfg.EPSILON_DECAY)
        self.steps_done += 1

        if sample > eps_threshold:
            # 利用（Exploitation）：选择Q值最高的动作
            with torch.no_grad():
                state_tensor = torch.tensor(state, dtype=torch.float32, device=cfg.DEVICE).unsqueeze(0)
                action_values = self.policy_net(state_tensor)
                return torch.argmax(action_values).view(1, 1)
        else:
            # 探索（Exploration）：随机选择一个动作
            return torch.tensor([[random.randrange(cfg.NUM_CANDIDATES)]], device=cfg.DEVICE, dtype=torch.long)

    def learn(self):
        """从经验回放池中采样并学习"""
        if len(self.memory) < cfg.BATCH_SIZE:
            return # 记忆库中样本不够，不学习

        transitions = self.memory.sample(cfg.BATCH_SIZE)
        batch = Transition(*zip(*transitions))

        state_batch = torch.stack([torch.from_numpy(s) for s in batch.state]).to(cfg.DEVICE)
        action_batch = torch.cat(batch.action)
        reward_batch = torch.cat(batch.reward)

        # 1. 计算当前Q值: Q(s, a)
        #    模型会输出所有动作的Q值，我们只选择实际执行的那个动作的Q值
        current_q_values = self.policy_net(state_batch).gather(1, action_batch)

        # 2. 计算目标Q值
        #    因为我们的任务是单步的，没有next_state，所以目标Q值就是奖励本身
        target_q_values = reward_batch.unsqueeze(1)

        # 3. 计算损失 (Huber loss更稳健)
        criterion = nn.SmoothL1Loss()
        loss = criterion(current_q_values, target_q_values)

        # 4. 优化模型
        self.optimizer.zero_grad()
        loss.backward()
        # 梯度裁剪，防止梯度爆炸
        torch.nn.utils.clip_grad_value_(self.policy_net.parameters(), 100)
        self.optimizer.step()