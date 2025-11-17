# environment.py
import random
import numpy as np
import config as cfg


class GraspingEnv:
    """
    模拟的抓取环境 (严格遵循项目文档定义)
    """

    def __init__(self):
        self.num_candidates = cfg.NUM_CANDIDATES
        self.num_features = cfg.NUM_FEATURES_PER_CANDIDATE

    def _generate_single_candidate(self, i):
        """生成一个候选抓取的所有特征"""
        return {
            'id': i,
            'objectness': random.uniform(0.7, 1.0),
            'score': random.uniform(0.5, 1.0),
            'tolerance': random.uniform(0.0, 0.1),  # τ
            'width': random.uniform(0.02, 0.1),
            'depth': random.uniform(0.01, 0.05),
            'angle': random.uniform(-np.pi / 2, np.pi / 2),
        }

    def reset(self):
        """
        开始一个新回合，生成一个新的场景（状态）。
        状态是所有K个候选抓取特征的拼接。
        """
        self.candidates = [self._generate_single_candidate(i) for i in range(self.num_candidates)]

        state_features = []
        for cand in self.candidates:
            # 特征归一化 (非常重要)
            normalized_tolerance = min(cand['tolerance'] / cfg.TAU_0, 1.0)  # τ̃
            normalized_width = cand['width'] / 0.1
            normalized_depth = cand['depth'] / 0.05
            normalized_angle = cand['angle'] / (np.pi / 2)

            features = [
                cand['objectness'],
                cand['score'],
                normalized_tolerance,
                normalized_width,
                normalized_depth,
                normalized_angle
            ]
            state_features.extend(features)

        return np.array(state_features, dtype=np.float32)

    def step(self, action: int):
        """
        执行一个动作（选择一个抓取），并根据文档中的公式计算奖励。
        """
        if not (0 <= action < len(self.candidates)):
            raise ValueError("无效的动作索引")

        chosen_grasp = self.candidates[action]
        s = chosen_grasp['score']
        tau = chosen_grasp['tolerance']

        # --- 模拟 Succ (成功) 和 Coll (碰撞) ---
        # 这是一个简化的模拟：一个好的抓取（高score，高tolerance）有更大概率成功且不碰撞
        # 在真实物理环境中，这将由传感器或物理引擎给出
        prob_succ = s * (tau / 0.1)  # 简化的成功概率
        prob_coll = (1 - s) * (1 - (tau / 0.1))  # 简化的碰撞概率

        Succ = 1 if random.random() < prob_succ else 0
        Coll = 1 if random.random() < prob_coll and Succ == 0 else 0

        # --- 计算奖励 r (严格按照公式) ---
        tau_tilde = min(tau / cfg.TAU_0, 1.0)  # τ̃

        # 文档中的公式似乎笔误，τ̃是归一化后的tolerance，不应再除以L_max
        # 我们假设 l̃ 就是 τ̃
        l_tilde = tau_tilde

        # 移动代价项
        move_cost = cfg.LAMBDA_MOVE * (1 - Coll) * (cfg.ALPHA * s + cfg.BETA * l_tilde)

        # 最终奖励
        reward = cfg.KAPPA_1 * Succ - cfg.LAMBDA_COLL * Coll - move_cost

        # 在这个单步任务中，执行动作后回合就结束了
        done = True
        next_state = None  # 没有下一个状态

        return next_state, reward, done