# model.py
import torch.nn as nn
import config as cfg

class DQN_Model(nn.Module):
    """
    用于DQN的深度Q网络。
    输入: 状态
    输出: 每个离散动作的Q值
    """
    def __init__(self):
        super(DQN_Model, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(cfg.INPUT_SIZE, cfg.HIDDEN_LAYER_1),
            nn.ReLU(),
            nn.Linear(cfg.HIDDEN_LAYER_1, cfg.HIDDEN_LAYER_2),
            nn.ReLU(),
            nn.Linear(cfg.HIDDEN_LAYER_2, cfg.NUM_CANDIDATES)
        )
        print("DQN模型(根据文档)初始化完成。")

    def forward(self, x):
        return self.network(x)