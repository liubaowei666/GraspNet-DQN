# config.py
import torch

# --- 环境与候选抓取配置 ---
NUM_CANDIDATES: int = 10         # K: 候选抓取数量
# 每个抓取的特征数量 (objectness, score, tolerance, width, depth, angle)
NUM_FEATURES_PER_CANDIDATE: int = 6

# --- 奖励函数参数 (严格按照文档) ---
KAPPA_1: float = 1.0             # κ₁: 成功奖励系数 (设为1)
LAMBDA_COLL: float = 0.2         # λ_coll: 碰撞惩罚系数
LAMBDA_MOVE: float = 0.1         # λ_move: 移动代价系数
ALPHA: float = 0.5               # α: score 的权重
BETA: float = 0.5                # β: tolerance 的权重
TAU_0: float = 0.05              # τ₀: 归一化用的基准 tolerance (m)

# --- 模型配置 ---
INPUT_SIZE: int = NUM_CANDIDATES * NUM_FEATURES_PER_CANDIDATE
HIDDEN_LAYER_1: int = 256
HIDDEN_LAYER_2: int = 128

# --- DQN 训练超参数 ---
NUM_EPISODES: int = 10000        # 训练的总回合数
BATCH_SIZE: int = 256
GAMMA: float = 0.99              # 折扣因子
EPSILON_START: float = 1.0       # 初始探索率 (从完全探索开始)
EPSILON_END: float = 0.01        # 最终探索率
EPSILON_DECAY: int = 2000        # 探索率衰减的速度
TARGET_UPDATE_FREQ: int = 20     # 目标网络更新频率
MEMORY_CAPACITY: int = 20000     # 经验回放池的容量
LEARNING_RATE: float = 0.001

# --- 运行环境 ---
DEVICE: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_SAVE_PATH: str = "dqn_grasp_selector_final.pth"

print("DQN项目配置(根据文档)加载成功...")
print(f"将使用设备: {DEVICE}")