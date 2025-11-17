# train_dqn.py

import torch
import matplotlib.pyplot as plt
from tqdm import tqdm
import numpy as np

# 从项目其他模块导入必要的组件
import config as cfg
from environment import GraspingEnv
from dqn_agent import DQNAgent


def main():
    """
    项目主训练流程。
    该函数负责初始化环境和智能体，执行训练循环，
    并在训练结束后生成专业的可视化报告。
    """
    # 1. 初始化环境和DQN智能体
    env = GraspingEnv()
    agent = DQNAgent()

    # 用于记录每个回合的奖励，以监控训练效果
    episode_rewards = []

    print("\n--- 开始DQN训练 (根据项目文档) ---")

    # 使用tqdm创建带描述的进度条
    progress_bar = tqdm(range(cfg.NUM_EPISODES), desc="DQN训练中")

    # 2. 开始训练循环
    for i_episode in progress_bar:
        # a. 获取新场景（状态）
        state = env.reset()

        # b. Agent根据当前策略选择一个动作
        action = agent.select_action(state)

        # c. 环境根据动作给出奖励和下一个状态
        # 在我们的单步任务中，next_state为None，done为True
        next_state, reward, done = env.step(action.item())

        # d. 将这次经历(s, a, s', r)存入记忆库
        reward_tensor = torch.tensor([reward], device=cfg.DEVICE, dtype=torch.float32)
        agent.memory.push(state, action, next_state, reward_tensor)

        # e. Agent从记忆库中采样，进行学习（更新Q网络）
        agent.learn()

        # f. 记录当前回合的奖励
        episode_rewards.append(reward)

        # g. 定期更新目标网络 (Target Network)，以稳定训练
        if i_episode % cfg.TARGET_UPDATE_FREQ == 0:
            agent.target_net.load_state_dict(agent.policy_net.state_dict())

        # h. 动态更新进度条的后缀信息，实时显示最近的平均奖励
        if i_episode > 100:
            # 计算最近100个回合的平均奖励
            avg_reward = np.mean(episode_rewards[-100:])
            progress_bar.set_postfix(avg_reward=f'{avg_reward:.3f}')

    print("--- 训练完成 ---")

    # 3. 保存训练好的模型权重
    torch.save(agent.policy_net.state_dict(), cfg.MODEL_SAVE_PATH)
    print(f"模型已保存到: {cfg.MODEL_SAVE_PATH}")

    # 4. 调用专业的可视化函数，生成报告图表
    generate_professional_plot(episode_rewards)


def generate_professional_plot(episode_rewards):
    """
    生成一张专业的、带双Y轴的训练奖励曲线图。

    Args:
        episode_rewards (list): 包含每个回合原始奖励的列表。
    """
    print("\n正在生成双Y轴专业级训练曲线图...")

    # 解决matplotlib中文乱码问题
    try:
        from matplotlib import pyplot as plt
        plt.rcParams['font.sans-serif'] = ['SimHei']  # 使用黑体
        plt.rcParams['axes.unicode_minus'] = False  # 正常显示负号
    except ImportError:
        print("警告: 未安装matplotlib，跳过绘图。请运行 'pip install matplotlib'。")
        return
    except Exception:
        print("警告: 未找到中文字体'SimHei'，图表中的中文可能显示为方块。")

    # 1. 创建画布和第一个坐标轴 (ax1)
    fig, ax1 = plt.subplots(figsize=(15, 8))  # 使用更大的画布

    # 2. 在 ax1 (左Y轴) 上绘制蓝色的原始奖励曲线
    #    我们使用较低的alpha使其更像背景
    ax1.plot(episode_rewards, label='单回合原始奖励', color='deepskyblue', alpha=0.5, zorder=1)
    ax1.set_xlabel('训练回合 (Episode)', fontsize=14)
    ax1.set_ylabel('原始奖励 (Raw Reward)', color='deepskyblue', fontsize=14)
    ax1.tick_params(axis='y', labelcolor='deepskyblue')
    ax1.grid(True, linestyle='--', alpha=0.6)  # 显示主网格

    # 3. 创建第二个坐标轴 (ax2)，它与ax1共享X轴
    ax2 = ax1.twinx()

    # 4. 在 ax2 (右Y轴) 上绘制红色的100回合移动平均奖励曲线
    window_short = 100
    if len(episode_rewards) >= window_short:
        moving_avg_short = np.convolve(episode_rewards, np.ones(window_short) / window_short, mode='valid')
        ax2.plot(np.arange(window_short - 1, len(episode_rewards)), moving_avg_short,
                 label=f'{window_short}回合移动平均', color='red', linewidth=2.5, zorder=3)

    # 5. 在 ax2 (右Y轴) 上绘制紫色的1000回合移动平均奖励曲线，以显示长期趋势
    window_long = 1000
    if len(episode_rewards) >= window_long:
        moving_avg_long = np.convolve(episode_rewards, np.ones(window_long) / window_long, mode='valid')
        ax2.plot(np.arange(window_long - 1, len(episode_rewards)), moving_avg_long,
                 label=f'{window_long}回合移动平均 (长期趋势)', color='purple', linewidth=2.5, linestyle='--', zorder=2)

    # 6. 设置右Y轴的标签和颜色
    ax2.set_ylabel('移动平均奖励 (Smoothed Reward)', color='red', fontsize=14, fontweight='bold')
    ax2.tick_params(axis='y', labelcolor='red')

    # 7.【核心】自动调整右Y轴的范围，以“放大”并凸显上升趋势
    if 'moving_avg_short' in locals():
        y_min = moving_avg_short.min() - 0.05
        y_max = moving_avg_short.max() + 0.05
        ax2.set_ylim(y_min, y_max)

    # 8. 合并两个坐标轴的图例，并放置在最佳位置
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc='upper left', fontsize=12)

    # 9. 设置整个图表的总标题
    plt.title('DQN智能体训练过程分析 (双Y轴)', fontsize=20, fontweight='bold', pad=20)

    # 10. 优化布局并保存为高分辨率图片
    fig.tight_layout()
    save_path = "dqn_training_dual_axes_curve.png"
    plt.savefig(save_path, dpi=300)
    print(f"双Y轴训练曲线图已保存为: {save_path}")

    # 11. 显示图像
    plt.show()


# 当直接运行此脚本时，执行main函数
if __name__ == '__main__':
    main()