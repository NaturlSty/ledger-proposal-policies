"""最小冒烟测试：证明 src/ 重构后核心训练管线仍可端到端跑通。

设计为"立刻能跑"：
- 5 个节点、数值特征（use_enhanced_state=False，不加载 BERT、不联网）；
- 1 个 episode、几步；固定随机种子。

运行：
    python -m tests.test_smoke
或：
    pytest tests/test_smoke.py
"""
import random

import numpy as np
import torch

from src.env.blockchain_env import BlockchainEnvironment
from src.train.trainer import train_marl_consensus


def _seed(seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def test_env_step_runs():
    """环境能初始化并推进若干步，返回结构正确。"""
    _seed(0)
    env = BlockchainEnvironment(num_nodes=5, transaction_rate=5, use_enhanced_state=False)
    state = env.reset()
    assert isinstance(state, dict)
    assert state["blockchain_length"] == 0

    for _ in range(10):
        actions = [random.randint(0, 2) for _ in range(env.num_nodes)]
        next_state, rewards, done = env.step(actions)

    assert len(rewards) == env.num_nodes
    assert isinstance(next_state["throughput"], float)
    assert 0.0 <= next_state["fork_rate"] <= 1.0


def test_training_loop_runs():
    """完整训练循环（不含 token/LLM/BERT）跑通一个小回合。"""
    _seed(0)
    env = BlockchainEnvironment(num_nodes=5, transaction_rate=5, use_enhanced_state=False)
    nodes, episode_rewards, performance_metrics, adaptation_stats = train_marl_consensus(
        num_episodes=1,
        num_steps_per_episode=8,
        num_nodes=5,
        transaction_rate=5,
        use_enhanced_state=False,
        environment=env,
    )
    assert len(nodes) == 5
    assert len(episode_rewards) == 1
    assert len(performance_metrics) == 1
    for key in ("throughput", "success_rate", "fork_rate"):
        assert key in performance_metrics[0]
    print("SMOKE OK:", performance_metrics[0])


if __name__ == "__main__":
    test_env_step_runs()
    test_training_loop_runs()
    print("\n[OK] smoke test passed / 冒烟测试通过")
