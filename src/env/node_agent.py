"""节点智能体 NodeAgent：本地区块链状态、PPO 风格学习、分叉处理。

从原 main.py 抽出。唯一的行为性改动：把原先通过 monkey-patch 注入的
``self.token_agent_id = None`` 直接写进 __init__（等价、且去掉了脆弱的运行时补丁）。
"""
import random
import time
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from src.agents.networks import ConsensusPolicyNetwork, ValueNetwork
from src.config import PPOConfig
from src.enhance.state_enhancer import get_shared_enhancer
from src.env.hashing import (
    calculate_block_hash,
    calculate_merkle_root,
    calculate_transaction_hash,
)


# 3. 节点智能体类
class NodeAgent:
    def __init__(self, node_id, state_dim, action_dim, learning_rate=0.001, use_enhanced_state=True):
        self.node_id = node_id
        self.use_enhanced_state = use_enhanced_state

        # 状态增强器
        if self.use_enhanced_state:
            # 共享单例：所有节点复用同一个 BERT（GPU），避免 n× 加载/占用
            self.state_enhancer = get_shared_enhancer(model_name="bert-base-uncased")
            # 增强后的状态维度 = 原始维度 + BERT嵌入维度
            enhanced_state_dim = state_dim + self.state_enhancer.embedding_dim
        else:
            self.state_enhancer = None
            enhanced_state_dim = state_dim

        self.state_dim = enhanced_state_dim
        self.action_dim = action_dim

        # 策略网络和价值网络
        self.policy_net = ConsensusPolicyNetwork(self.state_dim, action_dim)
        self.value_net = ValueNetwork(self.state_dim)

        # 优化器
        self.policy_optimizer = optim.Adam(self.policy_net.parameters(), lr=learning_rate)
        self.value_optimizer = optim.Adam(self.value_net.parameters(), lr=learning_rate)

        # PPO 超参（来自 PPOConfig）
        self.ppo_epochs = PPOConfig.PPO_EPOCHS
        self.clip_epsilon = PPOConfig.CLIP_EPSILON
        self.entropy_coef = PPOConfig.ENTROPY_COEF
        self.normalize_advantage = PPOConfig.NORMALIZE_ADVANTAGE
        self.min_buffer = PPOConfig.MIN_BUFFER
        self.batch_size = PPOConfig.BATCH_SIZE

        # 可选 LR 调度（默认关闭，仅加实现）
        if PPOConfig.USE_LR_SCHEDULE:
            self.policy_scheduler = optim.lr_scheduler.ExponentialLR(
                self.policy_optimizer, gamma=PPOConfig.LR_SCHEDULE_GAMMA)
            self.value_scheduler = optim.lr_scheduler.ExponentialLR(
                self.value_optimizer, gamma=PPOConfig.LR_SCHEDULE_GAMMA)
        else:
            self.policy_scheduler = None
            self.value_scheduler = None

        # 最近一次更新的诊断信息（ratio 分布等），供 sanity-check 读取
        self.last_update_stats = None

        # 经验回放缓冲区
        self.memory = deque(maxlen=10000)

        # 本地区块链状态
        self.blockchain = []
        self.transaction_pool = []
        self.neighbor_nodes = []

        # 初始化缺失的属性
        self.last_active_step = 0
        self.exploration_rate = 0.1
        self.new_block = None
        self.current_step = 0

        # 添加强制出块相关属性
        self.forced_to_propose = False
        self.consecutive_inactive_rounds = 0
        # 添加分叉相关属性
        self.fork_detected = False
        self.last_successful_update = 0
        self.receive_probability = 1  # 可配置的接收概率
        self.missing_blocks = []  # 记录缺失的区块

        # 对应的代币智能体ID（原先由 integrate_token_agents 通过 monkey-patch 注入）
        self.token_agent_id = None

    def update_global_context(self, global_context, reception_draw=None):
        """为节点更新全局上下文信息，包含概率性接收和分叉处理"""
        self.global_context = global_context

        # 获取全局的最新区块链
        finalized_blocks = global_context.get('finalized_blocks', [])
        if not finalized_blocks:
            return

        # 概率性接收共识结果
        draw = np.random.random() if reception_draw is None else reception_draw
        if draw < self.receive_probability:
            self.successful_consensus_update(finalized_blocks)
        else:
            self.failed_consensus_update(finalized_blocks)

    def successful_consensus_update(self, finalized_blocks):
        """成功接收共识结果"""
        global_chain_length = len(finalized_blocks)
        local_chain_length = len(self.blockchain)

        # 如果本地链为空，直接同步
        if local_chain_length == 0:
            self.blockchain = finalized_blocks.copy()
            # print(f"节点{self.node_id} 初始化同步区块链，长度: {len(self.blockchain)}")
            return

        # 检查是否发生分叉
        if self.detect_fork(finalized_blocks):
            # print(f"节点{self.node_id} 最长链同步")
            self.resolve_fork(finalized_blocks)
        else:
            # 正常同步缺失的区块
            self.sync_missing_blocks(finalized_blocks)

        self.fork_detected = False
        self.last_successful_update = self.current_step

    def failed_consensus_update(self, finalized_blocks):
        """接收共识结果失败"""
        # 记录缺失的区块信息
        if finalized_blocks:
            latest_block = finalized_blocks[-1]
            self.missing_blocks.append({
                'block': latest_block,
                'step': self.current_step,
                'global_chain_length': len(finalized_blocks)
            })

        # 限制缺失区块记录数量
        if len(self.missing_blocks) > 10:
            self.missing_blocks = self.missing_blocks[-10:]

    def detect_fork(self, finalized_blocks):
        """检测是否发生分叉"""
        if len(self.blockchain) == 0 or len(finalized_blocks) == 0:
            return False

        # 检查最新区块是否一致
        local_latest = self.blockchain[-1]
        global_latest = finalized_blocks[-1]

        # 如果哈希不同，说明发生分叉
        if local_latest.get('hash') != global_latest.get('hash'):
            return True

        return False

    def resolve_fork(self, finalized_blocks):
        """解决分叉，切换到最长链"""
        if len(finalized_blocks) == 0:
            return

        # 找到共同祖先
        common_ancestor_index = self.find_common_ancestor(finalized_blocks)

        if common_ancestor_index >= 0:
            # 从共同祖先之后开始替换
            new_chain = finalized_blocks[:common_ancestor_index + 1] + \
                        finalized_blocks[common_ancestor_index + 1:]

            # 验证新链的连续性
            if self.validate_chain_continuity(new_chain):
                old_length = len(self.blockchain)
                self.blockchain = new_chain

        else:
            # 没有共同祖先，完全替换
            if self.validate_chain_continuity(finalized_blocks):
                self.blockchain = finalized_blocks.copy()

    def find_common_ancestor(self, finalized_blocks):
        """找到两个链的共同祖先"""
        max_check = min(len(self.blockchain), len(finalized_blocks))

        for i in range(max_check):
            local_block = self.blockchain[i]
            global_block = finalized_blocks[i]

            if local_block.get('hash') == global_block.get('hash'):
                return i

        return -1  # 没有共同祖先

    def validate_chain_continuity(self, chain):
        """验证区块链的连续性"""
        if len(chain) <= 1:
            return True

        for i in range(1, len(chain)):
            current_block = chain[i]
            previous_block = chain[i - 1]

            if current_block.get('previous_hash') != previous_block.get('hash'):
                return False

        return True

    def sync_missing_blocks(self, finalized_blocks):
        """同步缺失的区块"""
        local_length = len(self.blockchain)
        global_length = len(finalized_blocks)

        if local_length >= global_length:
            return  # 本地链已经是最新的

        # 检查连续性
        if local_length > 0:
            local_tip = self.blockchain[-1]
            next_global_block = finalized_blocks[local_length]

            if next_global_block.get('previous_hash') != local_tip.get('hash'):
                self.resolve_fork(finalized_blocks)
                return

        # 添加缺失的区块
        missing_blocks = finalized_blocks[local_length:]
        for block in missing_blocks:
            self.blockchain.append(block.copy())

    def get_local_state(self, global_context=None):
        """获取局部状态观察"""
        # 状态特征：交易池深度、最近出块时间、网络延迟估计
        tx_pool_size = len(self.transaction_pool)
        time_since_last_block = self.get_time_since_last_block()
        network_health = self.estimate_network_health()

        base_state = np.array([tx_pool_size, time_since_last_block, network_health])

        # 如果使用增强状态并且提供了全局上下文
        if self.use_enhanced_state and global_context is not None:
            try:
                enhanced_state = self.enhance_with_global_context(base_state, global_context)
                return torch.FloatTensor(enhanced_state)
            except Exception as e:
                print(f"状态增强失败，使用基础状态: {e}")
                return torch.FloatTensor(base_state)
        else:
            return torch.FloatTensor(base_state)

    def enhance_with_global_context(self, base_state, global_context):
        """使用全局上下文增强状态"""
        try:
            base_state = np.array(base_state, dtype=np.float32)
            if self.use_enhanced_state and self.state_enhancer is not None:
                # 调用LMStateEnhancer进行状态增强
                enhanced_state = self.state_enhancer.enhance_state(
                    numerical_state=base_state,
                    textual_context=global_context
                )
                return enhanced_state
            else:
                # 不使用增强状态，只拼接基础特征
                global_features = [
                    global_context.get('blockchain_length', 0),
                    global_context.get('throughput', 0),
                    global_context.get('network_health', 0.5)
                ]
                global_features = np.array(global_features, dtype=np.float32)
                return np.concatenate([base_state, global_features])
        except Exception as e:
            print(f"状态增强失败: {e}, 使用基础状态")
            # 失败时返回基础状态
            return base_state

        # return enhanced_state

    def get_time_since_last_block(self):
        """获取距上次出块的时间"""
        if not self.blockchain:
            return 100  # 初始值，表示很久没有出块
        # 简化实现：返回区块链长度相关的值
        return len(self.blockchain) * 10

    def estimate_network_health(self):
        """估计网络健康状况"""
        if not self.neighbor_nodes:
            return 0.5  # 默认值

        active_neighbors = sum(1 for _ in self.neighbor_nodes)  # 简化
        return min(1.0, active_neighbors / 5.0)  # 假设最多5个邻居

    def get_current_time(self):
        """获取当前时间（模拟）"""
        return self.last_active_step

    def choose_action(self, state, exploration=True, forced_action=None):
        """根据状态选择动作"""
        if forced_action is not None:
            return forced_action

        if self.forced_to_propose:
            self.forced_to_propose = False
            return 0

        if exploration and random.random() < self.exploration_rate:
            return random.randint(0, self.action_dim - 1)

        with torch.no_grad():
            action_probs = self.policy_net(state)
            action = torch.multinomial(action_probs, 1).item()
        return action

    def update_inactivity_status(self, current_step, last_action):
        """更新不活跃状态"""
        if last_action == 0:  # 如果选择了出块
            self.consecutive_inactive_rounds = 0
        else:
            self.consecutive_inactive_rounds += 1

        # 检查是否需要强制出块（这里可以接入环境的博弈机制）
        if self.consecutive_inactive_rounds >= 10:  # 示例阈值
            self.forced_to_propose = True

    def execute_action(self, action):
        """执行选择的动作"""
        # 更新最后活跃步数
        self.last_active_step += 1

        if action == 0:  # 提议新区块
            self.propose_block()
        elif action == 1:  # 验证并投票
            self.validate_and_vote()
        elif action == 2:  # 等待并收集信息
            self.wait_and_collect()
        # 可以定义更多动作...

    def propose_block(self):
        """提议新区块逻辑（添加哈希计算）"""
        if len(self.transaction_pool) > 0:
            # 从交易池选择交易创建新区块
            transactions = self.select_transactions_for_block()

            # 计算前一个区块的哈希
            previous_hash = "0"  # 创世区块的前一个哈希为0
            if self.blockchain:
                previous_hash = self.blockchain[-1].get('hash', '0')

            # 计算Merkle根
            merkle_root = calculate_merkle_root(transactions)

            new_block = {
                'index': len(self.blockchain),
                'previous_hash': previous_hash,
                'timestamp': getattr(self, 'block_clock', time.time)(),
                'validator': self.node_id,
                'transactions': transactions,
                'merkle_root': merkle_root,
                'nonce': 0  # 简单实现，实际中可能需要工作量证明
            }

            # 计算区块哈希
            new_block['hash'] = calculate_block_hash(new_block)

            # 为每个交易添加哈希
            for tx in new_block['transactions']:
                tx['tx_hash'] = calculate_transaction_hash(tx)

            # 标记有新区块需要广播
            self.new_block = new_block
            # 添加到本地区块链
            self.blockchain.append(new_block)

    def select_transactions_for_block(self):
        """从交易池选择交易（添加哈希计算）"""
        max_tx_per_block = 10
        selected_tx = self.transaction_pool[:max_tx_per_block]

        # 为每个交易添加哈希（如果还没有）
        for tx in selected_tx:
            if 'tx_hash' not in tx:
                tx['tx_hash'] = calculate_transaction_hash(tx)

        # 从交易池移除已选择的交易
        self.transaction_pool = self.transaction_pool[max_tx_per_block:]
        return selected_tx

    def validate_and_vote(self):
        """验证并投票（简化实现）"""
        # 验证逻辑...
        pass

    def wait_and_collect(self):
        """等待并收集信息"""
        # 节点选择暂时不行动，观察网络状态
        pass

    def store_experience(self, state, action, reward, next_state, done):
        """存储经验到回放缓冲区"""
        self.memory.append((state, action, reward, next_state, done))

    # 类级计数器：对前 N 次 learn() 调用打印 ratio 诊断（sanity-check 用）。
    # 默认取自 PPOConfig.DEBUG_RATIO_UPDATES；脚本可在运行前覆写此值。
    _debug_ratio_remaining = PPOConfig.DEBUG_RATIO_UPDATES

    def learn(self, gamma=None):
        """从经验中学习——真正的 clipped PPO 更新。

        修复点（针对原实现 ratio≡1 的退化）：
        1) 在策略更新开始前，用**当前** θ 对 minibatch 的 (s,a) 计算并缓存 old log-prob
           （torch.no_grad + detach），这 K 个 epoch 内保持不变；
        2) 跑 K 个 epoch，每个 epoch 用**当前** θ 重算 new log-prob（带梯度），
           ratio = exp(new_logp − old_logp)，套 clip 目标
           min(ratio·Â, clip(ratio, 1−ε, 1+ε)·Â)；
        3) 第 1 个 epoch ratio 恒为 1（θ 未变），随后各 epoch 因 θ 更新而偏离，clip 偶尔触发。

        entropy bonus 与 LR 调度由 PPOConfig 控制，默认关闭。
        """
        if gamma is None:
            gamma = PPOConfig.GAMMA

        if len(self.memory) < self.min_buffer:  # 小批量学习
            return

        # 随机采样经验
        batch = random.sample(self.memory, min(self.batch_size, len(self.memory)))
        states, actions, rewards, next_states, dones = zip(*batch)

        states = torch.stack(states)                  # [B, state_dim]
        actions = torch.LongTensor(actions)           # [B]
        rewards = torch.FloatTensor(rewards)          # [B]
        next_states = torch.stack(next_states)        # [B, state_dim]
        dones = torch.BoolTensor(dones)               # [B]

        # 1) 计算固定的优势与价值目标（单步 TD），以及缓存的 old log-prob
        with torch.no_grad():
            values = self.value_net(states).squeeze(-1)            # [B]
            next_values = self.value_net(next_states).squeeze(-1)  # [B]
            targets = rewards + gamma * next_values * (~dones)     # [B]
            advantages = targets - values                          # [B]
            if self.normalize_advantage and advantages.numel() > 1:
                advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

            old_dist = torch.distributions.Categorical(self.policy_net(states))
            old_log_probs = old_dist.log_prob(actions).detach()    # [B]，K 个 epoch 内不变
            # 下限保护：避免 ε-greedy 采到的极低概率动作使 ratio 暴涨到 1e4 量级
            old_log_probs = old_log_probs.clamp(min=PPOConfig.LOG_PROB_FLOOR)

        eps = self.clip_epsilon
        epoch_stats = []

        # 2) K 个 epoch 的 PPO 更新
        for _ in range(self.ppo_epochs):
            # 策略：用当前 θ 重算 new log-prob（带梯度）
            dist = torch.distributions.Categorical(self.policy_net(states))
            new_log_probs = dist.log_prob(actions)                 # [B]
            entropy = dist.entropy().mean()

            ratio = torch.exp(new_log_probs - old_log_probs)       # [B]
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1 - eps, 1 + eps) * advantages
            policy_loss = -torch.min(surr1, surr2).mean() - self.entropy_coef * entropy

            self.policy_optimizer.zero_grad()
            policy_loss.backward()
            nn.utils.clip_grad_norm_(self.policy_net.parameters(), PPOConfig.GRAD_CLIP_NORM)
            self.policy_optimizer.step()

            # 价值：对固定 targets 做回归（每个 epoch 重算）
            value_pred = self.value_net(states).squeeze(-1)
            value_loss = nn.MSELoss()(value_pred, targets)
            self.value_optimizer.zero_grad()
            value_loss.backward()
            nn.utils.clip_grad_norm_(self.value_net.parameters(), PPOConfig.GRAD_CLIP_NORM)
            self.value_optimizer.step()

            # 记录该 epoch 的 ratio 诊断
            with torch.no_grad():
                clip_frac = ((ratio - 1.0).abs() > eps).float().mean().item()
                epoch_stats.append({
                    'policy_loss': policy_loss.item(),
                    'value_loss': value_loss.item(),
                    'ratio_mean': ratio.mean().item(),
                    'ratio_std': ratio.std(unbiased=False).item(),
                    'ratio_min': ratio.min().item(),
                    'ratio_max': ratio.max().item(),
                    'clip_fraction': clip_frac,
                    'entropy': entropy.item(),
                })

        # 可选 LR 调度
        if self.policy_scheduler is not None:
            self.policy_scheduler.step()
            self.value_scheduler.step()

        self.last_update_stats = epoch_stats

        # sanity-check：打印前若干次更新的 ratio 分布
        if NodeAgent._debug_ratio_remaining > 0:
            NodeAgent._debug_ratio_remaining -= 1
            print(f"[PPO ratio sanity] node={self.node_id} "
                  f"(epochs of one learn() call):")
            for k, s in enumerate(epoch_stats):
                print(f"    epoch {k}: ratio mean={s['ratio_mean']:.4f} "
                      f"std={s['ratio_std']:.4f} "
                      f"min={s['ratio_min']:.4f} max={s['ratio_max']:.4f} "
                      f"clip_frac={s['clip_fraction']:.3f} "
                      f"entropy={s['entropy']:.4f}")

        return {
            key: float(np.mean([epoch[key] for epoch in epoch_stats]))
            for key in epoch_stats[0]
        }
