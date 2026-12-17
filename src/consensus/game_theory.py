# GameTheoryMechanism.py
import numpy as np
import random
from collections import defaultdict, deque

from src.consensus.adaptive import AdaptiveParameterMechanism


def _new_node_history():
    return {
        'last_proposal_step': -1, 'proposal_count': 0, 'selected_count': 0,
        'total_reward': 0, 'decayed_reward': 0, 'inactivity_count': 0,
        'forced_proposal': False,
    }


class GameTheoryMechanism:
    """博弈机制实现类"""

    def __init__(self, total_nodes, base_penalty=10, base_reward=5,
                 inactivity_threshold=10, decay_factor=0.8, adaptive_mechanism=None,
                 proposal_threshold_alpha=1 / 3, proposal_threshold=None,
                 proposer_semantics="M0", proposer_weighting="F0",
                 proposer_weight_cap=2.0, reward_history_decay=0.95,
                 forced_proposals_enabled=True):
        """
        初始化博弈机制

        Args:
            total_nodes: 节点总数
            base_penalty: 基础惩罚值
            base_reward: 基础奖励值
            inactivity_threshold: 不活跃阈值（多少轮不选择出块会受到惩罚）
            decay_factor: 衰减因子，避免奖励过大
        """
        self.total_nodes = total_nodes
        self.base_penalty = base_penalty
        self.base_reward = base_reward
        self.inactivity_threshold = inactivity_threshold
        self.decay_factor = decay_factor
        self.proposal_threshold_alpha = proposal_threshold_alpha
        self.proposal_threshold = proposal_threshold
        if proposer_semantics not in {"M0", "M1"}:
            raise ValueError("proposer_semantics must be M0 or M1")
        self.proposer_semantics = proposer_semantics
        if proposer_weighting not in {"F0", "F1", "F2"}:
            raise ValueError("proposer_weighting must be F0, F1, or F2")
        self.proposer_weighting = proposer_weighting
        self.proposer_weight_cap = proposer_weight_cap
        self.reward_history_decay = reward_history_decay
        self.forced_proposals_enabled = forced_proposals_enabled
        self.selection_probability_records = []

        # 节点历史记录
        self.node_history = defaultdict(_new_node_history)

        # 全局状态记录
        self.global_state_history = deque(maxlen=50)  # 保存最近50个全局状态

        # 添加自适应参数机制
        self.adaptive_mechanism = AdaptiveParameterMechanism()
        self.adaptive_mechanism = None
        # 共识结果记录
        self.consensus_results = deque(maxlen=100)
        self.current_base_reward = base_reward
        self.current_decay_factor = decay_factor
        self.adaptive_mechanism = adaptive_mechanism
        self.current_base_reward = base_reward
        self.current_decay_factor = decay_factor




    def update_node_history(self, node_id, current_step, action, reward):
        """更新节点历史记录"""
        history = self.node_history[node_id]

        if action == 0:  # 选择出块
            history['last_proposal_step'] = current_step
            history['proposal_count'] += 1
            history['inactivity_count'] = 0
            history['forced_proposal'] = False
        else:
            # 更新不活跃计数
            if history['last_proposal_step'] != -1:
                inactivity_period = current_step - history['last_proposal_step']
                history['inactivity_count'] = inactivity_period
            else:
                history['inactivity_count'] += 1

        history['total_reward'] += reward
        history['decayed_reward'] = (
            self.reward_history_decay * history['decayed_reward'] + reward
        )

    def should_force_proposal(self, node_id, current_step):
        """改进强制出块判断逻辑"""
        history = self.node_history[node_id]

        # 如果已经被强制过，本轮不再强制（避免连续强制）
        if history.get('last_forced_step', -1) == current_step - 1:
            return False

        # 动态调整阈值
        dynamic_threshold = self.calculate_dynamic_threshold()

        # 检查不活跃周期
        if history['inactivity_count'] >= dynamic_threshold:
            # 记录强制出块信息
            history['last_forced_step'] = current_step
            history['total_forced'] = history.get('total_forced', 0) + 1

            # print(f"强制出块: 节点 {node_id} 已不活跃 {history['inactivity_count']} 轮")
            return True

        return False


    def calculate_dynamic_threshold(self):
        """基于网络状态动态计算不活跃阈值"""
        if len(self.global_state_history) < 5:
            return self.inactivity_threshold

        # 获取最近的网络状态
        recent_states = list(self.global_state_history)[-5:]

        # 计算平均吞吐量
        avg_throughput = np.mean([state.get('throughput', 0) for state in recent_states])

        # 计算网络健康度
        avg_health = np.mean([state.get('network_health', 0.5) for state in recent_states])

        # 动态调整阈值：网络状态好时阈值较高，状态差时阈值较低
        health_factor = max(0.5, min(2.0, avg_health * 2))
        throughput_factor = max(0.5, min(2.0, avg_throughput * 10))

        dynamic_threshold = int(self.inactivity_threshold * health_factor * throughput_factor)

        return max(5, min(20, dynamic_threshold))  # 限制在5-20轮之间

    def select_proposal_node(self, proposal_nodes, current_step):
        """根据历史奖励值选择出块节点"""
        if not proposal_nodes:
            return None

        # 计算每个提议节点的选择概率
        probabilities = []
        for node_id in proposal_nodes:
            history = self.node_history[node_id]

            reward_signal = (history['decayed_reward']
                             if self.proposer_weighting == "F2"
                             else history['total_reward'])
            base_prob = max(0.1, reward_signal / 100)
            if self.proposer_weighting == "F1":
                base_prob = min(self.proposer_weight_cap, base_prob)

            # 调整因子：近期活跃度低的节点概率更高
            inactivity_bonus = min(2.0, history['inactivity_count'] / 5)

            # 强制出块的节点有更高概率
            force_bonus = 2.0 if history['forced_proposal'] else 1.0

            probability = base_prob * inactivity_bonus * force_bonus
            probabilities.append(probability)

        # 归一化概率
        prob_sum = sum(probabilities)
        if prob_sum == 0:
            # 如果所有概率都为0，平均分配
            probabilities = [1.0 / len(proposal_nodes)] * len(proposal_nodes)
        else:
            probabilities = [p / prob_sum for p in probabilities]

        # 根据概率选择节点
        selected_node = random.choices(proposal_nodes, weights=probabilities)[0]
        self.node_history[selected_node]['selected_count'] += 1
        for node_id, probability in zip(proposal_nodes, probabilities):
            history = self.node_history[node_id]
            reward_signal = (history['decayed_reward']
                             if self.proposer_weighting == "F2"
                             else history['total_reward'])
            self.selection_probability_records.append({
                'node_id': node_id,
                'reward_history': reward_signal,
                'selection_probability': probability,
                'selected': int(node_id == selected_node),
            })
        return selected_node

    def apply_consensus_mechanism(self, actions, current_step, global_state,
                                  eligible_proposers=None):
        """
        修正共识机制，区分自愿出块和强制出块
        """
        # 更新全局状态历史
        self.global_state_history.append(global_state)

        # 分别统计自愿出块和强制出块节点
        voluntary_proposal_nodes = []  # 自愿出块节点
        forced_proposal_nodes = []  # 强制出块节点
        verify_nodes = []
        wait_nodes = []

        # 第一步：识别需要强制出块的节点
        forced_candidates = []
        for node_id in range(self.total_nodes):
            if self.forced_proposals_enabled and self.should_force_proposal(node_id, current_step):
                forced_candidates.append(node_id)
                # 标记为强制出块，但不立即修改动作
                self.node_history[node_id]['forced_proposal'] = True

        # 第二步：统计实际动作（考虑强制出块的影响）
        for i, action in enumerate(actions):
            if i in forced_candidates:
                # 强制出块节点，无论原动作是什么，都视为出块
                forced_proposal_nodes.append(i)
            elif action == 0:  # 自愿出块
                voluntary_proposal_nodes.append(i)
            elif action == 1:  # 验证
                verify_nodes.append(i)
            else:  # 等待
                wait_nodes.append(i)

        raw_voluntary_count = len(voluntary_proposal_nodes)
        forced_empty_pool_nodes = []
        ineligible_voluntary_nodes = []
        if self.proposer_semantics == "M1":
            eligible = set(eligible_proposers or ())
            ineligible_voluntary_nodes = [
                node_id for node_id in voluntary_proposal_nodes if node_id not in eligible
            ]
            forced_empty_pool_nodes = [
                node_id for node_id in forced_proposal_nodes if node_id not in eligible
            ]
            voluntary_proposal_nodes = [
                node_id for node_id in voluntary_proposal_nodes if node_id in eligible
            ]
            forced_proposal_nodes = [
                node_id for node_id in forced_proposal_nodes if node_id in eligible
            ]

        # 第三步：修正阈值判断 - 只统计有资格的自愿出块节点
        total_voluntary_proposers = len(voluntary_proposal_nodes)
        threshold = self.get_proposal_threshold()

        # 机制①：如果自愿出块节点过多，共识失败，但只惩罚自愿出块节点
        if total_voluntary_proposers >= threshold:
            rewards = self.apply_penalty_reward_mechanism(
                voluntary_proposal_nodes,  # 只惩罚自愿出块节点
                forced_proposal_nodes,  # 强制出块节点不惩罚
                verify_nodes,
                wait_nodes
            )

            consensus_info = {
                'step': current_step,
                'voluntary_proposers': total_voluntary_proposers,
                'raw_voluntary_proposers': raw_voluntary_count,
                'ineligible_voluntary_proposers': len(ineligible_voluntary_nodes),
                'forced_proposers': len(forced_proposal_nodes),
                'forced_empty_pool_proposers': len(forced_empty_pool_nodes),
                'consensus_successful': False,
                'reason': 'too_many_voluntary_proposers'
            }
            self.consensus_results.append(consensus_info)

            return None, rewards, False

        # 第四步：正常共识流程 - 从所有出块节点中选择（包括强制出块）
        all_proposal_nodes = voluntary_proposal_nodes + forced_proposal_nodes

        if all_proposal_nodes:
            selected_proposer = self.select_proposal_node(all_proposal_nodes, current_step)

            # 修正奖励计算，区分节点类型
            rewards = self.calculate_consensus_rewards(
                selected_proposer,
                voluntary_proposal_nodes,
                forced_proposal_nodes,
                verify_nodes,
                wait_nodes
            )

            consensus_info = {
                'step': current_step,
                'voluntary_proposers': total_voluntary_proposers,
                'raw_voluntary_proposers': raw_voluntary_count,
                'ineligible_voluntary_proposers': len(ineligible_voluntary_nodes),
                'forced_proposers': len(forced_proposal_nodes),
                'forced_empty_pool_proposers': len(forced_empty_pool_nodes),
                'selected_proposer': selected_proposer,
                'selected_was_forced': selected_proposer in forced_proposal_nodes,
                'consensus_successful': True,
                'reason': 'normal_consensus'
            }
            self.consensus_results.append(consensus_info)

            return selected_proposer, rewards, True
        else:
            # 没有出块节点（理论上不会发生，因为有强制出块机制）
            rewards = {i: self.base_reward * 0.1 for i in range(self.total_nodes)}

            consensus_info = {
                'step': current_step,
                'voluntary_proposers': total_voluntary_proposers,
                'raw_voluntary_proposers': raw_voluntary_count,
                'ineligible_voluntary_proposers': len(ineligible_voluntary_nodes),
                'forced_proposers': 0,
                'forced_empty_pool_proposers': len(forced_empty_pool_nodes),
                'consensus_successful': False,
                'reason': ('no_eligible_proposers'
                           if self.proposer_semantics == "M1" else 'no_proposers')
            }
            self.consensus_results.append(consensus_info)

            return None, rewards, False

    def apply_penalty_reward_mechanism(self, voluntary_proposers, forced_proposers, verifiers, waiters):
        """修正惩罚机制：只惩罚自愿出块节点"""
        rewards = {}

        # 1. 惩罚自愿出块节点（因为他们导致了共识失败）
        penalty = self.base_penalty * 1.2
        for node_id in voluntary_proposers:
            rewards[node_id] = -penalty

        # 2. 强制出块节点不受惩罚（他们是被迫的）
        # 给予基础参与奖励，鼓励他们继续参与
        forced_reward = self.base_reward * 0.3
        for node_id in forced_proposers:
            rewards[node_id] = forced_reward

        # 3. 验证节点获得正常奖励
        verifier_reward = self.base_reward * 0.7
        for node_id in verifiers:
            rewards[node_id] = verifier_reward

        # 4. 等待节点获得基础奖励
        wait_reward = self.base_reward * 0.1
        for node_id in waiters:
            rewards[node_id] = wait_reward

        return rewards

    def get_proposal_threshold(self):
        if self.proposal_threshold is not None:
            return int(self.proposal_threshold)
        return max(2, int(np.floor(self.proposal_threshold_alpha * self.total_nodes)))

    def calculate_consensus_rewards(self, proposer, voluntary_proposers, forced_proposers, verifiers, waiters):
        """修正奖励计算，区分节点类型"""
        rewards = {}

        current_reward = self.current_base_reward
        current_decay = self.current_decay_factor

        # 1. 出块节点奖励（无论是自愿还是强制）
        proposer_reward = current_reward * current_decay
        rewards[proposer] = proposer_reward

        # 2. 未选中的自愿出块节点获得参与奖励
        participation_reward = current_reward * 0.4
        for node_id in voluntary_proposers:
            if node_id != proposer:
                rewards[node_id] = participation_reward

        # 3. 未选中的强制出块节点获得基础奖励
        forced_participation_reward = current_reward * 0.2
        for node_id in forced_proposers:
            if node_id != proposer:
                rewards[node_id] = forced_participation_reward

        # 4. 验证节点奖励
        verifier_reward = current_reward * 0.6
        for node_id in verifiers:
            rewards[node_id] = verifier_reward

        # 5. 等待节点基础奖励
        wait_reward = current_reward * 0.1
        for node_id in waiters:
            rewards[node_id] = wait_reward

        return rewards

    def get_mechanism_stats(self):
        """获取机制统计信息（移除对adaptive_mechanism的引用）"""
        stats = {
            'total_nodes': self.total_nodes,
            'active_proposers': sum(1 for h in self.node_history.values() if h['proposal_count'] > 0),
            'avg_inactivity': np.mean([h['inactivity_count'] for h in self.node_history.values()]),
            'forced_proposals': sum(1 for h in self.node_history.values() if h['forced_proposal']),
            'dynamic_threshold': self.calculate_dynamic_threshold(),
            'proposal_threshold': self.get_proposal_threshold(),
            'proposal_threshold_alpha': self.proposal_threshold_alpha,
            'current_params': {
                'base_reward': self.current_base_reward,
                'base_penalty': self.base_penalty,
                'inactivity_threshold': self.inactivity_threshold,
                'decay_factor': self.current_decay_factor
            }
        }
        return stats
