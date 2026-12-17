"""区块链环境模拟器 BlockchainEnvironment。

从原 main.py 抽出，逻辑保持不变。
"""
import json
import numpy as np

from src.config import AdaptiveParameterConfig
from src.consensus.adaptive import AdaptiveParameterMechanism
from src.consensus.controller_versions import CONTROLLER_V2, resolve_controller_spec
from src.consensus.game_theory import GameTheoryMechanism
from src.env.hashing import calculate_transaction_hash
from src.env.node_agent import NodeAgent
from src.metrics import (
    ConsistencyLifecycleTracker,
    METRIC_VERSION,
    ForkEventTracker,
    consistency_checkpoint,
    normalized_replica_divergence,
    tip_disagreement_prevalence,
)


# 4. 区块链环境模拟器
class BlockchainEnvironment:
    def __init__(self, num_nodes, transaction_rate=10, use_enhanced_state=True,
                 adaptive_enabled=True,
                 base_reward=20, base_penalty=2, inactivity_threshold=10, decay_factor=0.8,
                 target_throughput=None, heterogeneous_precv=False,
                 controller_version=CONTROLLER_V2, controller_success_signal=None,
                 controller_logging=True, proposal_threshold_alpha=1 / 3,
                 proposal_threshold=None, proposer_semantics="M0",
                 uniform_receive_probability=0.95, proposer_weighting="F0",
                 proposer_weight_cap=2.0, reward_history_decay=0.95,
                 forced_proposals_enabled=True, attack_spec=None,
                 conflict_attack_enabled=False, conflict_attack_interval=10,
                 node_receive_probabilities=None):
        self.num_nodes = num_nodes
        self.use_enhanced_state = use_enhanced_state
        # 异质接收概率开关：True => 启用 {0.95,0.85,0.75,0.60,0.50} 五档（RQ5）；
        # 默认 False => 统一 0.95（向后兼容 RQ1–4 的可复现性）。
        self.heterogeneous_precv = heterogeneous_precv
        self.uniform_receive_probability = uniform_receive_probability
        self.node_receive_probabilities = (
            list(node_receive_probabilities)
            if node_receive_probabilities is not None else None
        )
        if (self.node_receive_probabilities is not None and
                len(self.node_receive_probabilities) != num_nodes):
            raise ValueError("node_receive_probabilities must contain one value per node")
        if (self.node_receive_probabilities is not None and
                any(not 0.0 <= float(value) <= 1.0
                    for value in self.node_receive_probabilities)):
            raise ValueError("node reception probabilities must be in [0, 1]")
        self.proposer_semantics = proposer_semantics
        self.attack_spec = attack_spec
        self.conflict_attack_enabled = conflict_attack_enabled
        self.conflict_attack_interval = conflict_attack_interval
        # 自适应机制开关：False => 全程固定初始博弈参数，不调用 adapt_parameters（用于自适应消融）
        self.adaptive_enabled = adaptive_enabled
        self.controller_spec = resolve_controller_spec(
            controller_version, controller_success_signal
        )
        self.controller_version = self.controller_spec['version']
        self.controller_success_signal = self.controller_spec['success_signal']
        # 基础状态维度为3（增加了资源利用率）
        base_state_dim = 3  # 基础状态维度

        self.nodes = [NodeAgent(i, base_state_dim, action_dim=3,
                               use_enhanced_state=use_enhanced_state)
                     for i in range(num_nodes)]
        self.transaction_rate = transaction_rate
        self.current_step = 0
        self.lifetime_step = 0
        self.finalized_blocks = []
        self.pending_transactions = []
        self.transaction_counter = 0
        self.source_nonces = {}
        self.canonical_transaction_registry = {}
        self.conflict_attempts = 0
        self.conflicts_detected = 0
        self.conflicts_rejected = 0
        self.dual_finalization_count = 0
        self.round_finalization_history = []
        self.forced_selected_attempts = 0
        self.forced_selected_successes = 0
        self.forced_selected_stale_rejections = 0
        self.mechanism_successes_in_episode = 0
        self.fork_event_tracker = ForkEventTracker()
        self.consistency_lifecycle_tracker = ConsistencyLifecycleTracker()
        self.fork_onset_rounds = 0
        self.last_consistency_checkpoints = {}
        self.last_finalization_failure_reason = None
        self.stale_parent_rejections = 0
        self.canonical_continuity_violations = 0
        self.last_step_metrics = {}

        # 博弈机制使用自适应参数。
        # 初始博弈参数可定制（默认 20/2/10/0.8 = 历史构造初值；OFF-200 基线用 ON 饱和终点）。
        # target_throughput 可覆盖（新 per-round 口径下需按规模重标定，避免 gap 钉死在 ±0.7）。
        self.adaptive_mechanism = AdaptiveParameterMechanism(
            target_throughput_override=target_throughput,
            logging_enabled=controller_logging,
        )
        self.game_theory = GameTheoryMechanism(
            total_nodes=num_nodes,
            base_penalty=base_penalty,
            base_reward=base_reward,
            inactivity_threshold=inactivity_threshold,
            decay_factor=decay_factor,
            adaptive_mechanism=self.adaptive_mechanism,
            proposal_threshold_alpha=proposal_threshold_alpha,
            proposal_threshold=proposal_threshold,
            proposer_semantics=proposer_semantics,
            proposer_weighting=proposer_weighting,
            proposer_weight_cap=proposer_weight_cap,
            reward_history_decay=reward_history_decay,
            forced_proposals_enabled=forced_proposals_enabled,
        )
        self.proposal_threshold_alpha = proposal_threshold_alpha
        self.configure_node_network_conditions()

    def generate_transactions(self):
        """生成新交易"""
        # 基于交易率决定生成多少交易
        num_new_tx = max(1, int(np.random.poisson(self.transaction_rate * 0.1)))  # 每步生成

        new_transactions = []
        for _ in range(num_new_tx):
            transaction = {
                'tx_id': f"tx_{self.transaction_counter}",
                'timestamp': self.current_step,
                'sender': np.random.randint(0, 1000),
                'receiver': np.random.randint(0, 1000),
                'amount': np.random.uniform(0.1, 10.0),
                'fee': np.random.uniform(0.001, 0.01),
            }
            transaction['source_id'] = transaction['sender']
            nonce = self.source_nonces.get(transaction['source_id'], 0)
            transaction['nonce'] = nonce
            self.source_nonces[transaction['source_id']] = nonce + 1
            new_transactions.append(transaction)
            self.transaction_counter += 1

        if (self.conflict_attack_enabled and self.current_step > 0 and
                self.current_step % self.conflict_attack_interval == 0):
            source_id = f"conflict_source_{self.current_step}"
            nonce = self.current_step
            common = {
                'source_id': source_id, 'nonce': nonce, 'sender': source_id,
                'amount': 5.0, 'fee': 0.001, 'timestamp': self.current_step,
            }
            for suffix, receiver in (("a", "victim_a"), ("b", "victim_b")):
                transaction = {
                    **common, 'tx_id': f"conflict_{self.current_step}_{suffix}",
                    'receiver': receiver,
                }
                new_transactions.append(transaction)
                self.transaction_counter += 1
            self.conflict_attempts += 1

        return new_transactions

    def distribute_transactions_to_nodes(self, transactions):
        """将交易分发给各节点"""
        for tx in transactions:
            # 每个交易有一定概率被每个节点接收
            for node in self.nodes:
                if np.random.random() < 0.8:  # 80%概率节点收到该交易
                    # 检查交易是否已存在
                    if not any(existing_tx.get('tx_id') == tx['tx_id']
                               for existing_tx in node.transaction_pool):
                        node.transaction_pool.append(tx.copy())

    def reset(self):
        """Reset episode-local state while preserving learning/controller state."""
        self.current_step = 0
        self.finalized_blocks = []
        self.pending_transactions = []
        self.mechanism_successes_in_episode = 0
        self.fork_event_tracker = ForkEventTracker()
        self.consistency_lifecycle_tracker = ConsistencyLifecycleTracker()
        self.fork_onset_rounds = 0
        self.last_consistency_checkpoints = {}
        self.last_finalization_failure_reason = None
        self.stale_parent_rejections = 0
        self.canonical_continuity_violations = 0
        self.last_step_metrics = {}
        self.canonical_transaction_registry = {}
        self.conflict_attempts = 0
        self.conflicts_detected = 0
        self.conflicts_rejected = 0
        self.dual_finalization_count = 0
        self.round_finalization_history = []
        self.forced_selected_attempts = 0
        self.forced_selected_successes = 0
        self.forced_selected_stale_rejections = 0

        for node in self.nodes:
            node.blockchain = []
            node.transaction_pool = []
            node.last_active_step = 0
            node.new_block = None

        # 重置自适应机制
        # self.adaptive_mechanism.reset()

        return self.get_global_state()

    def step(self, actions):
        """环境推进一步（使用自适应参数机制）"""
        self.current_step += 1
        self.lifetime_step += 1
        self.last_consistency_checkpoints = {
            'T0': consistency_checkpoint(
                self.finalized_blocks, [node.blockchain for node in self.nodes]
            )
        }

        # 1. 生成新交易
        new_transactions = self.generate_transactions()
        # 为每个新交易添加哈希
        for tx in new_transactions:
            tx['tx_hash'] = calculate_transaction_hash(tx)

        # 2. 分发交易给各节点
        self.distribute_transactions_to_nodes(new_transactions)

        # 3. 应用博弈共识机制
        global_context_before_consensus = self.get_global_state()
        history_step = (self.lifetime_step if self.controller_spec['persistent_clock']
                        else self.current_step)
        consensus_data = self.game_theory.apply_consensus_mechanism(
            actions, history_step, global_context_before_consensus,
            eligible_proposers={
                node_id for node_id, node in enumerate(self.nodes)
                if node.transaction_pool
            },
        )
        # 从共识数据中提取结果
        selected_proposer = consensus_data[0]  # 第一个元素
        rewards_dict = consensus_data[1]
        consensus_successful = consensus_data[2]

        # 4. 如果共识成功，处理出块逻辑
        finalized_block = None
        self.last_finalization_failure_reason = None
        if consensus_successful and selected_proposer is not None:
            finalized_block = self.process_successful_consensus(selected_proposer, actions)
            if finalized_block:
                if not self.append_finalized_block(finalized_block):
                    finalized_block = None
                # print(f"共识成功！新区块由节点{selected_proposer}产生，当前链长: {len(self.finalized_blocks)}")

        # 5. 更新全局上下文，让节点概率性接收共识结果
        global_context_after_consensus = self.get_global_state()
        self.update_all_nodes_context(global_context_after_consensus)
        self.last_consistency_checkpoints['T1'] = consistency_checkpoint(
            self.finalized_blocks, [node.blockchain for node in self.nodes]
        )

        # 6. 执行所有节点的动作
        for i, (node, action) in enumerate(zip(self.nodes, actions)):
            node.current_step = self.current_step
            if self.game_theory.node_history[i]['forced_proposal']:
                action = 0
            node.execute_action(action)
            # 历史记录
            reward = rewards_dict.get(i, 0)
            self.game_theory.update_node_history(i, history_step, action, reward)

        self.last_consistency_checkpoints['T2'] = consistency_checkpoint(
            self.finalized_blocks, [node.blockchain for node in self.nodes]
        )

        # 7. Explicitly separate mechanism selection from actual block finalization.
        block_finalization_success = finalized_block is not None
        self.mechanism_successes_in_episode += int(consensus_successful)
        node_chains = [node.blockchain for node in self.nodes]
        self.last_consistency_checkpoints['T3'] = consistency_checkpoint(
            self.finalized_blocks, node_chains
        )
        t3 = self.last_consistency_checkpoints['T3']
        lifecycle = self.consistency_lifecycle_tracker.update(t3['classifications'])
        nrd = t3['normalized_replica_divergence']
        tip_disagreement = t3['tip_disagreement_prevalence']
        new_fork_events = self.fork_event_tracker.update(self.finalized_blocks, node_chains)
        fork_onset_round = new_fork_events > 0
        self.fork_onset_rounds += int(fork_onset_round)
        mechanism_info = self.game_theory.consensus_results[-1] if self.game_theory.consensus_results else {}
        selected_was_forced = bool(mechanism_info.get('selected_was_forced', False))
        if selected_was_forced:
            self.forced_selected_attempts += 1
            self.forced_selected_successes += int(block_finalization_success)
            self.forced_selected_stale_rejections += int(
                self.last_finalization_failure_reason == 'stale_parent'
            )
        self.round_finalization_history.append(int(block_finalization_success))
        consensus_result = {
            'selected_proposer': selected_proposer,
            'mechanism_success': bool(consensus_successful),
            'block_finalization_success': block_finalization_success,
            'controller_version': self.controller_version,
            'controller_success_signal': self.controller_success_signal,
            'controller_success': (bool(consensus_successful)
                                   if self.controller_success_signal == 'mechanism'
                                   else block_finalization_success),
            'consensus_successful': consensus_successful,
            'block_transactions': new_transactions[:10] if new_transactions else [],
            'step': self.current_step,
            'normalized_replica_divergence': nrd,
            'tip_disagreement_prevalence': tip_disagreement,
            'new_fork_events': new_fork_events,
            'divergent_branch_onsets_per_round': self.fork_event_tracker.incidence,
            'fork_onset_round': fork_onset_round,
            'fork_onset_round_rate': self.fork_onset_rounds / self.current_step,
            'consistency_checkpoints': self.last_consistency_checkpoints,
            **lifecycle,
            'finalization_gap_reason': self.last_finalization_failure_reason,
            'stale_parent_rejections': self.stale_parent_rejections,
            'canonical_continuity_violations': self.canonical_continuity_violations,
            'canonical_chain_continuous': self.validate_canonical_chain_continuity(),
            'proposer_semantics': self.proposer_semantics,
            'conflict_attempts': self.conflict_attempts,
            'conflicts_detected': self.conflicts_detected,
            'conflicts_rejected': self.conflicts_rejected,
            'dual_finalization_count': self.dual_finalization_count,
            'liveness_proxy_w5': self.calculate_liveness_proxy(5),
            'fork_event_incidence': self.fork_event_tracker.incidence,
            # Deprecated aliases retained for old consumers.
            'fork_rate': nrd,
            'success_rate': 1.0 if block_finalization_success else 0.0,
        }
        self.last_step_metrics = {
            **consensus_result,
            'node_actions': list(actions),
            'voluntary_proposer_count': mechanism_info.get('voluntary_proposers', 0),
            'forced_proposer_count': mechanism_info.get('forced_proposers', 0),
            'forced_empty_pool_count': mechanism_info.get('forced_empty_pool_proposers', 0),
            'ineligible_voluntary_proposer_count': mechanism_info.get(
                'ineligible_voluntary_proposers', 0
            ),
            'threshold_violation': mechanism_info.get('reason') == 'too_many_voluntary_proposers',
            'reason': mechanism_info.get('reason'),
        }

        next_state = self.get_global_state()

        done = self.current_step >= 100

        # 更新自适应参数机制
        self.update_adaptive_mechanism(next_state, consensus_result)

        # 转换奖励格式为列表
        rewards = [rewards_dict.get(i, 0) for i in range(self.num_nodes)]

        return next_state, rewards, done

    def update_all_nodes_context(self, global_context):
        """为所有节点更新全局上下文"""
        for node in self.nodes:
            node.update_global_context(global_context)

    def update_adaptive_mechanism(self, next_state, consensus_result):
        """更新自适应参数机制"""
        self.adaptive_mechanism.update_training_phase()
        self.adaptive_mechanism.update_network_metrics(next_state, consensus_result)

        # 自适应消融：关闭时不调用 adapt_parameters、不覆写博弈参数（保持构造初值全程固定）
        if not self.adaptive_enabled:
            return

        schedule_step = (self.current_step if self.controller_spec['double_update']
                         else self.adaptive_mechanism.total_steps)
        if schedule_step % AdaptiveParameterConfig.ADAPTATION_INTERVAL == 0:
            # Historical reproduction only: the original controller recorded
            # phase and metrics twice on adaptation boundaries.
            if self.controller_spec['double_update']:
                self.adaptive_mechanism.update_training_phase()
                self.adaptive_mechanism.update_network_metrics(next_state, consensus_result)
            self.adaptive_mechanism.adapt_parameters(next_state, consensus_result)
            # 更新博弈机制参数
            self.game_theory.current_base_reward = self.adaptive_mechanism.base_reward
            self.game_theory.base_penalty = self.adaptive_mechanism.base_penalty
            self.game_theory.inactivity_threshold = self.adaptive_mechanism.inactivity_threshold
            self.game_theory.current_decay_factor = self.adaptive_mechanism.decay_factor

    def process_successful_consensus(self, proposer_id, actions):
        """处理成功共识的出块逻辑 - 修复版"""
        proposer = self.nodes[proposer_id]
        selected_pool_size = len(proposer.transaction_pool)
        total_pool_size = sum(len(node.transaction_pool) for node in self.nodes)

        # 如果被选中的提议者没有新区块，强制其生成一个
        if proposer.new_block is None:
            # print(f"节点 {proposer_id} 被选为提议者但无新区块，强制生成...")
            proposer.propose_block()  # 强制生成区块

        if proposer.new_block is not None:
            # 简化验证逻辑
            if self.validate_block(proposer.new_block, require_canonical_parent=True):
                finalized_block = proposer.new_block.copy()
                finalized_block['consensus_round'] = self.current_step
                finalized_block['validators'] = [i for i, action in enumerate(actions)
                                                 if action == 1]

                # 清除新区块标记
                proposer.new_block = None
                return finalized_block

            expected_parent = self.canonical_tip_hash()
            if proposer.new_block.get('previous_hash') != expected_parent:
                self.last_finalization_failure_reason = 'stale_parent'
                self.stale_parent_rejections += 1
            else:
                self.last_finalization_failure_reason = 'validation_failure'
            # Rejected candidates remain visible on the local branch but are no
            # longer pending for canonical finalization. Never silently re-parent.
            proposer.new_block = None
            return None

        if total_pool_size == 0:
            self.last_finalization_failure_reason = 'transaction_availability'
        elif selected_pool_size == 0:
            self.last_finalization_failure_reason = 'empty_proposer_pool'
        elif proposer.new_block is not None and not proposer.new_block.get('transactions'):
            self.last_finalization_failure_reason = 'selected_proposer_has_no_transactions'
        else:
            self.last_finalization_failure_reason = 'other'

        return None

    def canonical_tip_hash(self):
        return self.finalized_blocks[-1].get('hash', '0') if self.finalized_blocks else '0'

    def validate_block(self, block, require_canonical_parent=False):
        """简化版区块验证"""
        try:
            required = ['index', 'transactions', 'timestamp', 'validator']
            structurally_valid = all(field in block for field in required)
            if not structurally_valid:
                return False
            if require_canonical_parent:
                return block.get('previous_hash') == self.canonical_tip_hash()
            return True
        except:
            return False

    def append_finalized_block(self, block):
        """The sole canonical append gate; reject invalid or stale-parent blocks."""
        if not self.validate_block(block, require_canonical_parent=True):
            return False
        if not self.validate_transaction_conflicts(block):
            self.last_finalization_failure_reason = 'transaction_conflict'
            return False
        self.finalized_blocks.append(block.copy())
        if not self.validate_canonical_chain_continuity():
            self.finalized_blocks.pop()
            self.canonical_continuity_violations += 1
            return False
        self.register_canonical_transactions(block)
        return True

    @staticmethod
    def transaction_conflict_key(transaction):
        if 'source_id' not in transaction or 'nonce' not in transaction:
            return None
        return (str(transaction['source_id']), int(transaction['nonce']))

    @staticmethod
    def transaction_payload_signature(transaction):
        payload = {
            key: value for key, value in transaction.items()
            if key not in {'tx_hash', 'timestamp'}
        }
        return json.dumps(payload, sort_keys=True, default=str)

    def validate_transaction_conflicts(self, block):
        candidate = {}
        for transaction in block.get('transactions', []):
            key = self.transaction_conflict_key(transaction)
            if key is None:
                continue
            signature = self.transaction_payload_signature(transaction)
            existing = self.canonical_transaction_registry.get(key)
            local_existing = candidate.get(key)
            if ((existing is not None and existing != signature) or
                    (local_existing is not None and local_existing != signature)):
                self.conflicts_detected += 1
                self.conflicts_rejected += 1
                return False
            candidate[key] = signature
        return True

    def register_canonical_transactions(self, block):
        for transaction in block.get('transactions', []):
            key = self.transaction_conflict_key(transaction)
            if key is not None:
                signature = self.transaction_payload_signature(transaction)
                existing = self.canonical_transaction_registry.get(key)
                if existing is not None and existing != signature:
                    self.dual_finalization_count += 1
                self.canonical_transaction_registry[key] = signature

    def calculate_liveness_proxy(self, window=5):
        history = self.round_finalization_history
        if len(history) < window:
            return float(any(history)) if history else 0.0
        live = [int(any(history[start:start + window]))
                for start in range(len(history) - window + 1)]
        return float(np.mean(live))

    def validate_canonical_chain_continuity(self):
        return all(
            block.get('previous_hash') == self.finalized_blocks[index - 1].get('hash')
            for index, block in enumerate(self.finalized_blocks[1:], start=1)
        )

    def validate_transaction(self, transaction):
        """验证交易有效性（添加哈希验证）"""
        required_fields = ['tx_id', 'sender', 'receiver', 'amount', 'tx_hash']
        if not all(field in transaction for field in required_fields):
            return False

        # 验证交易哈希
        calculated_hash = calculate_transaction_hash(transaction)
        if transaction['tx_hash'] != calculated_hash:
            return False

        return True

    def calculate_throughput(self):
        """吞吐量 = 已确认交易数 / 共识轮数（per-step / per-round TPS）。

        口径修正（论文必改项，回应 R1"吞吐无单位、不可复现"）：
        原实现用区块的 time.time() 墙钟时间戳作分母，导致吞吐被推理/计算延迟污染
        （例如 +LLM 因 BERT 推理变慢，块间真实时间被拉长，吞吐被人为压低，
        但实际链增长一致）。现改为与墙钟无关、可复现的"每共识轮交易数"。
        旧的墙钟口径已作废。
        """
        if self.current_step <= 0:
            return 0.0

        total_transactions = sum(len(block.get('transactions', [])) for block in self.finalized_blocks)
        # 每轮（每 step）确认的交易数；与墙钟无关，跨硬件可复现
        return total_transactions / self.current_step

    def get_global_state(self):
        """获取全局状态信息"""
        sync_status = self.get_node_sync_status()
        nrd = self.calculate_normalized_replica_divergence()
        finalized_success = self.calculate_finalized_block_success_rate()
        global_state = {
            'current_step': self.current_step,
            'blockchain_length': len(self.finalized_blocks),
            'finalized_blocks': self.finalized_blocks.copy(),
            'latest_block': self.finalized_blocks[-1] if self.finalized_blocks else None,
            'total_transactions': sum(len(block.get('transactions', []))
                                   for block in self.finalized_blocks),
            'average_tx_pool_size': np.mean([len(node.transaction_pool)
                                           for node in self.nodes]) if self.nodes else 0,
            'throughput':self.calculate_throughput(),
            'metric_version': METRIC_VERSION,
            'normalized_replica_divergence': nrd,
            'tip_disagreement_prevalence': self.calculate_tip_disagreement_prevalence(),
            'divergent_branch_onsets_per_round': self.fork_event_tracker.incidence,
            'fork_onset_round_rate': (
                self.fork_onset_rounds / self.current_step if self.current_step else 0.0
            ),
            'canonical_continuity_violations': self.canonical_continuity_violations,
            'canonical_chain_continuous': self.validate_canonical_chain_continuity(),
            'stale_parent_rejections': self.stale_parent_rejections,
            'fork_event_incidence': self.fork_event_tracker.incidence,
            'legacy_success_metric': self.calculate_legacy_success_metric(),
            'finalized_block_success_rate': finalized_success,
            'mechanism_success_rate': self.calculate_mechanism_success_rate(),
            'fork_rate': nrd,
            'consensus_latency': self.calculate_consensus_latency(),
            'network_health': self.calculate_network_health(),
            'success_rate': finalized_success,

            # 同步状态信息
            'sync_status': sync_status,
            'fully_synced_nodes': sync_status['fully_synced'],
            'partially_synced_nodes': sync_status['partially_synced'],
            'out_of_sync_nodes': sync_status['out_of_sync'],
            'avg_sync_ratio': sync_status['avg_sync_ratio']
        }
        return global_state

    def calculate_consensus_latency(self):
        """计算共识延迟"""
        if len(self.finalized_blocks) == 0:
            return 0.0
        return self.current_step / len(self.finalized_blocks)

    def calculate_network_health(self):
        """计算网络健康度"""
        active_nodes = sum(1 for node in self.nodes if len(node.transaction_pool) > 0)
        return active_nodes / len(self.nodes) if self.nodes else 0.0

    def calculate_legacy_success_metric(self):
        """Historical cumulative finalized-block ratio, preserved verbatim."""
        if self.current_step == 0:
            return 0.0
        successful_rounds = len(self.finalized_blocks)
        return successful_rounds / self.current_step

    def calculate_finalized_block_success_rate(self):
        """Finalized blocks divided by rounds in the current episode."""
        return self.calculate_legacy_success_metric()

    def calculate_mechanism_success_rate(self):
        if self.current_step == 0:
            return 0.0
        return self.mechanism_successes_in_episode / self.current_step

    def calculate_success_rate(self):
        """Deprecated alias; v2 defaults to block-finalization success."""
        return self.calculate_finalized_block_success_rate()

    def detect_forks(self):
        """改进的分叉检测方法（基于区块哈希）"""
        if len(self.nodes) < 2:
            return 0

        # 收集所有节点的最新区块哈希
        latest_hashes = []
        for node in self.nodes:
            if node.blockchain:
                # 获取最新区块的哈希
                latest_block = node.blockchain[-1]
                latest_hash = latest_block.get('hash', 'unknown')
                latest_hashes.append(latest_hash)
            else:
                latest_hashes.append('empty')  # 空链

        # 统计不同的最新哈希数量
        unique_hashes = set(h for h in latest_hashes if h != 'empty')

        if len(unique_hashes) <= 1:
            return 0  # 没有分叉

        # 返回实际的分叉数量（不同链的数量 - 1）
        return len(unique_hashes) - 1

    def detect_forks_detailed(self):
        """详细分叉检测（返回分叉数量和受影响节点比例）"""
        if len(self.nodes) < 2:
            return 0, 0.0

        # 按链的特征分组
        chain_groups = {}
        for i, node in enumerate(self.nodes):
            if not node.blockchain:
                chain_signature = "empty"
            else:
                # 使用链的长度和最新区块哈希作为特征
                chain_length = len(node.blockchain)
                latest_hash = node.blockchain[-1].get('hash', 'unknown')[:16]  # 取前16位
                chain_signature = f"{chain_length}_{latest_hash}"

            if chain_signature not in chain_groups:
                chain_groups[chain_signature] = []
            chain_groups[chain_signature].append(i)

        # 计算分叉数量和受影响节点比例
        fork_count = len(chain_groups) - 1
        if fork_count < 0:
            fork_count = 0

        # 计算受影响节点比例（不在最长链上的节点比例）
        if chain_groups:
            longest_chain_size = max(len(nodes) for nodes in chain_groups.values())
            affected_ratio = (len(self.nodes) - longest_chain_size) / len(self.nodes)
        else:
            affected_ratio = 0.0

        return fork_count, affected_ratio

    def calculate_fork_rate(self):
        """Deprecated alias for :meth:`calculate_normalized_replica_divergence`."""
        return self.calculate_normalized_replica_divergence()

    def calculate_normalized_replica_divergence(self):
        return normalized_replica_divergence(
            self.finalized_blocks, [node.blockchain for node in self.nodes]
        )

    def calculate_tip_disagreement_prevalence(self):
        return tip_disagreement_prevalence(
            self.finalized_blocks, [node.blockchain for node in self.nodes]
        )

    def get_node_sync_status(self):
        """获取节点同步状态统计"""
        sync_status = {
            'fully_synced': 0,
            'partially_synced': 0,
            'out_of_sync': 0,
            'sync_ratios': []
        }

        main_chain_length = len(self.finalized_blocks)

        for node in self.nodes:
            node_chain_length = len(node.blockchain)

            if main_chain_length == 0:
                sync_ratio = 1.0 if node_chain_length == 0 else 0.0
            else:
                # 考虑内容和长度的同步
                if node_chain_length == main_chain_length:
                    # 检查内容是否一致
                    content_match = True
                    for i in range(min(node_chain_length, main_chain_length)):
                        if (i < len(node.blockchain) and i < len(self.finalized_blocks) and
                                node.blockchain[i].get('hash') != self.finalized_blocks[i].get('hash')):
                            content_match = False
                            break

                    sync_ratio = 1.0 if content_match else 0.5
                else:
                    sync_ratio = min(node_chain_length, main_chain_length) / max(node_chain_length, main_chain_length)

            sync_status['sync_ratios'].append(sync_ratio)

            if sync_ratio == 1.0:
                sync_status['fully_synced'] += 1
            elif sync_ratio >= 0.8:
                sync_status['partially_synced'] += 1
            else:
                sync_status['out_of_sync'] += 1

        sync_status['avg_sync_ratio'] = np.mean(sync_status['sync_ratios'])
        return sync_status

    def get_mechanism_statistics(self):
        """获取机制统计信息"""
        return self.game_theory.get_mechanism_stats()

    def configure_node_network_conditions(self):
        """配置不同节点的网络条件（接收概率）"""
        # 模拟不同类型的节点网络状况
        network_conditions = [
            {'type': 'excellent', 'receive_prob': 0.95, 'description': '优秀网络'},
            {'type': 'good', 'receive_prob': 0.85, 'description': '良好网络'},
            {'type': 'normal', 'receive_prob': 0.75, 'description': '一般网络'},
            {'type': 'poor', 'receive_prob': 0.60, 'description': '较差网络'},
            {'type': 'unstable', 'receive_prob': 0.50, 'description': '不稳定网络'},
        ]

        for i, node in enumerate(self.nodes):
            condition = network_conditions[i % len(network_conditions)]
            # heterogeneous_precv=True：启用 {0.95,0.85,0.75,0.60,0.50} 五档均匀分配（RQ5 用）；
            # 默认 False：保持统一 0.95（向后兼容 RQ1–4，保证其可复现）。
            if self.node_receive_probabilities is not None:
                node.receive_probability = float(self.node_receive_probabilities[i])
                node.node_type = 'configured_static'
            else:
                node.receive_probability = (
                    condition['receive_prob'] if self.heterogeneous_precv
                    else self.uniform_receive_probability
                )
                node.node_type = condition['type']
