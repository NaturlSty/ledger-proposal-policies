"""训练循环与入口。

从原 main.py 抽出 train_marl_consensus / train_marl_consensus_with_save / main。
逻辑保持不变。
"""
import random
import threading
import ctypes
import os
import time

import numpy as np
import torch
try:
    from tqdm import tqdm
except ModuleNotFoundError:  # Optional when all progress bars are disabled.
    class tqdm:  # noqa: N801 - compatibility shim for tqdm's public callable
        def __init__(self, *args, **kwargs):
            pass

        def update(self, *_args, **_kwargs):
            pass

        def set_postfix(self, *_args, **_kwargs):
            pass

        def close(self):
            pass

from src.env.blockchain_env import BlockchainEnvironment
from src.train.diagnostics import DiagnosticLogger
from src.train.mappo import MAPPOTrainer
from src.train.persistence import (
    save_detailed_metrics_to_excel,
    save_metrics_to_excel,
    save_training_data,
)


def resolve_episode_regime(episode_schedule, episode):
    """Resolve legacy one-shift or explicit segmented episode schedules."""
    if not episode_schedule:
        return None
    if "segments" in episode_schedule:
        for segment in episode_schedule["segments"]:
            if int(segment["start_episode"]) <= episode <= int(segment["end_episode"]):
                return segment
        raise ValueError(f"episode {episode} is not covered by the segmented schedule")
    shifted = episode >= int(episode_schedule["shift_episode"])
    return episode_schedule["post" if shifted else "pre"]


def h_local_rand_action(local_observation, num_nodes, rng):
    """Frozen information-matched decentralized randomized heuristic.

    The rule reads only the first component of the same local observation given
    to learned actors.  ``num_nodes`` is a static protocol configuration
    constant and ``rng`` is a run-local reproducible random stream.
    """
    if num_nodes <= 0:
        raise ValueError("num_nodes must be positive")
    q_i = float(local_observation[0])
    if q_i <= 0:
        return 1  # Validate
    return 0 if rng.random() < (1.0 / num_nodes) else 1


def _process_memory_bytes():
    """Return current and process-lifetime peak RSS without optional dependencies."""
    if os.name == "nt":
        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]
        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        get_current_process = ctypes.windll.kernel32.GetCurrentProcess
        get_current_process.restype = ctypes.c_void_p
        get_memory_info = ctypes.windll.psapi.GetProcessMemoryInfo
        get_memory_info.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ProcessMemoryCounters), ctypes.c_ulong
        ]
        get_memory_info.restype = ctypes.c_int
        handle = get_current_process()
        ok = get_memory_info(
            handle, ctypes.byref(counters), counters.cb
        )
        if ok:
            return int(counters.WorkingSetSize), int(counters.PeakWorkingSetSize)
    try:
        with open("/proc/self/status", encoding="utf-8") as handle:
            values = {}
            for line in handle:
                if line.startswith(("VmRSS:", "VmHWM:")):
                    key, value, _unit = line.split()
                    values[key.rstrip(":")] = int(value) * 1024
        return values.get("VmRSS", 0), values.get("VmHWM", values.get("VmRSS", 0))
    except (OSError, ValueError):
        return 0, 0


def apply_threading_patch():
    """修复线程兼容性问题（部分旧库仍调用 Thread.isAlive）"""
    if hasattr(threading.current_thread(), 'isAlive'):
        return  # 不需要补丁

    def isAlive_compat(self):
        return self.is_alive()

    threading.Thread.isAlive = isAlive_compat
    threading._MainThread.isAlive = isAlive_compat
    threading._DummyThread.isAlive = isAlive_compat


def train_marl_consensus(num_episodes=50, num_steps_per_episode=100,
                         num_nodes=3, transaction_rate=3, use_enhanced_state=True, environment=None,
                         diagnostics_enabled=False, diagnostics_path=None,
                         save_workbooks=False, output_dir="results_revision",
                         verbose=True, policy_mode="ippo",
                         learning_reward_mode="proposed", episode_schedule=None,
                         heuristic_rng_seed=None, local_policy=None, central_trainer=None,
                         update_weights=True, prepare_actions=None):
    """使用博弈机制奖励训练"""

    if environment is None:
        from src.train.integration import integrate_token_agents

        env = BlockchainEnvironment(num_nodes=num_nodes, transaction_rate=transaction_rate,
                                use_enhanced_state=use_enhanced_state)
        # 集成代币智能体系统
        env = integrate_token_agents(env)
    else:
        env = environment

    episode_rewards = []
    performance_metrics = []
    adaptation_stats = []
    diagnostic_logger = DiagnosticLogger(diagnostics_enabled, diagnostics_path)
    if policy_mode not in {"ippo", "mappo", "random", "heuristic", "h_local_rand"}:
        raise ValueError(
            "policy_mode must be ippo, mappo, random, heuristic, or h_local_rand"
        )
    if learning_reward_mode not in {"proposed", "simple_sparse"}:
        raise ValueError("learning_reward_mode must be proposed or simple_sparse")
    training_cumulative_rewards = [0.0] * env.num_nodes
    heuristic_rng = random.Random(heuristic_rng_seed)
    mappo = central_trainer
    if policy_mode == "mappo" and mappo is None:
        mappo = MAPPOTrainer(env.nodes)
    attack_spec = getattr(env, 'attack_spec', None)
    attacker_count = int(env.num_nodes * float(attack_spec.get('fraction', 0))) if attack_spec else 0
    attacker_ids = set(range(attacker_count))

    if verbose:
        print(f"开始训练 - 节点数: {num_nodes}, 状态增强: {use_enhanced_state}")
    # 创建主进度条（回合级别）
    episode_pbar = tqdm(total=num_episodes, desc="训练回合", unit="episode", disable=not verbose)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    for episode in range(num_episodes):
        episode_started = time.perf_counter()
        selected_before = [
            env.game_theory.node_history[i]['selected_count'] for i in range(env.num_nodes)
        ]
        active_regime = resolve_episode_regime(episode_schedule, episode)
        if active_regime:
            if "transaction_rate" in active_regime:
                env.transaction_rate = float(active_regime["transaction_rate"])
            if "node_receive_probabilities" in active_regime:
                probabilities = list(active_regime["node_receive_probabilities"])
                if len(probabilities) != env.num_nodes:
                    raise ValueError("scheduled node_receive_probabilities length mismatch")
                for node, probability in zip(env.nodes, probabilities):
                    node.receive_probability = float(probability)
            elif "receive_probability" in active_regime:
                receive_probability = float(active_regime["receive_probability"])
                for node in env.nodes:
                    node.receive_probability = receive_probability
        state = env.reset()
        episode_reward = [0] * env.num_nodes
        episode_metrics = {
            'throughput': 0,
            'mechanism_success': 0,
            'block_finalization_success': 0,
            'legacy_success_metric': 0,
            'normalized_replica_divergence': 0,
            'tip_disagreement_prevalence': 0,
            'fork_event_incidence': 0,
            'divergent_branch_onsets_per_round': 0,
            'fork_onset_round_rate': 0,
            'threshold_violation_probability': 0,
            'voluntary_proposer_count': 0,
            'forced_proposer_frequency': 0,
            'mechanism_finalization_gap_rate': 0,
            'canonical_continuity_violations': 0,
            'content_conflict_prevalence': 0,
            'lag_only_prevalence': 0,
            'forced_empty_pool_frequency': 0,
            'stale_parent_rejection_rate': 0,
            'post_broadcast_content_conflict_prevalence': 0,
            'post_broadcast_lag_only_prevalence': 0,
            'avg_inactivity': 0,
            'network_health': 0,  # 新增网络健康度
            'blockchain_length': 0,  # 新增区块链长度
            'total_transactions': 0,  # 新增总交易数
            'policy_entropy': 0,  # 每步各节点策略熵的均值（用于刻画 entropy 塌缩曲线）
            'action_selection_seconds': 0,
            'environment_step_seconds': 0,
            'learner_update_seconds': 0,
        }

        step_pbar = tqdm(
            total=num_steps_per_episode, desc="回合内步数", unit="step", disable=not verbose
        )
        for step in range(num_steps_per_episode):
            if prepare_actions is not None:
                prepare_actions()
            # 选择动作
            action_started = time.perf_counter()
            actions = []
            node_states = []
            step_entropy_sum = 0.0  # 本步各节点策略熵之和
            policy_entropies = [] if diagnostics_enabled else None

            for i, node in enumerate(env.nodes):
                global_context = env.get_global_state() if node.use_enhanced_state else None
                local_state = node.get_local_state(global_context)
                node_states.append(local_state)

                if policy_mode in {"ippo", "mappo"}:
                    with torch.no_grad():
                        probs = node.policy_net(local_state)
                        entropy = float(-(probs * (probs + 1e-8).log()).sum())
                elif policy_mode == "random":
                    entropy = float(np.log(3.0))
                else:
                    entropy = 0.0
                step_entropy_sum += entropy
                if diagnostics_enabled:
                    policy_entropies.append(entropy)

                # 检查是否被强制出块
                forced_action = None
                if env.game_theory.node_history[i]['forced_proposal']:
                    forced_action = 0

                if policy_mode in {"ippo", "mappo"}:
                    action = node.choose_action(
                        local_state, exploration=True, forced_action=forced_action
                    )
                elif policy_mode == "random":
                    action = forced_action if forced_action is not None else random.randint(0, 2)
                elif policy_mode == "h_local_rand":
                    action = (
                        forced_action if forced_action is not None else
                        (local_policy(i, local_state) if local_policy is not None else
                         h_local_rand_action(local_state, env.num_nodes, heuristic_rng))
                    )
                else:
                    action = 1  # replaced below by the frozen joint heuristic
                actions.append(action)

            if policy_mode == "heuristic":
                eligible = [i for i, node in enumerate(env.nodes) if node.transaction_pool]
                if eligible:
                    proposer = max(
                        eligible,
                        key=lambda i: (env.game_theory.node_history[i]['inactivity_count'], -i)
                    )
                    actions = [1] * env.num_nodes
                    actions[proposer] = 0
                else:
                    actions = [2] * env.num_nodes

            if attack_spec:
                attack_type = attack_spec.get('type', 'none')
                for attacker_id in attacker_ids:
                    active_type = attack_type
                    if attack_type == 'mixed':
                        active_type = ('proposer_spam', 'passive', 'validation_refusal')[
                            (attacker_id + episode + step) % 3
                        ]
                    if active_type == 'proposer_spam':
                        actions[attacker_id] = 0
                    elif active_type == 'passive':
                        actions[attacker_id] = 2
                    elif active_type == 'validation_refusal' and actions[attacker_id] == 1:
                        actions[attacker_id] = 2
            episode_metrics['action_selection_seconds'] += (
                time.perf_counter() - action_started
            )

            # 本步策略熵（对节点取均值），累加后在回合末除以步数 => 每回合平均策略熵
            episode_metrics['policy_entropy'] += step_entropy_sum / max(1, env.num_nodes)

            # 环境推进一步
            environment_started = time.perf_counter()
            next_state, environment_rewards, done = env.step(actions)
            episode_metrics['environment_step_seconds'] += (
                time.perf_counter() - environment_started
            )
            if learning_reward_mode == "simple_sparse":
                reward_value = float(env.last_step_metrics.get('block_finalization_success', False))
                rewards = [reward_value] * env.num_nodes
            else:
                rewards = environment_rewards
            for i, reward in enumerate(rewards):
                training_cumulative_rewards[i] += reward

            # 存储经验并学习
            learner_started = time.perf_counter()
            learning_stats = [None] * env.num_nodes if diagnostics_enabled else None
            next_node_states = []
            for i, node in enumerate(env.nodes):
                next_global_context = env.get_global_state() if node.use_enhanced_state else None
                next_local_state = node.get_local_state(next_global_context)
                next_node_states.append(next_local_state)

                if policy_mode != "ippo":
                    continue
                if i in attacker_ids:
                    continue

                node.store_experience(
                    state=node_states[i],
                    action=actions[i],
                    reward=rewards[i],
                    next_state=next_local_state,
                    done=done
                )

                # 定期学习
                if update_weights and step % 5 == 0 and len(node.memory) >= 16:
                    stats = node.learn()
                    if diagnostics_enabled:
                        learning_stats[i] = stats
            if policy_mode == "mappo":
                mappo.store(node_states, actions, rewards, next_node_states, done)
                if update_weights and step % 5 == 0:
                    stats = mappo.learn()
                    if diagnostics_enabled and stats:
                        learning_stats = stats["actors"]
            episode_metrics['learner_update_seconds'] += (
                time.perf_counter() - learner_started
            )

            # 累计奖励和指标
            for i in range(env.num_nodes):
                episode_reward[i] += rewards[i]

            # 收集步骤指标
            global_state = env.get_global_state()
            episode_metrics['throughput'] += global_state.get('throughput', 0)
            step_metrics = env.last_step_metrics
            episode_metrics['mechanism_success'] += int(step_metrics.get('mechanism_success', False))
            episode_metrics['block_finalization_success'] += int(
                step_metrics.get('block_finalization_success', False)
            )
            episode_metrics['legacy_success_metric'] += global_state.get('legacy_success_metric', 0)
            episode_metrics['normalized_replica_divergence'] += global_state.get(
                'normalized_replica_divergence', 0
            )
            episode_metrics['tip_disagreement_prevalence'] += global_state.get(
                'tip_disagreement_prevalence', 0
            )
            episode_metrics['fork_event_incidence'] += int(step_metrics.get('new_fork_events', 0))
            episode_metrics['divergent_branch_onsets_per_round'] += int(
                step_metrics.get('new_fork_events', 0)
            )
            episode_metrics['fork_onset_round_rate'] += int(
                step_metrics.get('fork_onset_round', False)
            )
            episode_metrics['threshold_violation_probability'] += int(
                step_metrics.get('threshold_violation', False)
            )
            episode_metrics['voluntary_proposer_count'] += step_metrics.get(
                'voluntary_proposer_count', 0
            )
            episode_metrics['forced_proposer_frequency'] += int(
                step_metrics.get('forced_proposer_count', 0) > 0
            )
            episode_metrics['mechanism_finalization_gap_rate'] += int(
                step_metrics.get('mechanism_success', False)
                and not step_metrics.get('block_finalization_success', False)
            )
            episode_metrics['canonical_continuity_violations'] += int(
                not step_metrics.get('canonical_chain_continuous', True)
            )
            t3 = step_metrics.get('consistency_checkpoints', {}).get('T3', {})
            episode_metrics['content_conflict_prevalence'] += (
                t3.get('content_conflict_disagreement_count', 0) / max(1, env.num_nodes)
            )
            episode_metrics['lag_only_prevalence'] += (
                t3.get('lag_only_disagreement_count', 0) / max(1, env.num_nodes)
            )
            episode_metrics['forced_empty_pool_frequency'] += int(
                step_metrics.get('forced_empty_pool_count', 0) > 0
            )
            episode_metrics['stale_parent_rejection_rate'] += int(
                step_metrics.get('finalization_gap_reason') == 'stale_parent'
            )
            t1 = step_metrics.get('consistency_checkpoints', {}).get('T1', {})
            episode_metrics['post_broadcast_content_conflict_prevalence'] += (
                t1.get('content_conflict_disagreement_count', 0) / max(1, env.num_nodes)
            )
            episode_metrics['post_broadcast_lag_only_prevalence'] += (
                t1.get('lag_only_disagreement_count', 0) / max(1, env.num_nodes)
            )
            episode_metrics['network_health'] += global_state.get('network_health', 0)  # 新增
            episode_metrics['blockchain_length'] += global_state.get('blockchain_length', 0)  # 新增
            episode_metrics['total_transactions'] += global_state.get('total_transactions', 0)  # 新增
            if diagnostics_enabled:
                gt = env.game_theory
                diagnostic_logger.log({
                    'episode': episode,
                    'step': env.current_step,
                    'lifetime_step': env.lifetime_step,
                    'node_actions': list(actions),
                    'voluntary_proposer_count': step_metrics.get('voluntary_proposer_count', 0),
                    'forced_proposer_count': step_metrics.get('forced_proposer_count', 0),
                    'threshold_violation': step_metrics.get('threshold_violation', False),
                    'selected_proposer': step_metrics.get('selected_proposer'),
                    'finalized_block': step_metrics.get('block_finalization_success', False),
                    'mechanism_success': step_metrics.get('mechanism_success', False),
                    'finalization_gap_reason': step_metrics.get('finalization_gap_reason'),
                    'consistency_checkpoints': step_metrics.get('consistency_checkpoints'),
                    'divergent_branch_onsets': step_metrics.get('new_fork_events', 0),
                    'fork_onset_round': step_metrics.get('fork_onset_round', False),
                    'divergence_persistence_duration': step_metrics.get(
                        'divergence_persistence_duration', {}
                    ),
                    'synchronization_recoveries': step_metrics.get(
                        'synchronization_recoveries', []
                    ),
                    'policy_entropy_per_node': policy_entropies,
                    'policy_loss_per_node': [s.get('policy_loss') if s else None for s in learning_stats],
                    'value_loss_per_node': [s.get('value_loss') if s else None for s in learning_stats],
                    'ppo_ratio_mean_per_node': [s.get('ratio_mean') if s else None for s in learning_stats],
                    'ppo_clip_fraction_per_node': [s.get('clip_fraction') if s else None for s in learning_stats],
                    'reward_parameters': {
                        'base_reward': gt.current_base_reward,
                        'base_penalty': gt.base_penalty,
                        'inactivity_threshold': gt.inactivity_threshold,
                        'decay_factor': gt.current_decay_factor,
                    },
                    'inactivity_counters': [gt.node_history[i]['inactivity_count']
                                            for i in range(env.num_nodes)],
                    'node_cumulative_rewards': list(training_cumulative_rewards),
                })
            step_pbar.update(1)

            if done:
                break
        step_pbar.close()
        # 计算平均指标
        steps = min(num_steps_per_episode, env.current_step)
        for key in episode_metrics:
            if steps > 0:
                episode_metrics[key] /= steps

        # Explicit v2 names are authoritative. Old aliases coexist for readers
        # of historical result schemas.
        episode_metrics['mechanism_success_rate'] = episode_metrics.pop('mechanism_success')
        episode_metrics['finalized_block_success_rate'] = episode_metrics.pop('block_finalization_success')
        episode_metrics['success_rate'] = episode_metrics['finalized_block_success_rate']
        episode_metrics['fork_rate'] = episode_metrics['normalized_replica_divergence']
        episode_metrics['final_chain_length'] = len(env.finalized_blocks)
        episode_metrics['canonical_tx_per_round'] = env.calculate_throughput()
        episode_metrics['liveness_proxy_w5'] = env.calculate_liveness_proxy(5)
        episode_metrics['forced_proposer_success_rate'] = (
            env.forced_selected_successes / env.forced_selected_attempts
            if env.forced_selected_attempts else 0.0
        )
        episode_metrics['forced_proposer_stale_rejection_rate'] = (
            env.forced_selected_stale_rejections / env.forced_selected_attempts
            if env.forced_selected_attempts else 0.0
        )
        episode_metrics['synchronization_recovery_delay'] = (
            float(np.mean(env.consistency_lifecycle_tracker.completed_durations))
            if env.consistency_lifecycle_tracker.completed_durations else 0.0
        )
        episode_metrics['conflict_attempts'] = env.conflict_attempts
        episode_metrics['conflicts_detected'] = env.conflicts_detected
        episode_metrics['conflicts_rejected'] = env.conflicts_rejected
        episode_metrics['dual_finalization_count'] = env.dual_finalization_count
        if active_regime:
            episode_metrics['regime_phase'] = active_regime.get(
                'id', 'post' if 'shift_episode' in episode_schedule and
                episode >= int(episode_schedule["shift_episode"]) else 'pre'
            )
            episode_metrics['active_transaction_rate'] = env.transaction_rate
        probabilities = [float(node.receive_probability) for node in env.nodes]
        episode_metrics['active_receive_probability_mean'] = float(np.mean(probabilities))
        episode_metrics['active_receive_probability_min'] = float(np.min(probabilities))
        episode_metrics['active_receive_probability_max'] = float(np.max(probabilities))

        # 计算平均不活跃度
        inactivity_counts = [h['inactivity_count'] for h in env.game_theory.node_history.values()]
        episode_metrics['avg_inactivity'] = np.mean(inactivity_counts) if inactivity_counts else 0

        # 记录每回合参数轨迹 + 自适应诊断。
        # 注意：记录的是 game_theory 的"生效"参数（真正驱动奖励/动力学的值）——
        # OFF 档全程固定为构造初值(20,2,10,0.8)，ON 档从 t=5 起被自适应覆写并漂移。
        # 不直接记 adaptive_mechanism.get_current_params()，因为 OFF 档下它的内部值(25,1.5,...)
        # 与实际生效值并不一致，会误导。
        gt = getattr(env, 'game_theory', None)
        am = getattr(env, 'adaptive_mechanism', None)
        if gt is not None:
            adaptation_stats.append({
                'base_reward': gt.current_base_reward,
                'base_penalty': gt.base_penalty,
                'inactivity_threshold': gt.inactivity_threshold,
                'decay_factor': gt.current_decay_factor,
                'throughput_gap': getattr(am, 'last_throughput_gap', 0.0) if am is not None else 0.0,
                'protection_count': getattr(am, 'protection_trigger_count', 0) if am is not None else 0,
            })

        # 记录奖励和指标
        avg_episode_reward = np.mean(episode_reward)
        episode_rewards.append(avg_episode_reward)
        # 每节点本回合累计 reward（供 fairness 分析；放在按步均值化之后，避免被 /steps）
        episode_metrics['node_rewards'] = list(episode_reward)
        selected_after = [
            env.game_theory.node_history[i]['selected_count'] for i in range(env.num_nodes)
        ]
        episode_metrics['node_selected_counts'] = [
            int(after - before) for before, after in zip(selected_before, selected_after)
        ]
        episode_metrics['node_selected_counts_cumulative'] = [int(value) for value in selected_after]
        current_rss, peak_rss = _process_memory_bytes()
        episode_metrics['current_rss_mb'] = current_rss / (1024 ** 2)
        episode_metrics['peak_rss_mb'] = peak_rss / (1024 ** 2)
        episode_metrics['peak_gpu_memory_mb'] = (
            torch.cuda.max_memory_allocated() / (1024 ** 2)
            if torch.cuda.is_available() else 0.0
        )
        episode_metrics['episode_wall_seconds'] = time.perf_counter() - episode_started
        performance_metrics.append(episode_metrics)

        # 更新回合进度条
        episode_pbar.update(1)
        episode_pbar.set_postfix({
            '平均奖励': f'{avg_episode_reward:.3f}',
            '吞吐量': f'{episode_metrics["throughput"]:.3f}',
            '分叉率': f'{episode_metrics["fork_rate"]:.3f}'
        })

        # 每10个episode打印详细统计
        if verbose and episode % 1 == 0:
            print(f"Episode {episode} 统计:")
            print(f"  平均奖励: {avg_episode_reward:.3f}")
            print(f"  吞吐量: {episode_metrics['throughput']:.3f}")
            print(f"  成功率: {episode_metrics['success_rate']:.3f}")
            print(f"  分叉率: {episode_metrics['fork_rate']:.3f}")
            print(f"  网络健康度: {episode_metrics['network_health']:.3f}")
            print(f"  平均不活跃度: {episode_metrics['avg_inactivity']:.1f}")
            game_stats = env.get_mechanism_statistics()
            print(f"  博弈机制:")
            print(f"    - 活跃出块节点: {game_stats['active_proposers']}")
            print(f"    - 强制出块次数: {game_stats['forced_proposals']}")
            print(f"    - 动态阈值: {game_stats['dynamic_threshold']:.1f}")

    diagnostic_logger.close()

    # Opt-in only. New infrastructure never silently overwrites historical results.
    if save_workbooks:
        try:
            # 保存基本指标
            basic_file = save_metrics_to_excel(performance_metrics, output_dir=output_dir)

            # 保存详细指标
            detailed_file = save_detailed_metrics_to_excel(
                env, performance_metrics, adaptation_stats, output_dir=output_dir
            )

            print(f"\n指标文件已保存:")
            print(f"基本指标: {basic_file}")
            print(f"详细指标: {detailed_file}")

        except Exception as e:
            print(f"保存Excel文件时出错: {e}")

    # 关闭回合进度条
    episode_pbar.close()
    return env.nodes, episode_rewards, performance_metrics, adaptation_stats


def train_marl_consensus_with_save(num_episodes=50, num_steps_per_episode=100,
                                   num_nodes=3, transaction_rate=3,
                                   use_enhanced_state=True, environment=None,
                                   save_data=True, output_dir="results_revision"):
    """带数据保存的训练函数"""

    # 原有的训练代码...
    trained_nodes, episode_rewards, performance_metrics, adaptation_stats = train_marl_consensus(
        num_episodes=num_episodes,
        num_steps_per_episode=num_steps_per_episode,
        num_nodes=num_nodes,
        transaction_rate=transaction_rate,
        use_enhanced_state=use_enhanced_state,
        environment=environment,
        output_dir=output_dir,
        save_workbooks=save_data,
    )

    # 保存训练数据
    if save_data:
        env = environment if environment else None
        data_file = save_training_data(trained_nodes, episode_rewards, performance_metrics,
                                       adaptation_stats, env,
                                       output_dir=f"{output_dir}/training_data")
        print(f"训练数据已保存: {data_file}")

    return trained_nodes, episode_rewards, performance_metrics, adaptation_stats


def main():
    """主函数 - 专注于状态增强对比实验"""
    apply_threading_patch()

    print("区块链共识与代币智能体集成实验 - 带数据保存")
    print("=" * 50)

    # 设置随机种子
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    try:
        # 使用新的训练函数（带数据保存）
        trained_nodes, episode_rewards, performance_metrics, adaptation_stats = (
            train_marl_consensus_with_save(
                num_episodes=10,  # 减少episode数以快速测试
                num_steps_per_episode=30,
                num_nodes=10,
                transaction_rate=5,
                save_data=True  # 启用数据保存
            )
        )

        # 显示最终代币余额
        if hasattr(trained_nodes[0], 'env') and hasattr(trained_nodes[0].env, 'token_system'):
            balances = trained_nodes[0].env.token_system.get_agent_balances()
            print("\n🎯🎯 最终代币余额:")
            for agent_id, balance in balances.items():
                print(f"  {agent_id}: {balance:.2f} 代币")

        print("\n" + "=" * 60)
        print("集成实验完成！训练数据已保存。")
        print("=" * 60)

    except Exception as e:
        print(f"实验过程中出现错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
