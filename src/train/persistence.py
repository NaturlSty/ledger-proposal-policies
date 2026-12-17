"""训练结果落盘：Excel 指标、pickle/JSON 训练数据。

从原 main.py 抽出，逻辑保持不变。
"""
import json
import os
import pickle
from datetime import datetime

import pandas as pd


def save_metrics_to_excel(performance_metrics, filename="blockchain_metrics.xlsx",
                          output_dir="results_revision"):
    """将性能指标保存到Excel文件"""
    # 创建数据字典
    data = {
        'Episode': list(range(len(performance_metrics))),
        'Throughput': [metrics['throughput'] for metrics in performance_metrics],
        'Normalized_Replica_Divergence': [metrics.get('normalized_replica_divergence', 0)
                                          for metrics in performance_metrics],
        'Tip_Disagreement_Prevalence': [metrics.get('tip_disagreement_prevalence', 0)
                                        for metrics in performance_metrics],
        'Fork_Event_Incidence': [metrics.get('fork_event_incidence', 0)
                                 for metrics in performance_metrics],
        'Finalized_Block_Success_Rate': [metrics.get('finalized_block_success_rate', 0)
                                         for metrics in performance_metrics],
        'Mechanism_Success_Rate': [metrics.get('mechanism_success_rate', 0)
                                   for metrics in performance_metrics],
        'Legacy_Success_Metric': [metrics.get('legacy_success_metric', 0)
                                  for metrics in performance_metrics],
        # Deprecated aliases retained as explicitly legacy-compatible columns.
        'Fork_Rate': [metrics['fork_rate'] for metrics in performance_metrics],
        'Success_Rate': [metrics['success_rate'] for metrics in performance_metrics],
        'Network_Health': [metrics.get('network_health', 0) for metrics in performance_metrics],
        'Avg_Inactivity': [metrics['avg_inactivity'] for metrics in performance_metrics]
    }

    # 创建DataFrame
    df = pd.DataFrame(data)

    # 确保results目录存在
    os.makedirs(output_dir, exist_ok=True)

    # 保存到Excel文件
    filepath = os.path.join(output_dir, filename)
    df.to_excel(filepath, index=False, engine='openpyxl')

    print(f"性能指标已保存到: {filepath}")
    return filepath


def save_detailed_metrics_to_excel(env, performance_metrics, adaptation_stats,
                                   filename="detailed_metrics.xlsx",
                                   output_dir="results_revision"):
    """保存更详细的指标数据"""
    data = {
        'Episode': list(range(len(performance_metrics))),
        'Throughput': [metrics['throughput'] for metrics in performance_metrics],
        'Normalized_Replica_Divergence': [metrics.get('normalized_replica_divergence', 0)
                                          for metrics in performance_metrics],
        'Tip_Disagreement_Prevalence': [metrics.get('tip_disagreement_prevalence', 0)
                                        for metrics in performance_metrics],
        'Fork_Event_Incidence': [metrics.get('fork_event_incidence', 0)
                                 for metrics in performance_metrics],
        'Finalized_Block_Success_Rate': [metrics.get('finalized_block_success_rate', 0)
                                         for metrics in performance_metrics],
        'Mechanism_Success_Rate': [metrics.get('mechanism_success_rate', 0)
                                   for metrics in performance_metrics],
        'Legacy_Success_Metric': [metrics.get('legacy_success_metric', 0)
                                  for metrics in performance_metrics],
        'Fork_Rate': [metrics['fork_rate'] for metrics in performance_metrics],
        'Success_Rate': [metrics['success_rate'] for metrics in performance_metrics],
        'Avg_Inactivity': [metrics['avg_inactivity'] for metrics in performance_metrics],
        'Blockchain_Length': [metrics.get('blockchain_length', 0) for metrics in performance_metrics],
        'Total_Transactions': [metrics.get('total_transactions', 0) for metrics in performance_metrics]
    }

    # 如果有自适应统计信息，也添加进去
    if adaptation_stats:
        for i, stats in enumerate(adaptation_stats):
            for key, value in stats.items():
                if f'Adaptation_{key}' not in data:
                    data[f'Adaptation_{key}'] = [0] * len(performance_metrics)
                if i < len(data[f'Adaptation_{key}']):
                    data[f'Adaptation_{key}'][i] = value

    df = pd.DataFrame(data)
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, filename)
    df.to_excel(filepath, index=False, engine='openpyxl')
    print(f"详细指标已保存到: {filepath}")
    return filepath


def save_training_data(trained_nodes, episode_rewards, performance_metrics,
                       adaptation_stats, env, filename=None,
                       output_dir=os.path.join("results_revision", "training_data")):
    """
    保存训练数据到文件，供后续分析使用

    Args:
        trained_nodes: 训练好的节点列表
        episode_rewards: 每轮奖励
        performance_metrics: 性能指标
        adaptation_stats: 自适应参数统计
        env: 环境对象
        filename: 保存文件名（可选）
    """
    if filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"training_data_{timestamp}.pkl"

    # 创建结果目录
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, filename)

    # 准备要保存的数据
    training_data = {
        'metadata': {
            'save_time': datetime.now().isoformat(),
            'num_nodes': len(trained_nodes),
            'num_episodes': len(episode_rewards),
            'training_steps': env.current_step if hasattr(env, 'current_step') else 0
        },
        'nodes_info': extract_nodes_info(trained_nodes),
        'episode_rewards': episode_rewards,
        'performance_metrics': performance_metrics,
        'adaptation_stats': adaptation_stats,
        'environment_state': extract_environment_state(env),
        'consensus_history': getattr(env, 'consensus_history', []) if env else [],
        'game_theory_stats': extract_game_theory_stats(env)
    }

    # 保存为pickle文件（保留对象结构）
    with open(filepath, 'wb') as f:
        pickle.dump(training_data, f)

    # 同时保存为JSON格式（便于查看）
    json_filepath = filepath.replace('.pkl', '.json')
    save_as_json(training_data, json_filepath)

    print(f"训练数据已保存到: {filepath}")
    print(f"JSON格式数据已保存到: {json_filepath}")

    return filepath


def extract_nodes_info(nodes):
    """提取节点信息"""
    nodes_info = []
    for i, node in enumerate(nodes):
        node_info = {
            'node_id': getattr(node, 'node_id', i),
            'node_type': getattr(node, 'node_type', 'unknown'),
            'receive_probability': getattr(node, 'receive_probability', 1.0),
            'blockchain_length': len(getattr(node, 'blockchain', [])),
            'transaction_pool_size': len(getattr(node, 'transaction_pool', [])),
            'exploration_rate': getattr(node, 'exploration_rate', 0.1),
            'consecutive_inactive_rounds': getattr(node, 'consecutive_inactive_rounds', 0)
        }

        # 如果有代币智能体信息
        if hasattr(node, 'token_agent_id'):
            node_info['token_agent_id'] = node.token_agent_id

        nodes_info.append(node_info)

    return nodes_info


def extract_environment_state(env):
    """提取环境状态"""
    if env is None:
        return {}

    env_state = {
        'current_step': getattr(env, 'current_step', 0),
        'num_nodes': getattr(env, 'num_nodes', 0),
        'transaction_rate': getattr(env, 'transaction_rate', 0),
        'finalized_blocks_count': len(getattr(env, 'finalized_blocks', [])),
        'pending_transactions_count': len(getattr(env, 'pending_transactions', [])),
        'use_enhanced_state': getattr(env, 'use_enhanced_state', False)
    }

    # 提取博弈机制状态
    if hasattr(env, 'game_theory'):
        gt = env.game_theory
        env_state['game_theory'] = {
            'base_reward': getattr(gt, 'current_base_reward', 0),
            'base_penalty': getattr(gt, 'base_penalty', 0),
            'inactivity_threshold': getattr(gt, 'inactivity_threshold', 0),
            'decay_factor': getattr(gt, 'current_decay_factor', 0)
        }

    # 提取自适应机制状态
    if hasattr(env, 'adaptive_mechanism'):
        am = env.adaptive_mechanism
        env_state['adaptive_mechanism'] = {
            'base_reward': getattr(am, 'base_reward', 0),
            'base_penalty': getattr(am, 'base_penalty', 0),
            'inactivity_threshold': getattr(am, 'inactivity_threshold', 0),
            'decay_factor': getattr(am, 'decay_factor', 0),
            'training_phase': getattr(am, 'training_phase', 'initial')
        }

    return env_state


def extract_game_theory_stats(env):
    """提取博弈机制统计"""
    if not hasattr(env, 'game_theory'):
        return {}

    gt = env.game_theory
    stats = {
        'node_history': dict(getattr(gt, 'node_history', {})),
        'consensus_success_count': getattr(gt, 'consensus_success_count', 0),
        'total_rounds': getattr(gt, 'total_rounds', 0),
        'success_rate': getattr(gt, 'consensus_success_count', 0) / max(1, getattr(gt, 'total_rounds', 1))
    }

    return stats


def save_as_json(training_data, filename):
    """将数据保存为JSON格式（处理不可序列化的对象）"""

    def json_serializable(obj):
        """将对象转换为JSON可序列化的格式"""
        if isinstance(obj, (int, float, str, bool, type(None))):
            return obj
        elif isinstance(obj, (list, tuple)):
            return [json_serializable(item) for item in obj]
        elif isinstance(obj, dict):
            return {str(key): json_serializable(value) for key, value in obj.items()}
        elif hasattr(obj, '__dict__'):
            return json_serializable(obj.__dict__)
        else:
            return str(obj)

    serializable_data = json_serializable(training_data)

    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(serializable_data, f, indent=2, ensure_ascii=False)
