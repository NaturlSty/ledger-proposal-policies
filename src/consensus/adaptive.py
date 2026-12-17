# AdaptiveParameterMechanism.py
from collections import deque
import statistics
from src.config import AdaptiveParameterConfig


class AdaptiveParameterMechanism:
    """自适应参数调整机制"""

    def __init__(self, config=None, target_throughput_override=None, logging_enabled=True):
        # 使用传入的配置或默认配置
        self.config = config if config else AdaptiveParameterConfig()
        self.logging_enabled = logging_enabled
        # 吞吐目标可被覆盖（新 per-round 口径下 TARGET_THROUGHPUT=10 错配，需按规模重标定）
        self._target_throughput_override = target_throughput_override

        # 初始化历史数据队列
        self.parameter_change_log = deque(maxlen=self.config.PARAMETER_CHANGE_LOG_LENGTH)
        self.throughput_history = deque(maxlen=self.config.HISTORY_QUEUE_LENGTH)
        self.fork_rate_history = deque(maxlen=self.config.HISTORY_QUEUE_LENGTH)
        self.success_rate_history = deque(maxlen=self.config.HISTORY_QUEUE_LENGTH)
        self.network_health_history = deque(maxlen=self.config.HISTORY_QUEUE_LENGTH)

        # 基础参数
        self.adaptation_interval = self.config.ADAPTATION_INTERVAL
        self.adaptation_rate = self.config.ADAPTATION_RATE
        self.adaptation_step = 0

        # 性能趋势
        self.performance_trends = {
            'throughput_trend': 'stable',
            'success_rate_trend': 'stable',
            'fairness_trend': 'stable'
        }

        # 训练状态
        self.total_steps = 0
        self.stable_epochs = 0
        self.training_phase = 'early'

        # 吞吐量保护
        self.throughput_decline_count = 0
        self.last_throughput = 0

        # 诊断（自适应消融 metric (b)）：证明新吞吐口径下自适应真在工作
        self.last_throughput_gap = 0.0       # 最近一次计算的 throughput_gap
        self.protection_trigger_count = 0    # 吞吐保护逻辑累计触发次数
        self.adaptation_call_count = 0       # scheduled controller update calls
        self.parameter_trajectory = []       # one snapshot per scheduled update

        # 动态参数（会在运行时调整）
        self.base_reward = self.config.BASE_REWARD
        self.base_penalty = self.config.BASE_PENALTY
        self.inactivity_threshold = self.config.INACTIVITY_THRESHOLD
        self.decay_factor = self.config.DECAY_FACTOR

        # 目标值
        self.throughput_baseline = self.config.THROUGHPUT_BASELINE
        self.target_throughput = (self._target_throughput_override
                                  if self._target_throughput_override is not None
                                  else self.config.TARGET_THROUGHPUT)
        self.target_fork_rate = self.config.TARGET_FORK_RATE
        self.target_success_rate = self.config.TARGET_SUCCESS_RATE

    def _analyze_performance_trends(self, current_metrics):
        """分析性能趋势"""
        if current_metrics['throughput'] < self.throughput_baseline * 0.7:
            self.performance_trends['throughput_trend'] = 'declining'
        elif current_metrics['throughput'] > self.throughput_baseline * 1.3:
            self.performance_trends['throughput_trend'] = 'improving'
        else:
            self.performance_trends['throughput_trend'] = 'stable'

    def update_training_phase(self):
        """根据训练进度调整阶段"""
        self.total_steps += 1

        if self.total_steps < self.config.EARLY_PHASE_STEPS:
            self.training_phase = 'early'
        elif self.total_steps < self.config.MIDDLE_PHASE_STEPS:
            self.training_phase = 'middle'
        else:
            self.training_phase = 'late'

    def get_phase_adjustment_factors(self):
        """根据训练阶段返回调整因子"""
        return self.config.PHASE_ADJUSTMENT_FACTORS[self.training_phase]

    def update_network_metrics(self, global_state, consensus_result):
        """更新网络指标历史"""
        throughput = global_state.get('throughput', 0)
        self.throughput_history.append(throughput)

        # 检查吞吐量是否下降
        if len(self.throughput_history) > 1:
            current_throughput = throughput
            previous_throughput = self.throughput_history[-2]

            if current_throughput < previous_throughput * self.config.THROUGHPUT_PROTECTION['decline_threshold']:
                self.throughput_decline_count += 1
            else:
                self.throughput_decline_count = max(0, self.throughput_decline_count - 1)

        fork_rate = consensus_result.get(
            'normalized_replica_divergence', consensus_result.get('fork_rate', 0)
        )
        self.fork_rate_history.append(fork_rate)

        success_rate = consensus_result.get('controller_success')
        if success_rate is None:
            # Compatibility for callers outside the versioned environment.
            success_rate = consensus_result.get(
                'block_finalization_success', consensus_result.get('success_rate', 0)
            )
        self.success_rate_history.append(success_rate)

        network_health = global_state.get('network_health', 0.5)
        self.network_health_history.append(network_health)

    def calculate_performance_gap(self):
        """计算性能差距"""
        if len(self.throughput_history) < self.config.MIN_ADAPTATION_DATA_POINTS:
            return {
                'throughput_gap': 0,
                'fork_rate_gap': 0,
                'success_rate_gap': 0,
                'overall_gap': 0
            }

        window_size = min(self.config.PERFORMANCE_WINDOW_SIZE, len(self.throughput_history))
        recent_throughput = statistics.mean(list(self.throughput_history)[-window_size:])
        recent_fork_rate = statistics.mean(list(self.fork_rate_history)[-window_size:])
        recent_success_rate = statistics.mean(list(self.success_rate_history)[-window_size:])

        if (self.logging_enabled and
                self.total_steps % self.config.LOGGING_INTERVALS['performance_log'] == 0):
            print(f"最近窗口的平均吞吐量为{recent_throughput:.3f}")
            print(f"最近窗口的平均分叉率为{recent_fork_rate:.3f}")
            print(f"最近窗口的平均成功率为{recent_success_rate:.3f}")

        # 使用配置中的分母保护值
        throughput_gap = (recent_throughput - self.target_throughput) / max(
            self.config.DENOMINATOR_PROTECTION['throughput'], self.target_throughput
        )
        fork_rate_gap = (self.target_fork_rate - recent_fork_rate) / max(
            self.config.DENOMINATOR_PROTECTION['fork_rate'], self.target_fork_rate
        )
        success_rate_gap = (recent_success_rate - self.target_success_rate) / max(
            self.config.DENOMINATOR_PROTECTION['success_rate'], self.target_success_rate
        )

        # 使用配置中的限制值
        throughput_gap = max(
            -self.config.ADJUSTMENT_LIMITS['throughput_gap_clamp'],
            min(self.config.ADJUSTMENT_LIMITS['throughput_gap_clamp'], throughput_gap)
        )
        fork_rate_gap = max(
            -self.config.ADJUSTMENT_LIMITS['fork_rate_gap_clamp'],
            min(self.config.ADJUSTMENT_LIMITS['fork_rate_gap_clamp'], fork_rate_gap)
        )
        success_rate_gap = max(
            -self.config.ADJUSTMENT_LIMITS['success_rate_gap_clamp'],
            min(self.config.ADJUSTMENT_LIMITS['success_rate_gap_clamp'], success_rate_gap)
        )

        # 使用配置中的权重
        overall_gap = (
                self.config.PERFORMANCE_WEIGHTS['throughput_weight'] * throughput_gap +
                self.config.PERFORMANCE_WEIGHTS['success_rate_weight'] * success_rate_gap +
                self.config.PERFORMANCE_WEIGHTS['fork_rate_weight'] * fork_rate_gap
        )

        return {
            'throughput_gap': throughput_gap,
            'fork_rate_gap': fork_rate_gap,
            'success_rate_gap': success_rate_gap,
            'overall_gap': overall_gap
        }

    def is_performance_stable(self, performance_gap):
        """检查性能是否稳定"""
        if abs(performance_gap['overall_gap']) < self.config.STABLE_THRESHOLD:
            self.stable_epochs += 1
        else:
            self.stable_epochs = 0

        return self.stable_epochs >= self.config.REQUIRED_STABLE_EPOCHS

    def should_protect_throughput(self):
        """检查是否需要启动吞吐量保护"""
        return self.throughput_decline_count >= self.config.THROUGHPUT_PROTECTION['decline_count_trigger']

    def adapt_parameters(self, global_state, consensus_result):
        """Run one scheduled update using already-recorded step metrics.

        ``BlockchainEnvironment.update_adaptive_mechanism`` owns per-step phase
        and metric updates. Keeping them out of this method prevents the former
        double update at adaptation boundaries.
        """
        self.adaptation_call_count += 1

        if len(self.throughput_history) < self.config.MIN_ADAPTATION_DATA_POINTS:
            self.parameter_trajectory.append(self.get_current_params().copy())
            return False

        throughput_protection = self.should_protect_throughput()
        if throughput_protection:
            self.protection_trigger_count += 1  # 诊断：保护逻辑触发计数
            if self.logging_enabled:
                print("[warn] 检测到吞吐量持续下降，启动保护机制")

        performance_gap = self.calculate_performance_gap()
        overall_gap = performance_gap['overall_gap']
        self.last_throughput_gap = performance_gap['throughput_gap']  # 诊断：记录最近 gap

        phase_factors = self.get_phase_adjustment_factors()
        min_gap = phase_factors['min_adaptation_gap']

        if abs(overall_gap) < min_gap and not throughput_protection:
            self.parameter_trajectory.append(self.get_current_params().copy())
            return False

        if not throughput_protection and self.is_performance_stable(performance_gap):
            if (self.logging_enabled and
                    self.total_steps % self.config.LOGGING_INTERVALS['stability_log'] == 0):
                print("性能稳定，暂不调整参数")
            self.parameter_trajectory.append(self.get_current_params().copy())
            return False

        old_params = self.get_current_params()

        adjustment_factor = self.config.ADAPTATION_SPEED * overall_gap * phase_factors['reward_factor']

        # 吞吐量调整
        if performance_gap['throughput_gap'] < self.config.PERFORMANCE_GAP_THRESHOLDS['throughput_trigger']:
            reward_adjustment = abs(adjustment_factor) * phase_factors['reward_factor']
            self.base_reward = self._clamp(
                self.base_reward * (1 + reward_adjustment),
                self.config.MIN_REWARD, self.config.MAX_REWARD
            )
            self.throughput_decline_count = 0

        # 正常惩罚调整
        if performance_gap['fork_rate_gap'] < self.config.PERFORMANCE_GAP_THRESHOLDS['fork_rate_trigger']:
            penalty_adjustment = abs(adjustment_factor) * 0.15 * phase_factors['penalty_factor']
            self.base_penalty = self._clamp(
                self.base_penalty * (1 + penalty_adjustment),
                self.config.MIN_PENALTY, self.config.MAX_PENALTY
            )

        # 调整不活跃阈值
        network_health = statistics.mean(self.network_health_history) if self.network_health_history else 0.5
        health_threshold = (self.config.NETWORK_HEALTH_THRESHOLD +
                            (self.config.NETWORK_HEALTH_EARLY_BONUS if self.training_phase == 'early' else 0))

        if network_health < health_threshold:
            threshold_adjustment = -abs(adjustment_factor) * self.config.ADJUSTMENT_LIMITS[
                'threshold_adjustment_multiplier']
            self.inactivity_threshold = self._clamp(
                self.inactivity_threshold * (1 + threshold_adjustment),
                self.config.MIN_THRESHOLD, self.config.MAX_THRESHOLD
            )

        # 调整衰减因子
        if (performance_gap['success_rate_gap'] < self.config.PERFORMANCE_GAP_THRESHOLDS['success_rate_trigger']):
            decay_adjustment = -abs(adjustment_factor) * self.config.ADJUSTMENT_LIMITS['decay_adjustment_multiplier']
            self.decay_factor = self._clamp(
                self.decay_factor * (1 + decay_adjustment),
                self.config.MIN_DECAY, self.config.MAX_DECAY
            )

        # 记录参数变化
        new_params = self.get_current_params()
        if any(old_params[key] != new_params[key] for key in old_params):
            change_record = {
                'step': self.total_steps,
                'old_params': old_params,
                'new_params': new_params,
                'performance_gap': performance_gap,
                'training_phase': self.training_phase,
                'reason': "吞吐量保护" if throughput_protection else self._get_adjustment_reason(performance_gap,
                                                                                                 network_health)
            }
            self.parameter_change_log.append(change_record)

            if (self.logging_enabled and
                    (self.total_steps % self.config.LOGGING_INTERVALS['parameter_log'] == 0
                     or throughput_protection)):
                print(f"=== 参数调整 (阶段: {self.training_phase}) ===")
                print(f"原因: {change_record['reason']}")
                print(f"奖励: {old_params['base_reward']:.2f} → {new_params['base_reward']:.2f}")
                print(f"惩罚: {old_params['base_penalty']:.2f} → {new_params['base_penalty']:.2f}")
                print(f"阈值: {old_params['inactivity_threshold']:.2f} → {new_params['inactivity_threshold']:.2f}")
                print(f"衰减: {old_params['decay_factor']:.3f} → {new_params['decay_factor']:.3f}")
                if throughput_protection:
                    print(f"吞吐量下降计数: {self.throughput_decline_count}")
                print("=" * 40)

            self.parameter_trajectory.append(new_params.copy())
            return True

        self.parameter_trajectory.append(new_params.copy())
        return False

    def _clamp(self, value, min_val, max_val):
        """限制数值在指定范围内"""
        return max(min_val, min(max_val, value))

    def _get_adjustment_reason(self, performance_gap, network_health):
        """生成参数调整原因描述"""
        reasons = []

        if performance_gap['throughput_gap'] < self.config.PERFORMANCE_GAP_THRESHOLDS['throughput_trigger']:
            reasons.append("吞吐量不足")
        if performance_gap['fork_rate_gap'] < -0.3:  # 这个值可以也移到配置中
            reasons.append("分叉率过高")
        if performance_gap['success_rate_gap'] < self.config.PERFORMANCE_GAP_THRESHOLDS['success_rate_trigger']:
            reasons.append("成功率偏低")
        if network_health < 0.55:
            reasons.append("网络健康度低")
        elif network_health > 0.8:
            reasons.append("网络健康度高")

        return "，".join(reasons) if reasons else "周期性调整"

    def get_current_params(self):
        """获取当前参数值"""
        return {
            'base_reward': self.base_reward,
            'base_penalty': self.base_penalty,
            'inactivity_threshold': self.inactivity_threshold,
            'decay_factor': self.decay_factor
        }
