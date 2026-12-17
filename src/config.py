# config.py
"""
自适应参数调整机制配置文件
所有参数都集中在这里管理，方便调整和优化
"""


class PPOConfig:
    """PPO 强化学习更新配置。

    默认值复现"修好 ratio 退化后的干净基线"：真正的 clipped PPO、K 个 epoch、
    缓存的 old log-prob；entropy bonus 与 LR 调度本轮仅加实现、默认关闭。
    """

    # 折扣因子
    GAMMA = 0.99
    # 经验回放最小样本数（低于此不更新）与 minibatch 大小
    MIN_BUFFER = 32
    BATCH_SIZE = 32
    # PPO 内层 epoch 数（在同一 minibatch 上、old log-prob 固定下迭代 K 次）
    PPO_EPOCHS = 4
    # clip 边界 ε（沿用原实现的 0.8/1.2，即 ε=0.2）
    CLIP_EPSILON = 0.2
    # 是否对优势做标准化（标准 PPO 做法，提升稳定性）：minibatch 内 (A-mean)/(std+1e-8)
    NORMALIZE_ADVANTAGE = True

    # ---- 数值护栏（与 entropy 无关，不改变"无 entropy 基线"语义，仅防 NaN/爆炸）----
    # global gradient-norm clipping 的 max_norm（策略/价值两网都套）
    GRAD_CLIP_NORM = 0.5
    # old log-prob 的下限保护：避免被 ε-greedy 采到的极低概率动作产生 1e4 量级 ratio。
    # ratio 上界约为 exp(-LOG_PROB_FLOOR)，故 -4.0 => 上界 ~55（个位数到几十）。
    LOG_PROB_FLOOR = -4.0

    # (a) entropy bonus 系数：对应 R3 "entropy 不足、易过早收敛" 的质疑。
    #     默认 0.0（关闭）——本轮只加实现，干净基线不启用。
    ENTROPY_COEF = 0.0

    # (b) 学习率调度：默认关闭。启用时对策略/价值两个优化器套同一指数衰减。
    USE_LR_SCHEDULE = False
    LR_SCHEDULE_GAMMA = 0.999  # 每次 learn() 调用后 lr *= 此值

    # sanity-check：对前 N 次 learn() 调用打印 ratio 分布与 clip 触发率（0 表示不打印）。
    DEBUG_RATIO_UPDATES = 0


class AdaptiveParameterConfig:
    """自适应参数配置类"""

    # 基础调整参数
    ADAPTATION_INTERVAL = 5
    ADAPTATION_RATE = 0.1
    ADAPTATION_SPEED = 3

    # 历史数据队列长度
    HISTORY_QUEUE_LENGTH = 40
    PARAMETER_CHANGE_LOG_LENGTH = 100

    # 性能目标值
    TARGET_THROUGHPUT = 10.0
    TARGET_FORK_RATE = 0.1
    TARGET_SUCCESS_RATE = 0.8
    THROUGHPUT_BASELINE = 1000

    # 稳定性检查参数
    REQUIRED_STABLE_EPOCHS = 10
    STABLE_THRESHOLD = 0.2
    MIN_ADAPTATION_DATA_POINTS = 1
    PERFORMANCE_WINDOW_SIZE = 25

    # 奖励参数范围
    BASE_REWARD = 25.0
    MIN_REWARD = 15.0
    MAX_REWARD = 200.0

    # 惩罚参数范围
    BASE_PENALTY = 1.5
    MIN_PENALTY = 0.5
    MAX_PENALTY = 3.0

    # 不活跃阈值参数范围
    INACTIVITY_THRESHOLD = 12
    MIN_THRESHOLD = 7
    MAX_THRESHOLD = 15

    # 衰减因子参数范围
    DECAY_FACTOR = 0.85
    MIN_DECAY = 0.6
    MAX_DECAY = 0.9

    # 训练阶段阈值
    EARLY_PHASE_STEPS = 1500
    MIDDLE_PHASE_STEPS = 4000

    # 阶段调整因子
    PHASE_ADJUSTMENT_FACTORS = {
        'early': {
            'reward_factor': 0.2,
            'penalty_factor': 0.2,
            'threshold_tolerance': 3.0,
            'min_adaptation_gap': 0.15
        },
        'middle': {
            'reward_factor': 0.4,
            'penalty_factor': 0.6,
            'threshold_tolerance': 2.0,
            'min_adaptation_gap': 0.1
        },
        'late': {
            'reward_factor': 0.7,
            'penalty_factor': 0.9,
            'threshold_tolerance': 1.2,
            'min_adaptation_gap': 0.05
        }
    }

    # 性能差距计算参数
    PERFORMANCE_GAP_THRESHOLDS = {
        'throughput_trigger': -0.1,
        'fork_rate_trigger': -0.35,
        'success_rate_trigger': -0.25,
        'throughput_protection_trigger': -0.25
    }

    # 权重配置
    PERFORMANCE_WEIGHTS = {
        'throughput_weight': 0.4,
        'success_rate_weight': 0.3,
        'fork_rate_weight': 0.3
    }

    # 网络健康度阈值
    NETWORK_HEALTH_THRESHOLD = 0.5
    NETWORK_HEALTH_EARLY_BONUS = 0.15

    # 调整幅度限制
    ADJUSTMENT_LIMITS = {
        'throughput_gap_clamp': 0.7,
        'fork_rate_gap_clamp': 0.7,
        'success_rate_gap_clamp': 0.7,
        'reward_adjustment_multiplier': 1.2,
        'penalty_adjustment_multiplier': 0.5,
        'threshold_adjustment_multiplier': 0.15,
        'decay_adjustment_multiplier': 0.08
    }

    # 吞吐量保护机制
    THROUGHPUT_PROTECTION = {
        'decline_threshold': 0.9,  # 下降10%视为下降
        'decline_count_trigger': 3,  # 连续3次下降触发保护
        'protection_reward_multiplier': 1.2,
        'protection_penalty_multiplier': 0.5
    }

    # 日志输出频率
    LOGGING_INTERVALS = {
        'performance_log': 5,
        'parameter_log': 5,
        'stability_log': 5
    }

    # 分母保护值（避免除零）
    DENOMINATOR_PROTECTION = {
        'throughput': 0.15,
        'fork_rate': 0.15,
        'success_rate': 0.6
    }