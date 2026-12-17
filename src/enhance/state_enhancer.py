import hashlib

import torch
from jinja2.utils import LRUCache
import numpy as np


# 共享单例缓存：所有节点复用同一个 BERT，避免 n× 加载与 n× 显/内存占用。
# BERT 在 eval 下是确定性的，共享后嵌入数值与 per-node 实例一致（GPU 与 CPU
# 之间可能有 ~1e-6 级浮点差异，对策略不构成实质影响）。
_SHARED_ENHANCERS = {}


def get_shared_enhancer(model_name="bert-base-uncased", cache_size=4096):
    """返回进程内共享的 LMStateEnhancer 单例（按 model_name 区分）。"""
    if model_name not in _SHARED_ENHANCERS:
        _SHARED_ENHANCERS[model_name] = LMStateEnhancer(model_name, cache_size=cache_size)
    return _SHARED_ENHANCERS[model_name]


class LMStateEnhancer:
    """方案1：增强状态表示"""

    def __init__(self, model_name, cache_size=1000):
        # Keep the retired, opt-in encoder from becoming a mandatory dependency
        # for corrected experiments where use_enhanced_state=False.
        from transformers import AutoTokenizer, AutoModel

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.cache = LRUCache(cache_size)
        self.embedding_dim = 768  # BERT-base的维度

    def generate_cache_key(self, numerical_state, textual_context):
        """生成缓存键"""
        state_str = ','.join([f"{x:.4f}" for x in numerical_state])
        context_str = str(textual_context.get('blockchain_length', 0)) + \
                      str(textual_context.get('total_transactions', 0))
        combined = state_str + context_str
        return hashlib.md5(combined.encode()).hexdigest()

    def analyze_recent_patterns(self, global_context):
        """分析近期模式"""
        patterns = []

        # 模拟模式分析逻辑
        tx_pool_size = global_context.get('average_tx_pool_size', 0)
        if tx_pool_size > 50:
            patterns.append("交易池负载较高，可能存在网络拥堵")
        elif tx_pool_size < 5:
            patterns.append("交易池负载较低，网络运行流畅")
        else:
            patterns.append("交易池负载正常")

        blockchain_len = global_context.get('blockchain_length', 0)
        if blockchain_len > 0:
            growth_rate = blockchain_len / global_context.get('current_step', 1)
            if growth_rate > 0.1:
                patterns.append("区块链增长迅速，共识活跃")
            else:
                patterns.append("区块链增长稳定")

        return "\n".join([f"- {pattern}" for pattern in patterns])
    def enhance_state(self, numerical_state, textual_context):
        """增强状态表示"""
        cache_key = self.generate_cache_key(numerical_state, textual_context)

        if cache_key in self.cache:
            return self.cache[cache_key]

        # 生成丰富的状态描述
        state_description = self.generate_state_description(numerical_state, textual_context)

        # 使用LM提取语义特征
        with torch.no_grad():
            inputs = self.tokenizer(state_description, return_tensors='pt',
                                    truncation=True, max_length=512)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            outputs = self.model(**inputs)
            semantic_features = outputs.last_hidden_state.mean(dim=1).squeeze().detach().cpu().numpy()

        # 融合数值特征和语义特征
        enhanced_state = np.concatenate([numerical_state, semantic_features])

        self.cache[cache_key] = enhanced_state
        return enhanced_state

    def generate_state_description(self, numerical_state, global_context):
        """生成详细的状态描述文本"""
        # - 资源利用率: {numerical_state[3]: .2f}(如果状态维度 > 3)
        description = f"""
        区块链节点状态分析 - 时间步: {global_context.get('current_step', 0)}

        本地观测指标:
        - 交易池负载: {numerical_state[0]:.1f} 笔交易
        - 网络延迟估计: {numerical_state[1]:.2f} 秒
        - 邻居节点活跃度: {numerical_state[2]:.2f}
        

        全局系统状态:
        - 区块链长度: {global_context.get('blockchain_length', 0)} 个区块
        - 系统吞吐量: {global_context.get('throughput', 0):.2f} TPS
        - 共识延迟: {global_context.get('consensus_latency', 0):.2f} 秒
        - 网络健康度: {global_context.get('network_health', 0):.2f}/1.0

        近期事件模式:
        {self.analyze_recent_patterns(global_context)}

        决策上下文:
        - 当前是否需要优先处理高价值交易?
        - 网络是否处于拥堵状态?
        - 是否存在潜在的安全威胁?
        - 资源约束条件如何?
        """
        return description
