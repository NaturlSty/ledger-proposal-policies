"""将代币智能体系统集成到区块链环境中。

从原 main.py 抽出。原先在这里通过 monkey-patch 给 NodeAgent 注入
``token_agent_id``；现已直接写进 NodeAgent.__init__，故此处不再打补丁。
"""
from src.token_system.token_agent import create_default_model_client
from src.token_system.token_agent_system import TokenAgentSystem


def integrate_token_agents(blockchain_env):
    """将代币智能体系统集成到区块链环境中"""

    # 创建代币智能体系统
    token_system = TokenAgentSystem(model_client=create_default_model_client())

    # 为每个节点创建对应的代币智能体
    for i, node in enumerate(blockchain_env.nodes):
        agent_id = f"agent_{i}"
        node_id = f"node_{i}"
        token_system.register_agent(agent_id, node_id, initial_balance=100.0)

        # 将代币智能体引用保存到节点中
        node.token_agent_id = agent_id

    # 设置区块链回调
    def blockchain_callback(transaction):
        """将代币交易添加到节点交易池"""
        # 找到对应的节点（通过发送方或接收方）
        for node in blockchain_env.nodes:
            if (hasattr(node, 'token_agent_id') and
                    (transaction['sender'] == node.token_agent_id or
                     transaction['receiver'] == node.token_agent_id)):
                if not hasattr(node, 'transaction_pool'):
                    node.transaction_pool = []
                node.transaction_pool.append(transaction)
                break

    token_system.blockchain_callback = blockchain_callback

    # 修改环境step方法以包含代币智能体逻辑
    original_step = blockchain_env.step

    def new_step(actions):
        # 运行代币智能体自主行动
        token_system.run_autonomous_cycle()

        # 执行原有的环境步骤
        next_state, rewards, done = original_step(actions)

        # 将节点奖励分发到对应智能体
        rewards_map = {}
        for i, reward in enumerate(rewards):
            agent_id = f"agent_{i}"
            rewards_map[agent_id] = reward

        token_system.distribute_rewards(rewards_map)

        return next_state, rewards, done

    blockchain_env.step = new_step
    blockchain_env.token_system = token_system

    return blockchain_env
