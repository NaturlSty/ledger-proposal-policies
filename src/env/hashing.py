"""区块/交易/Merkle 根的哈希工具函数。

从原 main.py 抽出，逻辑保持不变。
"""
import hashlib
import json


def calculate_transaction_hash(transaction):
    """计算交易的哈希值"""
    # 将交易数据转换为可哈希的字符串
    tx_data = json.dumps(transaction, sort_keys=True)
    return hashlib.sha256(tx_data.encode()).hexdigest()


def calculate_block_hash(block):
    """计算区块的哈希值"""
    # 创建区块头数据（不包括交易列表，以提高效率）
    block_header = {
        'index': block['index'],
        'previous_hash': block.get('previous_hash', '0'),
        'timestamp': block['timestamp'],
        'validator': block['validator'],
        'merkle_root': block.get('merkle_root', '0')
    }
    header_data = json.dumps(block_header, sort_keys=True)
    return hashlib.sha256(header_data.encode()).hexdigest()


def calculate_merkle_root(transactions):
    """计算交易的Merkle根"""
    if not transactions:
        return "0"

    # 计算每个交易的哈希
    tx_hashes = [calculate_transaction_hash(tx) for tx in transactions]

    # 简单的Merkle树计算（实际应用中应使用完整的二叉树）
    while len(tx_hashes) > 1:
        new_hashes = []
        for i in range(0, len(tx_hashes), 2):
            if i + 1 < len(tx_hashes):
                combined = tx_hashes[i] + tx_hashes[i + 1]
                new_hash = hashlib.sha256(combined.encode()).hexdigest()
            else:
                new_hash = tx_hashes[i]  # 奇数个交易时，最后一个单独处理
            new_hashes.append(new_hash)
        tx_hashes = new_hashes

    return tx_hashes[0] if tx_hashes else "0"
