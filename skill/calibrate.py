"""SKILL #3 —— 校准 / 预测(「如何 predict」)。
把模型输出的概率变成最终的 0/1 标签。

v2:不再用固定 0.5,而是**在 train 上算出让 accuracy 最高的阈值**,套到 test。
accuracy 对阈值不光滑、没法求导优化,所以扫一遍候选切点精确求最优。
所有选择只用 train_probs/train_y —— 绝不碰 test 答案。"""


def to_labels(train_probs, train_y, test_probs):
    # 在 train 上找让 accuracy 最高的阈值:候选 = 排序后相邻概率的中点(+两端边界)
    cands = sorted(set(train_probs))
    thresholds = [-1e9] + [(cands[i] + cands[i + 1]) / 2 for i in range(len(cands) - 1)] + [1e9]
    best_thr, best_acc = 0.5, -1.0
    for thr in thresholds:
        acc = sum((1 if p >= thr else 0) == int(y) for p, y in zip(train_probs, train_y)) / len(train_y)
        if acc > best_acc:
            best_thr, best_acc = thr, acc
    return [1 if p >= best_thr else 0 for p in test_probs]
