"""SKILL #2 —— 模型与训练(「用什么模型 / 怎么训练」)。
在(已被 feature_engineer 处理过的)训练数据上拟合一个 logistic,给训练集和测试集都输出概率。

v2:训练到 loss 收敛(而非写死迭代数)· lr/L2 经 grid search 选 · 加 L2 防过拟合。
所有超参选择都在「从 train 切出的验证集」上比 —— 绝不碰 test(test 答案拿不到)。"""
import numpy as np


def _fit(Xtr, y, lr, l2, max_iter=20000, tol=1e-6):
    """logistic + L2,全批梯度下降训到 loss 收敛。"""
    n = len(Xtr)
    w = np.zeros(Xtr.shape[1])
    prev = np.inf
    for _ in range(max_iter):
        p = 1 / (1 + np.exp(-Xtr @ w))
        grad = Xtr.T @ (p - y) / n + l2 * w          # L2 梯度
        w -= lr * grad
        loss = -np.mean(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12))
        if abs(prev - loss) < tol:                    # 收敛即停
            break
        prev = loss
    return w


def train_predict(train_X, train_y, test_X):
    Xtr = np.asarray(train_X, float)
    y = np.asarray(train_y, float)
    Xte = np.asarray(test_X, float)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    Xtr = (Xtr - mu) / sd
    Xte = (Xte - mu) / sd
    Xtr = np.hstack([np.ones((len(Xtr), 1)), Xtr])
    Xte = np.hstack([np.ones((len(Xte), 1)), Xte])

    # 从 train 切验证集(grid search 只在它上面比,绝不碰 test)
    perm = np.random.default_rng(0).permutation(len(Xtr))
    cut = int(len(Xtr) * 0.8)
    Xf, yf = Xtr[perm[:cut]], y[perm[:cut]]
    Xv, yv = Xtr[perm[cut:]], y[perm[cut:]]
    best = None
    for lr in (0.01, 0.05, 0.1, 0.3, 1.0):
        for l2 in (0.0, 1e-3, 1e-2, 1e-1):
            w = _fit(Xf, yf, lr, l2)
            acc = float(((1 / (1 + np.exp(-Xv @ w)) >= 0.5) == yv).mean())
            if best is None or acc > best[0]:
                best = (acc, lr, l2)
    # 用选中的超参,在【全部训练集】上重训;返回的 train 概率保持原始顺序(对齐 train_y)
    w = _fit(Xtr, y, best[1], best[2])
    return {
        "train": [float(v) for v in 1 / (1 + np.exp(-Xtr @ w))],
        "test": [float(v) for v in 1 / (1 + np.exp(-Xte @ w))],
    }
