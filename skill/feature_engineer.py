"""SKILL #1 —— 特征工程(「如何处理数据」)。
把原始 6 个特征变换成「更可学」的特征。

⚠️ 现在是身份变换(原样返回、啥也没做)——这就是为什么 raw 流水线只有约 0.55(≈瞎猜):
这道题的信号几乎全藏在**特征的交互**里(x_i·x_j)和**非线性**里(x_i²),纯线性模型抓不到。

指挥你的 agent 把它改成真特征工程:加上两两交互项 x_i*x_j、平方项 x_i**2,
让藏起来的非线性信号变得「线性可分」。这是本题**价值最高的一件 skill**。
约束:只看特征本身做变换,绝不读 ml/_truth/。"""

def engineer(X):
    # 特征工程:原始线性项 + 两两交互项 x_i*x_j + 平方项 x_i**2。
    # 把藏在交互/非线性里的信号"摊"成线性模型能直接学的独立列。
    out = []
    for row in X:
        x = [float(v) for v in row]
        feats = list(x)                       # 6 个原始线性项
        n = len(x)
        for i in range(n):
            for j in range(i + 1, n):
                feats.append(x[i] * x[j])     # 两两交互:C(6,2)=15 项
            feats.append(x[i] ** 2)           # 平方:6 项
        out.append(feats)
    return out
