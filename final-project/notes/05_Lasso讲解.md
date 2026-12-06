# Lasso 讲解（2026-11-27）

文中数字来自 T1 通胀任务，用 2001–2019 年的 227 个月训练。

## 1. 从线性回归说起（Week 8）
线性回归就是找一组权重 w 和截距 b：
  预测值 = w1·x1 + w2·x2 + … + w15·x15 + b
然后让 MSE（预测误差平方的平均）最小。

## 2. 问题：变量多、数据少，普通线性回归会把噪声当成规律
我们有 15 个变量，但训练数据只有 227 个月。普通线性回归会给每一个变量都分一点权重，结果如下（标准化后的权重）：

| 变量 | 权重 | 合理吗 |
|---|---|---|
| 基数效应 | −0.556 | 合理 |
| 本月油价 | +0.218 | 合理 |
| 上月油价 | +0.206 | 合理 |
| GDP | +0.126 | 可疑 |
| 利率 | +0.125 | 可疑 |
| 黄金 | +0.043 | 可疑 |
| 欧元、日元、标普…… | 0.003–0.03 | 很可能是巧合 |

这就像一个学生把练习题里的巧合也背了下来，换一套题就答错。

## 3. Lasso 改了什么：给每个权重收"税"
Lasso 要最小化的不只是误差，而是：
  MSE + α × (|w1| + |w2| + … + |w15|)
- 第一项：预测要准。
- 第二项：权重的绝对值越大，罚得越多，可以想成每单位权重都要交一份"税"。
- α：税率，是我们要设的旋钮。

## 4. 为什么有些权重会变成正好 0
可以把每个变量想成要交"房租"的租客：用了它，误差能降一点；但它的权重每大一点，就要多交 α 的房租。
- 如果一个变量能让误差降得比房租多，就保留它，只是权重会被压小一点。
- 如果降得还不够付房租，最划算的做法就是权重 = 0，等于直接不用它。

对比 Ridge：Ridge 收的是 w² 的税。w = 0.01 时，w² = 0.0001，几乎不用交税，所以 Ridge 下的小权重会一直保留，只是很小，不会变成 0。Lasso 收 |w| 的税，w = 0.01 也要交 0.01，小权重就"住不起"了。

一句话：**Ridge 让所有变量都"小声说话"，Lasso 直接让没用的变量"闭嘴"。**

## 5. α（税率）怎么选
在我们的数据上，税率越高，留下的变量越少：

| α | 留下几个变量 | 留下哪些 |
|---|---|---|
| 0.0001 | 15 | 全部（几乎等于普通线性回归） |
| 0.01 | 13 | |
| 0.05 | 7 | 油价 ×2、基数效应，加上几个很小的 |
| **0.147（选中）** | **3** | **本月油价、上月油价、基数效应** |
| 0.3 | 2 | 基数效应、本月油价（已经很小） |
| 0.6 | 0 | 什么都不用，只预测一个常数 |

选法：试了 22 个 α，每个都在验证集（2015–2019）上算 RMSE，挑最低的那个。测试集没有参与选择。

## 6. 为什么要先标准化（StandardScaler，Week 6 和 Week 8 都学过）
油价每月变化的标准差大约是 9%，基数效应的标准差只有 0.5。如果不先统一单位，同样的税率对两个变量是不公平的：天然数字大的变量，只需要很小的权重。所以先把每个变量变成"均值 0、标准差 1"，再收税。

## 7. 我们最终的模型，换回原始单位
  下个月通胀变化 ≈ 0.265 + 0.0152 × 本月油价变化% + 0.0096 × 上月油价变化% − 0.83 × 基数效应

例子：本月油价涨 10%，上月没变，基数效应是 0.5（去年同期那两个月物价共涨了 0.5%）：
  0.265 + 0.0152×10 + 0 − 0.83×0.5 = 0.265 + 0.152 − 0.415 ≈ 0.00
意思是：油价上涨的推动和基数效应的拉低差不多抵消了，预测下个月通胀基本不变。

（walk-forward 每年重新训练一次，所以每年的系数会略有不同。上面这组是用 2001–2019 年训练出来的。）

## 8. 局限
- 它仍然是一条直线式的关系，学不到弯曲的关系。
- 收税会把真实的效应也压小：本月油价的权重从 0.218 被压到了 0.138。这是用一点偏差换来更稳定的代价。
- 权重表示的是关联，不是因果。

## 9. 代码（sklearn）
```python
from sklearn.linear_model import Lasso
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

model = make_pipeline(StandardScaler(), Lasso(alpha=0.147))
model.fit(X_train, y_train)
model.predict(X_test)
```

## 10. 给组员的英文版
> Lasso is linear regression with a "tax" on the size of each weight. If a variable doesn't reduce the error enough to pay its tax, Lasso sets its weight to exactly zero, so it picks the useful variables for us. We gave it 15 variables and picked the tax rate on the 2015-2019 validation data. It kept only 3: this month's oil price change, last month's oil price change, and the base effect (how much prices rose in the same months last year, which drop out of the yearly inflation number). Everything else got a weight of zero.
