# ARIMA + LSTM 动态双向耦合数学支持文档

本文件给出项目中 ARIMA 与 LSTM 残差耦合框架的数学背景、变量定义以及迭代闭环的形式化说明，便于理解和复现实验。

## 1. 问题设定
设 y_t 为目标时间序列（股票收盘价）。我们希望对未来 H 步（例如 H = 10）进行预测。

传统思想：将序列分解为线性可建模部分与非线性残差：

y_t = L_t + R_t

其中 L_t 表示线性部分（由 ARIMA 捕捉），R_t 表示非线性残差（由 LSTM 捕捉）。

最终的预测 
\hat{y}_{t+h} = \hat{L}_{t+h} + \hat{R}_{t+h}

但在动态双向耦合框架中，我们允许 LSTM 的残差预测反馈到线性模型的预测过程，从而形成闭环。下面给出数学细节。

## 2. ARIMA 模型（线性部分）
ARIMA(p,d,q) 可写为：

\phi(B) (1 - B)^d y_t = c + \theta(B) \varepsilon_t

其中 B 为滞后算子（B y_t = y_{t-1}），\phi(B) = 1 - \phi_1 B - ... - \phi_p B^p，\theta(B) = 1 + \theta_1 B + ... + \theta_q B^q，\varepsilon_t 为白噪声。

ARIMA 的目标是在训练段内估计参数 \phi, \theta, d，并产生未来步长的预测 \hat{L}_{t+h}^{ARIMA}。

在本文实现中，我们使用 pmdarima.auto_arima 自动选择 p,d,q：

- auto_arima 在给定搜索空间上使用信息准则（AIC/BIC）和逐步（stepwise）策略进行模型选择；
- 选定模型后通过经验最大似然估计（MLE）或近似方法估计参数，得到预测与 in-sample 拟合值。

优点：自动化模型选择、可处理差分阶数 d 的估计，通常比手工小网格更稳健。

## 3. 残差建模与 LSTM（非线性部分）
定义训练段 ARIMA 的 in-sample 拟合为 \tilde{L}_t，残差序列为：

r_t = y_t - \tilde{L}_t

LSTM 的任务是学习残差的动态：

r_t \approx f(r_{t-1}, r_{t-2}, ..., r_{t-m}; \Theta_{LSTM})

其中 f 表示由 LSTM 参数化的非线性映射，m 为回看窗口（lookback），\Theta_{LSTM} 为 LSTM 的权重。

训练完成后，LSTM 可以递归地对未来 H 步残差进行预测：

\hat{r}_{t+1} = f( r_t, r_{t-1}, ..., r_{t-m+1} )
\hat{r}_{t+2} = f( \hat{r}_{t+1}, r_t, ..., r_{t-m+2} )

以此类推（即自回归式的多步预测）。

## 4. 动态双向耦合（闭环）
经典串联策略：先 ARIMA 得到 \hat{L}_{t+h}，再用 LSTM 预测残差 \hat{r}_{t+h}，并做线性叠加。

双向耦合的关键思想是：将 LSTM 预测的残差用于改进 ARIMA 的预测（或重新拟合），形成反馈回路。

一种实现方式（简化描述）：

1. 在训练区拟合 ARIMA，计算残差 r_t 并训练 LSTM。
2. 对未来步：先用 ARIMA 给出初始预测 \hat{L}_{t+1}^{(0)},...,\hat{L}_{t+H}^{(0)}。
3. 用 LSTM 在残差上进行递归预测得到 \hat{r}_{t+1}^{(0)},...,\hat{r}_{t+H}^{(0)}。
4. 将残差预测反馈到 ARIMA 的预测：构造修正序列 y_t^{(1)} = \hat{L}_{t+h}^{(0)} + \hat{r}_{t+h}^{(0)}，并可选择对 ARIMA 做短期的 rolling update 或直接将线性预测替换为 \hat{L}^{(1)} = \hat{L}^{(0)} + \alpha \hat{r}^{(0)}，其中 \alpha \in [0,1] 为��合系数。
5. 重复步骤 3-4 若干次，直到收敛或达到最大迭代次数。

在实践中，为节省计算成本，我们通常只做单次 ARIMA 预测并将 LSTM 的残差递归预测与 ARIMA 叠加（即一次反馈）。若需严格的双向耦合，也可在每一步将合成序列用作 ARIMA 的输入并重新拟合/更新参数（代价高）。

## 5. 集成（随机森林）
为了融合不同来源的信息（ARIMA 预测、LSTM 残差预测、技术指标等），我们用一个经典的回归集成器（例如随机森林）：

X_t = [ \hat{L}_{t}, \hat{r}_{t}, \hat{L}_{t}+\hat{r}_{t}, \text{MA}_5, \text{MA}_{10}, \text{RSI}, ... ]

目标 y_t 为真实价格，通过在训练区构建类似的特征-目标对来训练随机森林。此方法可以学习如何在不同市况下加权线性与非线性分量。

## 6. 正弦-余弦算法（SCA）用于 LSTM 超参优化
SCA 是一种群体启发式优化算法。给出种群中的解向量 x_i，SCA 用正弦/余弦变换引导个体朝当前最优解移动：

x_i^{t+1} = x_i^t + A \cdot sin(r_3) \cdot | C x_*^t - x_i^t |  (若 r_4 < 0.5)
x_i^{t+1} = x_i^t + A \cdot cos(r_3) \cdot | C x_*^t - x_i^t |  (若 r_4 >= 0.5)

其中 x_*^t 为当前最优解，A 和 C 是随迭代衰减或随机生��的系数，r_3,r_4 为随机数。

我们在实现中用 SCA 对 LSTM 的 hidden units 与学习率做粗搜索，以减少手动调参工作量。由于 SCA 是随机启发式算法，建议在实际部署时用更大的种群和更多迭代，并结合交叉验证。

## 7. 性能评估
常用回归指标：

- MSE (均方误差)
- RMSE (均方根误差)
- MAE (平均绝对误差)
- R^2 (决定系数)

R^2 = 1 - \frac{\sum (y_t - \hat{y}_t)^2}{\sum (y_t - \bar{y})^2}

## 8. 实践建议与注意事项
- ARIMA 适用于能被线性自回归与移动平均结构很好拟合的成分。若序列强烈非平稳或含季节性，可考虑 SARIMA / 季节差分。
- LSTM 的多步递归预测会累积误差；可用直接多输出 LSTM 或 seq2seq 架构来缓解。
- 双向耦合若频繁重新拟合 ARIMA，会导致计算开销大；可考虑只对滚动窗口边界做局部更新。
- SCA 搜索可能耗时，建议先粗搜再精调。

## 9. 参考
- Box, Jenkins, Reinsel: Time Series Analysis: Forecasting and Control
- Hochreiter, Schmidhuber: Long Short-Term Memory
- Mirjalili, Saremi: Sine Cosine Algorithm (SCA)

