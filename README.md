# 多时间序列融合模型 - 股票趋势预测系统

（已更新）本仓库实现了一个包含 ARIMA（线性）、LSTM（残差非线性）与随机森林（集成）的动态耦合框架。现已将 ARIMA 的 p,d,q 搜索改为使用 `pmdarima.auto_arima` 自动选择以提高线性拟合质量，并在 `docs/ARIMA_LSTM_Math.md` 中加入详细数学支持说明。

主要新增/更新文件：
- `dynamic_coupled_arima_lstm_rf.py`（ARIMA+LSTM+RF 主流程，使用 pmdarima.auto_arima）
- `requirements.txt`（加入 pmdarima）
- `docs/ARIMA_LSTM_Math.md`（数学支持与推导说明）

使用示例：
```bash
pip install -r requirements.txt
python dynamic_coupled_arima_lstm_rf.py
```

注意：auto_arima 可能增加拟合时间，但通常能显著提升 ARIMA 的线性部分建模质量。