# Epoch30：两模型比较

每模型160条（每组织20条），seed1042–1061。Delta = Prefix + MLP − MLP only。

| Metric | MLP only | Prefix + MLP | Delta |
|---|---:|---:|---:|
| Test-referenced agreement | 45.00% | **46.25%** | +1.25 pp |
| Test-referenced Macro-F1 | **0.4121** | 0.4065 | -0.0056 |
| Training-referenced agreement | 55.00% | **55.63%** | +0.63 pp |
| Training-referenced Macro-F1 | 0.5241 | **0.5248** | +0.0007 |


这些是epoch30重新计算的结果，不能混用旧epoch20表格中的Macro-F1。agreement与Macro-F1是质心一致性指标，并非实验活性验证。