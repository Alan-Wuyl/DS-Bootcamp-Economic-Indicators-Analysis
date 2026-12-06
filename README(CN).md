# DS Bootcamp · Economic Indicators Analysis

[English](README.md)

市场价格能否帮助预测通胀和失业率？宏观指标能否帮助预测股市收益？Alan Wu 负责建模，组员为 Om Dash、Selina Zheng 和 Carolina Zhu。本项目用 Yahoo Finance 和 FRED 的月度数据，在每个预测时点按当时可用的信息构造特征，并用按年份滚动重训的方法比较模型和简单基准。

**从这里开始** · [期末汇报 PowerPoint（14 页）](final-project/slides/Final-Presentation.pptx) · [最终建模 Notebook](final-project/colab_section/colab_modeling_section.ipynb) · [对应 Python 版本](final-project/colab_section/colab_modeling_section_test.py) · [2026 年逐月预测](final-project/results/holdout_2026/monthly_predictions.csv)

## 任务与结果

| 任务 | 月底预测的量 | 比较基准与主要发现 |
|---|---|---|
| T1 通胀 | 下个月 CPI 同比通胀率相对最近已公布月份的变化 | 仅用 CPI 的基数效应规则就比预测通胀不变降低约 31% 的测试 RMSE。2020–2025 年，加入油价的 Lasso 与算术规则基本打平。 |
| T2 失业率 | 三个月后失业率相对最近已公布月份的变化 | 相对失业率不变的预测，没有稳定增益。训练中是否包含疫情月份会显著影响误差。 |
| T3 标普 500 | 下个月的指数收益率 | 按验证期规则选中了历史平均收益率。 |
| T4 联邦基金利率（后续探索） | 利率变化 | 后续变量和模型探索中，简单的惯性规则表现最好。 |

训练与验证按时间排序，2015–2019 年用于选参，2020–2025 年用于测试。项目记录了查看测试结果后调整模型选择规则的过程。随后单独评估了冻结的通胀 Lasso。2026 年 1–8 月，Lasso 的 MAE 为 0.341 个百分点，算术规则为 0.597，Lasso 在 7 个发起月的绝对误差更小。因所需的历史 CPI 缺失，9 月和 10 月未纳入。八个月的结果只能说明该时期的表现。[评估说明](final-project/notes/08_2026_holdout.md)

## 文件导航

| 内容 | 入口 |
|---|---|
| 完整建模流程、测试日志与 Notebook 生成器 | [colab_section](final-project/colab_section) |
| 原始建模与数据对齐检查 | [model_draft.py](final-project/model_draft.py) · [verify_eda_shift.py](final-project/verify_eda_shift.py) |
| 审核反馈、冻结参数、疫情敏感性 | [review_fixes.py](final-project/review_fixes.py) · [holdout_2026.py](final-project/holdout_2026.py) · [covid_effect.py](final-project/covid_effect.py) |
| 后续变量组合与更多模型 | [explore_combos.py](final-project/explore_combos.py) · [explore_models.py](final-project/explore_models.py) |
| 数据、结果与图表 | [历史快照](final-project/data_snapshot) · [2026 快照](final-project/data_snapshot_2026) · [运行结果](final-project/results) · [汇报图](final-project/slides) |
| 项目笔记及早期独立审核 | [notes 01–11](final-project/notes) · [审核脚本与报告](final-project/independent-audit) |
| 独立修正、重跑和新旧指标对照 | [独立验证项目](DS_Bootcamp_Final_Model_verified) · [完整指标对照](DS_Bootcamp_Final_Model_verified/results/model_draft/test_metrics_old_new.csv) |

主项目记录了收到反馈后的探索和 2026 年评估。独立验证版修正了通胀和失业率训练标签的发布截止，并在去重股指后按原 672 次滞后比较校正 EDA 门槛。两个版本各自保留脚本和输出。例如 T1 的独立重跑给出 Lasso 测试 RMSE 0.564，主项目的反馈记录为 0.563。引用具体数值时应注明版本。[主项目反馈](final-project/notes/07_review_responses.md) · [独立验证说明](DS_Bootcamp_Final_Model_verified/notes/04_modeling_notes.md)

## 本地复现

从仓库根目录运行以下命令，在 Python 环境中安装依赖并使用独立验证版随附的数据快照重新计算 EDA 和模型指标。

```sh
python -m pip install -r final-project/requirements.txt
python DS_Bootcamp_Final_Model_verified/verify_eda_shift.py
python DS_Bootcamp_Final_Model_verified/model_draft.py
```

重跑会更新对应项目的 results 目录。最终 Notebook 含在线数据下载步骤，数据源的后续修订可能改变结果。直接核对归档实验可使用随附的 CSV、参数 JSON 和运行日志。根目录的 build_verified_notes.py 使用仓库内的结果重新生成历史对照表和独立验证说明。
