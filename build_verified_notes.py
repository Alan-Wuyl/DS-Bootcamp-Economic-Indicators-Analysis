from pathlib import Path
import pandas as pd
root=Path("DS_Bootcamp_Final_Model_verified")
source=Path("E:/Claude/Documents/DS_Bootcamp_Final_Model_2026-11-27")
out=root/"results/model_draft"
def load(path, name):
    return pd.read_csv(path/name)
for filename,keys in [("test_metrics",["task","model"]),("summary",["task"])]:
    before=load(source/"results/model_draft",filename+".csv")
    after=load(out,filename+".csv")
    before=before[before.task.str.startswith(("T1","T2"))]
    after=after[after.task.str.startswith(("T1","T2"))]
    joined=before.merge(after,on=keys,suffixes=("_old","_new"),validate="one_to_one")
    joined.to_csv(out/(filename+"_old_new.csv"),index=False,encoding="utf-8-sig")
metrics=load(out,"test_metrics.csv")
valid=load(out,"validation_best_per_family.csv")
def rows(data,task):
    return data[data.task.str.startswith(task)].set_index("model")
t=rows(metrics,"T1")
v=rows(valid,"T1")
log=(out/"run_log.txt").read_text(encoding="utf-8-sig")
import re
vb,vr=[float(re.search(p,log)[1]) for p in [r"validation baseline \(persistence\) RMSE = ([.\d]+)",r"validation no-fit inflation rule RMSE = ([.\d]+)"]]
note=root/"notes/04_建模草稿说明.md"
s=note.read_text(encoding="utf-8-sig").split("### T1 通胀")[0].replace("① 不变（persistence）<br>② 不用训练的算术规则（见下文）","① 不用训练的算术规则<br>② 不变（persistence）").replace("比如预测 2021 年时，用 2001–2020 年的数据训练。","例如 2021 年 1 月 1 日重训，T1 和 T2 最晚可用的目标月份为 2020 年 11 月，对应预测发起月份分别为 10 月和 8 月。").replace("（FRED 已经有这段数据，Yahoo 还需要另外下载）","")
s+="""### T1 通胀：Lasso 相对算术规则的增益接近零

RMSE 单位为通胀率变化的百分点。正增益表示误差更小。区间以同月的模型与算术规则误差配对计算。

| 模型 | 验证 RMSE | 测试 RMSE | 相对算术规则 | 相对规则 90% 区间 | 相对不变 |
|---|---:|---:|---:|---:|---:|
"""
for name in ["No-fit inflation rule","Lasso","Linear (rule + oil)","Linear (rule only)","Ridge","Neural net (MLP)","Baseline (persistence)"]:
    r=t.loc[name]
    val=v.loc[name,"RMSE"] if name in v.index else vr if name.startswith("No-fit") else vb
    s+=f"| {name} | {val:.3f} | {r.RMSE:.3f} | {r['skill_vs_rule_%']:+.1f}% | [{r.rule_skill_90_low:.1f}%, {r.rule_skill_90_high:.1f}%] | {r['skill_%']:+.1f}% |\n"
s+="""
算术规则单独就比不变预测降低约 31% 的 RMSE。这部分收益主要来自可提前计算的基数效应。测试期没有确立油价在算术规则之上的稳定增益。note 05 的三变量系数对应原说明中的历史解释性拟合；年度回测每年独立拟合。

原稿漏列的 Linear (rule + oil) 验证 RMSE 0.361，测试 RMSE 0.503，相对不变基线提升 38%。原版相对不变的区间分别为算术规则 [12.9%, 45.4%]、rule + oil [12.3%, 57.0%]。两个区间重叠本身不能检验模型差异，修正后的直接配对区间见上表。这个模型是看过测试排名后才注意到的，需用独立时期确认，不能作为主结论；与算术规则相比，它还重新估计了规则的系数和截距。

### T2 失业率：结果对训练中是否包含疫情高度敏感

同样的 56 个测试发起月（2021–2025），误差单位为失业率变化的百分点。第三行沿用修正后验证期选定的梯度提升参数。

| 情形 | RMSE | MAE |
|---|---:|---:|
"""
t2=rows(metrics,"T2")
sens=load(out,"T2_exclude_2020_training.csv").set_index("model")
for label,r,cols in [("不变基线",t2.loc["Baseline (persistence)"],["RMSE_no2020","MAE_no2020"]),("梯度提升，训练含疫情",t2.loc["Gradient boosting"],["RMSE_no2020","MAE_no2020"]),("梯度提升，训练也去疫情",sens.loc["Gradient boosting"],["RMSE","MAE"])]:
    s+=f"| {label} | {r[cols[0]]:.3f} | {r[cols[1]]:.3f} |\n"
s+="""
原版只去掉 2020 年测试月份时，梯度提升的 RMSE / MAE 为 1.205 / 0.829，基线为 0.440 / 0.279。重训敏感性排除起点或终点或两者之间涉及 2020 年的目标窗口 [t−1, t+3]，即排除 2019-10 至 2021-01 的训练发起月。特征仍按原定义计算。误差大幅回落支持疫情训练样本影响后续预测；这项对照无法区分单个特征的作用，也不能作为事后更换主模型的依据。

### T3 标普 500

按原验证规则选中历史平均。测试期方向命中率 64.8%，与上涨月份占比相同。

## 5. 结论与区间解释

算术规则已解释 T1 相对不变预测的大部分改善。T2 和 T3 均未显示稳定的样本外增益。这些结果不能说明因果关系。

90% 区间是在测试损失序列近似平稳的假设下，对同月配对损失做连续六个有效观测的块重采样（2,000 次，取第 5 和第 95 百分位）得到的采样不确定性。区间不涵盖模型筛选、事后比较或 2026 年结构变化带来的不确定性。

## 6. 2026 年一次性确认方案

在查看结果前锁定 T1 Lasso 的验证期参数、15 项输入、标准化流程与算术规则。按 2026-01-01 的发布截止一次拟合 Lasso，冻结系数与标准化参数。对 1–10 月的十个预测发起月分别使用当月底可得的数据；等各自的次月 CPI 发布后统一揭盲。只报两种方法的逐月绝对误差及其平均值（MAE，百分点），和方向一致次数（预测与实际的符号相同，零单列，报命中数/可评估月数）。缺失月份列明，不替换月份。不再调参，不按结果补选 rule + oil，不对十个月做显著性检验。本次没有评估 2026 年。
"""
note.write_text(s,encoding="utf-8")
