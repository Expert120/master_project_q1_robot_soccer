# Spec Delta

## Purpose

为踢球与绕杆课程提供统一且可复现的最终策略评估协议，使各队使用相同的测试案例与规则，并能从完整 episode 记录中复核课程自评和报告结论。

## ADDED Requirements

### Requirement: 课程自评使用仓库固定种子

每项任务的课程自评 SHALL 在学生本地运行 40 个 episode。所有队伍使用相同的基础案例和仓库固定种子序列 20261103 至 20261142。每次起始位置偏移最多 0.05 m，朝向偏移最多 5 度。统一入口 SHALL 不接受用户提供的种子或种子清单。

#### Scenario: 使用默认评估配置
- **WHEN** 学生未指定评估次数
- **THEN** 系统运行全部 40 个固定种子的 episode，并汇总课程自评结果

#### Scenario: 使用自定义诊断次数
- **WHEN** 学生指定 1 至 40 次
- **THEN** 系统从相同的起始种子顺序取用所需次数，并把报告标记为诊断；超过 40 次或小于 1 次时拒绝运行

### Requirement: 验证与课程自评用途独立

系统 SHALL 使用固定的评估物理、观测权限、重置规则、episode 时限和成功及失败规则。学生 SHALL 使用独立固定验证集选择 checkpoint，最终自评 SHALL 汇报冻结 checkpoint 的完整 40 次。

### Requirement: 每个评估 episode 均可审计
系统 SHALL 为每个计划中的 episode 记录任务、案例 ID、种子、初始条件、checkpoint 身份、成功与失败标签及任务指标；中止、无效或缺失的 episode SHALL 计为失败。

#### Scenario: 导出逐 episode 结果
- **WHEN** 一次评估运行完成
- **THEN** 系统输出包含全部计划 episode 的 CSV 或 JSON 记录以及可识别配置和 checkpoint 的汇总 JSON

#### Scenario: episode 中止或无效
- **WHEN** episode 中止、结果无效或没有产生结果记录
- **THEN** 汇总将该试验计为失败并保留可用的失败原因或无效状态

### Requirement: 课程得分和统计按统一口径计算
系统 SHALL 汇总全部试验的成功率和平均进度并计算每任务得分，并报告成功率 95% 置信区间及成功 episode 的完成时间和样本数；无成功时完成时间 SHALL 标记为 N/A。

#### Scenario: 计算正式评分
- **WHEN** 每项任务的 40 个自评 episode 均已完成或被标记失败
- **THEN** 得分按 `10 × success_rate + 5 × mean_progress` 计算，两个输入指标均使用全部 40 次试验

#### Scenario: 报告成功率不确定性
- **WHEN** 生成评估汇总报告
- **THEN** 报告总体成功率和 95% 置信区间，并报告成功试验的完成时间及数量

#### Scenario: 没有成功试验
- **WHEN** 某任务的评估集中没有成功 episode
- **THEN** 汇总将成功试验完成时间记为 N/A，完成时间样本数记为 0

### Requirement: 任务专属指标保留在统一报告中
统一报告 SHALL 保留各任务作业定义的成功、进度、失败和诊断指标，不得以通用字段替代任务专属判定。

#### Scenario: 汇总踢球评估
- **WHEN** 系统生成踢球任务报告
- **THEN** 报告分别包含 verified success、effective kicks、goals、falls、timeouts 和 out-of-bounds 事件，并按作业定义计算踢球进度

#### Scenario: 汇总绕杆评估
- **WHEN** 系统生成绕杆任务报告
- **THEN** 报告包含正确通过杆数、完成时间、终点误差、root XY trajectory RMSE、碰撞和摔倒，并按正确顺序通过杆数计算进度

#### Scenario: 不加载参考策略权重
- **WHEN** 系统载入学生 checkpoint 并执行课程评估
- **THEN** 评估路径不加载或查询参考策略权重
