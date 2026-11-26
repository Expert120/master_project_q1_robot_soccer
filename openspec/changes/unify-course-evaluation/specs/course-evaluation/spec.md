# Spec Delta

## Purpose

为踢球与绕杆课程提供统一且可复现的最终策略评估协议，使各队使用相同的测试案例与规则，并能从完整 episode 记录中复核课程评分和报告结论。

## ADDED Requirements

### Requirement: 课程评估次数和案例分层可配置
评估系统 SHALL 支持踢球和绕杆任务的固定基础案例评估；默认每项任务运行 40 个 episode，其中 nominal 与 held-out 各 20 个。每个 episode SHALL 使用唯一、可复现的种子；起始位置相对登记位置最多偏移 0.05 m，朝向最多偏移 5 度。非正式评估 SHALL 允许通过配置修改每项任务的总次数，并保持两类 episode 数量相等；正式评分 SHALL 使用课程公布的共同基础案例、扰动范围和种子。

#### Scenario: 使用默认评估配置
- **WHEN** 用户未指定评估次数并启动某项任务评估
- **THEN** 系统运行 20 个 nominal 和 20 个 held-out episode，每次使用不同且可复现的种子，并在规定的小范围内扰动起点

#### Scenario: 使用自定义诊断次数
- **WHEN** 用户为非正式评估指定一个正偶数次数
- **THEN** 系统将总次数平均分配到 nominal 和 held-out episode 并记录该配置

#### Scenario: 正式评分使用课程案例
- **WHEN** 工作人员对提交 checkpoint 执行正式评分
- **THEN** 系统使用课程预先公布的相同基础案例、扰动范围和种子计划，各运行 20 个 nominal 与 20 个 held-out episode，不接受队伍自选配置替代

### Requirement: 评估环境和随机种子可复现
正式评估 SHALL 使用课程公布的观测权限、重置与扰动范围、episode 时限、固定物理参数、成功规则和失败规则，并为所有队伍使用一致的案例；评分种子 SHALL 在提交前保留。正式 held-out 路线与种子 MUST 不得用于训练或 checkpoint 选择；学生诊断运行 MUST 使用独立验证协议。

#### Scenario: 不同队伍运行共同案例
- **WHEN** 工作人员使用正式评估集评估不同队伍的 checkpoint
- **THEN** 每个 checkpoint 都在同一案例、相同物理与成功判定规则下运行

#### Scenario: 正式评分种子未提前公开
- **WHEN** 学生在提交前运行训练或验证
- **THEN** 正式评分种子和测试轨迹不在训练或验证输入中

#### Scenario: 训练与 checkpoint 选择不读取正式 held-out
- **WHEN** 课程训练流程采集训练轨迹或选择 checkpoint
- **THEN** 流程不加载 `grading_case_ids` 中的正式 held-out 路线，只使用训练案例和独立验证案例

### Requirement: 测试集与验证数据隔离
系统 SHALL 将正式 held-out 测试案例与训练数据及 checkpoint 选择、调参使用的固定验证集隔离，并 SHALL 禁止用正式测试轨迹训练或调参。

#### Scenario: 训练数据请求 held-out 案例
- **WHEN** 训练或验证配置尝试包含正式 held-out 案例
- **THEN** 系统拒绝该配置或将其标记为无效，不把案例数据传入训练

#### Scenario: 选择最终 checkpoint
- **WHEN** 学生选择最终提交 checkpoint 或报告学生端评估结果
- **THEN** 系统使用独立固定验证集，不使用正式评分测试案例

### Requirement: 每个评估 episode 均可审计
系统 SHALL 为每个计划中的 episode 记录任务、类别、案例 ID、种子、初始条件、checkpoint 身份、成功与失败标签及任务指标；中止、无效或缺失的 episode SHALL 计为失败。

#### Scenario: 导出逐 episode 结果
- **WHEN** 一次评估运行完成
- **THEN** 系统输出包含全部计划 episode 的 CSV 或 JSON 记录以及可识别配置和 checkpoint 的汇总 JSON

#### Scenario: episode 中止或无效
- **WHEN** episode 中止、结果无效或没有产生结果记录
- **THEN** 汇总将该试验计为失败并保留可用的失败原因或无效状态

### Requirement: 课程得分和统计按统一口径计算
系统 SHALL 分别对 nominal 与 held-out 结果等权汇总成功率和平均进度，使用全部评分试验计算每任务得分，并报告成功率 95% 置信区间及成功 episode 的完成时间和样本数；无成功时完成时间 SHALL 标记为 N/A。

#### Scenario: 计算正式评分
- **WHEN** 每项任务的 40 个正式 episode 均已完成或被标记失败
- **THEN** 得分按 `10 × success_rate + 5 × mean_progress` 计算，nominal 和 held-out 各占一半，两个输入指标均使用全部 40 次试验

#### Scenario: 报告成功率不确定性
- **WHEN** 生成评估汇总报告
- **THEN** 报告总体及 nominal、held-out 的成功率和 95% 置信区间，并报告成功试验的完成时间及数量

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
