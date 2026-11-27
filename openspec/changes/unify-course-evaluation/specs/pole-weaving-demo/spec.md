# Spec Delta

## MODIFIED Requirements

### Requirement: Trained pole checkpoint passes source-aligned headless acceptance
系统 MUST 在无界面环境中使用项目训练的绕杆 checkpoint 评估已登记的 nominal、held-out 和步态保持案例，并报告路线完成、终点距离、杆接触、摔倒和轨迹 RMSE。课程评估 MUST 支持配置 episode 数，每项任务默认 40 次；课程自评 MUST 在公开 nominal 路线上使用仓库固定的 40 个种子，诊断运行 MAY 使用 1 至 40 次。评估 MUST 保留已登记路线和控制约束，使用课程定义的成功及进度规则，并记录每次试验的完成时间、正确通过杆数、终点误差、root XY RMSE、碰撞、摔倒以及无效或中止状态。

#### Scenario: Pass nominal and held-out routes
- **WHEN** checkpoint 在 nominal 675 步和 held-out 671 步 S 型路线参考上评估
- **THEN** 每条路线都在距终点 0.5 m 内完成，无杆接触或摔倒，且 root XY RMSE 不超过 0.5 m

#### Scenario: Pass gait-retention cases
- **WHEN** checkpoint 在直行、左转和右转步态保持参考上评估
- **THEN** 每条路线分别达到已登记的 198、298 和 298 步时长，无摔倒，且 root XY RMSE 不超过 0.3 m

#### Scenario: Repeat nominal evaluation
- **WHEN** 最终 checkpoint 执行 20 次固定种子的 nominal 回放试验
- **THEN** 所有试验均无杆接触或摔倒地完成，且每次均满足 nominal 终点和 RMSE 限制

#### Scenario: Run acceptance without a display
- **WHEN** 在无界面环境中运行验收
- **THEN** 系统无需打开 UI 即输出所有要求的指标和逐案例结果

#### Scenario: Run local course evaluation
- **WHEN** 使用项目训练的绕杆 checkpoint 进行本地课程自评
- **THEN** 系统在所有队伍共同的 40 个固定种子 episode 上运行，并逐条记录正确通过杆数、完成时间、终点误差、root XY RMSE、碰撞、摔倒、成功、进度、种子和 checkpoint 身份

#### Scenario: Configure a diagnostic evaluation
- **WHEN** 用户为诊断指定 1 至 40 的 episode 数
- **THEN** 系统从同一固定种子序列按次序取用，并在报告中记录次数及逐次种子
