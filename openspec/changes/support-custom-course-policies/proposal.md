# Proposal

## Why

课程测评目前按任务构造固定网络并加载专用权重，学生采用其他模型时无法自行使用统一测评。开放策略入口，让学生自行对接推理，课程继续提供可比较的仿真结果。

## What Changes

- 为踢球和绕杆增加同一个自定义策略入口，支持学生本地自评。
- 保留仅传 checkpoint 的原有命令，以及固定案例、种子和评分规则。
- 在两门课各自的中英文 README 新增自定义策略教程，并提供两项任务可直接运行的最小示例。

## Capabilities

### New Capabilities

- `course-evaluation-custom-policy`：在统一课程仿真中执行学生提供的策略，并为学生提供双语接入教程。

### Modified Capabilities

## Impact

涉及统一评测命令、两个任务的推理接入和报告身份字段，以及两门课共四份 README。
