# Design

## Context

踢球的 `BoundedSoccerPlayer` 已接收策略对象。绕杆的 `run_source_episode` 已接收可调用 actor。两处均可沿用现有仿真循环。

## Goals / Non-Goals

**Goals:** 让两项任务共用可由学生独立实现的推理接口，并提供完整的中英文教程。

**Non-Goals:** 集中执行学生提交、支持学生替换评测环境或修改计分。

## Decisions

- 新增 `--policy module:factory`。从 Python 模块导入工厂并以关键字调用 `factory(checkpoint=..., device=...)` 一次。权重参数为绝对 `Path` 或 `None`，设备参数为字符串。省略 `--policy` 时仍要求 checkpoint，由原有加载器处理。
- 策略实现 `reset(seed)` 和 `act(observation)`。每回合在第一次推理前用固定种子调用 reset。每控制步传入无批次维的 CPU NumPy 浮点数组副本。动作须可转换为形状 `(22,)` 的有限 float32 数组，随后由适配层转成任务运行时需要的张量。
- 踢球传 `observation`（79）和 `history`（50 × 79，最新帧在前），在现有 player 策略调用处包装。绕杆传 `history`（10 × 78，最旧帧在前）和 `goal`（570），在 episode 的 actor 调用处包装。控制顺序、缩放和限幅沿用各任务。
- 工厂或参数错误在回合开始前报错。回合内重置、推理或输出校验出错时，计为无效失败并继续。报告记录策略入口、可定位入口文件的 SHA-256，并在提供权重时保留权重路径与 SHA-256。控制台支持无权重策略的身份显示。
- 两门课的 `README.md` 和 `README.zh-CN.md` 均新增教程。每份教程从创建可导入模块开始，展示工厂、重置、推理、可选权重加载和运行命令，并说明本任务观测字段与归一化、动作顺序与缩放，以及一回合检查和正式 40 回合提交步骤。

## Risks / Trade-offs

本地入口运行用户提供的 Python。自评报告用于复现，入口文件哈希仅标识入口文件。绕杆自定义策略报告的来源字段与内置 checkpoint 校验结果应能区分。
