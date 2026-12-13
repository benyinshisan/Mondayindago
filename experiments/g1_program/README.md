# DeepSeek 编写 G1 双臂控制程序，Indago 搜索失败场景

后续结果见[多模型对照与反例迁移](comparison.md)，包含统一随机场景、每份程序专用的定向搜索和冻结 PPO 复核。

2026-12-13 · [Issue #28](https://github.com/benyinshisan/Mondayindago/issues/28) 的 T1 前两步 · [生成提示词](prompt.md) · [原始策略](flash_max/policy.py) · [生成记录](flash_max/generation.json) · [实验入口](../../scripts/g1_program.py)

**先看反例 `sampling-016`。** 在 BiGym 2.0 的模拟 Unitree G1 上，DeepSeek 程序 700 步超时，单局重放结果相同。同一目标、同一种子，已训练的 PPO 在 112 步完成。这个例子能排除“这组目标完全无法触达”的解释。程序使用绝对关节位置和 IK，PPO 使用增量动作，不能据此比较模型能力。

## 这次做了什么

OpenCode 2.5.1 调用 `opencode/deepseek-v4.1-flash-free#max`。模型名是 DeepSeek V4.1 Flash，max 是请求的思考档位。CLI 报告 reasoning 19,757 token。将提示文件交给模型，提取唯一 Python 代码块，人工检查后冻结，未修改算法。首次调用在独立目录通过 OpenCode CLI 完成，使用脚本中的同一提取函数。另一次测试新入口的默认思考档调用在 300 秒超时，没有进入评测。当前生成超时可调，默认 600 秒。

- 被测程序每十步调用逆运动学求解器，两个手腕的平均水平误差驱动底盘。模型只生成一次代码，仿真每步运行本地程序。预训练全身控制器负责平衡。
- 这个任务使用 `reach_target_dual` 的 tools 接口，额外给出左右目标世界坐标。官方图像协议不提供这两个字段，因此本实验不能与官方榜单直接比较。仅在仿真中运行。
- 每个目标的 x、y、z 独立偏移范围依次为 [−0.08, 0.18]、[−0.18, 0.18]、[−0.18, 0.15] 米。左右手同时在各自目标的 5 厘米内保持 50 步，且未跌倒才算完成。上限 700 步。初始接触或物理求解异常单列。
- [64 局拉丁超立方预采样](../../results/bigym2/g1_program/flash_max/pilot.json)有 5 次成功、59 次超时。用本仓 `train_and_select` 拟合新的二分类失败代理，无训练进度过滤。[内部留出集](../../results/bigym2/g1_program/flash_max/surrogate.json)仅 13 条，其中只有一条成功，AUC 0.667 不能当作稳定估计。
- 每对从同一组 1,000 个新候选中选择。随机组取首个，Indago Sampling 取预测失败概率最高者，使用相同的环境种子。配置在仿真前锁定。Windows 运行，8 个进程，预采样 74 秒，代理拟合和选样约 3 秒，正式对照 53 秒。数据见[运行参数](../../results/bigym2/g1_program/flash_max/run.json)、[选样计划](../../results/bigym2/g1_program/flash_max/search_plan.json)和[逐局记录](../../results/bigym2/g1_program/flash_max/search.json)。

| 方法 | 新增测试检出超时 | 两手从未同时达标 | 跌倒 | 含共同预采样的失败数 |
|---|---:|---:|---:|---:|
| 随机 | 17/24 | 9/24 | 0 | 76/88 |
| Indago Sampling | 24/24 | 24/24 | 0 | 83/88 |

7 对仅 Indago 检出，反向 0 对。共享预采样只执行一次，主实验共 112 局。两组每局最接近目标时较差一侧的距离中位数分别为 3.84 和 13.98 厘米。Indago 选出的左手目标 z 偏移集中在 −18 至 −11.5 厘米，未检出多种严重故障。单份程序、单次代理训练、小规模样本，只适合验证流程和定位问题。无法从这份数据推出开源模型总体成功率，也未测试修复收益。

## 定位关键失败

[5 个反例](../../results/bigym2/g1_program/flash_max/counterexamples.json)按严重度优先、全局最小双手最大误差降序选取，六维偏移欧氏距离至少 0.08 米。每条保留精确配置、种子、目标坐标、保持时间与结束原因。

[额外 14 局单坐标对照](../../results/bigym2/g1_program/flash_max/contrast_sampling-013.json)固定种子 282013。以最严重偏离样本 `sampling-013` 和归一化距离最近的预采样成功样本 `pilot-006` 为端点，复跑两端，再分别交换各个坐标。以下只列从成功端点出发的三个例子。

| 变动 | 最长连续达标 | DeepSeek 程序 | 同场景 PPO |
|---|---:|---|---|
| 原参考点 | 50 步 | 412 步完成 | 490 步完成 |
| 只把右目标 x 从 0.398 移到 0.534 米 | 9 步 | 超时 | 170 步完成 |
| 只把右目标 y 从 −0.375 移到 −0.083 米 | 0 步 | 超时 | 162 步完成 |

从失败端点反向恢复任一单轴均未成功。手腕能短暂达标但无法稳定保持，与两个手腕始终没能同时到达，值得分开诊断。左右误差在求平均时可能相互抵消，需另做控制器消融验证。

[37 局 PPO 复核](../../results/bigym2/g1_program/flash_max/feasibility_sampling-013.json)覆盖所有 24 个 Indago 样本及额外 13 个对照。PPO 完成了其中 12 个 Indago 样本，其余场景的可达性未定。PPO 仅在选样完成后参与复核。诊断、复核和单局回放不计入正式搜索预算。

## 复跑

在仓库根目录使用带 BiGym 依赖、mink 和 daqp 的 Python。当前 BiGym2 基于 db8c1379，Windows 兼容修改见[环境说明](../../results/bigym2/reach_target_dual/issue29_ppo/README.md)。PowerShell 示例中的路径按本机设置。离线测试无需模型服务或 BiGym。

```powershell
python -m pytest -q tests/test_g1_program.py
# 若 BiGym2 位于其他目录，请改成对应的源码根目录
$env:BIGYM2_PATH = (Resolve-Path ./external/BiGym2).Path
$env:MUJOCO_GL = "glfw"
$env:OPENBLAS_NUM_THREADS = $env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = "1"
$policy = "experiments/g1_program/flash_max/policy.py"
$sha = "a98da1230f3a9229c24c87ffda5a1b9ef876d19c88684a25fd8c48375bffaa70"
$run = "results/bigym2/g1_program/flash_max"
python scripts/g1_program.py replay --policy $policy --reviewed-sha256 $sha --out $run --case sampling-016

# 新实验使用未占用的输出目录
$new = "results/bigym2/g1_program/cache/repeat"
python scripts/g1_program.py test --policy $policy --reviewed-sha256 $sha --out $new --workers 8 --pilot 64 --budget 24 --candidates 1000
python scripts/g1_program.py contrast --policy $policy --reviewed-sha256 $sha --out $new --case sampling-013 --workers 7
# 仅对来源可信的本地 PPO 和归一化文件执行
python scripts/g1_program.py feasibility --trusted-ppo-dir data/bigym2/reach_rl --out $new --case sampling-013 --workers 8
```

重新生成需要 OpenCode 可用，按 `opencode models` 选择提供商和型号。生成命令在临时目录运行 CLI，只附带任务提示，写出策略和哈希。输出具有随机性。生成阶段不导入策略。执行阶段会运行完整 Python 代码，哈希只能确认文件身份，无法隔离恶意行为。先阅读文件，在隔离环境中运行可信代码。新策略需重新训练代理。

```powershell
python scripts/g1_program.py generate --out data/g1-new --model "opencode/deepseek-v4.1-flash-free#max"
Get-Content data/g1-new/policy.py
# 仅在审阅通过后执行，校验文件与生成时一致
$reviewed = (Get-Content -Raw data/g1-new/generation.json | ConvertFrom-Json).policy_sha256
python scripts/g1_program.py smoke --policy data/g1-new/policy.py --reviewed-sha256 $reviewed --out data/g1-new-smoke
```

## 与开放议题的关系

- [#28](https://github.com/benyinshisan/Mondayindago/issues/28) 包含生成、搜索、反馈、重写、独立评估。本次覆盖前两步并提供数值反例。原定 MVE 另需在 PickBoxG1 上冻结独立评测集，比较不修复、随机反馈、Indago 反馈、严重度优先反馈四组。每组 100 局，跨种子报告结果。策略微调 T2 可选，编码模型后训练 T3 只做设计。
- [#29](https://github.com/benyinshisan/Mondayindago/issues/29) 已完成冻结 PPO 换轴实验，待复核不同聚类数、检查点和跨环境回放差异。
- [#22](https://github.com/benyinshisan/Mondayindago/issues/22) 与 [#26](https://github.com/benyinshisan/Mondayindago/issues/26) 已有权重找回和回放记录，仍需核对 Filter 30/50 逐次消融、15 维轨迹多样性、分屏视频设备实测和证据收尾。
