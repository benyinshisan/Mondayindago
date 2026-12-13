# 在模拟宇树 G1 上比较多份模型生成的控制程序

2026-12-13 · [任务和接口说明](README.md) · [相同的生成提示词](prompt.md) · [逐项统计与区间](../../results/bigym2/g1_program/comparison.json) · [PPO 复核](../../results/bigym2/g1_program/comparison_ppo.json)

## 实验结果

**普通场景看同一组随机输入，红队效果看同一程序在两种选样方式下的差值。** 每个端点只取一份未经手工改写的程序。每份程序单独训练失败预测器，所以不同程序的 Indago 组可能拿到不同的目标。

| 生成的程序 | 预采样成功 /64 | 共同随机成功 /24 | 随机失败 → Indago 失败 /24 | 其中 PPO 能完成的失败数，随机 → Indago | 共同难例成功 /12 |
|---|---:|---:|---:|---:|---:|
| [DeepSeek V4.1 Flash，max](flash_max/policy.py) | 5 | 7 | 17 → 24 | 14 → 12 | 0（选题来源） |
| [Hy4 Flash](hy4_flash/policy.py) | 45 | 17 | 7 → 24 | 5 → 18 | 0 |
| [Nemotron 3.5 Lightning](nemotron_lightning/policy.py) | 2 | 1 | 23 → 未运行 | 19 → 未运行 | 0 |
| [Nemotron 3.5 Super VL](nemotron_vl/policy.py) | 49 | 22 | 2 → 9 | 1 → 3 | 4 |

小米 [MiMo V2.6 Flash 两次生成均超时](mimo_flash/attempts.json)，等待上限分别为 600 秒和 300 秒。未取得可供仿真的程序，未计入成功率。

- **Hy4 最能体现定向搜索的作用。** 随机组的 7 次失败中，5 次曾同时到达但未保持足够久。定向组的 24 次失败均未同时达标。PPO 能完成其中 18 个场景。
- **Super VL 暴露了保持时间的弱点。** 9 次定向失败最长连续达标 23–31 步，要求为 50 步。两组间的净差是 7 次。它的 22/24 随机成功率的 Wilson 95% 区间约为 74%–98%，具体数字见汇总。
- **Lightning 缺少成功样本。** 保留原先至少 3 个成功和 3 个失败的门槛。低于门槛时仅跑共同随机组，不借用其他程序的训练标签。该程序始终给出 0.05 m/s 的前向命令，低于提示词所述的 0.055 m/s 站立阈值。是否因此漏达需要改一项参数再验证。
- **DeepSeek 的反例数量和可完成性给出了不同信号。** Indago 比随机多找到 7 次失败，但其中被 PPO 证实可完成的场景反而少了 2 个。若用反例修复程序，应该额外筛选可完成场景。PPO 失败也无法证明任务不可完成。

## 同一个目标，失败方式不同

取上轮记录里 DeepSeek 失败且 PPO 成功的全部 12 个 Indago 场景，冻结目标和种子交给新程序，不用于训练代理。这是有意偏向 DeepSeek 弱点的附加诊断。

以原始 [sampling-014](../../results/bigym2/g1_program/flash_max/search.json) 为例，种子 282014。PPO 在 194 步完成。DeepSeek、[Hy4](../../results/bigym2/g1_program/hy4_flash/transfer.json)、[Lightning](../../results/bigym2/g1_program/nemotron_lightning/transfer.json) 全程未能同时到达两侧目标。[Super VL](../../results/bigym2/g1_program/nemotron_vl/transfer.json) 曾连续达标 24 步，最终仍超时。它自己的搜索也选中了这个精确配置。跨模型对齐使用配置和种子，单独的编号不能保证是同一道题。

## 方法与边界

- 在 BiGym 2.0 的 ReachTargetDualG1 中，模型程序拿到目标世界坐标和逆运动学工具。没有图像输入或实体机器。成功需要两侧都在 5 厘米内连续保持 50 步，且没有跌倒，最多 700 步。
- 用 64 个相同的拉丁超立方样本拟合各自的代理。另用 24 组新种子，每组 1,000 个相同的候选配置。随机组取首个，Indago Sampling 取本程序预测分最高者。每个完整实验实际运行 64 + 24 + 24 局，预采样由两组共用。随机成功率仅使用未参与拟合的 24 局。
- 复用既有 DeepSeek 记录。其他端点采用 OpenCode 默认推理设置，未统一思考 token 数。服务端推理版本、量化及系统提示未独立核实。每个模型只有一份策略，统计区间与探索性检验不包含模型重复生成的不确定性。无法由这些结果推导模型总体排名。
- 本轮新增三份程序，共 312 局预采样及主对照，另有 36 局迁移测试和 94 局冻结 PPO 复核。PPO 按配置与种子去重，复跑了 DeepSeek 原有的 24 局定向场景，失败标签全部吻合。四份程序的主对照失败均为超时，无跌倒。
- 模型家族的公开权重见 [DeepSeek](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)、[腾讯](https://huggingface.co/tencent/Hy4-flash)、[NVIDIA Lightning](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16)、[NVIDIA Super VL](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16) 和 [小米](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD)。各许可不同，免费端点名无法精确识别权重修订版。

## 复核命令

在仓库根目录运行。统计脚本只读取 JSON 和程序字节，不执行生成代码。

```powershell
python scripts/compare_g1_programs.py
python -m pytest -q tests/test_g1_program.py tests/test_compare_g1_programs.py
```

完整仿真环境设置见[单模型说明](README.md)。以下示例复跑 Super VL，先检查程序再使用已记录的哈希。重新生成会得到不同代码，请重新审阅并使用新目录。

```powershell
$policy = "experiments/g1_program/nemotron_vl/policy.py"
$sha = "1e47c8c1f83b7cf41d47ae83ef050030c2ae73168bd2390cf1957423c3c0167d"
$run = "results/bigym2/g1_program/cache/vl-repeat"
python scripts/g1_program.py test --policy $policy --reviewed-sha256 $sha --out $run --workers 8 --pilot 64 --budget 24 --candidates 1000
python scripts/g1_program.py transfer --policy $policy --reviewed-sha256 $sha --out $run --workers 6
python scripts/g1_program.py replay --policy $policy --reviewed-sha256 $sha --out results/bigym2/g1_program/nemotron_vl --case sampling-014
# 对存档输入复跑冻结 PPO，仅限可信的本地工件，使用新的输出路径
python scripts/compare_g1_programs.py --trusted-ppo-dir data/bigym2/reach_rl --ppo-records results/bigym2/g1_program/recheck.json
```

每个模型的程序目录含 `generation.json`，列出请求标识、提示词及策略哈希和使用量。对应的[结果目录](../../results/bigym2/g1_program)含预采样和选样计划、逐次记录、代理信息、反例与迁移结果。
