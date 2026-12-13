# #29 交接｜在原生 Ubuntu 找回双臂触达 PPO，复核 44% 与 96% 的差距

2026-12-13 · [研究问题 #29](https://github.com/benyinshisan/Mondayindago/issues/29) · [工件交接 #22](https://github.com/benyinshisan/Mondayindago/issues/22) · [Phase 2 #12](https://github.com/benyinshisan/Mondayindago/issues/12)

**更新　已在 Windows 找到 1,806,336 步 PPO、同一步 VecNormalize、训练日志和原代理，无需再挂载分区找权重。** Windows 回放与旧记录有 26/30 局标签吻合，另完成 680 局新配置仿真。请先读[新实验报告](../results/bigym2/reach_target_dual/issue29_ppo/README.md)。下文保留为工件恢复和原生 Ubuntu 复核指南，跨系统逐局差异仍待解释。

## 1　进入原生 Ubuntu 后先定位文件

保存 Windows 工作，正常重启并从启动菜单进入已安装的 Ubuntu。不要进入 WSL。新建独立工作目录，保留原训练仓库、原 Python 环境和软链接。若已在该分支的干净副本中，直接从磁盘检查开始。

```bash
work=$(mktemp -d "$HOME/indago29.XXXXXX")
git clone --single-branch --branch benyinshisan/indago-alphadefect-integration \
  https://github.com/benyinshisan/Mondayindago.git "$work/repo" && cd "$work/repo"
git rev-parse HEAD
```

先看挂载表和 Linux 自己的开机挂载配置，再按文件名找。未命中时注意是否有权限错误。

```bash
lsblk -o NAME,SIZE,FSTYPE,LABEL,MOUNTPOINTS
findmnt --mountpoint /mnt/kuorong
findmnt --fstab --target /mnt/kuorong
ls -ld /mnt/kuorong/workplace/bigym2-assets/reach_rl
find "$HOME" /mnt /media /opt /srv -type f \( \
  -name 'ppo_reach_1806336.zip' -o -name 'vecnorm_1806336.pkl' -o \
  -name 'surrogate_binary_f30.pt' -o -name 'training_logs.npz' -o \
  -name 'selected_checkpoint.json' \) -print
```

如果目录已挂载，直接使用实际路径。若旧仓库里的 `data/bigym2` 是链接，用 `readlink -f` 确认目标。若数据盘没挂载，先核对文件系统类型和本机挂载记录。**不要猜测设备名，不要再次挂载系统根分区。** 确认目标是未挂载的 ext4、且获得本机管理员授权后，才执行下面这组只读操作。其他文件系统、加密卷、LVM 或识别不清时先停在磁盘检查，记录具体原因。

```bash
# 将下行替换为已确认的数据分区路径
dev=/dev/REPLACE_WITH_CONFIRMED_PARTITION
if [ -b "$dev" ] && [ "$(lsblk -dn -o FSTYPE "$dev")" = ext4 ] && ! findmnt -rn -S "$dev"; then
  ro=$(mktemp -d)
  sudo mount -t ext4 -o ro,noload "$dev" "$ro" && \
    find "$ro" -type f -name 'ppo_reach_1806336.zip' -print
fi
```

[Linux 内核说明](https://www.kernel.org/doc/html/latest/admin-guide/ext4.html)指出单独使用 `ro` 仍可能回放日志。不要修复、格式化或强制挂载。若从上面的临时挂载点找到文件，完成下节复制并关闭占用后，只对自己本次成功挂载的目录执行 `sudo umount "$ro"`。

## 2　采集与校验

在新克隆的仓库根目录执行。[采集脚本](../scripts/collect_reach_checkpoint.py)只用 Python 标准库，验证 ZIP 完整性、策略项、训练步数及存在时的选择记录，按白名单复制，核对 SHA-256，遇到同名异内容文件则停止。它不会加载 pickle。若有多个候选目录，分别导出到不同的 `--dest`，不要拼接不同实验的文件。

```bash
# 若上一步找到的是别处，改成含 PPO ZIP 的实际目录
src=/mnt/kuorong/workplace/bigym2-assets/reach_rl
dst="$PWD/data/bigym2/reach_rl"
python3 scripts/collect_reach_checkpoint.py --source "$src" --dest "$dst"
# 复制成功后核对本地条目，保留清单供跨系统复核
(cd "$dst" && find . -maxdepth 1 -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 -r sha256sum > SHA256SUMS && sha256sum -c SHA256SUMS)
```

| 工件 | 对后续实验的作用 |
|---|---|
| `ppo_reach_1806336.zip`、`vecnorm_1806336.pkl` | 冻结策略与同一步观测归一化，缺任一项就跳过策略回放 |
| `selected_checkpoint.json` | 检查 `chosen.steps`。其中绝对路径可能属于旧主机，保留原件 |
| `training_logs.npz` | 核对截至选定步数的 6,011 局训练记录，恢复失败起点池 |
| `surrogate_binary_f30.pt` | 原二分类代理，核对旧配置分数和梯度。缺失时可从训练日志重建，标记为重建版本 |
| `oracle_evals.npz`、`surrogate_safety_f30.pt` | 可选的额外评测数据和安全代理 |

只找到部分工件时，记录文件名、大小、哈希和缺项。只有代理时可先做搜索诊断。若未找到原 PPO，不要触发长训练，检查训练机或备份线索。**不要直接启动 `run_phase2_reach_rl.py`**，它可能开始训练或覆盖已有汇总。

留在 Ubuntu 可以直接评测。若要回到 Windows，把校验过的整个 `reach_rl` 副本放在个人可写的共享存储或移动盘，回到 Windows 后再使用同一采集脚本指定 `--source`。不要强制写入休眠或只读的 Windows 卷。模型、日志、绝对路径和设备标识均保留在本地，不要上传公开仓库。

## 3　只做 10 局回放，核实身份

先运行[回放脚本](../scripts/check_reach_checkpoint.py)的默认模式，只打印计划。真实执行需要可信的原始文件，因为 SB3 和 pickle 反序列化可能执行代码。优先复用原训练环境，核对 BiGym 源码与资产。仅新建环境时，可用 `uv sync --frozen --extra bigym` 安装项目依赖，BiGym 本体和大资产另备。

```bash
python3 scripts/check_reach_checkpoint.py
# 下面使用包含训练依赖的 Python，按实际路径设置 BiGym 代码根目录
export BIGYM2_PATH=/mnt/kuorong/workplace/BiGym2
export PYTHONPATH="$PWD/src:$BIGYM2_PATH${PYTHONPATH:+:$PYTHONPATH}"
python -c 'import bigym, mujoco, stable_baselines3, torch; print(bigym.__file__, mujoco.__version__, stable_baselines3.__version__, torch.__version__)'
python scripts/check_reach_checkpoint.py --run-trusted --source "$dst" \
  --out results/bigym2/reach_target_dual/cache/recovery-smoke.json
```

脚本取[归档](../results/bigym2/reach_target_dual/raw_envelope_trials.json)中 `random` 第 0 轮，种子 620000–620009，单进程、确定性动作、每局上限 7,000 步。归档为 4 次失败、0 次跌倒。逐局比较这两项，不能仅看合计。差异时保留输出并核实归一化、版本、种子与环境配置。另一次运行请换输出文件名。10 局吻合只说明回放初检通过。

## 4　回到 #29 的开放问题

[旧主表](../results/bigym2/reach_target_dual/table_main.md)中，显著性 HC 检出 88/200，Sampling 检出 192/200。前者失败输入覆盖率更高，k=5 时为 1.00 对 0.60。[此前诊断](../results/bigym2/reach_target_dual/issue29/README.md)复算 1,800 条旧记录、做了 8,000 次代理搜索。185/200 个失败起点 HC 终点相对推断起点只改变一维。代理分数提升能否转化为实测收益仍待验证。

1. **H1 边界受阻。** 用原代理记录每轮首选轴、方向余量、实际步长和同分邻居占比。只在余量不超过该维跨度的百万分之一时，改选可移动轴中梯度绝对值最大的轴。
2. **H2 单维探索。** 对照原 HC、每轮均匀换轴、每邻居均匀换轴和随机变异 HC。匹配起点与步长随机流，区分长期停留一轴与同轮只走一轴。
3. **H3 区域偏差。** 既有共同分数区间内 HC 仅 7 例。对共同候选按分数和区域分层补测，分别报告样本数与预测残差。

固定 PPO、代理、扰动范围和每组仿真预算，保留 Sampling。另报实际代理调用次数、梯度次数与墙钟耗时。使用新种子，按轮次统计失败检出、输入覆盖率与熵和不确定性。将新记录另存，区分历史复算、代理实验、旧配置回放和新配置仿真。向接手者汇报执行命令、版本、哈希、逐局结果与尚未验证的结论。
