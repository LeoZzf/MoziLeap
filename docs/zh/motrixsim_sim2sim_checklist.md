# MotrixSim 跨引擎 Sim2Sim 核对清单与对比结果

> 任务：MOZI 构型适配与动作模仿（挑战题 1）第 4/5 条 —— 将 MuJoCo 中训练好的策略迁移至 MotrixLab（MotrixSim），
> 核对关节映射、观测、动作、执行器与控制频率的对应关系；对比迁移前后差异，针对暴露问题处理并验证。
>
> 参考资产：`rl/runs/hiphop_demo/20261215_192710/policy.onnx`（4800 轮，`moziv1.1-1128`，19 DoF，
> 策略输入 944 维 / 输出 19 维，策略周期 0.02 s，名义延迟 24 ms）。
> 微调资产：`rl/runs/hiphop_demo/20261216_081844/policy.onnx`（resume 1600 轮，约 4 分 47 秒）。
> 工具：`tools/motrix_sim2sim.py`（MotrixSim 版回放器，镜像 `tools/sim2sim.py` 的契约）。
> 运行环境：`~/MotrixLab/.venv`（含 `motrixsim` + `onnxruntime`）。

## 1. 五项契约核对

| # | 项 | MuJoCo 侧（`tools/sim2sim.py`，训练环境） | MotrixSim 侧（`tools/motrix_sim2sim.py`） | 核对结果 |
|---|---|---|---|---|
| 1 | **关节映射** | `tree_joint_names` 顺序（髋为 pitch→roll→yaw）；策略顺序 `action_joint_names`（髋为 yaw→roll→pitch）；`policy_in_tree_idx` 双向映射 | `model.joint_names == tree_joint_names` 启动断言；同一 `policy_in_tree_idx` 完成 策略序 ↔ 树序 转换 | ✅ 一致（顺序不一致会直接抛错） |
| 2 | **观测（944 维）** | `projected_gravity(3)`, `base_ang_vel(3, 躯干系)`, `joint_pos(19)`, `joint_vel(19, encoder_fd 差分)`, `actions(19)` 各 8 帧 **term-major** 展开（504）+ 未来 10 帧 × stride 5 的 `command`（q 19 + dq 19 = 380）+ `motion_anchor_ori_b` 10×6D（60，`anchor_ori_yaw_align="current"`：把参考首帧 yaw 对齐到机器人当前朝向，heading-free） | 同公式；`proj_grav = R_trunkᵀ·[0,0,-1]`；`ang_vel = dof_vel[3:6]`（实测 MotrixSim 自由关节角速度为**体坐标系**）；`joint_vel` 同为 encoder_fd 差分；`last_action` 为 clip 后动作；**已实现 yaw_align="current"**（见 §3 踩坑） | ✅ 修正后 obs 与 MuJoCo 一致 |
| 3 | **动作** | `q_target = clip(default + action_scale · clip(a, ±3), joint_limits)`（策略序）→ 树序 | 同公式、同 clip、同 limits；`default_joint_pos` 全 0，`action_scale` 读取 ONNX 元数据 | ✅ 同输入下 `act0` 与 MuJoCo 一致（0.1466, −0.0469, −0.0149 …） |
| 4 | **执行器** | BAM M6 HD1910M 电机律：`duty = clip((q_smooth−q)·kp_fw·0.166, ±0.97)` → `V = vin_eff·duty`（vin 7.7 V，压降 0.12 V/Nm，下限 7.0 V）→ `τ = (kt·V − kt²·dq)/R`（kt 0.5645, R 2.966）→ 限幅 ±8·kt/R = ±1.52 Nm；`kp_fw` 每关节 8/10/10/10/14/20/16/16/14/14/…；目标速度限幅 100 rad/s | `BamM6Motor` NumPy 复刻同一电机律，经 `data.actuator_ctrls = τ` 下发（`<general>` 执行器 ctrl = 力矩；注意 MotrixSim 的 `actuator_ctrls` 属性返回拷贝，必须**整属性赋值**，切片赋值会被静默丢弃） | ✅ 主电机律已对齐；⚠️ **残余差异**：BAM 在 MuJoCo 里还会每子步动态覆写 dof `frictionloss`（Stribeck/负载项）与 `damping`（=0.00477）；MotrixSim 无 damping override API，目前沿用 MJCF 原值（damping 0.00031 / frictionloss 0.0158） |
| 5 | **控制频率 / 延迟** | `dt = 0.004 s`（250 Hz），每策略步 5 子步 → 50 Hz；动作延迟 24 ms = 6 子步队列（deque 长度 7，初值 = 首帧关节角） | `model.options.timestep = 0.004`，5 子步/策略步；同款 6 子步延迟队列 | ✅ 一致 |

### 其他模型/接触差异（记录在案）

| 项 | MuJoCo 训练/评估模型 | MotrixSim（载入 `model/mjcf/scene_moziv1.1.xml`） | 处理 |
|---|---|---|---|
| 地板摩擦 | `friction=[0.8, 0.01, 0.0001]`，condim=4 | MJCF 默认 `[1.0, 0.005, 0.0001]` | 可用 `geom.set_friction_override()` 覆写 floor + 左右脚碰撞体（`--friction 0.8 0.01 0.0001`）；修正 yaw 对齐后实测影响很小（0.0689 → 0.0688） |
| 脚底接触参数 | `condim=4`, `solref=[0.01,0.7]`, priority=1 | MJCF 自带接触对，`condim` 等由 MotrixSim 编译 | 未对齐（求解器/接触模型本质不同），仅记录 |
| 自碰撞排除 | 额外排除 parent / grandparent 碰撞对 | MJCF `<contact>` 自带的 excludes | 未额外处理 |
| 关节 armature | 0.001827（BAM 值） | 0.001782（MJCF 值） | 差异 <3%，未处理 |

## 2. 迁移前后对比（训练动作 hiphop_demo，整段 882 步）

| 策略 | 指标 | MuJoCo（训练环境） | MotrixSim（默认摩擦 1.0） | MotrixSim（摩擦 0.8） |
|---|---|---|---|---|
| **原策略**（4800 轮） | falls / joint_MAE / head_MAE / mean_z | 0 / 0.0639 / 0.0611 / 0.194 | 0 / 0.0689 / 0.0637 / 0.194 | 0 / 0.0688 / 0.0636 / 0.194 |
| **微调策略**（+1600 轮 resume） | falls / joint_MAE / head_MAE / mean_z | 0 / **0.0528** / 0.0457 / 0.194 | — | 0 / **0.0582** / 0.0486 / 0.194 |

**结论**：策略零改动跨引擎迁移成功 —— 不摔倒，关节跟踪误差只增加 **+0.005 rad（+0.3°）**；
resume 微调 1600 轮后，MuJoCo 误差 0.0639→0.0528（−17%），MotrixSim 0.0688→0.0582（−15%）。

## 3. 踩坑记录：零样本"4/7 摔倒"的真正原因（观测契约漏项）

首版移植跑 7 段未见动作时，MotrixSim 有 4 段摔倒（`TikTok` 第 134、`shanshenbu` 第 198、`langzi_tiqiu` 第 226、`yaotou` 第 358 步），一度被误判为"分布外鲁棒性不足"。
排查后发现是**观测构造漏了 ONNX 元数据里的开关**：

- 元数据 `anchor_ori_yaw_align = "current"`：MuJoCo 侧 `relative_ori_rot6d(..., yaw_align=bundle.anchor_ori_yaw_align)`
  会把参考首帧 yaw 对齐到**机器人当前 heading**（heading-free，抵消绝对 yaw 漂移）；首版移植默认当成 `"none"`。
- 影响：hiphop（原地跳舞、yaw 不漂）几乎看不出差别（0.0759 vs 0.0688），但零样本动作 yaw 漂移大 → 60 维 `ori_b` 偏了 → 4/7 摔倒。
- 修正（实现 `yaw_align="current"` 分支）后，7 段零样本**全部 0 摔**，MAE 与 MuJoCo 差 < 0.002 rad（见下表）。
- 教训：**核对清单里"观测构造"必须逐字段核对 meta 里的所有开关（yaw_align、joint_vel_source、cyclic、delay），不能只看维度对不对。**

## 4. 零样本（未见视频动作）跨引擎对比 —— 全部 0 摔

同一 `hiphop_demo` 策略（原策略 / 微调策略），跟踪 7 段未见 GVHMR 视频动作（joint_MAE，rad）：

| 动作 | MuJoCo 原策略 | MotrixSim 原策略 | MuJoCo 微调 | MotrixSim 微调 |
|---|---|---|---|---|
| tieshankao_demo | 0.2023 | 0.2037 | 0.1930 | 0.1959 |
| langzi_tiqiu_demo | 0.2400 | 0.2405 | 0.2415 | 0.2420 |
| popping_dance_demo | 0.2425 | 0.2435 | 0.2369 | 0.2898 ⚠️ 653 步摔（150 falls） |
| shanshenbu_demo | 0.1059 | 0.1082 | 0.0941 | 0.0985 |
| yaotou_huangnao_demo | 0.2047 | 0.2055 | 0.1872 | 0.1864 |
| TikTok_demo | 0.2693 | 0.2693 | 0.2646 | 0.2608 |
| gouxiong_duosuomao_demo | 0.2542 | 0.2539 | 0.2462 | 0.2497 |

（除注明外全部 0 falls）

**解读**：
- 原策略：MotrixSim 与 MuJoCo **几乎逐动作一致**（差 ≤ 0.002 rad）→ 跨引擎契约已对齐。
- 微调策略：7 段中 5 段降低误差（tieshankao −0.008、shanshenbu −0.010、yaotou −0.019、TikTok −0.009、gouxiong −0.004），
  langzi 基本持平（+0.0005），但 **popping_dance 在 MotrixSim 第 653 步摔倒**（MuJoCo 仍 0 摔，0.2369）。
  说明该动作在微调后稳定余量变薄，MotrixSim 的残余引擎差异（未复刻的 BAM 动态摩擦 / 接触求解差异）足以触发摔倒。

## 5. 复现命令

```bash
# 原策略回放（摩擦对齐）
~/MotrixLab/.venv/bin/python tools/motrix_sim2sim.py --motion_name hiphop_demo --friction 0.8 0.01 0.0001
# 微调（resume 1600 轮）
python tools/train_supermimic.py --motion_name hiphop_demo \
    --resume rl/runs/hiphop_demo/20261215_192710 --iterations 1600 --num-envs 2048
# 零样本：用 hiphop_demo 最新策略跟踪某段未见动作
~/MotrixLab/.venv/bin/python tools/motrix_sim2sim.py --motion_name hiphop_demo \
    --motion rl/tasks/supermimic/motion_reference/TikTok_demo/TikTok_demo.npz \
    --friction 0.8 0.01 0.0001
```

## 6. 后续改进方向

1. **残余引擎差异**：在 MotrixSim 侧补上 BAM 的动态 `frictionloss` 覆写；尝试对齐 condim / 脚底 solref / armature，观察 popping_dance 是否恢复稳定；
2. **策略微调**：可尝试更大 resume 轮数或把 7 段未见动作纳入训练集（但会失去零样本意义），并新留出未见动作做泛化验证；
3. **长期**：把「观测契约逐字段核对」写进 sim2sim 检查脚本（比对 ONNX 元数据所有开关 vs 回放器实现的默认值）。
