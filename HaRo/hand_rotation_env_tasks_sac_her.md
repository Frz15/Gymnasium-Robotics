# Hand Rotation（灵巧手操作）环境/任务/模型 I/O 说明（SAC + HER）

本文档整理了你当前在 `HaRo/` 里训练用到的仿真环境、两个任务（`rotatez` 与 `fixedpos_rotatez`）、强化学习模型的输入/输出，以及所用算法 `SAC + HER` 的要点。

---

## 1. 仿真环境是什么？

环境来自 `gymnasium_robotics` 的 Shadow Dexterous Hand “Manipulate Block” 系列任务（以 `HandManipulateBlock` 为基础）。

你的训练脚本 `HaRo/train.py` 当前实际训练的环境是：

- 环境 id：`HandManipulateBlock-v1`
- 仿真时长截断：`max_episode_steps=200`
- 奖励类型：`reward_type="sparse"`
- 任务目标（方块姿态）：
  - 位置：`target_position="fixed"`
  - 旋转：`target_rotation="z"`
  - 位置达成阈值：`distance_threshold=0.03`

对应 reward 的成功判定来自环境内部的 `_is_success()`：

- 稀疏奖励：`reward = success - 1.0`
  - 失败：`success=0` => `reward=-1`
  - 成功：`success=1` => `reward=0`
- 达成条件（简化）：
  - 位置达成：`d_pos < distance_threshold`（当 `target_position != "ignore"` 时才会计算）
  - 旋转达成：`d_rot < rotation_threshold`（环境默认 `rotation_threshold=0.1`，单位为 rad）

---

## 2. 两个任务分别是什么？

### 2.1 `rotatez`（只学 z 轴旋转；忽略目标位置）

这一阶段的目标是让方块达到某个随机的 z 轴旋转目标；目标位置不参与成功判定（即“忽略位置”）。

在 `gymnasium_robotics` 中对应环境变体：

- 环境 id：`HandManipulateBlockRotateZ-v1`
- 任务含义（环境定义中说明）：随机目标 z 轴旋转；**无目标位置**

从环境内部实现角度，对应的等价参数可理解为：

- `target_rotation="z"`
- `target_position="ignore"`

因此在 reward 计算时：

- `d_pos` 不参与（`target_position="ignore"` 时不会计算位置距离）
- `success` 只取决于 `d_rot < rotation_threshold`

你训练时会产出日志目录：`./logs_sac_her_rotatez/`（用于后续 warm-start）。

---

### 2.2 `fixedpos_rotatez`（z 轴旋转 + 固定位置约束）

这一阶段让智能体同时满足：

- 旋转：达到目标 z 轴旋转（`target_rotation="z"`）
- 位置：方块不要“滑走”，需要回到“固定位置目标”

在你的 `HaRo/train.py` 当前配置中是：

- 环境 id：`HandManipulateBlock-v1`
- `reward_type="sparse"`
- `target_position="fixed"`
- `distance_threshold=0.03`
- `target_rotation="z"`
- `max_episode_steps=200`

对应成功判定：

- 位置达成：`d_pos < 0.03`（因为 `target_position != "ignore"`）
- 旋转达成：`d_rot < rotation_threshold`（默认 0.1 rad）
- 稀疏奖励：成功为 0，失败为 -1

你训练时会产出日志目录：`./logs_sac_her_fixedpos_rotatez/` 与 `./tb_sac_her_fixedpos_rotatez/`。

---

## 3. 强化学习模型的输入是什么？

你在 `train.py` 里使用了 `SAC("MultiInputPolicy", ...)`，意味着策略模型接收的是一个**字典型 observation**（goal-aware observation space）。

`gymnasium_robotics` 的 `HandManipulateBlock` observation（字典，3 个 key）为：

1. `observation`：`ndarray`，形状约为 `(61,)`
   - 含义：机器人关节状态 + 方块状态（含部分速度/姿态等）的拼接向量
2. `achieved_goal`：`ndarray`，形状 `(7,)`
   - 内容：方块当前位姿（`[x, y, z, qw, qx, qy, qz]`）
3. `desired_goal`：`ndarray`，形状 `(7,)`
   - 内容：方块目标位姿（同样是 `[...]`，即 `[x, y, z, qw, qx, qy, qz]`）

因此：**SAC+HER 的输入 = (observation 字典里的三个字段)**。

---

## 4. 强化学习模型的输出是什么？

你的环境的 action space 定义为连续控制，`Box(-1.0, 1.0, (20,), float32)`：

- 输出给环境的动作向量长度：`20`
- 含义：20 个受控关节的角度控制（绝对关节角位置，经过缩放后落在 `[-1, 1]`）

因此：**模型输出 = 连续动作向量 `a \in R^{20}`**，用于控制手指与腕部关节。

---

## 5. 算法：SAC + HER（你训练中用到的核心点）

### 5.1 SAC（Soft Actor-Critic）

SAC 是 off-policy 的连续动作 actor-critic 方法，核心目标是：

- 学一个随机策略（actor），在最大化 Q 值的同时加入熵正则项（鼓励探索）
- 学一个或多个 Q 网络（critic），并用目标网络稳定训练

在你的 `train.py`（从头训练分支）中关键超参包括：

- `learning_rate=3e-4`
- `buffer_size=500_000`
- `batch_size=256`
- `gamma=0.98`
- `tau=0.05`（目标网络软更新）
- `train_freq=1`, `gradient_steps=1`
- `ent_coef="auto"`（熵系数自动调节）

### 5.2 HER（Hindsight Experience Replay）

HER 针对“稀疏奖励 + 目标导向学习（goal-conditioned learning）”的问题：  
即便一次 episode 里没真正成功，HER 也会把采样时的 `desired_goal` **重标定**为 episode 中后续（或未来）实际达到过的 `achieved_goal`，从而制造更多“看起来成功的”训练信号。

你使用的是 stable-baselines3 的 `HerReplayBuffer`，并在 `train.py` 配置了：

- `replay_buffer_class=HerReplayBuffer`
- `replay_buffer_kwargs=dict(n_sampled_goal=4, goal_selection_strategy="future")`

解释：

- `goal_selection_strategy="future"`：对每条 transition 采样未来时间步达到的 goal 来重标定
- `n_sampled_goal=4`：每次采样会进行多次 goal 重标定（增加训练信号数量）

---

## 6. 补充：为什么需要 MultiInputPolicy + HER？

因为环境的 observation 是“字典型 goal-aware observation”，而 HER 需要 `achieved_goal/desired_goal` 来做重标定；因此你用 `MultiInputPolicy` 让 SAC 可以直接处理字典输入，并让 `HerReplayBuffer` 在 replay 阶段对 goal 做 relabel。

---

## 7. 你当前 `train.py` 覆盖的范围

注意：你当前这一版 `HaRo/train.py` 的“主训练分支”实现的是 `fixedpos_rotatez`（`target_position="fixed"` + `distance_threshold=0.03` + `target_rotation="z"`）。

`rotatez` 阶段对应的 warm-start 来源在你的脚本里通过：

- `rotatez_logs_path = "./logs_sac_her_rotatez/"`

用于后续 fixedpos 阶段的接力训练。

