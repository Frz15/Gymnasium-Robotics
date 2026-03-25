import os

import gymnasium as gym
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.her import HerReplayBuffer


class TimestepCheckpointCallback(BaseCallback):
    """
    按「环境总步数」定期保存模型，避免仅依赖 CheckpointCallback 的调用次数与并行环境不一致。
    中断训练（Ctrl+C）前若已跨过某个间隔，也会有最近一次 checkpoint。
    """

    def __init__(
        self,
        save_path: str,
        name_prefix: str,
        save_interval: int = 10_000,
        save_replay_buffer: bool = False,
        verbose: int = 1,
    ):
        super().__init__(verbose)
        self.save_path = save_path
        self.name_prefix = name_prefix
        self.save_interval = save_interval
        self.save_replay_buffer = save_replay_buffer
        self._next_save_at = save_interval

    def _on_training_start(self) -> None:
        # 续训时把下一个 checkpoint 对齐到“当前步数之后”的下一个整间隔，避免刚开始就立即保存一次。
        current = self.model.num_timesteps
        self._next_save_at = ((current // self.save_interval) + 1) * self.save_interval

    def _on_step(self) -> bool:
        if self.num_timesteps >= self._next_save_at:
            os.makedirs(self.save_path, exist_ok=True)
            stem = os.path.join(
                self.save_path,
                f"{self.name_prefix}_{self.num_timesteps}_steps",
            )
            self.model.save(stem)
            if self.verbose >= 1:
                print(f"[checkpoint] 已保存: {stem}.zip (timesteps={self.num_timesteps})")
            if self.save_replay_buffer and hasattr(self.model, "save_replay_buffer"):
                rb_path = stem + "_replay_buffer.pkl"
                self.model.save_replay_buffer(rb_path)
                if self.verbose >= 1:
                    print(f"[checkpoint] 已保存 replay buffer: {rb_path}")
            while self._next_save_at <= self.num_timesteps:
                self._next_save_at += self.save_interval
        return True

# 下一阶段任务：fixed 位置约束 + 只旋转 z
# - reward_type="sparse"，适合 HER
# - target_position="fixed"，约束方块别滑走
# - distance_threshold=0.03，先从宽松开始（再逐步收紧）


def make_env(rank: int, seed: int = 0):
    def _init():
        import gymnasium_robotics  # noqa: F401

        env = gym.make(
            "HandManipulateBlock-v1",
            max_episode_steps=200,
            reward_type="sparse",
            target_position="fixed",
            distance_threshold=0.03,
            target_rotation="z",
        )
        env = Monitor(env)
        env.reset(seed=seed + rank)
        if rank == 0:
            print("--- SAC + HER ---")
            print("env=HandManipulateBlock-v1 (sparse, fixed-pos + z-rotation)")
            print("-----------------")
        return env

    return _init


def find_latest_checkpoint(ckpt_dir: str, prefix: str) -> str | None:
    """
    在目录中查找形如 `prefix<N>_steps.zip` 的 checkpoint，返回步数最大的一条的完整路径。
    与 test.py 逻辑一致，便于训练和测试加载同一套权重。
    """
    if not os.path.isdir(ckpt_dir):
        return None
    best_n = -1
    best_path = None
    for name in os.listdir(ckpt_dir):
        if not name.startswith(prefix) or not name.endswith("_steps.zip"):
            continue
        middle = name[len(prefix) : -len("_steps.zip")]
        if not middle.isdigit():
            continue
        n = int(middle)
        if n > best_n:
            best_n = n
            best_path = os.path.join(ckpt_dir, name)
    return best_path


if __name__ == "__main__":
    num_cpu = 4
    max_ep_len = 200

    # fixed-position 阶段的输出目录（避免和 ignore-position 阶段混在一起）
    model_path = "sac_her_block_fixedpos_pos0p03"
    logs_path = "./logs_sac_her_fixedpos_rotatez/"
    tb_path = "./tb_sac_her_fixedpos_rotatez/"

    # 作为 warm-start 的来源：ignore-position 阶段的最新 checkpoint
    rotatez_logs_path = "./logs_sac_her_rotatez/"

    # 续训/接力时：learn() 的 total_timesteps 是“目标总步数”（不是额外步数）
    # 所以这里用 extra_steps 表示再训练多少步，然后目标总步数在加载模型后计算。
    extra_steps = 1_000_000

    vec_env = SubprocVecEnv([make_env(i) for i in range(num_cpu)])

    os.makedirs(logs_path, exist_ok=True)
    os.makedirs(tb_path, exist_ok=True)

    # 按环境总步数定期存盘（默认每 1 万步）；中断时也能保留最近一次 checkpoint
    save_interval = 10_000
    ckpt_cb = TimestepCheckpointCallback(
        save_path=logs_path,
        name_prefix="sac_her_fixedpos",
        save_interval=save_interval,
        save_replay_buffer=False,  # True 会很大且慢；续训需 buffer 时再开
        verbose=1,
    )

    # 接力训练：默认自动选 logs 里 step 最大的 checkpoint（不要再硬编码某个步数）
    # 如需强制指定某文件，可在 PowerShell 里先设置：
    #   $env:HARO_RESUME_CHECKPOINT="E:\path\to\sac_her_fixedpos_1880000_steps.zip"
    force_ckpt = os.environ.get("HARO_RESUME_CHECKPOINT", "").strip()
    if force_ckpt:
        if not os.path.isfile(force_ckpt):
            raise FileNotFoundError(f"HARO_RESUME_CHECKPOINT 指向的文件不存在: {force_ckpt}")
        latest_ckpt = force_ckpt
        print(f"使用环境变量指定的 checkpoint: {latest_ckpt}")
    else:
        latest_ckpt = find_latest_checkpoint(logs_path, "sac_her_fixedpos_")
        if latest_ckpt is None:
            latest_ckpt = find_latest_checkpoint(rotatez_logs_path, "sac_her_rotatez_")
        if latest_ckpt is not None:
            print(f"检测到最新 checkpoint，接力训练/ warm-start: {latest_ckpt}")

    if latest_ckpt is not None:
        model = SAC.load(
            latest_ckpt,
            env=vec_env,  # HerReplayBuffer load 必须传 env
            device="cpu",
            tensorboard_log=tb_path,
        )
        # 关键修复：
        # - 若 checkpoint 附带 replay buffer，则恢复它，续训会更平滑；
        # - 否则 replay buffer 为空，为避免立刻训练报错/表现短期大幅波动，
        #   先把 learning_starts 推到当前步数之后，再收集一段轨迹。
        replay_loaded = False

        # latest_ckpt 是形如 ..._steps.zip
        rb_path = latest_ckpt[:-4] + "_replay_buffer.pkl" if latest_ckpt.endswith(".zip") else latest_ckpt + "_replay_buffer.pkl"
        if os.path.exists(rb_path):
            print(f"检测到 replay buffer，尝试加载: {rb_path}")
            try:
                model.load_replay_buffer(rb_path)
                replay_loaded = True
            except Exception as e:
                print(f"[warn] replay buffer 加载失败，改用预热策略: {e}")

        if not replay_loaded:
            warmup_steps = max_ep_len * num_cpu * 2
            model.learning_starts = max(model.learning_starts, model.num_timesteps + warmup_steps)
            print(
                f"续训预热: learning_starts={model.learning_starts} "
                f"(current={model.num_timesteps}, warmup={warmup_steps})"
            )
        reset_num_timesteps = False
    else:
        print("未检测到历史 checkpoint，从头开始训练...")
        # HER：用 HerReplayBuffer + SAC；sparse 任务上 HER 才有明显优势
        model = SAC(
            "MultiInputPolicy",
            vec_env,
            learning_rate=3e-4,
            buffer_size=500_000,
            learning_starts=max_ep_len * num_cpu * 5,
            batch_size=256,
            tau=0.05,
            gamma=0.98,
            train_freq=1,
            gradient_steps=1,
            ent_coef="auto",
            verbose=1,
            tensorboard_log=tb_path,
            device="cpu",
            replay_buffer_class=HerReplayBuffer,
            replay_buffer_kwargs=dict(
                n_sampled_goal=4,
                goal_selection_strategy="future",
            ),
        )
        reset_num_timesteps = True

    print("开始 SAC + HER 训练...")
    # 目标总步数 = 当前模型步数 + 额外训练步数
    total_steps = model.num_timesteps + extra_steps
    print(f"续训目标: total_timesteps={total_steps} (current={model.num_timesteps}, extra={extra_steps})")
    try:
        model.learn(
            total_timesteps=total_steps,
            callback=ckpt_cb,
            reset_num_timesteps=reset_num_timesteps,
        )
    except KeyboardInterrupt:
        print("\n中断，保存模型 + replay buffer（用于更平滑续训）...")
        # 这里用当前步数创建一个临时 stem，确保下次 resume 时能找到对应 buffer。
        stem = os.path.join(
            logs_path,
            f"{ckpt_cb.name_prefix}_{model.num_timesteps}_steps",
        )
        try:
            model.save(stem)
        except Exception:
            # 如果保存失败，至少仍会在 finally 里保存 model_path
            pass
        try:
            if hasattr(model, "save_replay_buffer"):
                model.save_replay_buffer(stem + "_replay_buffer.pkl")
                print(f"[checkpoint] 已保存 replay buffer: {stem + '_replay_buffer.pkl'}")
        except Exception as e:
            print(f"[warn] replay buffer 保存失败: {e}")
    finally:
        model.save(model_path)
        print(f"模型已保存: {model_path}.zip")
