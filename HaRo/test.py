import gymnasium as gym
import gymnasium_robotics  # noqa: F401
from stable_baselines3 import SAC
from stable_baselines3.common.monitor import Monitor


def make_env():
    env = gym.make(
        "HandManipulateBlock-v1",
        render_mode="human",
        max_episode_steps=200,
        reward_type="sparse",
        target_position="fixed",
        distance_threshold=0.03,
        target_rotation="z",
    )
    return Monitor(env)

# HerReplayBuffer 要求 load 时必须传入 env；之后用 model.env（VecEnv）做 reset/step
def find_latest_checkpoint() -> str:
    """
    自动选择 logs_sac_her_rotatez 下最新的
    `sac_her_rotatez_<N>_steps.zip`，返回去掉 `.zip` 的路径给 SAC.load 用。
    """
    import os

    def _find_in_dir(ckpt_dir: str, prefix: str) -> str | None:
        if not os.path.isdir(ckpt_dir):
            return None
        best_n = -1
        best_path = None
        for name in os.listdir(ckpt_dir):
            # expected: {prefix}<N>_steps.zip
            if not name.startswith(prefix) or not name.endswith("_steps.zip"):
                continue
            middle = name[len(prefix) : -len("_steps.zip")]
            if not middle.isdigit():
                continue
            n = int(middle)
            if n > best_n:
                best_n = n
                best_path = os.path.join(ckpt_dir, name)
        if best_path is None:
            return None
        return best_path[:-4]  # strip ".zip"

    # 先找 fixedpos 阶段；如果还没训练过，则回退到 rotatez 阶段 warm-start
    found = _find_in_dir("./logs_sac_her_fixedpos_rotatez", "sac_her_fixedpos_")
    if found is not None:
        return found
    found = _find_in_dir("./logs_sac_her_rotatez", "sac_her_rotatez_")
    if found is not None:
        return found

    raise FileNotFoundError("在 fixedpos 或 rotatez 日志中未找到 sac_her_*_steps.zip")


CHECKPOINT = find_latest_checkpoint()

gym_env = make_env()
model = SAC.load(CHECKPOINT, env=gym_env, device="cpu")
vec_env = model.env

num_episodes = 50
episode_successes = 0
episode_rewards = []

for ep in range(1, num_episodes + 1):
    obs = vec_env.reset()
    ep_reward = 0.0
    ep_steps = 0
    episode_success = False

    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, rewards, dones, infos = vec_env.step(action)
        ep_reward += float(rewards[0])
        ep_steps += 1

        if bool(infos[0].get("is_success", False)):
            episode_success = True

        if dones[0]:
            break

    episode_rewards.append(ep_reward)
    if episode_success:
        episode_successes += 1

    print(
        f"[Episode {ep}/{num_episodes}] steps={ep_steps}, "
        f"reward={ep_reward:.3f}, success={episode_success}"
    )

success_rate = episode_successes / num_episodes
mean_reward = sum(episode_rewards) / num_episodes
print(f"\nEval done: success_rate={success_rate:.3f}, mean_reward={mean_reward:.3f}")

vec_env.close()
