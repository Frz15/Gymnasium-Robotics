import gymnasium as gym
import gymnasium_robotics

# 1. 创建环境，最关键的参数是 render_mode="human"
# HandManipulateBlock-v1 是掌内旋转方块的任务
env = gym.make("HandManipulateBlock-v1", render_mode="human")

# 2. 初始化环境，获取初始观测值
obs, info = env.reset()

print("已启动 MuJoCo 渲染窗口。当前执行的是随机动作...")

# 3. 运行一个循环来持续刷新画面
try:
    for i in range(5000):
        # 从动作空间中随机采样一个动作（手指会乱动）
        random_action = env.action_space.sample()
        
        # 将动作输入环境，步进一帧
        obs, reward, terminated, truncated, info = env.step(random_action)
        
        # 如果方块掉落（terminated）或达到最大回合步数（truncated），则重置环境
        if terminated or truncated:
            obs, info = env.reset()
            
except KeyboardInterrupt:
    print("手动停止仿真。")

# 4. 关闭环境
env.close()