import pybullet as p
import pybullet_data
import time
import numpy as np
import torch
import torch.nn as nn
import collections
import random
import torch.optim as optim
import argparse
import sys
import os 

try:
    import imageio
    HAS_IMAGEIO = True
except ImportError:
    HAS_IMAGEIO = False
    print("提示: 未安装 imageio 库。")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==============================================================================
# 1. AI 核心: 预测型 LSTM (结构不变)
# ==============================================================================
class LSTM_Predictor(nn.Module):
    def __init__(self, input_dim=7, hidden_dim=128, latent_dim=4, seq_len=5):
        # [调整] 增加 hidden_dim 到 128 以增强拟合能力
        super(LSTM_Predictor, self).__init__()
        self.seq_len = seq_len
        self.input_dim = input_dim
        
        self.encoder_lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.compress_fc = nn.Linear(hidden_dim, latent_dim)
        
        self.decompress_fc = nn.Linear(latent_dim, hidden_dim)
        self.decoder_lstm = nn.LSTM(hidden_dim, hidden_dim, batch_first=True)
        self.output_fc = nn.Linear(hidden_dim, input_dim)

    def encode(self, x):
        _, (h_n, _) = self.encoder_lstm(x)
        return self.compress_fc(h_n.squeeze(0))

    def decode(self, z):
        h_init = self.decompress_fc(z).unsqueeze(0)
        c_init = torch.zeros_like(h_init)
        decoder_input = h_init.repeat(self.seq_len, 1, 1).permute(1, 0, 2)
        out, _ = self.decoder_lstm(decoder_input, (h_init, c_init))
        return self.output_fc(out)

    def forward(self, x):
        z = self.encode(x)
        return self.decode(z), z

# ==============================================================================
# 2. PyBullet 仿真环境
# ==============================================================================
class PickAndPlaceEnv:
    def __init__(self, headless=False):
        if sys.platform == 'linux' and os.environ.get('DISPLAY') is None:
            if not headless: headless = True
        self.headless = headless
        
        if self.headless: p.connect(p.DIRECT)
        else:
            try: p.connect(p.GUI)
            except: p.connect(p.DIRECT); self.headless = True
            
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.8)
        
        # 加载环境
        self.plane = p.loadURDF("plane.urdf")
        self.table = p.loadURDF("table/table.urdf", basePosition=[0.5, 0, -0.65])
        self.kuka = p.loadURDF("kuka_iiwa/model.urdf", basePosition=[0, 0, 0], useFixedBase=True)
        self.num_joints = 7
        self.cube = p.loadURDF("cube_small.urdf", basePosition=[0.6, 0.1, 0.05], globalScaling=1.5)
        
        self.frames = []
        self.width = 640; self.height = 480
        
        # 预设位置
        self.home_pos = [0.5, 0, 0.4]

    def reset_arm(self):
        # 重置机械臂到初始位置
        initial_joint_positions = self.solve_ik(self.home_pos)
        for i in range(self.num_joints):
            p.resetJointState(self.kuka, i, initial_joint_positions[i])

    def capture_frame(self):
        view_matrix = p.computeViewMatrix([1.2, -0.5, 0.8], [0.5, 0, 0], [0, 0, 1])
        proj_matrix = p.computeProjectionMatrixFOV(60, float(self.width)/self.height, 0.1, 100.0)
        (_, _, px, _, _) = p.getCameraImage(self.width, self.height, view_matrix, proj_matrix, renderer=p.ER_TINY_RENDERER)
        rgb = np.array(px, dtype=np.uint8).reshape(self.height, self.width, 4)
        self.frames.append(rgb[:, :, :3])

    def save_video(self, filename="simulation_result.mp4"):
        if HAS_IMAGEIO: imageio.mimsave(filename, self.frames, fps=30)

    def apply_action(self, target_joint_positions, gripper_close_intent=False):
        # PID 控制
        p.setJointMotorControlArray(self.kuka, range(self.num_joints), p.POSITION_CONTROL, 
                                    targetPositions=target_joint_positions, forces=[200]*self.num_joints)
        
        # === [改进] 基于感知的抓取逻辑 ===
        # 不再依赖 Master 的指令，而是 Slave 自己判断：如果离物体足够近，且AI判定处于抓取阶段，就吸附
        cube_pos, _ = p.getBasePositionAndOrientation(self.cube)
        ee_pos = p.getLinkState(self.kuka, 6)[0] 
        dist = np.linalg.norm(np.array(cube_pos) - np.array(ee_pos))
        
        # 判定条件：距离 < 10cm 
        if dist < 0.10:
             # 吸附
             p.resetBasePositionAndOrientation(self.cube, ee_pos, [0,0,0,1])

    def solve_ik(self, target_pos):
        return p.calculateInverseKinematics(self.kuka, 6, target_pos)

# ==============================================================================
# 3. [关键修复] 基于真实 IK 数据的训练
# ==============================================================================
def pretrain_model_on_real_data(model, env):
    print(f">>> [Training] 生成真实 IK 轨迹数据进行训练 (Imitation Learning)...", flush=True)
    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()
    model.train()
    
    # 1. 生成数据集：随机点到点的运动
    # 这比正弦波更接近真实的 Pick & Place 任务
    dataset_input = []
    dataset_target = []
    
    num_trajectories = 100 # 生成 100 条轨迹
    print(f"    正在生成 {num_trajectories} 条 IK 轨迹...", flush=True)
    
    for _ in range(num_trajectories):
        # 随机生成起点和终点 (在桌子上方的工作空间内)
        start_pos = [0.4 + np.random.rand()*0.3, -0.2 + np.random.rand()*0.4, 0.1 + np.random.rand()*0.4]
        end_pos =   [0.4 + np.random.rand()*0.3, -0.2 + np.random.rand()*0.4, 0.1 + np.random.rand()*0.4]
        
        # 插值生成路径
        steps = model.seq_len * 3 # 生成稍长的路径
        traj = []
        for t in np.linspace(0, 1, steps):
            pos = np.array(start_pos) + (np.array(end_pos) - np.array(start_pos)) * t
            joints = env.solve_ik(pos)
            traj.append(list(joints))
        
        traj = np.array(traj) # [Steps, 7]
        
        # 制作滑窗数据 [Past, Future]
        for i in range(len(traj) - model.seq_len * 2):
            past = traj[i : i+model.seq_len]
            future = traj[i+model.seq_len : i+model.seq_len*2]
            dataset_input.append(past)
            dataset_target.append(future)

    # 转为 Tensor
    X_in = torch.FloatTensor(np.array(dataset_input)).to(device)
    X_tgt = torch.FloatTensor(np.array(dataset_target)).to(device)
    print(f"    数据集构建完成: {len(X_in)} 个样本. 开始训练...", flush=True)

    # 2. 训练循环
    epochs = 500
    for epoch in range(epochs):
        optimizer.zero_grad()
        
        # Batch 训练
        indices = torch.randperm(len(X_in))[:64] # 随机采样 Batch
        batch_in = X_in[indices]
        batch_tgt = X_tgt[indices]
        
        recon, _ = model(batch_in)
        loss = criterion(recon, batch_tgt)
        loss.backward()
        optimizer.step()
        
        if (epoch + 1) % 50 == 0:
            print(f"    Epoch {epoch + 1}/{epochs}, Loss: {loss.item():.6f}", flush=True)

    print(">>> 模型训练完成.\n", flush=True)

# ==============================================================================
# 4. JCC 网络层 (不变)
# ==============================================================================
class JCC_Network_Channel:
    def __init__(self, bandwidth_limit=1, packet_loss_prob=0.1, delay_steps=2):
        self.bandwidth = bandwidth_limit; self.loss_prob = packet_loss_prob; self.delay = delay_steps
        self.queue = collections.deque()
    def transmit(self, packet):
        if random.random() < self.loss_prob: return False 
        self.queue.append((packet['timestamp'] + self.delay, packet))
        return True
    def receive(self, current_time):
        received = []
        while self.queue and self.queue[0][0] <= current_time: received.append(self.queue.popleft()[1])
        return received

# ==============================================================================
# 5. 主程序
# ==============================================================================
def run_demo(headless=False):
    # 1. 启动环境 (先启动环境以便计算 IK 数据)
    print(f">>> Step 1: 启动物理引擎 (Headless={headless})...", flush=True)
    env = PickAndPlaceEnv(headless=headless)
    
    # 2. 初始化并训练 AI
    print(">>> Step 2: 基于真实 IK 轨迹训练 AI...", flush=True)
    ai_model = LSTM_Predictor(input_dim=7, latent_dim=4, seq_len=5).to(device)
    pretrain_model_on_real_data(ai_model, env) # 传入 env 生成真实数据
    ai_model.eval()
    
    network = JCC_Network_Channel(bandwidth_limit=1, packet_loss_prob=0.05, delay_steps=2)
    
    # === Master 规划路径 ===
    waypoints = [
        [0.5, 0, 0.4],     # Ready
        [0.6, 0.1, 0.05],  # Pick (Cube位置)
        [0.6, 0.1, 0.4],   # Lift
        [0.4, -0.2, 0.4],  # Move
        [0.4, -0.2, 0.05], # Place
    ]
    master_trajectory = []
    # 增加点数，让运动更慢、更稳，给 AI 更多反应时间
    steps_per_segment = 80 
    for i in range(len(waypoints)-1):
        start, end = np.array(waypoints[i]), np.array(waypoints[i+1])
        for t in np.linspace(0, 1, steps_per_segment):
            pos = start + (end - start) * t
            master_trajectory.append(list(env.solve_ik(pos)))
            
    # 为了防止开头没数据，填充一些初始姿态
    init_pose = master_trajectory[0]
    for _ in range(10): master_trajectory.insert(0, init_pose)
            
    print(f"Master 规划完成. 开始 JCC 预测控制...", flush=True)
    
    # Debug 线条：画出 Master 期望的轨迹（红色）
    for i in range(0, len(master_trajectory), 10):
        # 由于我们只存了关节角，这里不反算笛卡尔坐标画图了，太复杂
        pass

    master_buffer = []
    slave_buffer = [] 
    last_slave_target = init_pose
    idx = 0
    max_steps = len(master_trajectory) + 100 
    
    env.reset_arm()
    
    try:
        while True:
            if env.headless and idx > max_steps: break
            if not env.headless and not p.isConnected(): break

            # 1. Master 生成数据
            if idx < len(master_trajectory):
                current_ref = master_trajectory[idx]
                master_buffer.append(current_ref)
            else:
                if master_buffer: master_buffer.append(master_buffer[-1])
            
            idx += 1
            
            # 2. JCC 压缩 (发送过去5个点)
            if len(master_buffer) >= ai_model.seq_len:
                seq_data = np.array(master_buffer[-ai_model.seq_len:])
                seq_tensor = torch.FloatTensor(seq_data).unsqueeze(0).to(device)
                
                with torch.no_grad():
                    z = ai_model.encode(seq_tensor)
                
                packet = {'data': z, 'timestamp': idx}
                network.transmit(packet)
            
            # 3. Slave 接收与解压 (得到未来5个点)
            packets = network.receive(idx)
            if packets:
                z_recv = packets[-1]['data']
                with torch.no_grad():
                    decoded = ai_model.decode(z_recv).cpu().numpy().squeeze(0)
                
                # 只有当预测值不是全0（异常）时才采纳
                if np.abs(decoded).max() > 0.01:
                    slave_buffer.extend(decoded.tolist())

            # 4. 执行
            if slave_buffer:
                target = slave_buffer.pop(0)
                last_slave_target = target
                env.apply_action(target)
            else:
                env.apply_action(last_slave_target)
                
            p.stepSimulation()
            if env.headless and idx % 5 == 0: env.capture_frame()
            if not env.headless: time.sleep(1./240.) 
                
    except KeyboardInterrupt: pass
    finally:
        if env.headless and HAS_IMAGEIO: env.save_video()
        p.disconnect()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--headless', action='store_true')
    args = parser.parse_args()
    run_demo(headless=args.headless)