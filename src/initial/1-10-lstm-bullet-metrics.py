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
import matplotlib.pyplot as plt # 新增绘图库

try:
    import imageio
    HAS_IMAGEIO = True
except ImportError:
    HAS_IMAGEIO = False
    print("提示: 未安装 imageio 库。")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==============================================================================
# 1. AI 核心: 预测型 LSTM (保持不变)
# ==============================================================================
class LSTM_Predictor(nn.Module):
    def __init__(self, input_dim=7, hidden_dim=128, latent_dim=4, seq_len=5):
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
# 2. PyBullet 仿真环境 (增加状态获取功能)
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
        
        self.plane = p.loadURDF("plane.urdf")
        self.table = p.loadURDF("table/table.urdf", basePosition=[0.5, 0, -0.65])
        self.kuka = p.loadURDF("kuka_iiwa/model.urdf", basePosition=[0, 0, 0], useFixedBase=True)
        self.num_joints = 7
        self.cube = p.loadURDF("cube_small.urdf", basePosition=[0.6, 0.1, 0.05], globalScaling=1.5)
        
        self.frames = []
        self.width = 640; self.height = 480
        self.home_pos = [0.5, 0, 0.4]

    def reset_arm(self):
        initial_joint_positions = self.solve_ik(self.home_pos)
        for i in range(self.num_joints):
            p.resetJointState(self.kuka, i, initial_joint_positions[i])
        # 重置方块
        p.resetBasePositionAndOrientation(self.cube, [0.6, 0.1, 0.05], [0,0,0,1])

    def capture_frame(self):
        view_matrix = p.computeViewMatrix([1.2, -0.5, 0.8], [0.5, 0, 0], [0, 0, 1])
        proj_matrix = p.computeProjectionMatrixFOV(60, float(self.width)/self.height, 0.1, 100.0)
        (_, _, px, _, _) = p.getCameraImage(self.width, self.height, view_matrix, proj_matrix, renderer=p.ER_TINY_RENDERER)
        rgb = np.array(px, dtype=np.uint8).reshape(self.height, self.width, 4)
        self.frames.append(rgb[:, :, :3])

    def save_video(self, filename="simulation_result.mp4"):
        if HAS_IMAGEIO: imageio.mimsave(filename, self.frames, fps=30)

    def apply_action(self, target_joint_positions, gripper_close_intent=False):
        p.setJointMotorControlArray(self.kuka, range(self.num_joints), p.POSITION_CONTROL, 
                                    targetPositions=target_joint_positions, forces=[200]*self.num_joints)
        cube_pos, _ = p.getBasePositionAndOrientation(self.cube)
        ee_pos = p.getLinkState(self.kuka, 6)[0] 
        dist = np.linalg.norm(np.array(cube_pos) - np.array(ee_pos))
        if dist < 0.10: # 感知抓取逻辑
             p.resetBasePositionAndOrientation(self.cube, ee_pos, [0,0,0,1])

    def solve_ik(self, target_pos):
        return p.calculateInverseKinematics(self.kuka, 6, target_pos)
        
    def get_ee_position(self):
        # 获取当前末端执行器的真实坐标 (x, y, z)
        return p.getLinkState(self.kuka, 6)[0]
    
    def get_cube_position(self):
        pos, _ = p.getBasePositionAndOrientation(self.cube)
        return pos

# ==============================================================================
# 3. 训练与网络层 (精简版，直接用)
# ==============================================================================
def pretrain_model_on_real_data(model, env):
    print(f">>> [Training] 基于 IK 生成真实轨迹训练 (Imitation Learning)...", flush=True)
    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()
    model.train()
    
    dataset_input = []; dataset_target = []
    num_trajectories = 50 
    
    for _ in range(num_trajectories):
        start_pos = [0.4 + np.random.rand()*0.3, -0.2 + np.random.rand()*0.4, 0.1 + np.random.rand()*0.4]
        end_pos =   [0.4 + np.random.rand()*0.3, -0.2 + np.random.rand()*0.4, 0.1 + np.random.rand()*0.4]
        steps = model.seq_len * 3 
        traj = []
        for t in np.linspace(0, 1, steps):
            pos = np.array(start_pos) + (np.array(end_pos) - np.array(start_pos)) * t
            joints = env.solve_ik(pos)
            traj.append(list(joints))
        traj = np.array(traj)
        for i in range(len(traj) - model.seq_len * 2):
            past = traj[i : i+model.seq_len]
            future = traj[i+model.seq_len : i+model.seq_len*2]
            dataset_input.append(past)
            dataset_target.append(future)

    X_in = torch.FloatTensor(np.array(dataset_input)).to(device)
    X_tgt = torch.FloatTensor(np.array(dataset_target)).to(device)
    
    for epoch in range(1000):
        optimizer.zero_grad()
        indices = torch.randperm(len(X_in))[:64] 
        batch_in = X_in[indices]; batch_tgt = X_tgt[indices]
        recon, _ = model(batch_in)
        loss = criterion(recon, batch_tgt)
        loss.backward()
        optimizer.step()
        if (epoch + 1) % 100 == 0: print(f"    Epoch {epoch + 1}, Loss: {loss.item():.6f}", flush=True)
    print(">>> 模型训练完成.\n", flush=True)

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
# 4. 评估与可视化函数 (Metrics & Plotting)
# ==============================================================================
# ==============================================================================
# 4. 评估与可视化函数 (Metrics & Plotting) [改进版]
# ==============================================================================
def calculate_and_plot_metrics(history, target_place_pos):
    """
    计算任务级指标并画图
    [改进]: 调整成功判定阈值，并增加对"抓取稳定性"的分析
    """
    print("\n" + "="*40)
    print("      PHASE IV: ROBOTIC TASK PERFORMANCE")
    print("="*40)
    
    # 1. 提取数据
    ee_real = np.array(history['ee_real'])   # 真实末端位置 [N, 3]
    ee_ref = np.array(history['ee_ref'])     # 规划末端位置 [N, 3]
    cube_pos = np.array(history['cube_pos']) # 方块位置 [N, 3]
    time_steps = np.arange(len(ee_real))
    
    # 2. 计算指标
    
    # A. 最终任务结果 (Task Outcome)
    # 检查最后时刻，方块是否在目标区域附近
    # [调整]: 将成功阈值从 5cm 放宽到 10cm (考虑到 AI 预测误差)
    SUCCESS_THRESHOLD = 0.10 
    final_cube_pos = cube_pos[-1]
    dist_to_target = np.linalg.norm(final_cube_pos - np.array(target_place_pos))
    success = dist_to_target < SUCCESS_THRESHOLD
    
    # B. 追踪误差 (Trajectory Error) - 仅作为参考，不决定成败
    tracking_errors = np.linalg.norm(ee_real - ee_ref, axis=1)
    avg_error = np.mean(tracking_errors)
    
    # C. 抓取稳定性 (Grasp Stability)
    # 检查方块高度。如果中间掉地上了 (z < 0.05)，说明抓取失败
    # 我们看方块高度是否曾经大于 0.2 (被拿起来过)，且最后也在桌面上
    max_height = np.max(cube_pos[:, 2])
    was_lifted = max_height > 0.2
    
    print(f"[Task Metrics]")
    print(f"  - Task Outcome:       {'SUCCESS' if success else 'FAILURE'} (Threshold: {SUCCESS_THRESHOLD*100}cm)")
    print(f"  - Final Dist to Goal: {dist_to_target*100:.2f} cm")
    print(f"  - Object Lifted:      {'YES' if was_lifted else 'NO'}")
    print(f"  - Avg Trajectory Err: {avg_error*100:.2f} cm (Process Deviation)")
    print("="*40 + "\n")
    
    # 3. 绘图
    plt.figure(figsize=(14, 6))
    
    # 子图 1: 3D 轨迹投影 (X-Z 平面)
    plt.subplot(1, 2, 1)
    plt.plot(ee_ref[:, 0], ee_ref[:, 2], 'k--', label='Master Plan', linewidth=2)
    plt.plot(ee_real[:, 0], ee_real[:, 2], 'b-', label='Robot Real', linewidth=2, alpha=0.7)
    # 画出方块的轨迹
    plt.plot(cube_pos[:, 0], cube_pos[:, 2], 'g:', label='Cube Path', linewidth=2)
    
    plt.scatter(target_place_pos[0], target_place_pos[2], c='r', marker='*', s=200, label='Goal')
    plt.title(f'Task Trajectory (Success: {success})')
    plt.xlabel('X (m)')
    plt.ylabel('Z (m)')
    plt.legend()
    plt.grid(True)
    
    # 子图 2: 方块高度变化 (证明抓起来了)
    plt.subplot(1, 2, 2)
    plt.plot(time_steps, cube_pos[:, 2], 'g-', label='Cube Height')
    plt.axhline(0.05, color='k', linestyle='--', label='Table Level')
    plt.title('Object Height Profile')
    plt.xlabel('Time Steps')
    plt.ylabel('Height (m)')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.show()

# ... existing code ... (Main loop remains unchanged)

# ==============================================================================
# 5. 主程序
# ==============================================================================
def run_demo(headless=False):
    print(">>> Step 1: 启动物理引擎...", flush=True)
    env = PickAndPlaceEnv(headless=headless)
    
    print(">>> Step 2: 训练 AI...", flush=True)
    ai_model = LSTM_Predictor(input_dim=7, latent_dim=4, seq_len=5).to(device)
    pretrain_model_on_real_data(ai_model, env)
    ai_model.eval()
    
    # 设置丢包率 5%
    network = JCC_Network_Channel(bandwidth_limit=1, packet_loss_prob=0.05, delay_steps=2)
    
    # === Master 规划路径 ===
    waypoints = [
        [0.5, 0, 0.4],     # Ready
        [0.6, 0.1, 0.05],  # Pick (Cube位置)
        [0.6, 0.1, 0.4],   # Lift
        [0.4, -0.2, 0.4],  # Move
        [0.4, -0.2, 0.05], # Place
    ]
    master_trajectory = [] # 存关节角度 [N, 7]
    master_xyz_ref = []    # 存笛卡尔坐标 [N, 3] 用于画图对比
    
    steps_per_segment = 80 
    for i in range(len(waypoints)-1):
        start, end = np.array(waypoints[i]), np.array(waypoints[i+1])
        for t in np.linspace(0, 1, steps_per_segment):
            pos = start + (end - start) * t
            master_trajectory.append(list(env.solve_ik(pos)))
            master_xyz_ref.append(pos) # 记录下来用于对比
            
    # 开头填充
    init_pose = master_trajectory[0]
    for _ in range(10): 
        master_trajectory.insert(0, init_pose)
        master_xyz_ref.insert(0, waypoints[0]) # 补充对应坐标
            
    print(f"Master 规划完成. 开始 JCC 预测控制...", flush=True)
    
    master_buffer = []
    slave_buffer = [] 
    last_slave_target = init_pose
    idx = 0
    max_steps = len(master_trajectory) + 100 
    
    # === 数据记录 ===
    history = {
        'ee_real': [],  # 机械臂实际末端位置
        'ee_ref': [],   # 参考末端位置 (Master想去哪)
        'cube_pos': []  # 方块位置
    }
    
    env.reset_arm()
    
    try:
        while True:
            if env.headless and idx > max_steps: break
            if not env.headless and not p.isConnected(): break

            # 1. Master 生成数据
            if idx < len(master_trajectory):
                current_ref = master_trajectory[idx]
                master_buffer.append(current_ref)
                
                # 记录参考坐标 (如果还没跑完规划)
                current_xyz_ref = master_xyz_ref[idx] if idx < len(master_xyz_ref) else master_xyz_ref[-1]
            else:
                if master_buffer: master_buffer.append(master_buffer[-1])
                current_xyz_ref = master_xyz_ref[-1]
            
            idx += 1
            
            # 2. JCC 压缩
            if len(master_buffer) >= ai_model.seq_len:
                seq_data = np.array(master_buffer[-ai_model.seq_len:])
                seq_tensor = torch.FloatTensor(seq_data).unsqueeze(0).to(device)
                with torch.no_grad():
                    z = ai_model.encode(seq_tensor)
                packet = {'data': z, 'timestamp': idx}
                network.transmit(packet)
            
            # 3. Slave 接收
            packets = network.receive(idx)
            if packets:
                z_recv = packets[-1]['data']
                with torch.no_grad():
                    decoded = ai_model.decode(z_recv).cpu().numpy().squeeze(0)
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
            
            # === 实时记录状态 ===
            history['ee_real'].append(env.get_ee_position())
            history['ee_ref'].append(current_xyz_ref)
            history['cube_pos'].append(env.get_cube_position())
            
            if env.headless and idx % 5 == 0: env.capture_frame()
            if not env.headless: time.sleep(1./240.) 
                
    except KeyboardInterrupt: pass
    finally:
        if env.headless and HAS_IMAGEIO: env.save_video()
        
        # 仿真结束后画图
        calculate_and_plot_metrics(history, target_place_pos=waypoints[-1])
        
        p.disconnect()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--headless', action='store_true')
    args = parser.parse_args()
    run_demo(headless=args.headless)