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
import matplotlib.pyplot as plt

try:
    import imageio
    HAS_IMAGEIO = True
except ImportError:
    HAS_IMAGEIO = False
    print("提示: 未安装 imageio 库。")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==============================================================================
# 1. AI 核心: 预测型 LSTM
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
# 2. PyBullet 仿真环境 (含全流程录制优化)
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
        p.resetBasePositionAndOrientation(self.cube, [0.6, 0.1, 0.05], [0,0,0,1])

    def capture_frame(self):
        # [改进] 动态相机跟随
        # 获取机械臂末端位置
        ee_pos = p.getLinkState(self.kuka, 6)[0]
        
        # 相机位置：稍微高于末端，侧后方视角
        camera_pos = [ee_pos[0]+0.8, ee_pos[1]-0.5, ee_pos[2]+0.6]
        target_pos = ee_pos # 相机始终盯着末端看

        view_matrix = p.computeViewMatrix(
            cameraEyePosition=camera_pos,
            cameraTargetPosition=target_pos,
            cameraUpVector=[0, 0, 1]
        )
        proj_matrix = p.computeProjectionMatrixFOV(60, float(self.width)/self.height, 0.1, 100.0)
        
        (_, _, px, _, _) = p.getCameraImage(self.width, self.height, view_matrix, proj_matrix, renderer=p.ER_TINY_RENDERER)
        rgb = np.array(px, dtype=np.uint8).reshape(self.height, self.width, 4)
        self.frames.append(rgb[:, :, :3])

    def save_video(self, filename="simulation_full_process.mp4"):
        if not HAS_IMAGEIO:
            print("    [Error] 无法保存视频，请先安装 imageio。", flush=True)
            return
        
        print(f"    [Video] 正在保存全流程视频到 {filename} ({len(self.frames)} 帧)...", flush=True)
        try:
            # [关键] 降低 FPS 到 10，匹配录制频率 (每2步一帧，物理频率20Hz -> 视频频率10Hz = 1倍速)
            imageio.mimsave(filename, self.frames, fps=10)
            print(f"    [Video] 保存成功！请下载 {filename} 查看。", flush=True)
        except Exception as e:
            print(f"    [Video] 保存失败: {e}", flush=True)

    def apply_action(self, target_joint_positions, gripper_close_intent=False):
        p.setJointMotorControlArray(self.kuka, range(self.num_joints), p.POSITION_CONTROL, 
                                    targetPositions=target_joint_positions, forces=[200]*self.num_joints)
        cube_pos, _ = p.getBasePositionAndOrientation(self.cube)
        ee_pos = p.getLinkState(self.kuka, 6)[0] 
        dist = np.linalg.norm(np.array(cube_pos) - np.array(ee_pos))
        if dist < 0.10: 
             p.resetBasePositionAndOrientation(self.cube, ee_pos, [0,0,0,1])

    def solve_ik(self, target_pos):
        return p.calculateInverseKinematics(self.kuka, 6, target_pos)
        
    def get_ee_position(self):
        return p.getLinkState(self.kuka, 6)[0]
    
    def get_cube_position(self):
        pos, _ = p.getBasePositionAndOrientation(self.cube)
        return pos

# ==============================================================================
# 3. 训练与网络层
# ==============================================================================
def pretrain_model_on_real_data(model, env):
    print(f">>> [Training] 基于 IK 生成真实轨迹训练...", flush=True)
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
    
    for epoch in range(2000):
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
# 4. 评估与可视化函数
# ==============================================================================
def calculate_and_plot_metrics(history, target_place_pos):
    print("\n" + "="*40)
    print("      PHASE IV: ROBOTIC TASK PERFORMANCE")
    print("="*40)
    
    ee_real = np.array(history['ee_real'])   
    ee_ref = np.array(history['ee_ref'])     
    cube_pos = np.array(history['cube_pos']) 
    time_steps = np.arange(len(ee_real))
    
    SUCCESS_THRESHOLD = 0.10 
    final_cube_pos = cube_pos[-1]
    dist_to_target = np.linalg.norm(final_cube_pos - np.array(target_place_pos))
    success = dist_to_target < SUCCESS_THRESHOLD
    
    tracking_errors = np.linalg.norm(ee_real - ee_ref, axis=1)
    avg_error = np.mean(tracking_errors)
    max_height = np.max(cube_pos[:, 2])
    was_lifted = max_height > 0.2
    
    print(f"[Task Metrics]")
    print(f"  - Task Outcome:       {'SUCCESS' if success else 'FAILURE'} (Threshold: {SUCCESS_THRESHOLD*100}cm)")
    print(f"  - Final Dist to Goal: {dist_to_target*100:.2f} cm")
    print(f"  - Object Lifted:      {'YES' if was_lifted else 'NO'}")
    print(f"  - Avg Trajectory Err: {avg_error*100:.2f} cm")
    print("="*40 + "\n")
    
    plt.figure(figsize=(14, 6))
    plt.subplot(1, 2, 1)
    plt.plot(ee_ref[:, 0], ee_ref[:, 2], 'k--', label='Master Plan', linewidth=2)
    plt.plot(ee_real[:, 0], ee_real[:, 2], 'b-', label='Robot Real', linewidth=2, alpha=0.7)
    plt.plot(cube_pos[:, 0], cube_pos[:, 2], 'g:', label='Cube Path', linewidth=2)
    plt.scatter(target_place_pos[0], target_place_pos[2], c='r', marker='*', s=200, label='Goal')
    plt.title(f'Task Trajectory (Success: {success})')
    plt.xlabel('X (m)')
    plt.ylabel('Z (m)')
    plt.legend()
    plt.grid(True)
    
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
    master_xyz_ref = []    
    
    steps_per_segment = 80 
    for i in range(len(waypoints)-1):
        start, end = np.array(waypoints[i]), np.array(waypoints[i+1])
        for t in np.linspace(0, 1, steps_per_segment):
            pos = start + (end - start) * t
            master_trajectory.append(list(env.solve_ik(pos)))
            master_xyz_ref.append(pos)
            
    init_pose = master_trajectory[0]
    for _ in range(10): 
        master_trajectory.insert(0, init_pose)
        master_xyz_ref.insert(0, waypoints[0]) 
            
    print(f"Master 规划完成. 开始 JCC 预测控制...", flush=True)
    
    master_buffer = []
    slave_buffer = [] 
    last_slave_target = init_pose
    idx = 0
    
    # [关键] 增加仿真步数，防止视频过早结束
    max_steps = len(master_trajectory) + 300 
    
    history = {
        'ee_real': [], 'ee_ref': [], 'cube_pos': []
    }
    
    env.reset_arm()
    
    try:
        while True:
            # 退出条件
            if env.headless and idx > max_steps: 
                break
            if not env.headless and not p.isConnected():
                break

            if idx < len(master_trajectory):
                current_ref = master_trajectory[idx]
                master_buffer.append(current_ref)
                current_xyz_ref = master_xyz_ref[idx] if idx < len(master_xyz_ref) else master_xyz_ref[-1]
            else:
                if master_buffer: master_buffer.append(master_buffer[-1])
                current_xyz_ref = master_xyz_ref[-1]
            
            idx += 1
            
            if len(master_buffer) >= ai_model.seq_len:
                seq_data = np.array(master_buffer[-ai_model.seq_len:])
                seq_tensor = torch.FloatTensor(seq_data).unsqueeze(0).to(device)
                with torch.no_grad():
                    z = ai_model.encode(seq_tensor)
                packet = {'data': z, 'timestamp': idx}
                network.transmit(packet)
            
            packets = network.receive(idx)
            if packets:
                z_recv = packets[-1]['data']
                with torch.no_grad():
                    decoded = ai_model.decode(z_recv).cpu().numpy().squeeze(0)
                if np.abs(decoded).max() > 0.01:
                    slave_buffer.extend(decoded.tolist())

            if slave_buffer:
                target = slave_buffer.pop(0)
                last_slave_target = target
                env.apply_action(target)
            else:
                env.apply_action(last_slave_target)
                
            p.stepSimulation()
            
            history['ee_real'].append(env.get_ee_position())
            history['ee_ref'].append(current_xyz_ref)
            history['cube_pos'].append(env.get_cube_position())
            
            # [关键] 提高录制频率，每 2 步录一帧 (Headless Only)
            if env.headless and idx % 2 == 0: 
                env.capture_frame()
                
            if not env.headless: 
                time.sleep(1./240.) 
                
    except KeyboardInterrupt: pass
    finally:
        if env.headless and HAS_IMAGEIO: env.save_video()
        calculate_and_plot_metrics(history, target_place_pos=waypoints[-1])
        p.disconnect()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--headless', action='store_true')
    args = parser.parse_args()
    run_demo(headless=args.headless)