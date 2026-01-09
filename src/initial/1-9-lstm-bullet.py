import pybullet as p
import pybullet_data
import time
import numpy as np
import torch
import torch.nn as nn
import collections
import random
import torch.optim as optim

# ==============================================================================
# 1. 复用你的 AI 核心 (LSTM Autoencoder)
# ==============================================================================
device = torch.device(device="cuda" if torch.cuda.is_available() else "cpu")

class LSTM_Autoencoder(nn.Module):
    def __init__(self, input_dim=7, hidden_dim=64, latent_dim=4, seq_len=10):
        # 注意：KUKA 机械臂有 7 个自由度，所以 input_dim=7
        super(LSTM_Autoencoder, self).__init__()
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

# 快速预训练函数 (让模型适应 7自由度的数据)
def pretrain_model(model):
    print(f">>> AI 模型预训练中 (设备: {device})...", flush=True)
    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.002)
    criterion = nn.MSELoss()
    model.train()
    
    # 生成模拟的机械臂关节运动数据 (平滑的正弦波组合)
    t = np.linspace(0, 5, model.seq_len)
    total_epochs = 200
    
    for epoch in range(total_epochs): # 快速训练200轮
        X_train = []
        for _ in range(32):
            seq = []
            # 生成7条随机波形代表7个关节
            for _ in range(7): 
                freq = 0.2 + np.random.rand() * 0.5
                phase = np.random.rand() * 2 * np.pi
                seq.append(np.sin(freq * t + phase))
            X_train.append(np.stack(seq, axis=1)) # [Seq, 7]
            
        X_tensor = torch.FloatTensor(np.array(X_train)).to(device)
        optimizer.zero_grad()
        recon, _ = model(X_tensor)
        loss = criterion(recon, X_tensor)
        loss.backward()
        optimizer.step()
        
        # 增加 flush=True 强制刷新输出
        if (epoch + 1) % 20 == 0:
            print(f"    Epoch {epoch + 1}/{total_epochs}, Loss: {loss.item():.6f}", flush=True)
            
    print(">>> 预训练完成. 准备启动 3D 仿真环境...\n", flush=True)

# ==============================================================================
# 2. 复用 JCC 网络层
# ==============================================================================
class JCC_Network_Channel:
    def __init__(self, bandwidth_limit=1, packet_loss_prob=0.1, delay_steps=2):
        self.bandwidth = bandwidth_limit
        self.loss_prob = packet_loss_prob
        self.delay = delay_steps
        self.queue = collections.deque()

    def transmit(self, packet):
        if random.random() < self.loss_prob: return False # 丢包
        delivery_time = packet['timestamp'] + self.delay
        self.queue.append((delivery_time, packet))
        return True

    def receive(self, current_time):
        received = []
        while self.queue and self.queue[0][0] <= current_time:
            received.append(self.queue.popleft()[1])
        return received

# ==============================================================================
# 3. PyBullet 仿真环境封装
# ==============================================================================
class PickAndPlaceEnv:
    def __init__(self):
        # 连接物理引擎 GUI
        # 注意：一旦运行这一行，PyBullet 窗口就会弹出。
        print("    [PyBullet] 正在尝试连接图形界面 (GUI)...", flush=True)
        try:
            p.connect(p.GUI)
            print("    [PyBullet] 图形界面连接成功！", flush=True)
        except Exception as e:
            print(f"    [PyBullet] 连接失败: {e}", flush=True)
            
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.8)
        
        # 加载环境
        self.plane = p.loadURDF("plane.urdf")
        self.table = p.loadURDF("table/table.urdf", basePosition=[0.5, 0, -0.65])
        
        # 加载 KUKA iiwa 机械臂 (7自由度)
        self.kuka = p.loadURDF("kuka_iiwa/model.urdf", basePosition=[0, 0, 0], useFixedBase=True)
        self.num_joints = 7
        
        # 加载目标方块 (Cube)
        # cube_small.urdf 是 pybullet_data 自带的文件，无需额外下载
        self.cube = p.loadURDF("cube_small.urdf", basePosition=[0.6, 0.1, 0.05], globalScaling=1.5)
        
        # 预设抓取目标位置 (Pick) 和 放置位置 (Place)
        self.pick_pos = [0.6, 0.1, 0.05]
        self.place_pos = [0.4, -0.2, 0.05]
        
        # 简单的夹爪状态模拟
        self.gripper_closed = False

    def get_joint_states(self):
        # 获取当前真实的关节角度
        states = p.getJointStates(self.kuka, range(self.num_joints))
        return [s[0] for s in states]

    def apply_action(self, target_joint_positions):
        # Slave 执行：PID 控制驱动电机
        p.setJointMotorControlArray(
            self.kuka, range(self.num_joints), p.POSITION_CONTROL, 
            targetPositions=target_joint_positions, forces=[100]*self.num_joints
        )
        
        # 简单的磁吸逻辑模拟抓取 (简化夹爪物理)
        cube_pos, _ = p.getBasePositionAndOrientation(self.cube)
        ee_pos = p.getLinkState(self.kuka, 6)[0] # End Effector
        dist = np.linalg.norm(np.array(cube_pos) - np.array(ee_pos))
        
        # 如果距离够近且处于“抓取阶段”，就把方块吸在末端
        if dist < 0.15 and self.gripper_closed:
            # 强制设置方块位置随动
            p.resetBasePositionAndOrientation(self.cube, ee_pos, [0,0,0,1])

    def solve_ik(self, target_pos):
        # Master 规划：逆运动学求解关节角度
        return p.calculateInverseKinematics(self.kuka, 6, target_pos)

# ==============================================================================
# 4. 主程序：Pick & Place under JCC
# ==============================================================================
def run_demo():
    # 1. 先初始化 AI 并训练
    print(">>> Step 1: 初始化 AI 压缩算法...", flush=True)
    ai_model = LSTM_Autoencoder(input_dim=7, latent_dim=4, seq_len=5).to(device)
    pretrain_model(ai_model) # 这里会耗时几秒钟
    ai_model.eval()
    
    # 2. 训练完后再打开 3D 仿真环境
    print(">>> Step 2: 启动 PyBullet 物理引擎...", flush=True)
    env = PickAndPlaceEnv()
    
    network = JCC_Network_Channel(bandwidth_limit=1, packet_loss_prob=0.05, delay_steps=2) # 5%丢包
    
    # === Master 规划路径 (生成 Ground Truth) ===
    # 简单的插值路径: Home -> Pick -> Lift -> Place
    waypoints = [
        [0.5, 0, 0.4],     # Ready
        [0.6, 0.1, 0.05],  # Pick (Cube位置)
        [0.6, 0.1, 0.4],   # Lift
        [0.4, -0.2, 0.4],  # Move
        [0.4, -0.2, 0.05], # Place
    ]
    
    master_trajectory = []
    # 生成平滑轨迹点
    for i in range(len(waypoints)-1):
        start = np.array(waypoints[i])
        end = np.array(waypoints[i+1])
        steps = 50 # 两点之间插50个点
        for t in np.linspace(0, 1, steps):
            pos = start + (end - start) * t
            # IK 解算得到 7个关节角度
            joint_angles = env.solve_ik(pos)
            master_trajectory.append(list(joint_angles))
            
    print(f"Master 规划完成，共 {len(master_trajectory)} 个路径点。开始 JCC 传输与执行...", flush=True)
    
    # === 实时仿真循环 ===
    master_buffer = []
    slave_buffer = [] # Slave 解压出来的指令队列
    last_slave_target = [0]*7
    
    idx = 0
    while p.isConnected():
        # 1. Master 产生数据 (按时间步取出规划好的点)
        if idx < len(master_trajectory):
            current_ref = master_trajectory[idx]
            master_buffer.append(current_ref)
            idx += 1
            
            # 逻辑：控制抓取时机
            # 当 Master 规划到第 2 个路点 (Pick) 附近时，告诉 Slave 闭合夹爪
            # 这里简化：如果 idx 在 50-100 之间，认为是抓取阶段
            if 50 <= idx <= 150: 
                env.gripper_closed = True
            elif idx > 150: # Place 阶段
                env.gripper_closed = False # 放下
                
        else:
            # 规划走完了，Master 保持最后一个姿态
            if master_buffer: master_buffer.append(master_buffer[-1])
            
        # 2. JCC 压缩与发送
        if len(master_buffer) >= ai_model.seq_len:
            seq_data = np.array(master_buffer[-ai_model.seq_len:])
            seq_tensor = torch.FloatTensor(seq_data).unsqueeze(0).to(device)
            
            with torch.no_grad():
                z = ai_model.encode(seq_tensor)
                
            packet = {'data': z, 'timestamp': idx}
            network.transmit(packet)
            pass 

        # 3. Slave 接收与解压
        packets = network.receive(idx)
        if packets:
            z_recv = packets[-1]['data'] # 取最新的包
            with torch.no_grad():
                decoded = ai_model.decode(z_recv).cpu().numpy().squeeze(0) # [Seq, 7]
            
            # Slave 拿到了一段未来意图，存入 buffer
            # 注意：因为是滑动窗口，这里会有重叠，简单处理取最后一个点
            slave_buffer.extend(decoded.tolist())

        # 4. Slave 执行
        if slave_buffer:
            target = slave_buffer.pop(0)
            last_slave_target = target
            env.apply_action(target)
        else:
            # Data Starvation (网络卡了): 保持上一个姿态
            env.apply_action(last_slave_target)
            
        p.stepSimulation()
        time.sleep(1./240.) # 控制仿真速度
        
        # 简单的视角跟随
        ee_pos = p.getLinkState(env.kuka, 6)[0]
        p.resetDebugVisualizerCamera(cameraDistance=1.5, cameraYaw=50, cameraPitch=-35, cameraTargetPosition=ee_pos)

if __name__ == "__main__":
    run_demo()