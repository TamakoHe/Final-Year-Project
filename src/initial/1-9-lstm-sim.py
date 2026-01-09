import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import collections
import random
import torch.optim as optim

# 设置计算设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ==============================================================================
# 第一部分：深度学习压缩核心算法 (The Innovation - Topic 8)
# 对应 Project Outline Section 4: Methodology - Deep Learning Compression
# ==============================================================================

class LSTM_Autoencoder(nn.Module):
    """
    你的核心算法创新点：将高维轨迹序列压缩为低维意图向量 (Latent Vector)。
    """
    def __init__(self, input_dim=2, hidden_dim=64, latent_dim=4, seq_len=10):
        super(LSTM_Autoencoder, self).__init__()
        self.seq_len = seq_len
        self.input_dim = input_dim
        
        # --- Encoder (Master Side) ---
        # 输入: [Batch, Seq_Len, Joint_States]
        self.encoder_lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        # 压缩层: 将 LSTM 最后的隐状态压缩成极小的 Latent Vector
        self.compress_fc = nn.Linear(hidden_dim, latent_dim)
        
        # --- Decoder (Slave Side) ---
        # 解压层: 将 Latent Vector 还原回 LSTM 的初始状态
        self.decompress_fc = nn.Linear(latent_dim, hidden_dim)
        self.decoder_lstm = nn.LSTM(hidden_dim, hidden_dim, batch_first=True)
        self.output_fc = nn.Linear(hidden_dim, input_dim)

    def encode(self, x):
        """发送端调用：压缩数据"""
        # x shape: [Batch, Seq, Dim]
        # x 应该已经在 device 上了
        _, (h_n, _) = self.encoder_lstm(x)
        # h_n shape: [1, Batch, Hidden] -> Squeeze -> [Batch, Hidden]
        latent_z = self.compress_fc(h_n.squeeze(0))
        return latent_z

    def decode(self, z):
        """接收端调用：还原意图"""
        # z shape: [Batch, Latent]
        # z 应该已经在 device 上了
        h_init = self.decompress_fc(z).unsqueeze(0) # [1, Batch, Hidden]
        # c_init 会自动创建在和 h_init 同一个 device 上
        c_init = torch.zeros_like(h_init)
        
        # Decoder 输入: 重复 h_init 作为输入驱动
        decoder_input = h_init.repeat(self.seq_len, 1, 1).permute(1, 0, 2)
        
        out, _ = self.decoder_lstm(decoder_input, (h_init, c_init))
        reconstructed = self.output_fc(out)
        return reconstructed

    def forward(self, x):
        z = self.encode(x)
        return self.decode(z), z

# ==============================================================================
# 新增模块：模型训练器 (Model Trainer)
# ==============================================================================
def train_model(model, epochs=200):
    """
    在仿真开始前，先训练模型让它学会正弦波特征。
    """
    print(f">>> 正在进行 AI 模型特训 (Pre-training on {device})...")
    
    # 确保模型在正确的设备上
    model.to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=0.005)
    criterion = nn.MSELoss()
    
    # 生成训练数据: 各种频率和相位的正弦波组合
    train_size = 500
    seq_len = model.seq_len
    
    # 生成数据 [Batch, Seq, Dim]
    X_train = []
    t = np.linspace(0, 5, seq_len)
    for _ in range(train_size):
        phase1 = np.random.rand() * 2 * np.pi
        phase2 = np.random.rand() * 2 * np.pi
        freq = 0.5 + np.random.rand() * 0.5 # 0.5 ~ 1.0 Hz
        
        # 关节 0 和 关节 1 的轨迹
        j0 = np.sin(2 * np.pi * freq * t + phase1)
        j1 = np.cos(2 * np.pi * freq * t + phase2)
        
        seq = np.stack([j0, j1], axis=1)
        X_train.append(seq)
        
    # === CUDA 修改点: 将训练数据移动到 GPU ===
    X_tensor = torch.FloatTensor(np.array(X_train)).to(device)
    
    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        recon, _ = model(X_tensor)
        loss = criterion(recon, X_tensor)
        loss.backward()
        optimizer.step()
        
        if (epoch+1) % 50 == 0:
            print(f"    Epoch {epoch+1}/{epochs}, Loss: {loss.item():.6f}")
            
    print(">>> 模型训练完成！准备开始仿真...\n")

# ==============================================================================
# 第二部分：JCC 通信信道模拟 (The Constraint - Topic 6)
# ==============================================================================

class JCC_Network_Channel:
    def __init__(self, bandwidth_limit=1, packet_loss_prob=0.1, delay_steps=2):
        self.bandwidth = bandwidth_limit
        self.loss_prob = packet_loss_prob
        self.delay = delay_steps
        self.queue = collections.deque()

    def transmit(self, packet):
        # 模拟丢包
        if random.random() < self.loss_prob:
            return False, "LOST"
        
        # 模拟带宽拥塞
        if len(self.queue) >= self.bandwidth * 10:
            return False, "CONGESTION"
            
        # 模拟延迟
        delivery_time = packet['timestamp'] + self.delay
        self.queue.append((delivery_time, packet))
        return True, "SENT"

    def receive(self, current_time):
        received_packets = []
        while self.queue:
            delivery_time, pkt = self.queue[0]
            if delivery_time <= current_time:
                received_packets.append(pkt)
                self.queue.popleft()
            else:
                break
        return received_packets

# ==============================================================================
# 第三部分：物理对象与代理 (The Plant & Agents)
# ==============================================================================

class RoboticArm2DOF:
    def __init__(self, dt=0.01):
        self.dt = dt
        self.theta = np.array([0.0, 0.0]) # [shoulder, elbow]
        self.omega = np.array([0.0, 0.0])
        self.max_omega = 8.0 # 稍微提高速度限制

    def step(self, target_omega):
        target_omega = np.clip(target_omega, -self.max_omega, self.max_omega)
        self.omega = target_omega
        self.theta += self.omega * self.dt
        return self.theta.copy()

class SlaveAgent:
    def __init__(self, agent_id, dl_model):
        self.id = agent_id
        self.dl_model = dl_model
        self.buffer_trajectory = [] 
        self.current_target = 0.0
        # 增加一个平滑滤波器，避免动作突变
        self.last_cmd = 0.0

    def process_packet(self, packet):
        if packet is None:
            return 
            
        z = packet['data'] # 这是一个 tensor，应该已经在 device 上了
        with torch.no_grad():
            decoded_out = self.dl_model.decode(z) # [Batch, Seq, Dim]
            
            # === CUDA 修改点: 从 GPU 取回 CPU 才能转 numpy ===
            recon_traj = decoded_out.squeeze(0).cpu().numpy()
            
        # 接收到新轨迹，更新缓冲区
        # 策略：直接替换 (简单粗暴)，或者加权融合 (更平滑)
        self.buffer_trajectory = list(recon_traj[:, self.id]) 

    def get_control_command(self, current_state):
        if len(self.buffer_trajectory) > 0:
            target = self.buffer_trajectory.pop(0)
            self.current_target = target
        else:
            # 数据耗尽 (Data Starvation)
            # 策略：保持最后一个目标
            target = self.current_target
            
        # P 控制器
        error = target - current_state
        kp = 15.0 # 提高增益以加快响应
        cmd_velocity = kp * error
        
        return cmd_velocity, target

# ==============================================================================
# 第四部分：主仿真循环 (Simulation Loop)
# ==============================================================================

def run_jcc_simulation():
    # 1. 参数设置
    DT = 0.05
    SEQ_LEN = 10 # 每次打包 10 个点 (0.5秒的数据)
    TOTAL_TIME = 15.0
    steps = int(TOTAL_TIME / DT)
    
    # 2. 实例化
    robot = RoboticArm2DOF(dt=DT)
    
    # 初始化 AI 模型
    # input_dim=2 (两个关节), latent_dim=4 (压缩率 20/4 = 5倍)
    # === CUDA 修改点: 模型移动到 device ===
    ai_model = LSTM_Autoencoder(input_dim=2, hidden_dim=64, latent_dim=4, seq_len=SEQ_LEN).to(device)
    
    # === 关键步骤：先训练模型！ ===
    train_model(ai_model, epochs=250)
    ai_model.eval() # 切换到推理模式
    
    # 网络环境 (丢包率 10%)
    network = JCC_Network_Channel(bandwidth_limit=2, packet_loss_prob=0.1, delay_steps=2)
    
    agent_0 = SlaveAgent(0, ai_model)
    agent_1 = SlaveAgent(1, ai_model)
    
    # 3. 记录
    history = {'t': [], 'master_ref': [], 'slave_real': [], 'comm_events': []}
    
    # 生成测试信号 (Master Reference)
    t_all = np.linspace(0, TOTAL_TIME, steps)
    # 更加复杂的轨迹：正弦 + 慢速漂移
    master_ref_signal = np.stack([
        np.sin(1.5 * t_all),           # Joint 0
        np.cos(1.5 * t_all) * 0.8      # Joint 1
    ], axis=1)
    
    # 4. 开始循环
    print(">>> 开始 JCC 仿真 (Simulation Started)...")
    master_buffer = [] 
    
    for k in range(steps):
        current_time = k * DT
        current_ref = master_ref_signal[k]
        master_buffer.append(current_ref)
        packet_sent = False
        
        # --- A. Master Side (Encoder) ---
        if len(master_buffer) >= SEQ_LEN:
            seq_data = np.array(master_buffer[-SEQ_LEN:])
            # === CUDA 修改点: 输入 tensor 移动到 device ===
            seq_tensor = torch.FloatTensor(seq_data).unsqueeze(0).to(device)
            
            with torch.no_grad():
                z_vector = ai_model.encode(seq_tensor)
            
            packet = {'data': z_vector, 'timestamp': k, 'id': 'broadcast'}
            success, msg = network.transmit(packet)
            
            if success:
                packet_sent = True
                # 这里我们清空 buffer，但在真实场景可以用滑动窗口
                master_buffer = [] 
            else:
                # 发送失败，保留 buffer 下次重试 (简单的重传机制)
                # 为了防止 buffer 无限增长，我们只保留最近的 SEQ_LEN
                if len(master_buffer) > SEQ_LEN:
                     master_buffer = master_buffer[-SEQ_LEN:]
        
        # --- B. Network & Slave ---
        arrived_packets = network.receive(k)
        pkt = arrived_packets[0] if arrived_packets else None
        
        agent_0.process_packet(pkt)
        agent_1.process_packet(pkt)
        
        # Control
        theta = robot.theta
        v0, t0 = agent_0.get_control_command(theta[0])
        v1, t1 = agent_1.get_control_command(theta[1])
        
        robot.step(np.array([v0, v1]))
        
        # Log
        history['t'].append(current_time)
        history['master_ref'].append(current_ref)
        history['slave_real'].append(robot.theta.copy())
        if packet_sent:
            history['comm_events'].append(current_time)

    plot_results(history)

def plot_results(hist):
    t = hist['t']
    ref = np.array(hist['master_ref'])
    real = np.array(hist['slave_real'])
    
    plt.figure(figsize=(12, 10))
    
    # 1. 关节 0 轨迹
    plt.subplot(3, 1, 1)
    plt.plot(t, ref[:, 0], 'k--', linewidth=2, label='Master Ref (Target)')
    plt.plot(t, real[:, 0], 'r-', linewidth=2, label='Slave Real (Tracking)')
    plt.title('Joint 0: Tracking Performance under Compression')
    plt.ylabel('Angle (rad)')
    plt.legend()
    plt.grid(True)
    
    # 2. 关节 1 轨迹
    plt.subplot(3, 1, 2)
    plt.plot(t, ref[:, 1], 'k--', linewidth=2, label='Master Ref (Target)')
    plt.plot(t, real[:, 1], 'b-', linewidth=2, label='Slave Real (Tracking)')
    plt.title('Joint 1: Tracking Performance under Compression')
    plt.ylabel('Angle (rad)')
    plt.legend()
    plt.grid(True)
    
    # 3. 通信事件
    plt.subplot(3, 1, 3)
    events = hist['comm_events']
    plt.plot(events, np.ones_like(events), 'gx', markersize=8, label='Compressed Packet Sent')
    plt.ylim(0.8, 1.2)
    plt.yticks([])
    plt.title(f'Communication Timeline (Total Packets: {len(events)})')
    plt.xlabel('Time (s)')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    run_jcc_simulation()