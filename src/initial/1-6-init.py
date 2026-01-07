import numpy as np
import matplotlib.pyplot as plt
import scipy.linalg

# ==========================================
# 1. 辅助函数 (LQR 计算)
# ==========================================
def design_lqr(A, B, Q, R):
    """
    解代数 Riccati 方程计算 LQR 增益 K
    """
    P = scipy.linalg.solve_continuous_are(A, B, Q, R)
    K = np.linalg.inv(R) @ B.T @ P
    return K

def uniform_quantizer(x, mu, bits):
    """
    均匀量化器
    x: 输入标量或向量
    mu: 当前量化范围 (Range limit)
    bits: 量化比特数
    """
    L = 2 ** bits
    delta = (2 * mu) / L  # 量化步长
    
    # 1. 截断 (Saturation) - 模拟量化范围限制
    x_clipped = np.clip(x, -mu, mu)
    
    # 2. 量化 (Quantization) - 映射到整数索引
    # 将 [-mu, mu] 映射到 [0, L-1]
    q_index = np.floor((x_clipped + mu) / delta)
    q_index = np.clip(q_index, 0, L - 1)
    
    # 3. 反量化 (Reconstruction) - 仅用于计算传输值，实际通信传的是 q_index
    x_hat = -mu + delta * (q_index + 0.5)
    
    return x_hat, q_index

# ==========================================
# 2. 核心模块定义 (对应架构文档)
# ==========================================

class Plant:
    """对应文档 2.1: 被控对象"""
    def __init__(self, A, B, x0, dt):
        self.A = A
        self.B = B
        self.x = x0
        self.dt = dt
    
    def update(self, u):
        """物理演化: Euler 积分"""
        dx = self.A @ self.x + self.B @ u
        self.x = self.x + dx * self.dt
        return self.x

class NetworkedSensor:
    """对应文档 2.2 & 2.3: 传感器 + 事件触发 + 动态量化"""
    def __init__(self, x0, sigma, bits):
        self.last_sent_x = np.zeros_like(x0) # 上一次发送的值
        self.sigma = sigma    # 触发阈值
        self.bits = bits      # 量化比特数
        self.mu = 2.0         # 初始量化范围 (Zooming 参数)
        
        # Zooming 参数
        self.rho_out = 1.2    # 扩大因子
        self.rho_in = 0.9     # 缩小因子
        
    def check_and_send(self, x_current, t):
        """
        核心逻辑:
        1. Zooming 策略调整 mu
        2. 判断是否触发事件
        3. 如果触发，返回量化后的值; 否则返回 None
        """
        
        # --- 简单 Zooming 策略 ---
        # 如果当前状态快跑出量化范围了，就扩大范围 (Zoom-out)
        # 如果当前状态很小且没跑出去，就缩小范围 (Zoom-in) 以提高精度
        norm_x = np.linalg.norm(x_current)
        
        if norm_x > 0.8 * self.mu:
            self.mu *= self.rho_out
        elif norm_x < 0.3 * self.mu:
            self.mu *= self.rho_in
            
        # 保持 mu 在合理范围内 (防止无限缩小或扩大)
        self.mu = np.clip(self.mu, 0.01, 50.0)

        # --- 事件触发逻辑 (Event Trigger) ---
        # 误差定义: e = x_current - x_last_sent
        # 这里为了简化，我们假设接收端保持的是 x_last_sent (零阶保持)
        error = x_current - self.last_sent_x
        
        # 触发条件: ||e|| >= sigma * ||x||  (相对阈值)
        threshold = self.sigma * norm_x + 0.001 # 加一个小常数防止 x=0 时除零
        
        is_triggered = False
        if np.linalg.norm(error) >= threshold:
            is_triggered = True
            
        # --- 输出 ---
        if is_triggered:
            # 量化 (这里简化为对每个维度分别量化)
            x_quantized = np.array([uniform_quantizer(xi, self.mu, self.bits)[0] for xi in x_current])
            self.last_sent_x = x_quantized
            return x_quantized, True
        else:
            return None, False

class Controller:
    """对应文档 2.5: 控制器"""
    def __init__(self, K):
        self.K = K
        self.x_hat = None # 估计状态 (ZOH)

    def compute_control(self, received_packet):
        """
        如果收到新包，更新 x_hat；
        如果没有，保持旧的 x_hat (Zero-Order Hold)
        """
        if received_packet is not None:
            self.x_hat = received_packet
            
        if self.x_hat is None:
            return np.zeros(self.K.shape[0]) # 初始无控制
            
        # u = -K * x_hat
        u = -self.K @ self.x_hat
        return u

# ==========================================
# 3. 主仿真循环 (Main Loop)
# ==========================================

def run_simulation():
    # --- A. 系统定义 (不稳定的二阶系统) ---
    # x1_dot = x2
    # x2_dot = x1 + u
    A = np.array([[0, 1], [1, 0]]) 
    B = np.array([[0], [1]])
    
    # 初始状态
    x0 = np.array([2.0, -2.0])
    
    # LQR 参数
    Q = np.eye(2)
    R = np.eye(1) * 0.1
    K = design_lqr(A, B, Q, R)
    print(f"LQR Gain K: {K}")

    # --- B. 初始化模块 ---
    dt = 0.01
    t_max = 10.0
    time_steps = np.arange(0, t_max, dt)
    
    plant = Plant(A, B, x0, dt)
    # sigma=0.1 (10% 误差触发), bits=4 (4比特量化)
    sensor = NetworkedSensor(x0, sigma=0.1, bits=4) 
    controller = Controller(K)
    
    # --- C. 数据记录 ---
    history = {
        't': [], 'x': [], 'u': [], 
        'events': [], 'mu': [] # 记录缩放因子变化
    }
    
    # --- D. 循环迭代 ---
    u = np.array([0.0]) # 初始控制量
    
    for t in time_steps:
        # 1. 物理层演化
        x_curr = plant.update(u)
        
        # 2. 传感器层 (检测 + 触发 + 量化)
        # 注意: 实际系统中，Zooming 参数 mu 需要同步发给接收端，或者双方有一致的更新逻辑
        packet, triggered = sensor.check_and_send(x_curr, t)
        
        # 3. 控制层 (接收 + 计算)
        u = controller.compute_control(packet)
        
        # 4. 数据记录
        history['t'].append(t)
        history['x'].append(x_curr.copy())
        history['u'].append(u.copy())
        history['mu'].append(sensor.mu)
        if triggered:
            history['events'].append(t)

    return history

# ==========================================
# 4. 绘图与分析
# ==========================================
if __name__ == "__main__":
    hist = run_simulation()
    
    t = np.array(hist['t'])
    x = np.array(hist['x'])
    u = np.array(hist['u']).reshape(-1)
    events = np.array(hist['events'])
    
    plt.figure(figsize=(12, 10))
    
    # 图1: 状态响应
    plt.subplot(3, 1, 1)
    plt.plot(t, x[:, 0], label='State x1 (Position)')
    plt.plot(t, x[:, 1], label='State x2 (Velocity)')
    plt.axhline(0, color='k', linestyle='--', alpha=0.3)
    plt.title('System State Response with Event-Triggered Quantized Control')
    plt.ylabel('Amplitude')
    plt.legend()
    plt.grid(True)
    
    # 图2: 事件触发时刻 (Inter-event times)
    plt.subplot(3, 1, 2)
    # 画出所有的触发点
    plt.plot(events, np.zeros_like(events), 'rx', markersize=10, label='Trigger Events')
    # 为了好看，画出累积触发次数
    # plt.step(events, np.arange(len(events)), where='post') 
    plt.title(f'Communication Events (Total: {len(events)} packets sent)')
    plt.xlabel('Time (s)')
    plt.yticks([])
    plt.legend()
    plt.grid(True)
    
    # 图3: 控制输入与量化范围
    plt.subplot(3, 1, 3)
    plt.plot(t, u, label='Control Input u(t)')
    plt.plot(t, hist['mu'], 'g--', label='Zooming Range ($\mu$)', alpha=0.5)
    plt.title('Control Input & Dynamic Quantization Range')
    plt.xlabel('Time (s)')
    plt.ylabel('u(t)')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.show()
    
    # 计算压缩率
    total_steps = len(t)
    triggered_steps = len(events)
    print(f"Total Simulation Steps: {total_steps}")
    print(f"Total Packets Sent: {triggered_steps}")
    print(f"Communication Rate: {triggered_steps/total_steps*100:.2f}% (Compression: {100 - triggered_steps/total_steps*100:.2f}%)")