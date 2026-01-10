import numpy as np
import matplotlib.pyplot as plt
import scipy.linalg
import heapq

# ==========================================
# 1. 辅助函数
# ==========================================
def design_lqr(A, B, Q, R):
    """解代数 Riccati 方程计算 LQR 增益 K"""
    P = scipy.linalg.solve_continuous_are(A, B, Q, R)
    K = np.linalg.inv(R) @ B.T @ P
    return K

def uniform_quantizer(x, mu, bits):
    """均匀量化器"""
    if bits >= 32: # 模拟 32-bit 浮点数 (无量化)
        return x, 0
    
    L = 2 ** bits
    delta = (2 * mu) / L
    # 截断与量化
    x_clipped = np.clip(x, -mu, mu)
    q_index = np.floor((x_clipped + mu) / delta)
    q_index = np.clip(q_index, 0, L - 1)
    # 重构
    x_hat = -mu + delta * (q_index + 0.5)
    return x_hat, q_index

# ==========================================
# 2. 核心类定义
# ==========================================
class Plant:
    def __init__(self, A, B, x0, dt):
        self.A = A
        self.B = B
        self.x = x0.astype(float)
        self.dt = dt
    
    def update(self, u):
        dx = self.A @ self.x + self.B @ u
        self.x = self.x + dx * self.dt
        return self.x

class NetworkedSensor:
    def __init__(self, x0, sigma, bits):
        self.last_sent_x = np.zeros_like(x0)
        self.sigma = sigma
        self.bits = bits
        self.mu = 5.0 # 固定量化范围，为了凸显低比特带来的精度问题
        
    def check_trigger(self, x_current):
        # 简化版触发逻辑：基于相对误差
        error = x_current - self.last_sent_x
        norm_x = np.linalg.norm(x_current)
        threshold = self.sigma * norm_x + 0.05 
        
        is_triggered = np.linalg.norm(error) >= threshold
        return is_triggered, np.linalg.norm(error)

    def pack_data(self, x_current):
        # 量化
        x_quantized = np.array([uniform_quantizer(xi, self.mu, self.bits)[0] for xi in x_current])
        self.last_sent_x = x_quantized
        return x_quantized

class NetworkScheduler:
    def __init__(self, max_packets_per_step):
        self.capacity = max_packets_per_step
        
    def schedule(self, requests):
        if not requests: return []
        # 优先传误差大的
        pq = []
        for req in requests:
            heapq.heappush(pq, (-req[1], req[0])) 
        allowed_ids = []
        count = 0
        while pq and count < self.capacity:
            _, ag_id = heapq.heappop(pq)
            allowed_ids.append(ag_id)
            count += 1
        return allowed_ids

# ==========================================
# 3. 单次仿真函数
# ==========================================
def run_simulation_case(bits_setting, label):
    # --- 系统参数 ---
    A = np.array([[0, 1], [0, 0]]) 
    B = np.array([[0], [1]])
    dt = 0.01
    t_max = 10.0
    time_steps = np.arange(0, t_max, dt)
    
    # --- JCC 配置 ---
    N_AGENTS = 1 # Phase I 重点展示量化对单个控制回路稳定性的影响
    # 为了凸显量化噪声，我们放宽一点带宽限制，排除丢包干扰
    BANDWIDTH_LIMIT = 1 
    
    # LQR Gain
    Q = np.diag([10, 1])
    R = np.eye(1)
    K = design_lqr(A, B, Q, R)
    
    # 初始化
    x0 = np.array([2.0, 0.0])
    plant = Plant(A, B, x0, dt)
    # sigma 设置一个小值，模拟近似周期采样，让量化噪声成为主导因素
    sensor = NetworkedSensor(x0, sigma=0.02, bits=bits_setting)
    scheduler = NetworkScheduler(BANDWIDTH_LIMIT)
    
    x_estimated = np.zeros_like(x0) # 控制器端的估计值
    
    # 记录数据
    history_x = []
    history_error = []
    
    for t in time_steps:
        # 1. Target (Sine wave tracking)
        target = np.array([np.sin(t), np.cos(t)])
        
        # 2. Control Law
        # u = -K * (x_estimated - target)
        # 注意：控制器只能看到 x_estimated (经过量化和传输的)
        u = -K @ (x_estimated - target)
        
        # 3. Physical Update
        plant.update(u)
        real_x = plant.x.copy()
        history_x.append(real_x)
        
        # 计算真实的跟踪误差 (用于绘图评估)
        tracking_error = np.linalg.norm(real_x - target)
        history_error.append(tracking_error)
        
        # 4. Sensor & Network
        triggered, priority = sensor.check_trigger(real_x)
        if triggered:
            # 尝试发送
            allowed = scheduler.schedule([(0, priority, sensor, real_x)])
            if 0 in allowed:
                # 传输量化后的数据
                x_q = sensor.pack_data(real_x)
                x_estimated = x_q
    
    return time_steps, np.array(history_x), np.array(history_error)

# ==========================================
# 4. 主程序：对比不同量化精度
# ==========================================
if __name__ == "__main__":
    # 定义对比实验组
    scenarios = [
        {'bits': 32, 'label': 'Ideal (32-bit Float)', 'color': 'black', 'style': '--'},
        {'bits': 8,  'label': 'High Res (8-bit)',     'color': 'blue',  'style': '-'},
        {'bits': 3,  'label': 'Low Res (3-bit)',      'color': 'red',   'style': '-'} 
    ]
    
    results = {}
    
    print("Running Phase I Baseline Simulations...")
    for s in scenarios:
        print(f"  - Simulating {s['label']}...")
        t, x, err = run_simulation_case(s['bits'], s['label'])
        results[s['bits']] = {'t': t, 'x': x, 'err': err, 'config': s}

    # --- 绘图 ---
    plt.figure(figsize=(12, 10))
    
    # 子图 1: 轨迹跟踪对比 (Zoom in to show oscillations)
    plt.subplot(2, 1, 1)
    
    # 画参考轨迹
    t_ref = results[32]['t']
    plt.plot(t_ref, np.sin(t_ref), 'g:', linewidth=2, label='Reference (Target)', alpha=0.6)
    
    for bits, res in results.items():
        cfg = res['config']
        # 只画位置 (x[0])
        plt.plot(res['t'], res['x'][:, 0], 
                 color=cfg['color'], linestyle=cfg['style'], linewidth=1.5, 
                 label=cfg['label'])
        
    plt.title('Phase I Results: Impact of Quantization on Control Stability', fontsize=14)
    plt.ylabel('Position (m)', fontsize=12)
    plt.legend(loc='upper right')
    plt.grid(True, which='both', linestyle='--', alpha=0.7)
    
    # 局部放大图 (Inset) - 可选，或者直接在说明里写
    # 重点：展示 3-bit 在波峰处的“梯形”和震荡
    
    # 子图 2: 跟踪误差对比 (MSE Analysis)
    plt.subplot(2, 1, 2)
    for bits, res in results.items():
        cfg = res['config']
        mse = np.mean(res['err']**2)
        plt.plot(res['t'], res['err'], 
                 color=cfg['color'], linestyle=cfg['style'], linewidth=1.5,
                 label=f"{cfg['label']} (MSE={mse:.4f})")
        
    plt.title('Tracking Error Evolution', fontsize=14)
    plt.xlabel('Time (s)', fontsize=12)
    plt.ylabel('Error Norm ||x - x_ref||', fontsize=12)
    plt.legend(loc='upper right')
    plt.grid(True, which='both', linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    plt.show()
    
    # 打印定量结果，用于填入报告表格
    print("\n=== Simulation Summary for Section 2.3 ===")
    print(f"{'Quantization':<20} | {'MSE':<10} | {'Max Error':<10}")
    print("-" * 45)
    for bits, res in results.items():
        mse = np.mean(res['err']**2)
        max_err = np.max(res['err'])
        label = res['config']['label']
        print(f"{label:<20} | {mse:.5f}    | {max_err:.5f}")