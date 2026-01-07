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
    L = 2 ** bits
    delta = (2 * mu) / L
    x_clipped = np.clip(x, -mu, mu)
    q_index = np.floor((x_clipped + mu) / delta)
    q_index = np.clip(q_index, 0, L - 1)
    x_hat = -mu + delta * (q_index + 0.5)
    return x_hat, q_index

# ==========================================
# 2. 核心类定义
# ==========================================

class Plant:
    """被控对象: 不稳定的二阶系统"""
    def __init__(self, A, B, x0, dt, agent_id):
        self.A = A
        self.B = B
        self.x = x0.astype(float) # 确保是浮点数
        self.dt = dt
        self.id = agent_id
    
    def update(self, u):
        dx = self.A @ self.x + self.B @ u
        self.x = self.x + dx * self.dt
        return self.x

class NetworkedSensor:
    """传感器: 负责检测误差、触发事件、量化数据"""
    def __init__(self, x0, sigma, bits, agent_id):
        self.last_sent_x = np.zeros_like(x0)
        self.sigma = sigma
        self.bits = bits
        self.mu = 5.0 # 初始范围
        self.id = agent_id
        
        # Zooming 参数
        self.rho_out = 1.1
        self.rho_in = 0.95
        
    def check_trigger(self, x_current):
        """
        第一阶段: 仅检查是否 *想要* 发送数据
        返回: (是否触发, 误差优先级)
        """
        # Zooming 逻辑
        norm_x = np.linalg.norm(x_current)
        if norm_x > 0.8 * self.mu:
            self.mu *= self.rho_out
        elif norm_x < 0.3 * self.mu:
            self.mu *= self.rho_in
        self.mu = np.clip(self.mu, 0.1, 50.0)

        # 触发逻辑
        error = x_current - self.last_sent_x
        # 加上绝对阈值 0.05 避免在原点附近死循环
        threshold = self.sigma * norm_x + 0.05 
        
        error_norm = np.linalg.norm(error)
        is_triggered = error_norm >= threshold
        
        return is_triggered, error_norm

    def pack_data(self, x_current):
        """第二阶段: 实际打包量化数据 (只有获得发送权后才调用)"""
        x_quantized = np.array([uniform_quantizer(xi, self.mu, self.bits)[0] for xi in x_current])
        self.last_sent_x = x_quantized
        return x_quantized

class NetworkScheduler:
    """
    [JCC 核心体现 - 通信资源竞争]
    模拟带宽限制: 假如同一时刻有多个 Agent 想发数据，
    只能允许优先级最高(误差最大)的 N 个包通过。
    """
    def __init__(self, max_packets_per_step):
        self.capacity = max_packets_per_step
        
    def schedule(self, requests):
        """
        requests: list of tuples (agent_id, error_priority, sensor_obj, current_x)
        Returns: list of successful agent_ids
        """
        if not requests:
            return []
            
        # 按误差优先级排序 (大误差优先)
        # heapq 是最小堆，所以存负值来实现最大堆
        pq = []
        for req in requests:
            heapq.heappush(pq, (-req[1], req[0])) # (-error, agent_id)
            
        allowed_ids = []
        count = 0
        while pq and count < self.capacity:
            _, ag_id = heapq.heappop(pq)
            allowed_ids.append(ag_id)
            count += 1
            
        return allowed_ids

# ==========================================
# 3. 多智能体仿真主程序
# ==========================================

def run_multi_agent_simulation():
    # --- 系统参数 ---
    A = np.array([[0, 1], [0, 0]]) # 双积分器模型 (简单车辆动力学)
    B = np.array([[0], [1]])
    dt = 0.01
    t_max = 8.0
    time_steps = np.arange(0, t_max, dt)
    
    # --- JCC 配置 ---
    N_AGENTS = 3
    BANDWIDTH_LIMIT = 1  # 极度受限: 每时刻全网只能发 1 个包!
    
    # 控制增益 (用于跟随误差)
    # 状态误差 e = x_me - x_target
    Q = np.diag([10, 1])
    R = np.eye(1)
    K = design_lqr(A, B, Q, R)
    
    # --- 初始化 Agents ---
    plants = []
    sensors = []
    
    # 初始位置分散开
    initial_states = [
        np.array([2.0, 0.0]),  # Agent 0 (Leader)
        np.array([1.0, 0.0]),  # Agent 1 (Follows 0)
        np.array([0.0, 0.0])   # Agent 2 (Follows 1)
    ]
    
    for i in range(N_AGENTS):
        plants.append(Plant(A, B, initial_states[i], dt, i))
        # Agent 0 阈值稍大(它是领队)，Follower 阈值小一点以保持紧密
        sensors.append(NetworkedSensor(initial_states[i], sigma=0.15, bits=4, agent_id=i))
        
    scheduler = NetworkScheduler(max_packets_per_step=BANDWIDTH_LIMIT)
    
    # 全网状态估计值 (控制器以为的状态)
    # 初始时刻假设都知道初始位置
    global_estimates = np.array(initial_states) 

    # --- 数据记录 ---
    history = {
        't': [], 
        'x': [[] for _ in range(N_AGENTS)],
        'u': [[] for _ in range(N_AGENTS)],
        'events': [[] for _ in range(N_AGENTS)] # 记录谁成功发送了
    }

    # --- 仿真循环 ---
    for t in time_steps:
        current_xs = []
        
        # 1. 物理层演化 & 收集当前真实状态
        for i in range(N_AGENTS):
            # 定义拓扑与控制目标 (Platoon: 0->Ref, 1->0, 2->1)
            if i == 0:
                # Leader: 目标是去原点 [0,0]，或者跟踪一个正弦波
                target_state = np.array([np.sin(t), np.cos(t)]) 
                x_target = target_state
            else:
                # Follower: 目标是前一个 Agent 的 *估计状态* (受通信影响!)
                # JCC 关键点: 只能看到 global_estimates，看不到真实状态
                x_target = global_estimates[i-1] 
            
            # 计算控制律 u = -K * (x_own - x_target)
            # 注意: x_own 也只能用自己估计的值(如果是输出反馈)，这里假设自己知道自己真实值，
            # 或者更严格点，自己也只能用 last_sent_x。这里简化为状态反馈。
            error_state = plants[i].x - x_target
            u = -K @ error_state
            
            # 更新物理状态
            plants[i].update(u)
            current_xs.append(plants[i].x.copy())
            
            # 记录
            history['x'][i].append(plants[i].x.copy())
            history['u'][i].append(u.copy())

        # 2. 通信层 (JCC 核心: 竞争与调度)
        requests = []
        for i in range(N_AGENTS):
            wants_to_send, priority = sensors[i].check_trigger(current_xs[i])
            if wants_to_send:
                requests.append((i, priority, sensors[i], current_xs[i]))
        
        # 调度器决定谁能发
        allowed_ids = scheduler.schedule(requests)
        
        # 3. 更新网络侧的全局估计值
        for i in range(N_AGENTS):
            if i in allowed_ids:
                # 成功发送: 更新估计值
                x_q = sensors[i].pack_data(current_xs[i])
                global_estimates[i] = x_q
                history['events'][i].append(t)
            else:
                # 没发 (没触发 OR 被阻塞): 保持旧值 (ZOH)
                pass # global_estimates[i] remains unchanged

        history['t'].append(t)

    return history

# ==========================================
# 4. 绘图
# ==========================================
if __name__ == "__main__":
    hist = run_multi_agent_simulation()
    t = np.array(hist['t'])
    
    plt.figure(figsize=(14, 8))
    
    # 图1: 位置轨迹 (体现协同)
    plt.subplot(2, 1, 1)
    colors = ['b', 'g', 'r']
    labels = ['Leader (Ag0)', 'Follower 1 (Ag1)', 'Follower 2 (Ag2)']
    
    for i in range(3):
        pos = np.array(hist['x'][i])[:, 0]
        plt.plot(t, pos, color=colors[i], label=labels[i], linewidth=2)
        
    # 画参考轨迹 (Leader 的目标)
    plt.plot(t, np.sin(t), 'k--', alpha=0.3, label='Reference (Sin)')
    
    plt.title('Multi-Agent Platoon Control under Bandwidth Constraint')
    plt.ylabel('Position')
    plt.legend()
    plt.grid(True)
    
    # 图2: 通信事件 (体现资源竞争)
    plt.subplot(2, 1, 2)
    for i in range(3):
        evts = np.array(hist['events'][i])
        plt.plot(evts, np.ones_like(evts) * i, 'x', color=colors[i], markersize=8, label=f'Agent {i} Sent')
    
    plt.yticks([0, 1, 2], ['Agent 0', 'Agent 1', 'Agent 2'])
    plt.title('Communication Events (Note: Only 1 packet allowed per step!)')
    plt.xlabel('Time (s)')
    plt.grid(True, axis='x')
    
    plt.tight_layout()
    plt.show() 