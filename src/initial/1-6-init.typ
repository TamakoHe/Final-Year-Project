#set text(size: 15pt, font: ("Source Han Serif"))
#show raw: set text(font: "Source Han Serif")
= 总体架构
```
[ 被控对象 Plant ] <---------+
      |  x(t)                | u(t)
      v                      |
[ 传感器 Sensor ]            |
      |                      |
      v                      |
[ 事件触发器 Event Gen ]     |
      | (仅当触发时通过)      |
      v                      |
[ 动态量化器 Quantizer ]      |
      | q_k (量化索引)        |
      v                      |
[ 通信网络 Network ] --------+
      | (存在时延/丢包)       |
      v                      |
[ 解码器 Decoder ]           |
      | \hat{x}(t) (重构状态) |
      v                      |
[ 控制器 Controller ] -------+

```
= 被控对象(Plant)
```py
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
```
基本原理是连续时间系统方程
$ dot(x)(t)=(d x)/(d t)=A x(t)+B u(t) $
- A: system matrix, 表现系统状态内部关系的矩阵
    比如这里就是速度和位置之间的关系
- B: input matrix, 表现外部输入$u$如何影响系统的状态
- $x_0$: $x$的初始状态
- dt: time step, 仿真步长
