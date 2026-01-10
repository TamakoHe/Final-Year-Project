#show heading.where(level: 1): set text(size: 14pt, font: ("Times New Roman"))
#set heading(numbering: "1.")
#set text(size: 12pt, font: ("Times New Roman"))
// Joint Communication and Control for Teleoperated Robotic Systems using Deep Learning-based Data Compression
#set par(first-line-indent: 12pt) // TODO: 行距，indent要仔细调整
= Project Outline 
== Introduction
#par("")
Modern distributed systems---ranging from industrial automation to environmental monitoring---
require tight coordination among multiple autonomous agents. *Joint Communication and Control (JCC)* is a co-design framework developed to address these needs by integrating control algorithms with communication strategies, ensuring system resilience under limited resources
such as bandwidth, energy and varying time delays. Current research primarily focuses on optimizing bandwidth through methods including uniform quantization and event-triggered control (ETC), effectively minimizing transmission frequency in general linear systems.

A particularly challenging and critical application of this framework is teleoperated robotic systems, specifically multi-degree-of-freedom (DoF) mechanical arms used in hazardous environments or remote surgery. In this context, each joint acts as a distributed agent that must synchronize with a master controller in real-time. However, traditional JCC methods often
treat these agents independently and utilize static compression techniques. *To overcome this, the central focus of this research is the development of an advanced compression algorithm*, as 
static methods fail to capture the complex, non-linear kinematics and strong spatio-temporal 
correlations inherent in continuous human motion. 

To address these limitations and better align with practical industrial needs, this project proposes to implement a JCC framework specifically on a *robotic arm platform*. 
By moving beyond simple simulations to a specific application, the project aims to demonstrate how advanced data compression can maintain high-fidelity tracking of a high-dimensional mechanical system even under severe communications constraints.
== Problem Statement
This project addresses the challenge of maintaining high-fidelity tracking performance in multi-agent robotics systems (where each joint is modeled as an autonomous agent 
) under severe bandwidth constraints. The core problem is that conventional compression techniques fail to exploit temporal and spatial correlations inherent in human motion intent, resulting in inefficient data transmission.
== Project Objectives
The primary goal is to design and evaluate a JCC framework that integrates *Deep Learning-based compression*
to minimize communication load while ensuring control stability. Specific objective include:
+ *System Modeling*: To model the robotic arm joints as distributed agents within a networked control 
    system subject to bandwidth limitations.
+ *Algorithm Design*: To develop a autoencoder-like architecture that compress high-dimensional trajectory data into low-dimensional latent vectors, 
    transmitting "motion intent" and other information rather than raw vectors.
+ *Performance Evaluation*: To demonstrate via simulation and hardware implementation that the proposed method outperforms traditional quantization in terms of tracking error and compression ratio.
== Excepted Outcomes
+ A functional *JCC simulation platform* for a multi-DoF robotic arm.
+ A novel *deep learning-based* compression algorithm achieving significant bandwidth reduction.
+ A comprehensive analysis on trade-off between communication rates and control fidelity.
= Work done so far
== Introduction to the Experiment Framework
To address the challenges of Joint Communication and Control (JCC) in teleoperated robotic systems, we have adopted a progressive research methodology. Our work began with the establishment of a fundamental control loop constrained by static quantization, evolving into a 
sophisticated, data-driven framework utilizing Deep Learning (DL) for semantic compression. Finally, these algorithms were validated on a high-fidelity physics simulation of a 7-DoF KUKA 
robotic arm. This section details the theoretical modeling, algorithm design, and simulation 
environments developed to date.
== Phase I: Baseline Framework Implementation (Uniform Quantization)
The initial phase focused on establishing a benchmark to quantity the impact of limited bandwidth on control stability. We modeled the system as a Networked Control System (NCS) with a traditional communication channel.
=== System Modeling 
We defined the distributed agents (e.g., robotic joints) using linear time-invariant (LTI) state-space models. For a single agent $i_i$, the dynamics were governed by:
$ dot(x)_i (t)=A_i x_i (t)+B_i u_i (t) $
Where $x_i in RR^n$ represents the state vector (position and velocity), and $u_i$ is the control input. A Linear Quadratic Regulator (LQR) was designed to calculate the optimal feedback gain $K$, minimizing the cost function $J=integral (x^T Q x+u^T R u)d t$.
=== Quantization Mechanism
To simulate bandwidth constraints, we implemented a uniform quantizer in the feedback loop. 
The continuous state signal $x(t)$ was mapped to a discrete set of values before transmission.
The quantizer $Q(dot)$ is defined as:
$ q_k="round"(x(t_k)/(Delta)), space space hat(x)(t_k)=q_k dot Delta $
Where $Delta$ is the quantization step size determined by the available bit rate. 
=== Simulation Results & Limitations 
To quantitative evaluate the baseline framework, we conducted a comparative simulation study focusing on the trade-off between quantization and control fidelity. Keeping the control parameters ($Q,R,K$) and bandwidth limit constant, we varied the quantization bit depth across 
three scenarios: *Ideal Case (32-bit Float), High-Resolution (8-bit)* and *Low-Resolution Case  (3-bit)*.

*Trajectory Tracking Analysis*: The simulation results (visualized in #ref(<phase-1>)) reveal 
a direct correlation between bit depth and system convergence.
- The Ideal Case (32-bit) and High-Resolution (8-bit) trajectories almost completely overlapped.
    Both scenarios converged after the initial transient phase ($t>2s$). It is important to note that neither case perfectly overlapped with the reference trajectory; instead, they both exhibited a consistent, bounded tracking error. This indicates that the primary source 
    of error in the 8-bit scenario is the inherent dynamic limitation of LQR controller rather than the quantization.
- In contrast, the *Low-Resolution (3-bit)* exhibited significant performance degradation. 
    Even after the initial stabilization period ($t>2s$), it failed to converge to the smooth
    baseline established by the ideal case. Instead, it maintained a large, fluctuating error norm caused by the coarse quantization steps preventing the system from setting at the equilibrium point.
/*
=== Simulation Summary for Section 2.3 ===
Quantization         | MSE        | Max Error 
---------------------------------------------
Ideal (32-bit Float) | 0.46925    | 2.29696
High Res (8-bit)     | 0.46988    | 2.29837
Low Res (3-bit)      | 0.72669    | 2.23720
*/
*Quantitative Performance Metrics*: The Mean Square Error (MSE) and Maximum Tracking Error for 
each scenario are summarized in #ref(<tab-phase-1>). The data confirms that reducing the bit rate to 3 bits increases the MSE compared to the high-resolution case. 
#figure(caption: [Comparison of Control Performance under Different Quantization Levels])[#table(align: left, columns: 3)[Quantization Scenario][MSE ($r a d^2$)][Max Error ($ r a d$)][Ideal (32-bit)][0.46925][2.29696][High Res (8-bit)][0.46988][2.29837][Low Res (3-bit)][0.72669][2.23720]]<tab-phase-1>
*Identified Limitations*: These findings highlight a fundamental limitation of uniform quantization in JCC systems:
+ *Inefficiency*: It allocates bits equally across the entire state space, wasting resolution   on unlikely states.
+ *Steady-State Error*: At low bit rates, the system can not converge to zero but instead oscillates. (as seen in the 3-bit scenario). 
+ *Lack of Semantic Awareness*: The quantizer does not exploit the temporal correlation of the motion (e.g., smoothness of the trajectory), treating each sample independently.
These limitations strongly motivated the transition of Phase II, where we introduce Deep Learning methods to achieve high-fidelity compression at low bit rates.
#figure(caption: [The results of Phase I, different parameters of quantization levels are compared.])[#image("/assets/Figure_1.png")]<phase-1>
== Phase II: Deep Learning-Based Compression Architecture
In the second phase, we moved from "syntax-based" compression (transmitting raw bits) to "semantic-based" compression (transmitting intent). We proposed and implemented a Long Short-Term Memory (LSTM) Autoencoder architecture to capture the temporal correlations of motion.
=== Network Topology: Master-Slave JCC 
The robotic teleoperation is abstracted into a Master-Slave topology:
- *The Master (Encoder)*: Collects a sequence of state observations ($x_t,x_(t-1),...$) and compresses them into a low-dimensional latent vector ($z$).
- *The JCC Channel*: A simulated network environment introducing package loss ($P_"loss"=10%$), transmission delay ($T_"delay"=0.1s$), and bandwidth limits.
- *The Slave (Decoder)*: Receives the latent vector $z$, reconstructs the trajectory segment using the pre-trained decoder, and excutes it via a local controller.
=== Algorithm Design: LSTM-Autoencoder
To exploit the temporal correlations in human motion, we utilized LSTMs. The model processes a sequence of historical states in $X_"in" in RR^(T times D)$.
- *Model Architecture*:
    - *Input*: Sequence length $T=10 (0.5s "window")$, Dimension $D=2 (2-"DoF")$
    - *Encoder*: $h_T="LSTM"_"enc" (X_"in")$ with hidden dimension 64.
    - *Latent Space*: A fully connected layer projects $h_T$ to a latent vector $z in RR^4$. This achieves a theoretical compression from 20 floats (input) to 4 floats (latent).
    - *Decoder*: Reconstructs the sequence $hat(X)_"out"="LSTM"_"dec" (z)$
- *Training Strategy*: The model was pre-trained for 5000 epochs using a dynamic data generation strategy. Random sinusoidal waves with varying frequencies (0.1Hz-2.0Hz) and phases were generated on-the-fly to prevent overfitting and ensure the model captured the generalized dynamics of continuous motion.
=== Simulation Results & Performance Analysis
We evaluated the framework on a simulated 2-DoF arm tracking a composite sinusoidal (same frequency as phase I) reference signal over 15 seconds (300-steps).

- *Communication Efficiency*: The Deep Learning approach demonstrated superior bandwidth economy. As shown in #ref(<tab-phase2>), the system transmitted packets only when thye buffer was full and the network allowed, resulting in a *9.67% network duty cycle*. This implies the network was idle for over 90% of the operation time, available for other agents. 
#figure(caption: [Numerical experiment results of Phase II])[#table(align: left, columns: 4)[Metric Category][Metric Name][Value][Description][#table.cell(rowspan: 3)[*Communication*]][Network Usage (Sparsity)][9.67%][Extremely low bandwidth occupancy][Compression Ratio][$5.17 times$][Saved 80.7% of data compared to raw transmission][Total Packets Sent][29 / 300][Sparse event-triggered communication][#table.cell(rowspan: 2)[*Control*]][Average MSE][0.1812 $r a d^2$][Mean Squared Error between reference and actual trajectory][Max Tracking Error][0.9767 $r a d$][Maximum deviation observed]]<tab-phase2>
*Trajectory Analysis*: #ref(<fig-phase2>) presents the tracking results. While the reconstructed trajectory (Slave) successfully mimics the shape and frequency of the reference signal (Master), there is a noticeable *time delay*. The Slave Real consistently lags behind the black dashed line (Master Ref).
#figure(caption: [Trajectory of Phase II])[#image("/assets/image.png")]<fig-phase2>
=== Identified Limitation: The "Buffering Lag"
The simulation results highlighted a critical trade-off inherent to the Autoencoder approach.
- *The Cause*: The encoder requires accumulating $T=10$ steps (0.5s) before a latent vector can be generated and transmitted.
- *The Effect*: This introduces a minimum inherent latency of 0.5s, independence of network delay. As reflected in the *Max Tracking Error (0.9767 rad)*, this lag causes the slave to execute "stale" commands, leading to poor synchronization in dynamic tasks.
This finding indicates that while the Autoencoder excels at compression, it fails to meet the 
real-time constraints of teleoperation.
== Phase III: Predictive Control & Limitation Learning
To address the "Buffering Lag" identified in Phase II, we fundamentally re-engineered the
architecture from a reconstructive model to a *Sequence-to-Sequence* (Seq2Seq) Predictive Model. This evolution aimed to anticipate the master's intent, thereby nullifying the inherent
delays caused by data buffering and transmission.
=== Methodology: From Reconstruction to Prediction
We modified the objective function of the LSTM network. Instead of mapping the input sequence back to itself (Autoencoder:$X_"past"->X_"past"$), the model was trained to map a history window to a future horizon (Predictor $X_"past"->X_"future"$).
- Mechanism:
    - *Master (Encoder)*: Collects $T=10$ steps of historical data (0.5s).
    - *Latent Space*: Encodes the _trend and momentum_ of the trajectory into latent vector $z$.
    - *Slave (Decoder)*: Decodes $z$ into the predicted trajectory for the next $T$ steps.
- *Latency Cancellation*: By the time the slave receives the packet, the "future" prediction aligns with the "current" real-time requirement, effectively canceling out the buffering delay.
=== Enhanced Training Strategy: Composite Waveforms & Smoothing
Initial experiment with simple sine waves revealed two critical issues: model overfitting to single frequencies and prediction overshoot (jitter) at inflection points. To resolve these, we 
implemented a robust two-stage enhancement:
+ *Composite Waveform Training*: We upgraded the data generator to produce *composite sinusoidal waves* (Base Frequency+Harmonic Frequency+Noise). The model was trained for 5,000 epochs on dynamically generated trajectories covering the $0.1 H z-1.0 H z$ spectrum. This ensured the model learned generalized kinematic features rather than memorizing specific patterns.
+ *Target Smoothing Strategy*: To mitigate the "overshoot" phenomenon where prediction errors cause abrupt robotic movements, we introduced an exponential moving average (EMA) filter at the slave controller. The target position is updated as: 
$ "Target"_"new"=alpha dot "Prediction"+(1-alpha) dot "Target"_"prev" $
where $alpha=0.6$ is the smoothing factor.
=== Simulation Results
We conducted the same 15-second tracking using the optimized Predictive Control framework. The results demonstrated a significant breakthrough in performance.


#figure(caption: [*Performance Comparison* between algorithms of Phase II and Phase III])[#table(align: left, columns: 4)[*Metric*][*Phase II(Autoencoder)*][*Phase III (Predictive)*][*Improvement*][*Average MSE*][$0.3018 r a d^2$][$0.1687 r a d^2$][*Reduced by 44%*][*Max Tracking Error*][$1.0335 r a d$][$0.8325 r a d$][*Reduced by 19.4%*][*Comparison Ratio*][$5.17x$][$5.17x$][Maintained]]
== Phase IV: High-Fidelity Simulation with PyBullet
The final validation step involved integrating the proposed algorithms into a physics-based 
simulation environment to verify real-world applicability.
=== 5.1 Simulation Environment Setup
We constructed a virtual robotic cell using *PyBullet*, a physics engine widely used in robotics
research.
- *Robot Model*: A KUKA iiwa 14 (7-DoF) manipulator was imported via URDF.
- *Task*: A "Pick-and-Place" operation involving grasping a cube from a table and moving it to a target zone.
- *JCC Channel Implementation*: We developed a custom Python class ```JCC_Network_Channel``` that intercepts communication between the planner (Master) and the controller (Slave). This module allows real-time injection of:
    - *Packet Loss*: Bernoulli dropouts (tested at 5% - 20 %)
    - *Bandwidth Constraints*: Limiting the frequency of latent vector transmission.
=== Perception-Driven Grasping Strategy
To handle the uncertainties of network transmission during the critical "grasping" phase,
we enhanced the slave agent with local autonomy. Instead of relying solely on the Master's timing signal to close the gripper (which might be misaligned due to packet loss), the 
Slave agent employs a *Perception-Driven Reflex*:
- *Mechanism*: The Slave continuously monitors the Euclidean distance between the end-effector and the target object.
- *Trigger*: If $"Distance"<10"cm"$, the grasping action is triggered locally.
- *Benefits*: This decoupling ensures that even if the "grasp" command packet is lost or delayed, the robot will still successfully acquire the object once it is physically close enough.
=== Experimental Results: Task Performance Analysis
We executed the pick-and-place task under constrained JCC conditions. The quantitative (Table 3) reveal a significant insight: while the intermediate trajectory tracking exhibited deviations, the final task outcomes was highly reliable.
#figure(caption: [Phase IV Robotic Task Performance Metrics])[#table(align: left, columns: 3)[*Metric*][*Value*][*Interpretation*][*Task Outcome*][*SUCCESS*][$"Threshold"<10"cm error"$][*Final Goal Distance*][*2.42"cm"*][High terminal accuracy][*Object Lifted*][*22.16cm*][High deviation during transient motion]]
*Interpretation of Results(The Accuracy-Reliability Trade-off)*: The disparity between the high 
*Average Trajectory Error (22.16cm)* and the low *Final Goal Distance (2.42cm)* is a key finding of this research.
+ *Transient Deviation*: The high trajectory error indicates that during rapid movement (e.g., lifting and transporting), the predictive model's "overshoot" combined with the smoothing filter caused the robot to deviate from the optimal straight-line path. However, in an obstacle-free workspace, this deviation is acceptable.
+ *Terminal Precision*: As the robot approached the target and the motion slowed, the prediction error diminished significantly, allowing the controller to converge to the goal with high precision (2.42cm).
+ *Robustness*: Most importantly, the boolean metric *Object Lifted: YES* confirms that the local perception layer successfully mitigated the risks of packet loss during the critical grasping phase.
*Visual Analysis*: 
To qualitatively validate the system's robustness, #ref(<fig-phase4-1>) presents a six-frame 
sequential breakdown of the task execution. This sequencen illustrates the robust performance of
the system from initialization to completion, confirming that despite potential network-induced 
trajectory deviations, the system successfully navigates the robot through the approach, grasp, 
transport, and placement phases, ultimately achieving the task goal.

#ref(<fig-phase4-2>) presents the 3D trajectory plot. It can be observed that while the blue 
curve (Actual Path) oscillates around the black dashed line (Planned Path) during the transport
phase, it successfully converges to the red star (Goal) at the end. This validates the core hypothesis of Phase IV:*In bandwidth-constrained teleoperation, trajectory fidelity can be sacrificed for task complete reliability*.
#figure(caption: [Six-frame sequential breakdown of Phase IV])[#image("/assets/combine.png")]<fig-phase4-1>
#figure(caption: [3DS trajectory plot for Phase IV])[#image("/assets/Figure_2.png", height: 30%)]<fig-phase4-2>

= Challenges and Solutions
= Conclusions from initial work and Future Work
= Revised Gantt Chart
= References
