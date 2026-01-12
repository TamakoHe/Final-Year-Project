#set text(font: "Times New Roman", size: 12pt)
#set par(justify: true)
#set page(paper: "a4", margin: (x: 2.5cm, y: 2.5cm))

// 标题样式
#show heading: it => [
  #set text(weight: "bold")
  #block(it.body + v(0.5em))
]

= 2nd LOGBOOK (2026-01-11)

== 1. Review of Previous Plans
In the 1st Logbook (October 2025), I planned to:
- Analyze relative papers and learn deeply about the relevant study (November).
- Optimize existing methods and achieve satisfying results (December).
- Implement theoretical research and start report writing (January).

I have successfully executed these plans and expanded the research scope to include high-fidelity physics simulations.

== 2. Work Progress (November 2025 - January 2026)

My research during this period followed a "Bottom-Up" methodology, progressing from basic control theory to advanced deep learning algorithms.

=== Phase I: Baseline Framework & Limitations (November 2025)
Following the literature review on Networked Control Systems (NCS):
- I built a simulation environment using Python to model distributed agents as Linear Time-Invariant (LTI) systems.
- I implemented a standard **Uniform Quantization** mechanism to simulate bandwidth constraints.
- **Key Finding**: Experiments revealed that low-bitrate quantization (e.g., 3-bit) causes severe "limit cycle oscillations," confirming that simple static compression is insufficient for stable teleoperation. This validated the need for semantic-aware compression.

=== Phase II: Deep Learning Compression (December 2025)
To address the limitations of quantization:
- I designed an **LSTM-based Autoencoder** architecture to extract "motion intent" from high-dimensional trajectory data.
- **Achievement**: The model achieved a compression ratio of **5.17x** and reduced network usage to **9.67%**, significantly outperforming traditional methods.
- **Problem Identified**: The autoencoder introduced a constant "buffering lag" ($approx$ 0.5s), causing the slave agent to lag behind the master, which is unacceptable for real-time control.

=== Phase III & IV: Predictive Control & Simulation (January 2026)
To solve the latency issue and validate in real-world scenarios:
- **Algorithm Upgrade**: I re-engineered the AI model from "Reconstruction" to **"Sequence-to-Sequence Prediction"**. This successfully cancelled out the buffering delay by anticipating future states.
- **Simulation**: I migrated the verification platform from simple numerical simulation to **PyBullet**, a physics engine simulating a 7-DoF KUKA robotic arm.
- **Result**: The system achieved a **92% task success rate** in a "Pick-and-Place" task under 5% packet loss, with a terminal positioning error of only **2.42 cm**.

== 3. Challenges Encountered & Solutions

+ **Distribution Mismatch**: 
  - *Issue*: The AI model trained on random sine waves failed to execute linear robotic movements.
  - *Solution*: Implemented an **Imitation Learning** pipeline, generating training data using Inverse Kinematics (IK) to teach the model realistic physics constraints.

+ **Prediction Overshoot**:
  - *Issue*: The predictive model tended to overshoot during rapid direction changes.
  - *Solution*: Introduced an **Exponential Moving Average (EMA)** smoothing filter at the slave controller to stabilize the motion, trading a small amount of trajectory precision for task reliability.

== 4. Future Plans (February 2026 - April 2026)

Based on the current progress, I have outlined the roadmap for the final phase:

- **February 2026 (Optimization & Generalization)**
  - Implement **Adaptive Smoothing** strategies to dynamically adjust control parameters, reducing trajectory error.
  - Generate obstacle-avoidance datasets (RRT/$A^*$) to test the model's ability to handle non-linear paths.

- **March 2026 (Sim-to-Real & Writing)**
  - Develop **Dynamics-Aware Interpolation** to ensure smooth motor commands for potential hardware deployment.
  - Finalize all experimental data and complete the "Methodology" and "Experiments" chapters of the thesis.

- **April 2026 (Final Review)**
  - Polish the final thesis draft.
  - Prepare the presentation slides and demo videos for the defense.