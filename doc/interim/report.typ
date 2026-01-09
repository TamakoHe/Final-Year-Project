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
= Challenges and Solutions 
= Conclusions from initial work and Future Work
= Revised Gantt Chart
= References
