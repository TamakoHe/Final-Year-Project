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


= Work done so far
= Challenges and Solutions 
= Conclusions from initial work and Future Work
= Revised Gantt Chart
= References
