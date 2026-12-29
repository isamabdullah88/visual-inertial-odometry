# First-Principles Visual-Inertial Odometry

A from-scratch Python implementation of the **Multi-State Constraint Kalman Filter (MSCKF)** for monocular Visual-Inertial Odometry (VIO), derived and built from first principles without relying on VIO/SLAM libraries or nonlinear solver frameworks.

---
## Simulation Results

<img width="900" height="565" alt="demo" src="https://github.com/user-attachments/assets/c1542a4d-1270-4a4b-ab8e-d1057d8da655" />

Link to HQ demo video: https://youtu.be/UW9YKm9kHpg

---

## EuRoC Dataset Run


<img width="720" height="465" alt="preview" src="https://github.com/user-attachments/assets/752eb5c2-ade3-42da-9f78-28f194163896" />

Link to HQ full demo video: https://youtu.be/w7fUwpF4F8U



---

## Highlights
* **Modular Object-Oriented Architecture:** Architected with a focus on modular, clean and expandable code design making it straightforward for further development and feature expansions.
* **Extended Kalman Filter Dynamics (EKF):** Maintains a 15-DOF active IMU state (orientation, gyroscope bias, velocity, accelerometer bias, and position) alongside a sliding window of $N$ cloned camera poses, resulting in a total error-state dimension of $15 + 6N$.
* **JPL Quaternion Kinematics:** Uses vector-first unit quaternions $\bar{\mathbf{q}} = [q_x, q_y, q_z, q_w]^\top$ with manifold error-state injection to keep the covariance matrix positive definite and free of gimbal lock.
* **Visual Front-End:** Combines Shi-Tomasi corner detection, pyramidal Lucas-Kanade (KLT) optical flow tracking, forward-backward consistency-based pruning, parallax and Mahalanobis gating.
* **Multi-View Triangulation & Update:** Estimates 3D landmarks via inverse-depth Gauss-Newton optimization in an anchor camera frame, followed by left null-space projection to eliminate landmark states from the EKF update.
* **Simulator:** A standalone simulator that models IMU, camera projection and simple 3D models to verify the filter parameters.

---

## How to run

### Prerequisites

* Python 3.10+
* `numpy`, `scipy`, `opencv-python`, `rerun-sdk`

### Running on the Simulator

1. Install the required Python packages:
   ```bash
   pip install numpy scipy opencv-python rerun-sdk

   ```
3. Run the filter in Simulator:
   ```bash
   python -m simulator.run
   ```
4. Visualize the filter working in Rerun.

---

## Roadmap

- [x] MSCKF implementation and verification on simulator in Python.
- [x] Improve front-end and verify on real-world datasets.
- [ ] Build the algorithm in C++.
- [ ] Deploy on a real robot.

---

## References

1. A. I. Mourikis and S. I. Roumeliotis, *"A Multi-State Constraint Kalman Filter for Vision-aided Inertial Navigation,"* IEEE International Conference on Robotics and Automation (ICRA), 2007.
