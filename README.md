# RosettaBot v1.3
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/inheritancesoronnadi-bot/rosetta-bot/blob/main/demo.ipynb)

**Cross-Embodiment 6-DOF Robot Compiler, Closed-Loop Physics Verifier, Continual Learning Flywheel & Human-Video-to-Robot Studio**

Robot training data is trapped in hardware silos. **RosettaBot** compiles manipulation trajectories recorded on one robot armâ€”or plain smartphone MP4 videos of human handsâ€”into physics-verified, camera-synced `.parquet` datasets and autonomous policies for completely different robot hardware.

---

## Core Capabilities (v1.3)
- **4-Tab Dark-Mode Autonomous Studio (`studio.py`):** Interactive Gradio web console featuring a Cross-Embodiment Compiler, Closed-Loop Autonomy & Policy Lab, Human-Video-to-Robot Pipeline, and Parquet Dataset Inspector.
- **7 Supported Robot Arms + Custom `.urdf` / `.xml`:** Built-in support for `franka_panda`, `ur5e`, `so100` (5-DOF desktop arm), `widowx` (ALOHA / BridgeData 6-DOF), `kuka_iiwa`, `kinova_gen3`, and `sawyer`â€”plus mesh-safe loading for custom `.urdf` and MJCF `.xml` files.
- **Closed-Loop Obstacle-Aware Physics & Imitation Policy (`autonomy.py` & `policy.py`):** Plans minimum-jerk top-down pick-and-place trajectories around obstacles and trains goal-conditioned RBF policies evaluated on unseen object poses.
- **Continuous Learning Flywheel (`continual.py`):** Automated 3-round DAgger failure-mining loop that harvests corrective trajectories for failed scenes, expands the experience replay buffer, and boosts unseen task success rates.
- **Human-Video-to-Robot (`from-video`) & Synced VLA Camera Rendering (`--render-cameras`):** Extracts 3D wrist and pinch trajectories from MP4 videos via MediaPipe and renders overhead (`top`) and angled (`side`) PNG frames directly into LeRobot-compatible `.parquet` files.

---

## Quickstart

```bash
git clone https://github.com
cd rosetta-bot
python -m venv venv
source venv/bin/activate  # On Windows: .\venv\Scripts\activate
pip install -r requirements.txt

# 1. Launch the 4-Tab Interactive Web Studio (http://127.0.0.1:7860)
python studio.py

# 2. Or use the CLI directly:
python cli.py init-demo --output data/franka_demo.parquet --episodes 5
python cli.py translate --input data/franka_demo.parquet --source franka_panda --target ur5e --render-cameras --save-video twin_demo.mp4
python cli.py autonomous-demo --target ur5e --seed 42 --save-video autonomous_demo.mp4
```

---

## Real-World Use Cases
1. **Cross-Embodiment Dataset Reuse:** Compile open-source datasets (Open X-Embodiment, BridgeData V2, LeRobot) onto custom startup `.urdf` arms without re-recording teleoperation from scratch.
2. **Zero-Hardware Field Data Capture:** Record tasks on a standard smartphone camera and compile them into multimodal `.parquet` files (`observation.state`, `action`, `observation.images.*`) for Vision-Language-Action models (`ACT`, `Diffusion Policy`, `OpenVLA`).
3. **Pre-Deployment Sim-to-Real Auditing:** Catch self-collisions, reach failures, and joint velocity spikes in MuJoCo physics before deploying policies to physical hardware.
