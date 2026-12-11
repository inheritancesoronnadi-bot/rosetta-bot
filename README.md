# RosettaBot 🤖🔄
**Cross-Embodiment 6-DOF Robot Trajectory Translator & Physics Verifier**

Robot training data is trapped in hardware silos. **RosettaBot** translates manipulation trajectories recorded on one robot arm (e.g., 7-DOF Franka Panda) into verified, collision-free trajectories for completely different robot hardware (e.g., 6-DOF UR5e, KUKA iiwa, Kinova Gen3, Sawyer, or custom MJCF models)—verified in MuJoCo physics before export.

## Features
- **Full 6-DOF Kinematic Retargeting:** Extracts end-effector position & relative orientation via Forward Kinematics and solves damped least-squares Inverse Kinematics for target hardware.
- **Workspace Scaling & Clamping:** Automatically adapts trajectories across different arm reaches and mounting offsets.
- **Automated Physics Audit:** Rejects trajectories with self-collisions, joint limit violations, or unsafe velocity spikes.
- **Side-by-Side 3D Twin Replay:** Visualizes source and target robots executing tasks in sync inside MuJoCo.
- **Hugging Face & Parquet Native:** Ingests local `.parquet` or `hf://` datasets and exports clean, ready-to-train Parquet files + JSON verification reports.

## Quickstart

```bash
git clone  https://github.com/inheritancesoronnadi-bot/rosetta-bot.git
cd rosetta-bot
python -m venv venv
source venv/bin/activate  # On Windows: .\venv\Scripts\activate
pip install -r requirements.txt

# 1. Generate a sample 7-DOF Franka Panda dataset
python cli.py init-demo --output data/franka_demo.parquet --episodes 5

# 2. Translate to 6-DOF UR5e, audit physics & launch 3D side-by-side replay
python cli.py translate --input data/franka_demo.parquet --source franka_panda --target ur5e --visualize
```

## Roadmap
- [ ] Add low-cost open-source arms (`SO-100`, `WidowX`, `ALOHA` bimanual)
- [ ] Visual wrist-camera re-rendering & background augmentation
- [ ] Hosted Cloud Batch Translation API for large-scale datasets
