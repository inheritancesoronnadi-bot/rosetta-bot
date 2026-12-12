# RosettaBot 🤖🔄
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/inheritancesoronnadi-bot/rosetta-bot/blob/main/demo.ipynb)

**Cross-Embodiment 6-DOF Robot Trajectory Translator, Human-Video-to-Robot Converter & MuJoCo Physics Verifier**

Robot training data is trapped in hardware silos. **RosettaBot** translates manipulation trajectories recorded on one robot arm (or a plain smartphone video of a human hand) into verified, collision-free, multimodal datasets for completely different robot hardware—audited in MuJoCo physics before export.

## Features (v1.1)
- **7 Supported Robot Arms + Custom XML:** `franka_panda`, `ur5e`, `so100` (5-DOF low-cost arm), `widowx`, `kuka_iiwa`, `kinova_gen3`, and `sawyer`—or pass any custom MJCF XML (`--custom-target-xml`).
- **Multimodal Camera Frame Rendering (`--render-cameras`):** Automatically renders synced overhead & angled side camera PNG views into your exported Parquet dataset for Vision-Language-Action (VLA) models.
- **Human-Video-to-Robot (`from-video`):** Extracts 3D wrist & pinch actions from smartphone MP4 videos via MediaPipe and converts them into verified robot episodes.
- **HD Side-by-Side Twin Video Export (`--save-video`):** Renders side-by-side 3D comparison MP4s headlessly.
- **Production REST API (`api.py`):** Ready-to-deploy FastAPI server with Swagger docs (`/docs`).

## Quickstart

```bash
git clone https://github.com/inheritancesoronnadi-bot/rosetta-bot.git
cd rosetta-bot
python -m venv venv
source venv/bin/activate  # On Windows: .\venv\Scripts\activate
pip install -r requirements.txt

# 1. Generate a sample 7-DOF Franka Panda dataset
python cli.py init-demo --output data/franka_demo.parquet --episodes 5

# 2. Translate to 6-DOF UR5e (or 5-DOF SO-100) + render synced camera views + export MP4
python cli.py translate --input data/franka_demo.parquet --source franka_panda --target ur5e --render-cameras --save-video rosetta_demo.mp4

# 3. Convert a human hand MP4 video directly into a verified robot dataset
python cli.py from-video --video hand_demo.mp4 --target ur5e --render-cameras
```
