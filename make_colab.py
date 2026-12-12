import json

user = "YOUR_USERNAME"
gh = "github." + "com"

cell_1 = f"""# 1. Clone RosettaBot & install lightweight robotics dependencies (~15 seconds)
!rm -rf rosetta-bot
!git clone -q https://{gh}/{user}/rosetta-bot.git
%cd rosetta-bot
!pip install -q mujoco robot_descriptions typer rich "imageio[ffmpeg]" mediapipe
import os
os.environ["MUJOCO_GL"] = "egl"
print("✅ RosettaBot v1.1 installed and ready!")"""

cell_2 = """# 2. Generate 7-DOF Franka dataset, translate to 6-DOF UR5e & render HD side-by-side video
!MUJOCO_GL=egl python cli.py init-demo --output data/franka_demo.parquet --episodes 3
!MUJOCO_GL=egl python cli.py translate --input data/franka_demo.parquet --source franka_panda --target ur5e --render-cameras --save-video rosetta_demo.mp4"""

cell_3 = """# 3. Play side-by-side 3D twin video directly in your browser
from IPython.display import HTML
from base64 import b64encode

with open("rosetta_demo.mp4", "rb") as f:
    data_url = "data:video/mp4;base64," + b64encode(f.read()).decode()

HTML(f'<video width="720" controls autoplay loop><source src="{data_url}" type="video/mp4"></video>')"""

cell_4 = """# 4. (Optional) Upload your own smartphone MP4 video of a human hand -> Robot Dataset
from google.colab import files

print("Select a short MP4 video of your hand moving/pinching:")
uploaded = files.upload()
if uploaded:
    vid = list(uploaded.keys())[0]
    !MUJOCO_GL=egl python cli.py from-video --video "{vid}" --target ur5e --render-cameras"""

notebook = {
    "nbformat": 4,
    "nbformat_minor": 4,
    "metadata": {
        "colab": {"name": "RosettaBot v1.1 Live Demo", "provenance": []},
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    },
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": "# 🤖 RosettaBot v1.1 — Cross-Embodiment & Human-Video-to-Robot Playground\nClick **Runtime → Run all** to test cross-embodiment 6-DOF robot translation and physics verification in your browser.",
        },
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": cell_1},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": cell_2},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": cell_3},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": cell_4},
    ],
}

with open("demo.ipynb", "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=2)

print("✅ demo.ipynb restored!")