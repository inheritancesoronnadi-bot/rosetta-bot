import json

user = "YOUR_USERNAME"
gh = "github." + "com"

cell_1 = f"""# 1. Install CPU OpenGL & clone RosettaBot (~25 seconds)
!apt-get -qq update && apt-get -qq install -y libosmesa6-dev libgl1 libglib2.0-0 ffmpeg
!rm -rf rosetta-bot
!git clone -q https://{gh}/{user}/rosetta-bot.git
%cd rosetta-bot
!pip install -q mujoco robot_descriptions typer rich "imageio[ffmpeg]" mediapipe
import os
os.environ["MUJOCO_GL"] = "osmesa"
print("✅ Setup complete! Ready to translate.")"""

cell_2 = """# 2. Generate Franka Panda dataset, translate to UR5e & render side-by-side 3D MP4
!MUJOCO_GL=osmesa python cli.py init-demo --output data/franka_demo.parquet --episodes 2
!MUJOCO_GL=osmesa python cli.py translate --input data/franka_demo.parquet --source franka_panda --target ur5e --save-video rosetta_demo.mp4"""

cell_3 = """# 3. Play the rendered 3D robot video right here in Colab
from IPython.display import HTML
from base64 import b64encode
import os

assert os.path.exists("rosetta_demo.mp4"), "Video file was not created — check Cell 2 output above!"
with open("rosetta_demo.mp4", "rb") as f:
    data_url = "data:video/mp4;base64," + b64encode(f.read()).decode()

HTML(f'<video width="720" controls autoplay loop muted><source src="{data_url}" type="video/mp4"></video>')"""

notebook = {
    "nbformat": 4,
    "nbformat_minor": 4,
    "metadata": {
        "colab": {"name": "RosettaBot Live Demo", "provenance": []},
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    },
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": "# 🤖 RosettaBot — Cross-Embodiment 6-DOF Robot Translator\nClick **Runtime → Run all** to run the physics-verified translation and watch the side-by-side 3D robot twin video.",
        },
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": cell_1},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": cell_2},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": cell_3},
    ],
}

with open("demo.ipynb", "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=2)

print("✅ Clean demo.ipynb written!")