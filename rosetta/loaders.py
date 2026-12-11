from pathlib import Path
import numpy as np
import pandas as pd


def load_source_dataframe(input_uri: str, max_episodes: int | None = None) -> pd.DataFrame:
    """Loads trajectories from local Parquet files or Hugging Face datasets (hf://repo_id)."""
    if input_uri.startswith("hf://"):
        from datasets import load_dataset

        repo_id = input_uri.replace("hf://", "", 1)
        ds = load_dataset(repo_id, split="train")
        df = ds.to_pandas()
    else:
        path = Path(input_uri)
        if not path.exists():
            raise FileNotFoundError(f"Input dataset not found: {path}")
        df = pd.read_parquet(path)

    # Normalize column names across different LeRobot versions
    if "episode_index" not in df.columns:
        df["episode_index"] = 0
    if "frame_index" not in df.columns:
        df["frame_index"] = np.arange(len(df))
    if "timestamp" not in df.columns:
        df["timestamp"] = df["frame_index"] / 30.0
    if "observation.state" not in df.columns:
        raise ValueError("Dataset must contain an 'observation.state' column with joint angles.")

    if max_episodes is not None:
        keep_eps = sorted(df["episode_index"].unique())[:max_episodes]
        df = df[df["episode_index"].isin(keep_eps)].copy()

    return df