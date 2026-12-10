from pathlib import Path
import sys
import yaml
import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.generate_datasets import generate_twin_datasets
from model.pinn_net import AeroTwinPINN
from train.train_pinn import train_pinn
from evaluate.evaluate_model import evaluate_model


def main():
    config_path = ROOT / "config" / "twin_config.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    torch.manual_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    obs_tensors, col_xy, eval_data = generate_twin_datasets(cfg, device)
    model = AeroTwinPINN(
        hidden_dim=cfg["model"]["hidden_dim"],
        num_layers=cfg["model"]["num_layers"],
    ).to(device)

    train_pinn(model, obs_tensors, col_xy, cfg, device)
    evaluate_model(model, eval_data, cfg)


if __name__ == "__main__":
    main()
