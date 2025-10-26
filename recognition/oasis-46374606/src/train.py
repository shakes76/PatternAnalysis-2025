import argparse
import sys
from pathlib import Path
import yaml
import random
import numpy as np
import torch


# Load config
def load_config(path: str):
    p = Path(path)
    
    # Check if config works correctly
    if not p.exists():
        print(f"Config Not Found: {p.resolve()}")
        return {}
    with p.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg or {}


def set_seed(seed: int = 44):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    

# Set device to GPU if avaliable else CPU
# The default config is using cuda, but you can change it to auto in configs
def set_device(dev: str):
    if dev == "auto":
        return "cuda is avaliable" if torch.cuda.is_available() else "cpu is avaliable"
    return dev


def config_check(cfg: dict):
    print("Path Check:")
    data = cfg["data"]
    root = Path(data["root"]).expanduser()
    print(f"root: {root}  ->  {'Path exists' if root.exists() else 'Path does not exists.'}")
    keys = ["train_images","train_masks","val_images","val_masks","test_images","test_masks"]
    for k in keys:
        p = root / data[k]
        print(f"{k:<12}: {p}  ->  {'Exist' if p.exists() else 'Does not exists.'}")
    
    
# Print out config summary
def config_summary(cfg: dict, device: str):
    print(f"  seed           : {cfg.get('seed')}")
    print(f"  device         : {device}")
    print(f"  img_size       : {cfg['data']['image_size']}")
    print(f"  in_channels    : {cfg['model']['in_channels']}")
    print(f"  num_classes    : {cfg['model']['num_classes']}")
    print(f"  base_channels  : {cfg['model']['base_channels']}")
    print(f"  batch_size     : {cfg['train']['batch_size']}")
    print(f"  lr             : {cfg['train']['lr']}")


# A simple run that checks the config works propably
def dry_run(cfg: dict):
    device = set_device(cfg.get("device", "auto"))
    set_seed(cfg.get("seed", 44))
    config_check(cfg)
    config_summary(cfg, device)
    print("Config all set")
    

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="configs path")
    parser.add_argument("--dry-run", action="store_true", help="config check")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if not cfg:
        print("Config does not exist, please create configs/default.yaml")
        sys.exit(1)

    for path in ["data", "model", "train"]:
        if path not in cfg:
            print(f"Config lack of '{path}'")
            sys.exit(1)
    
    # Simple config check
    if args.dry_run:
        dry_run(cfg)
        return


if __name__ == "__main__":
    main()