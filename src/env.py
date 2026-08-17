import json, random, sys
from datetime import datetime
from pathlib import Path
import numpy as np
from . import config as C


def mount_drive():
    try:
        from google.colab import drive
        drive.mount("/content/drive")
    except Exception as e:  # not on Colab
        print("Drive not mounted (not on Colab?):", e)


def set_seeds(seed=C.SEED):
    random.seed(seed); np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def new_run_dir(kind, root=None):
    root = Path(root) if root else C.RESULTS_ROOT
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    d = root / C.RUN_DIRS[kind] / run_id
    d.mkdir(parents=True, exist_ok=True)
    return d, run_id


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def write_run_config(run_dir, extra=None):
    cfg = C.as_dict()
    cfg.update(extra or {})
    save_json(cfg, Path(run_dir) / "config.json")
    return cfg


def environment_info():
    info = {"python": sys.version, "numpy": np.__version__}
    try:
        import pandas, scipy; info.update(pandas=pandas.__version__, scipy=scipy.__version__)
    except ImportError: pass
    try:
        import torch, transformers
        info.update(torch=torch.__version__, transformers=transformers.__version__,
                    cuda=torch.cuda.is_available(),
                    gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    except ImportError: pass
    return info
