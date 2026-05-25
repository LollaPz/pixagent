import torch
import numpy as np
import random
import os

def seed_everything(seed):
    """
    保证训练过程可复现的随机数种子设置。
    兼容 CPU、CUDA 和 Mac MPS 后端。
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)

    # PyTorch 基础种子（CPU + 所有后端通用）
    torch.manual_seed(seed)

    # CUDA（如果你在 Linux/Windows 服务器上跑）
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    # MPS（Mac Apple Silicon）
    # PyTorch 2.0+ 中 torch.manual_seed 已经覆盖 MPS，
    # 不需要额外调用 torch.mps.manual_seed（这 API 不存在）

    # 设置多线程确定性（可选，能提升可复现性但可能降低性能）
    torch.set_num_threads(1)
