"""实验脚本共用的项目路径和数值库线程设置。"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# 在加载 NumPy、SciPy 前应用，避免多进程运行时每个进程再启动多条计算线程。
SINGLE_THREAD_ENV = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "BLIS_NUM_THREADS": "1",
}
