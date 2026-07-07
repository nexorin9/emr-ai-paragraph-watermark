"""Mock 院内 HIS / EMR 服务包（FastAPI）。

PoC 仅暴露 4 个端点：/healthz、/ready、POST/GET DocumentReference；
不接入真实 HIS 数据库，使用进程内 dict 存储。"""

__version__ = "0.1.0"

__all__ = ["server"]
