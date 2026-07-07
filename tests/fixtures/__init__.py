# 公共 pytest fixtures / 工具

import os

# 项目根目录 = 本文件上两级
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
MOCK_EMR_DIR = os.path.join(PROJECT_ROOT, "mock_emr", "cases")


def data_path(*parts: str) -> str:
    """data/<...> 绝对路径"""

    return os.path.join(DATA_DIR, *parts)


def mock_case_path(filename: str) -> str:
    """mock_emr/cases/<filename> 绝对路径"""

    return os.path.join(MOCK_EMR_DIR, filename)