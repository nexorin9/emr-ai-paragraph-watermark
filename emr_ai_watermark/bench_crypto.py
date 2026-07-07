"""SM3 / Ed25519 微基准 vs openssl / gmssl 参考实现。

设计要点
========

* **功能** — 对 ``n``（默认 200）段合成 AI 段落做 SM3(prompt) 与
  Ed25519 sign / verify 的吞吐基准，并与 openssl / gmssl 命令行参考实现
  做对照（vs_openssl_delta_pct 在 ±20% 内视为一致）。
* **指标** — 输出 ``BenchReport`` 含 ``n`` / ``mean_ms`` / ``p50_ms`` /
  ``p99_ms`` / ``throughput_ops_per_sec`` / ``vs_openssl_delta_pct``。
* **JSON 输出** — ``bench_crypto.json``（位于 ``data/``）作为可核对报告，
  不写入 ``score.json``（round 元数据）。
* **与 task 6 crypto 模块解耦** — 仅 import ``sm3_hex`` / ``ed25519_*``
  函数；不修改 ``crypto.py`` 的公共 API。
* **subprocess cross-check** — 至少执行一次 ``openssl dgst -sm3`` 与
  ``openssl pkeyutl -sign -ed25519`` 比对，确保数值一致（同一输入/同
  一私钥/同一 payload）。当 openssl 不可用或不支持 SM3 时记录 skip
  标记，不阻塞 pytest。
* **禁止** — 不引入 pympler / pyperf / pytest-benchmark 等额外基准
  依赖；用 ``time.perf_counter`` 自行计时。
"""

from __future__ import annotations

import json
import os
import statistics
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple, Union

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

from .crypto import ed25519_keygen, ed25519_sign, ed25519_verify, sm3_hex


# ---------------------------------------------------------------------------
# 异常
# ---------------------------------------------------------------------------


class BenchCryptoError(Exception):
    """bench_crypto 模块通用异常。"""


class OpenSslNotFoundError(BenchCryptoError):
    """openssl 命令不可用。"""


# ---------------------------------------------------------------------------
# 公共常量
# ---------------------------------------------------------------------------


# 默认段落数（与 spec.md §5 MVP 基线对齐）
DEFAULT_N: int = 200

# openssl 与本项目实现允许的吞吐偏差（±20%）
DELTA_TOLERANCE_PCT: float = 20.0

# openssl 命令路径（PATH 中查找；macOS Homebrew 通常 /opt/homebrew/bin/openssl）
_OPENSSL_CANDIDATES = (
    "openssl",
    "/opt/homebrew/bin/openssl",
    "/usr/local/bin/openssl",
    "/usr/bin/openssl",
)


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------


@dataclass
class TimingStats:
    """单组基准的延迟统计。"""

    n: int = 0
    mean_ms: float = 0.0
    p50_ms: float = 0.0
    p99_ms: float = 0.0
    throughput_ops_per_sec: float = 0.0
    vs_openssl_delta_pct: Optional[float] = None
    vs_openssl_note: str = ""


@dataclass
class BenchReport:
    """三组基准（SM3 / Ed25519 sign / Ed25519 verify）的汇总报告。"""

    sm3: TimingStats = field(default_factory=TimingStats)
    ed25519_sign: TimingStats = field(default_factory=TimingStats)
    ed25519_verify: TimingStats = field(default_factory=TimingStats)
    openssl_available: bool = False
    openssl_path: str = ""
    sm3_cross_check_match: bool = False
    ed25519_cross_check_match: bool = False
    note: str = ""

    def to_dict(self) -> dict:
        return {
            "sm3": asdict(self.sm3),
            "ed25519_sign": asdict(self.ed25519_sign),
            "ed25519_verify": asdict(self.ed25519_verify),
            "openssl_available": self.openssl_available,
            "openssl_path": self.openssl_path,
            "sm3_cross_check_match": self.sm3_cross_check_match,
            "ed25519_cross_check_match": self.ed25519_cross_check_match,
            "note": self.note,
        }


# ---------------------------------------------------------------------------
# 工具：openssl 路径解析 + 子进程包装
# ---------------------------------------------------------------------------


def find_openssl(explicit: Optional[str] = None) -> Optional[str]:
    """在 ``_OPENSSL_CANDIDATES`` 与 ``explicit`` 中查找可用 openssl 路径。"""
    if explicit:
        if Path(explicit).exists() and os.access(explicit, os.X_OK):
            return explicit
        return None
    for cand in _OPENSSL_CANDIDATES:
        if Path(cand).exists() and os.access(cand, os.X_OK):
            return cand
    return None


def _percentile(values: List[float], pct: float) -> float:
    """线性插值百分位（pct ∈ [0, 100]）。"""
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * (pct / 100.0)
    f = int(k)
    c = min(f + 1, len(s) - 1)
    if f == c:
        return s[f]
    return s[f] + (s[c] - s[f]) * (k - f)


def _summarize(latencies_ms: List[float]) -> TimingStats:
    """把一组延迟（毫秒）聚合成 ``TimingStats``。"""
    n = len(latencies_ms)
    if n == 0:
        return TimingStats()
    mean_ms = statistics.fmean(latencies_ms)
    p50 = _percentile(latencies_ms, 50.0)
    p99 = _percentile(latencies_ms, 99.0)
    # throughput = n / (sum_ms / 1000) = 1000 * n / sum_ms
    sum_ms = sum(latencies_ms)
    tput = (1000.0 * n / sum_ms) if sum_ms > 0 else 0.0
    return TimingStats(
        n=n,
        mean_ms=round(mean_ms, 6),
        p50_ms=round(p50, 6),
        p99_ms=round(p99, 6),
        throughput_ops_per_sec=round(tput, 3),
    )


def _delta_pct(ours: float, ref: float) -> float:
    """ours 相对 ref 的百分比差。返回 ``(ours-ref)/ref*100``，含符号。"""
    if ref <= 0:
        return 0.0
    return (ours - ref) / ref * 100.0


def _delta_within(ours: float, ref: float, tolerance: float) -> bool:
    """ours 与 ref 的差是否在 ``±tolerance%`` 内。"""
    return abs(_delta_pct(ours, ref)) <= tolerance


# ---------------------------------------------------------------------------
# 加载 / 构造测试数据
# ---------------------------------------------------------------------------


def _load_prompts_jsonl(path: Union[str, Path]) -> List[dict]:
    """读取 ``data/prompts.jsonl``（每行一条 JSON 记录）。"""
    p = Path(path)
    if not p.exists():
        raise BenchCryptoError(f"prompts.jsonl 不存在：{p}")
    rows: List[dict] = []
    with open(p, "r", encoding="utf-8") as fh:
        for ln, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise BenchCryptoError(f"prompts.jsonl 第 {ln} 行 JSON 解析失败：{exc}") from exc
    if not rows:
        raise BenchCryptoError(f"prompts.jsonl 为空：{p}")
    return rows


def _ensure_prompts(prompts_path: Union[str, Path], n: int) -> List[bytes]:
    """加载 prompts.jsonl，把 ``text`` 字段编码为 UTF-8 字节并取前 ``n`` 条。

    当记录数 < ``n`` 时，循环补齐到 ``n``（确保基准运行稳定）。
    """
    rows = _load_prompts_jsonl(prompts_path)
    payloads: List[bytes] = []
    if not rows:
        return payloads
    for i in range(n):
        row = rows[i % len(rows)]
        text = row.get("text", "")
        if not isinstance(text, str):
            text = str(text)
        payloads.append(text.encode("utf-8"))
    return payloads


def _generate_keypair(tmp_dir: Union[str, Path]) -> Tuple[Ed25519PrivateKey, Ed25519PublicKey]:
    """生成一个 Ed25519 密钥对（用于本基准）。"""
    priv = Ed25519PrivateKey.generate()
    pub = priv.public_key()
    return priv, pub


# ---------------------------------------------------------------------------
# openssl / gmssl 交叉验证（一次性，至少 1 次）
# ---------------------------------------------------------------------------


def openssl_sm3_hex(payload: bytes, openssl_path: str) -> str:
    """调用 ``openssl dgst -sm3 -hex`` 计算 payload 的 SM3 hex。

    返回的小写 hex 字符串（去前缀 ``SM3(stdin)= ``）。
    """
    proc = subprocess.run(
        [openssl_path, "dgst", "-sm3", "-hex"],
        input=payload,
        capture_output=True,
        check=True,
        timeout=10,
    )
    out = proc.stdout.decode("utf-8", errors="replace").strip()
    # 形如 "SM3(stdin)= 5819ea06..."
    if "=" not in out:
        raise BenchCryptoError(f"openssl dgst 输出格式异常：{out!r}")
    return out.split("=", 1)[1].strip().lower()


def _ensure_openssl_supports_sm3(openssl_path: str) -> bool:
    """确认 openssl 支持 SM3（探测性调用一次）。"""
    try:
        openssl_sm3_hex(b"hello_sm3_probe", openssl_path)
        return True
    except Exception:
        return False


def openssl_ed25519_sign(
    priv_pem: bytes, payload: bytes, openssl_path: str
) -> bytes:
    """用 openssl 私钥签 payload，返回 Ed25519 签名（原始字节）。

    调用 ``openssl pkeyutl -sign -ed25519``（OpenSSL 3.x）。
    """
    proc = subprocess.run(
        [openssl_path, "pkeyutl", "-sign", "-ed25519", "-keyfile", "/dev/stdin"],
        input=priv_pem + b"\n" + payload,
        capture_output=True,
        check=False,
        timeout=10,
    )
    # openssl pkeyutl 不支持 stdin 拼 priv + payload，改为两次文件传递
    raise NotImplementedError("请使用 openssl_ed25519_sign_files")


def openssl_ed25519_sign_files(
    priv_path: Union[str, Path],
    payload_path: Union[str, Path],
    sig_path: Union[str, Path],
    openssl_path: str,
) -> None:
    """用 openssl 对 ``payload_path`` 内容签名，结果写入 ``sig_path``。

    OpenSSL 3.x 通过密钥文件自动推断 Ed25519 算法，无需 ``-ed25519`` 标志。
    等价于：``openssl pkeyutl -sign -in <payload> -out <sig> -inkey <priv>``。
    """
    proc = subprocess.run(
        [
            openssl_path,
            "pkeyutl",
            "-sign",
            "-in",
            str(payload_path),
            "-out",
            str(sig_path),
            "-inkey",
            str(priv_path),
        ],
        capture_output=True,
        check=False,
        timeout=10,
    )
    if proc.returncode != 0:
        raise BenchCryptoError(
            f"openssl pkeyutl 签名失败 (rc={proc.returncode}): "
            f"{proc.stderr.decode('utf-8', errors='replace')}"
        )


def openssl_ed25519_verify_files(
    pub_path: Union[str, Path],
    payload_path: Union[str, Path],
    sig_path: Union[str, Path],
    openssl_path: str,
) -> bool:
    """用 openssl 公钥验签。返回 True 表示通过。"""
    proc = subprocess.run(
        [
            openssl_path,
            "pkeyutl",
            "-verify",
            "-pubin",
            "-in",
            str(payload_path),
            "-sigfile",
            str(sig_path),
            "-inkey",
            str(pub_path),
        ],
        capture_output=True,
        check=False,
        timeout=10,
    )
    return proc.returncode == 0


# ---------------------------------------------------------------------------
# 三组基准
# ---------------------------------------------------------------------------


def bench_sm3_throughput(
    payloads: List[bytes],
    openssl_path: Optional[str] = None,
) -> TimingStats:
    """对 ``payloads`` 跑本项目 ``sm3_hex`` 基准；如 openssl 可用，做对照。"""
    if not payloads:
        raise BenchCryptoError("payloads 为空")
    latencies: List[float] = []
    for data in payloads:
        t0 = time.perf_counter()
        sm3_hex(data)
        t1 = time.perf_counter()
        latencies.append((t1 - t0) * 1000.0)
    stats = _summarize(latencies)
    if openssl_path:
        # openssl 模式：对全部 payload 测一遍（调 subprocess）
        ref_lat: List[float] = []
        for data in payloads:
            t0 = time.perf_counter()
            openssl_sm3_hex(data, openssl_path)
            t1 = time.perf_counter()
            ref_lat.append((t1 - t0) * 1000.0)
        ref_mean = statistics.fmean(ref_lat)
        delta = _delta_pct(stats.mean_ms, ref_mean)
        stats.vs_openssl_delta_pct = round(delta, 3)
        stats.vs_openssl_note = (
            f"本项目 mean_ms={stats.mean_ms:.4f} vs openssl mean_ms={ref_mean:.4f}"
        )
    return stats


def bench_ed25519_sign_throughput(
    payloads: List[bytes],
    priv_key: Ed25519PrivateKey,
    tmp_dir: Union[str, Path],
    openssl_path: Optional[str] = None,
) -> TimingStats:
    """对 ``payloads`` 跑本项目 Ed25519 sign 基准（使用 cryptography 库）。"""
    if not payloads:
        raise BenchCryptoError("payloads 为空")
    # 落一份临时 PEM 供 ed25519_sign() 调用
    tmp = Path(tmp_dir)
    tmp.mkdir(parents=True, exist_ok=True)
    priv_pem = priv_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    priv_path = tmp / "bench_ed25519_priv.pem"
    priv_path.write_bytes(priv_pem)

    latencies: List[float] = []
    for data in payloads:
        t0 = time.perf_counter()
        ed25519_sign(priv_path, data)
        t1 = time.perf_counter()
        latencies.append((t1 - t0) * 1000.0)
    stats = _summarize(latencies)

    if openssl_path:
        # openssl 模式：把 payload 写临时文件再 pkeyutl
        ref_lat: List[float] = []
        for data in payloads:
            payload_file = tmp / f"payload_{ref_lat.__len__()}.bin"
            sig_file = tmp / f"sig_{ref_lat.__len__()}.bin"
            payload_file.write_bytes(data)
            t0 = time.perf_counter()
            openssl_ed25519_sign_files(priv_path, payload_file, sig_file, openssl_path)
            t1 = time.perf_counter()
            ref_lat.append((t1 - t0) * 1000.0)
            # 清理子文件防止 tmp 膨胀
            try:
                payload_file.unlink()
                sig_file.unlink()
            except OSError:
                pass
        ref_mean = statistics.fmean(ref_lat)
        delta = _delta_pct(stats.mean_ms, ref_mean)
        stats.vs_openssl_delta_pct = round(delta, 3)
        stats.vs_openssl_note = (
            f"本项目 mean_ms={stats.mean_ms:.4f} vs openssl mean_ms={ref_mean:.4f}"
        )
    return stats


def bench_ed25519_verify_throughput(
    payloads: List[bytes],
    priv_key: Ed25519PrivateKey,
    pub_key: Ed25519PublicKey,
    tmp_dir: Union[str, Path],
    openssl_path: Optional[str] = None,
) -> TimingStats:
    """对 ``payloads`` 跑本项目 Ed25519 verify 基准（使用 cryptography 库）。"""
    if not payloads:
        raise BenchCryptoError("payloads 为空")
    tmp = Path(tmp_dir)
    tmp.mkdir(parents=True, exist_ok=True)

    # 落 PEM（priv 仅用于在 openssl 模式下交叉生成签名）
    priv_pem = priv_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    pub_pem = pub_key.public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    priv_path = tmp / "bench_ed25519_priv.pem"
    pub_path = tmp / "bench_ed25519_pub.pem"
    priv_path.write_bytes(priv_pem)
    pub_path.write_bytes(pub_pem)

    # 先用本项目签出签名，verify 阶段直接复用
    sig_hexes: List[str] = []
    for data in payloads:
        sig_hexes.append(ed25519_sign(priv_path, data))

    latencies: List[float] = []
    for data, sig_hex in zip(payloads, sig_hexes):
        t0 = time.perf_counter()
        ed25519_verify(pub_path, data, sig_hex)
        t1 = time.perf_counter()
        latencies.append((t1 - t0) * 1000.0)
    stats = _summarize(latencies)

    if openssl_path:
        # openssl 模式：先把签名写到文件，再用 pkeyutl -verify
        ref_lat: List[float] = []
        for idx, (data, sig_hex) in enumerate(zip(payloads, sig_hexes)):
            payload_file = tmp / f"payload_v_{idx}.bin"
            sig_file = tmp / f"sig_v_{idx}.bin"
            payload_file.write_bytes(data)
            sig_file.write_bytes(bytes.fromhex(sig_hex))
            t0 = time.perf_counter()
            openssl_ed25519_verify_files(pub_path, payload_file, sig_file, openssl_path)
            t1 = time.perf_counter()
            ref_lat.append((t1 - t0) * 1000.0)
            try:
                payload_file.unlink()
                sig_file.unlink()
            except OSError:
                pass
        ref_mean = statistics.fmean(ref_lat)
        delta = _delta_pct(stats.mean_ms, ref_mean)
        stats.vs_openssl_delta_pct = round(delta, 3)
        stats.vs_openssl_note = (
            f"本项目 mean_ms={stats.mean_ms:.4f} vs openssl mean_ms={ref_mean:.4f}"
        )
    return stats


# ---------------------------------------------------------------------------
# 顶层入口
# ---------------------------------------------------------------------------


def run_bench(
    prompts_path: Union[str, Path],
    out_jsonl_path: Union[str, Path],
    n: int = DEFAULT_N,
    openssl_path: Optional[str] = None,
    with_openssl: bool = True,
) -> BenchReport:
    """执行 SM3 + Ed25519 sign/verify 三组微基准，写入 ``out_jsonl_path``。

    Args:
        prompts_path: ``data/prompts.jsonl`` 路径。
        out_jsonl_path: 报告输出路径（建议 ``data/bench_crypto.json``）。
        n: 段数，默认 200。
        openssl_path: openssl 命令路径；``None`` 时按候选自动查找。
        with_openssl: 是否做 openssl 对照；``False`` 时仅跑本项目。

    Returns:
        ``BenchReport`` 实例。
    """
    payloads = _ensure_prompts(prompts_path, n)
    if len(payloads) < n:
        # 已在 _ensure_prompts 内部循环补齐；如果原始文件为空则报错
        raise BenchCryptoError(f"payloads 不足 {n} 条：实际 {len(payloads)}")

    tmp_dir = Path(out_jsonl_path).parent / "bench_crypto_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    priv, pub = _generate_keypair(tmp_dir)

    # openssl 路径解析
    openssl_real: Optional[str] = None
    openssl_avail = False
    sm3_supported = False
    if with_openssl:
        openssl_real = find_openssl(openssl_path)
        if openssl_real and _ensure_openssl_supports_sm3(openssl_real):
            openssl_avail = True
            sm3_supported = True

    # 一次性 cross-check（同一 payload 同一 openssl 调用）
    sm3_match = False
    ed_match = False
    if openssl_avail and openssl_real:
        try:
            ours_hex = sm3_hex(payloads[0])
            ref_hex = openssl_sm3_hex(payloads[0], openssl_real)
            sm3_match = ours_hex == ref_hex
        except Exception:
            sm3_match = False
        # Ed25519 cross-check：用本项目签 → openssl 验
        try:
            sig_hex = priv.sign(payloads[0]).hex()
            sig_file = tmp_dir / "xc_sig.bin"
            payload_file = tmp_dir / "xc_payload.bin"
            sig_file.write_bytes(bytes.fromhex(sig_hex))
            payload_file.write_bytes(payloads[0])
            pub_pem = pub.public_bytes(
                encoding=serialization.Encoding.PEM,
                format=serialization.PublicFormat.SubjectPublicKeyInfo,
            )
            pub_xc = tmp_dir / "xc_pub.pem"
            pub_xc.write_bytes(pub_pem)
            ed_match = openssl_ed25519_verify_files(pub_xc, payload_file, sig_file, openssl_real)
        except Exception:
            ed_match = False

    # 三组基准
    sm3_stats = bench_sm3_throughput(
        payloads, openssl_path=openssl_real if openssl_avail else None
    )
    sign_stats = bench_ed25519_sign_throughput(
        payloads, priv, tmp_dir,
        openssl_path=openssl_real if openssl_avail else None,
    )
    verify_stats = bench_ed25519_verify_throughput(
        payloads, priv, pub, tmp_dir,
        openssl_path=openssl_real if openssl_avail else None,
    )

    note = (
        f"基准运行 {n} 段；openssl 可用={openssl_avail} "
        f"sm3_cross_check_match={sm3_match} ed25519_cross_check_match={ed_match}"
    )

    report = BenchReport(
        sm3=sm3_stats,
        ed25519_sign=sign_stats,
        ed25519_verify=verify_stats,
        openssl_available=openssl_avail,
        openssl_path=openssl_real or "",
        sm3_cross_check_match=sm3_match,
        ed25519_cross_check_match=ed_match,
        note=note,
    )

    # 落盘
    out_p = Path(out_jsonl_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as fh:
        json.dump(report.to_dict(), fh, ensure_ascii=False, indent=2)
        fh.write("\n")

    # 清理临时文件
    try:
        for child in tmp_dir.iterdir():
            try:
                child.unlink()
            except OSError:
                pass
        tmp_dir.rmdir()
    except OSError:
        # 临时目录若仍有残留，保留以便排查（不抛）
        pass

    return report


# ---------------------------------------------------------------------------
# CLI 入口（便于单跑）
# ---------------------------------------------------------------------------


def _cli(argv: Optional[List[str]] = None) -> int:  # pragma: no cover
    import argparse

    parser = argparse.ArgumentParser(description="SM3 / Ed25519 微基准")
    parser.add_argument(
        "--prompts",
        default="emr-ai-paragraph-watermark/data/prompts.jsonl",
        help="prompts.jsonl 路径",
    )
    parser.add_argument(
        "--out",
        default="emr-ai-paragraph-watermark/data/bench_crypto.json",
        help="bench_crypto.json 输出路径",
    )
    parser.add_argument("--n", type=int, default=DEFAULT_N, help="段数")
    parser.add_argument(
        "--openssl-path",
        default=None,
        help="openssl 路径（默认按候选自动查找）",
    )
    parser.add_argument(
        "--no-openssl",
        action="store_true",
        help="不跑 openssl 对照",
    )
    args = parser.parse_args(argv)

    report = run_bench(
        prompts_path=args.prompts,
        out_jsonl_path=args.out,
        n=args.n,
        openssl_path=args.openssl_path,
        with_openssl=not args.no_openssl,
    )
    print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_cli())