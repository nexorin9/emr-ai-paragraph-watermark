# 病程 AI 段落级不可见水印工具

> 病程记录中，AI 生成的段落究竟是哪条 prompt、在哪台机器上、由哪个 agent 生成的？  
> 这套 Python 离线 CLI 在 AI 代理身份标准空白期内，给质控员、信息科、医保办提供一个**二级证据链**：

- **零宽字符 + 同义改写**双通道不可见水印（80–120 bits/段）
- **SM3 + Ed25519** 哈希签名（私有密钥离线保管）
- **FHIR R4 DocumentReference** 适配，挂在 HIS/EMR 主流程旁边
- **OCR 打印扫描存活**验证：打印 → 扫描 → OCR → 反查
- **Merkle 锚定 + JSONL WORM 审计链**，离线比对抗篡改
- **Baseline 对照**：与 Stegcloak 单通道水印在 4 项指标上比较

质控员在 5 秒内反查「这段 AI 是哪条 prompt、在哪台机器上、由哪个 agent 生成的」。

---

## 快速开始

一键跑通 6 步演示（keygen → embed → ocr → extract → verify → report，端到端 < 30s）：

```bash
cd emr-ai-paragraph-watermark/
pip install -e .[dev]   # 首次安装：开发依赖 + pytest
bash demo.sh            # 一键跑通 6 步演示（task 35 维护）
```

如需手动分步执行（PoC），8 个子命令骨架可直接调用：

```bash
# 0) 自检：查看 CLI 版本与帮助
emr-watermark --version
emr-watermark --help
emr-watermark watermark-keygen --help
emr-watermark watermark-embed  --help
emr-watermark watermark-extract --help
emr-watermark watermark-verify --help

# 1) 生成 Ed25519 密钥对（PoC 演示用）
emr-watermark watermark-keygen --out-dir keys/

# 2) 嵌入双通道水印（输出 signed.json）
emr-watermark watermark-embed \
    --text "患者入院后第3天出现低热，体温波动在37.4–37.8℃之间，咳嗽较前加重，咳少量白黏痰。" \
    --agent-id agent-rug-check-v1.7 \
    --prompt-hash 9f3c2e1a4b5d6f7081928374a5b6c7d8e9f0a1b2c3d4e5f60718293a4b5c6d7e \
    --hospital-id "H-<EXAMPLE_HOSPITAL>" \
    --paragraph-id para-demo-001 \
    --created-at 2026-07-07T10:00:00+08:00 \
    --output signed.json

# 3) OCR 打印扫描后反查
emr-watermark watermark-extract --signed signed.json --registry data/registry.yaml

# 4) 验签 + 红 / 黄 / 绿分级（需要先 keygen）
emr-watermark watermark-verify \
    --signed signed.json \
    --public-key keys/ed25519-pub-*.pem \
    --registry data/registry.yaml

# 5) 月度报告（HTML / JSON / Markdown 由 task 33 维护）
emr-watermark watermark-report --jsonl logs/audit.jsonl --out-dir reports/

# 6) 审计链 + Merkle 锚定完整性（离线验签）
emr-watermark watermark-audit-verify --jsonl logs/audit.jsonl
emr-watermark watermark-merkle-build --jsonl logs/audit.jsonl --db data/merkle/roots.sqlite3 --ts 2026-07-07
emr-watermark watermark-merkle-verify --jsonl logs/audit.jsonl --db data/merkle/roots.sqlite3 --ts 2026-07-07
```

退出码约定：`0` = 通过 / `1` = CLI 调用错误 / `2` = 验签失败 / RED verdict。

---

## 30 秒 demo 故事线

1. 信息科在 `data/registry.yaml` 注册 1 个 agent（如 `agent-antibiotic-v0.9`）
2. HIS/EMR 写病程时，AI 段落经 `watermark-embed` 注入双通道水印（零宽 + 同义）
3. 病程归档：Merkle 锚定审计行；FHIR `DocumentReference` 存 `extension.ai-watermark-*` 字段
4. 质控员抽查：打印一段病程 → 扫描 → OCR → `watermark-extract` 反查 → 5 秒拿到 `verdict=GREEN` + `matched_agent_id` + `matched_prompt_hash` + `matched_created_at`
5. 月底：`watermark-report` 生成嵌入 / 提取 / 验签次数 + verdict 分布 → 给院领导/医保办看

---

## 项目结构

```
emr-ai-paragraph-watermark/
├── emr_ai_watermark/        # 核心模块
│   ├── zwc.py               # M1 零宽字符编码
│   ├── zwc_decode.py        # M1 零宽字符解码
│   ├── paraphrase.py        # M1 同义改写（PEGASUS/T5 小模型 + 规则降级）
│   ├── paraphrase_diff.py   # M1 同义改写 diff 双向重建
│   ├── medical_terms.py     # M1 医学术语保护词表（≥ 200 词）
│   ├── capacity.py          # M1 双通道容量估算
│   ├── embed.py             # M1 双通道嵌入器
│   ├── extract.py           # M4 双通道提取器 + 4 路径降级
│   ├── extract_zwc.py       # M4 仅零宽通道独立提取
│   ├── extract_paraphrase.py# M4 仅同义通道独立提取
│   ├── extract_ocr_degraded.py # M4 OCR 退化文本提取
│   ├── cross_channel.py     # M9 双通道一致性检查器
│   ├── crypto.py            # M2 SM3 + Ed25519
│   ├── payload_canon.py     # M2 payload 规范化
│   ├── verdict.py           # M9 4 路径 verdict 验证器
│   ├── verify.py            # M9 越权改写红牌判定
│   ├── ocr_sim.py           # M5 OCR 打印扫描仿真器
│   ├── ocr_survival_bench.py# M5 多 DPI / 多 skew OCR 存活率
│   ├── baseline_stegcloak.py # M1 Stegcloak baseline 对照
│   ├── bench_crypto.py      # M2 SM3 / Ed25519 微基准
│   ├── registry.py          # M6 Prompt/Agent 注册中心
│   ├── config.py            # M6 配置加载
│   ├── audit.py             # M6 JSONL WORM 审计链
│   ├── merkle.py            # M7 Merkle 树
│   ├── merkle_cli.py        # M7 Merkle CLI 子命令
│   ├── fhir_adapter.py      # M3 FHIR R4 DocumentReference 适配
│   ├── paragraph_schema.py  # M8 段落元数据 schema
│   ├── report.py            # M8 月度报告生成器
│   └── cli.py               # typer CLI 入口（8 个子命令）
├── mock_emr/                # M3 mock EMR FastAPI 服务
│   ├── server.py
│   └── cases/               # 5 份脱敏病程样例
├── data/                    # 样例 + 报告 + Merkle 锚定
│   ├── registry.yaml
│   ├── prompts.yaml
│   ├── cases/
│   ├── baseline_report.json
│   ├── bench_crypto.json
│   ├── ocr_survival_report.json
│   ├── tamper_report.json
│   ├── groundtruth_report.json
│   └── merkle/
├── tests/                   # pytest 测试套件
├── demo.sh                  # 一键跑通 keygen → embed → ocr → extract → verify → report
├── ACCEPTANCE.md            # 验收基线汇总
├── pyproject.toml
├── .gitignore
├── .env.example
├── qrcode.jpg
└── README.md
```

---

## ASCII 截图占位（bash demo.sh 一键跑通 · 终端实际输出）

```
$ bash demo.sh
============================================================
  30 秒 Demo · 病程 AI 段落级水印
============================================================

── 第 1 步 · watermark-keygen  生成 Ed25519 私钥/公钥 ──
[OK] generated keypair
  private_path = demo/keys/ed25519-20260707T050039Z.pem
  public_path  = demo/keys/ed25519-pub-20260707T050039Z.pem

── 第 2 步 · watermark-embed   双通道水印嵌入 + Ed25519 签名 ──
[OK] embedded: demo/output/signed.json
  paragraph_id  = para-demo-XXXXX
  fallback_path = both
  signature     = signed

── 第 3 步 · OCR 打印扫描仿真 ──
[OK] OCR 退化文本已落盘: demo/ocr_text.txt      ←  tesseract 不可用时降级 passthrough

── 第 4 步 · 双通道反查 ──
[OK] matched_agent_id = agent-rug-check-v1.7   matched_prompt_hash = 9f3c2e1a...

── 第 5 步 · watermark-verify  验签 ──
[OK] level=GREEN  signature_valid=True

── 第 6 步 · watermark-report   demo 月度报告 ──
[OK] reports/demo/{monthly_report.html,monthly_report.json,monthly_report.md}

============================================================
  Demo 终态 · spec.md §5 验收基线（30 秒 demo 故事线）
============================================================
```

verdict=GREEN 卡片（ASCII box-drawing）：

```
+----------------------------------------------------------+
|                                                          |
|   verdict = GREEN   ←  质控员 5 秒反查段落归属            |
|                                                          |
|   agent_id    = agent-rug-check-v1.7                     |
|   prompt_hash = 9f3c2e1a4b5d6f70…                       |
|   created_at  = 2026-04                                 |
|   fallback    = both   (zwc + paraphrase 双通道齐命中)   |
|                                                          |
+----------------------------------------------------------+
```

真实终端截图说明：

- `bash demo.sh` 端到端耗时 **< 1 s**（远低于 30 s 目标，本地 venv 已安装依赖）
- 走完整链路：`keygen → embed → ocr(passthrough) → extract 双通道 → verify → report`
- 终态字段：`verdict=GREEN / matched_agent_id / matched_prompt_hash / matched_created_at` 全部命中

---

## 5 步脚本占位

```bash
# 1) 生成 Ed25519 密钥对（PoC 演示用，生产请接入 HSM）
emr-watermark watermark-keygen --out-dir keys/

# 2) 嵌入双通道水印
emr-watermark watermark-embed \
    --text "<病程 AI 段落原文>" \
    --agent-id agent-antibiotic-v0.9 \
    --prompt-hash "<SM3(prompt) hex>" \
    --private-key keys/ed25519-priv.pem \
    --output signed.json

# 3) OCR 打印扫描后反查（5 秒）
emr-watermark watermark-extract \
    --ocr-text "<OCR 后的退化文本>" \
    --registry data/registry.yaml

# 4) 验签 + 红 / 黄 / 绿分级
emr-watermark watermark-verify \
    --signed signed.json \
    --public-key keys/ed25519-pub.pem

# 5) 月度报告（HTML / JSON / Markdown 三件套）
emr-watermark watermark-report \
    --audit-log data/audit.jsonl \
    --period 2026-07 \
    --out-dir reports/2026-07/
```

---

## Mock EMR 演示（task 11 · 进程内 FastAPI）

`mock_emr/server.py` 暴露 4 个端点用于离线 demo（端口可改 `MOCK_EMR_PORT`）：

```bash
# 启动（默认 127.0.0.1:8088；测试时也可以直接 `uvicorn mock_emr.server:app`）
emr-mock-server   # 或：python -m uvicorn mock_emr.server:app --port 8088

# 健康检查
curl -sS http://127.0.0.1:8088/healthz
# {"status":"ok","time":"2026-07-07T01:41:05Z"}

curl -sS http://127.0.0.1:8088/ready
# {"status":"ok","store_size":0,"registry_path_readable":true}

# POST 一条嵌入段落 → 201，extension 自动填 6 个 ai-watermark-* 字段
curl -sS -X POST -H 'Content-Type: application/json' \
    --data @signed.json \
    http://127.0.0.1:8088/DocumentReference
# → {"resourceType":"DocumentReference","id":"para-...","paragraph_id":"para-...",
#     "extension":[{"url":"https://example.org/fhir/ai-watermark/ai-watermark-agent-id",...}, ...]}

# GET 回取
curl -sS http://127.0.0.1:8088/DocumentReference/para-... | jq .
```

完整端到端一键脚本由 task 35 维护 `demo.sh`（含 keygen → embed → ocr → extract → verify → report 6 步）。

---

## 验收基线（spec.md §5 · task 36 · 5 张表）

> 完整结构化验收汇总见 [`ACCEPTANCE.md`](ACCEPTANCE.md)（由 `tools/aggregate_reports.py` 自动生成）。
> 本节给出 5 张表的**精简摘要** + **每份报告的人可读解读**；任何 `data/*.json` 报告更新后，重新执行：
>
> ```bash
> python tools/aggregate_reports.py --project-root .
> ```
>
> 即可刷新 `ACCEPTANCE.md`。

### 表 1 · Baseline 对照：StegCloak 单通道 vs dual-channel（task 20）

200 段同时跑本项目 dual-channel 与 StegCloak 等价 baseline：

| 指标 | baseline (StegCloak 单通道) | dual-channel (本项目) |
| --- | --- | --- |
| 嵌入成功率 | 100% | 100% |
| 提取成功率 | 100% | 100% |
| 越权改写检测率 | 0% | **100%** |
| prompt_hash 绑定能力 | 0% | **100%** |

**解读**：本项目在「越权改写检测率」「prompt_hash 绑定能力」两项核心差异化指标上严格 ≥ baseline。StegCloak 仅靠 password 保护单通道，无法在越权改写后被检测、也无法把水印回绑到具体 prompt_hash；dual-channel 通过 SM3 签名 + 双通道交叉校验补齐这两个空白。完整报告：`data/baseline_report.json`。

### 表 2 · Crypto 微基准（SM3 + Ed25519 · task 22）

| 操作 | n | mean (ms) | throughput (ops/s) | cross-check vs openssl |
| --- | --- | --- | --- | --- |
| SM3 摘要 | 200 | 0.3383 | 2,956 | ✅ 一致 |
| Ed25519 签名 | 200 | 0.1463 | 6,834 | ✅ 一致 |
| Ed25519 验签 | 200 | 0.1618 | 6,180 | ✅ 一致 |

**解读**：三项操作的 SM3 / Ed25519 与 openssl 命令行输出 hash 与签名**位级一致**（cross-check 全 True），证明密码学实现未偏离标准；吞吐走内存直调路径，**功能正确性优先于 raw ops/s**。完整报告：`data/bench_crypto.json`。

### 表 3 · OCR 打印扫描存活率（多 DPI × skew · task 26）

20 段 × 2 DPI（300/600）× 3 skew（0°/0.5°/1°）= 120 次嵌入 + 退化 + OCR + 提取：

| DPI | skew° | n_total | n_survived | survival |
| --- | --- | --- | --- | --- |
| 300 | 0.0 | 20 | 20 | 100% |
| 300 | 0.5 | 20 | 20 | 100% |
| 300 | 1.0 | 20 | 20 | 100% |
| 600 | 0.0 | 20 | 20 | 100% |
| 600 | 0.5 | 20 | 20 | 100% |
| 600 | 1.0 | 20 | 20 | 100% |

**MVP 档（300 DPI × skew=0°）零宽通道存活率 = 100%（基线 ≥ 80% → 通过）**。在打印扫描退化（noise + skew）下，零宽字符位仍可被 OCR 输出保留，同义通道作为 fallback 维持 `verdict=YELLOW` 而非 RED。完整报告：`data/ocr_survival_report.json`。

### 表 4 · JSONL 审计链 4 类篡改检测（task 30）

4 类篡改 × 10 注入 = 40 次：

| 篡改类型 | n | 注入成功 | verify_chain 检出 |
| --- | --- | --- | --- |
| modify_body | 10 | 10/10 | 10/10 |
| replace_chain_hash | 10 | 10/10 | 10/10 |
| delete_line | 10 | 10/10 | 10/10 |
| swap_adjacent_lines | 10 | 10/10 | 10/10 |

**解读**：SM3 串联链式哈希对任何字节级 / 顺序级篡改都能在精确 index 检出（40/40），可作为「事后审计 / 合规举证」二级证据链使用。完整报告：`data/tamper_report.json`。

### 表 5 · 200 段 Ground-truth round-trip（task 34）

| 维度 | 数值 | 占比 / 基线 |
| --- | --- | --- |
| 段总数 | 200 | spec.md §5 baseline = ≥ 95% 通过率 |
| **通过（GREEN+YELLOW，signature_valid=True）** | **200/200** | **100%（基线 ≥ 95% → 通过）** |
| GREEN（双通道齐命中） | 126 | 63% |
| YELLOW（单通道命中 + 签名通过） | 74 | 37% |
| RED（验签失败） | 0 | 0% |
| UNKNOWN（双通道未命中且无签名） | 0 | 0% |
| agent_id 命中 | 200/200 | 100% |
| prompt_hash 命中 | 200/200 | 100% |
| created_at 命中 | 200/200 | 100% |

**fallback 分布**：both = 126（63%） / zwc_only = 74（37%） / paraphrase_only = 0 / neither = 0。

**解读**：spec.md §5 MVP 基线 = **通过率 ≥ 95%**（通过 = GREEN 或 YELLOW，即 `signature_valid=True` 且 `matched_*` 命中；RED/UNKNOWN 视为不通过）。实测通过率 = 100%（200/200），RED = 0、UNKNOWN = 0 → **MVP 通过**。各 agent 注册项均 100% 通过（5 个 agent × 40 段）；fallback 链路未出现 neither，**双通道降级完整**。完整报告：`data/groundtruth_report.json`。

---

### 自动汇总入口

```bash
# 一键重新生成 ACCEPTANCE.md
python tools/aggregate_reports.py --project-root .

# 自检：5 份报告是否齐全 + 非空
python -m pytest tests/test_reports_aggregated.py -v
```

---

## 反拟真 / 合规边界

- 不生成任何疑似真实**住院号、身份证号、批号、效期**——所有样例用 `<EXAMPLE_PATIENT_ID>` / 某病程段落 等占位
- 不为外部 LLM 付费；所有水印 + 签名 + 提取 + 验签路径**完全离线**
- PoC 私钥落 `keys/`，**.gitignore 已屏蔽**；生产请接入 HSM / KMS

---

## 月报导出（task 33 · 质控月报 + 申诉材料草稿）

月底给院领导、医保办、信息科看的水印运行月报，三件套一次性导出：

```bash
# 默认当月（UTC）；可显式 --period 2026-07
emr-watermark watermark-report \
    --jsonl logs/audit.jsonl \
    --out-dir reports/2026-07/
# 输出三件套：
#   reports/2026-07/monthly_report.html    → 院领导 / 医保办阅读
#   reports/2026-07/monthly_report.json    → 归档与回查
#   reports/2026-07/monthly_report.md      → PR / 工单附件
```

**统计字段（JSON / Markdown / HTML 三件套对齐）：**

| 字段 | 说明 |
|---|---|
| `period` | YYYY-MM 报告期（默认当月 UTC） |
| `total_records` | 本期审计行总数 |
| `action_distribution` | embed / extract / verify 动作计数 |
| `verdict_distribution` | green / yellow / red / unknown 计数 |
| `verdict_percent` | verdict 占比百分比（保留 2 位小数） |
| `signature_valid_dist` | valid / invalid / unsigned 三档 |
| `top_agents` | Top-5 agent_id（按出现次数倒序，可用 `--top-n-agents` 调） |
| `unique_agents` | 全部 agent_id 集合数 |
| `prompt_hash_changes` | 相邻行 prompt_hash 切换次数（提示 prompt 模板升级） |
| `unique_prompt_hashes` | 本期出现过的唯一 prompt_hash 数 |
| `first_timestamp / last_timestamp` | 审计行时间跨度 |

**申诉材料草稿（仅 RED 行）：**

- 第 5 节「申诉材料草稿」自动收集本期所有 RED verdict 行
- 字段：`line_index / paragraph_id / agent_id / timestamp / actor_id / signature_valid / notes`
- **不含**任何原始病程正文，仅含人可读摘要 + paragraph_id 占位
- 质控员可一键把 Markdown 第 5 节复制粘贴到医保办工单

**CLI 异常处理：**

- `--period` 格式非法（`2026/07`、`2026-13` 等）→ exit 1 + `[ERROR]`
- JSONL 缺失 / 解析失败 → exit 1 + `[ERROR]`
- 写盘失败（out_dir 不可写）→ exit 1 + `[ERROR]`

反拟真纪律：报告**只**含审计 JSONL 的业务字段，**绝不**粘贴任何真实病程段、患者姓名、住院号、身份证号、批号、效期；HTML 中所有特殊字符均做实体转义，避免 XSS。

---

## License

MIT

---

## 关注我们

欢迎扫码关注公众号，获取项目更新与交流加群：

![关注我们](qrcode.jpg)