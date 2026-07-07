# AI Paragraph-Level Invisible Watermark Tool for Medical Records

> In a progress note, which prompt, which machine, and which agent produced an AI-generated paragraph?  
> This Python offline CLI gives quality control staff, IT, and the Medical Insurance Office a **secondary evidence chain** during the gap period before AI agent identity standards are formalized:

- **Dual-channel invisible watermark** using zero-width characters + paraphrase rewriting (80–120 bits/paragraph)
- **SM3 + Ed25519** hash signature (private keys kept offline)
- **FHIR R4 DocumentReference** adaptation, attached alongside the HIS/EMR main pipeline
- **OCR print-scan survival** validation: print → scan → OCR → reverse lookup
- **Merkle anchoring + JSONL WORM audit chain**, offline resistance against tampering
- **Baseline comparison** against StegCloak single-channel watermark across 4 metrics

Quality control staff can reverse-lookup "which prompt, which machine, which agent produced this paragraph" in 5 seconds.

---

## Quick Start

Run the end-to-end 6-step demo (keygen → embed → ocr → extract → verify → report, end-to-end < 30s):

```bash
cd emr-ai-paragraph-watermark/
pip install -e .[dev]   # First install: dev dependencies + pytest
bash demo.sh            # One-shot 6-step demo (maintained by task 35)
```

For manual step-by-step execution (PoC), all 8 subcommands are directly callable:

```bash
# 0) Self-check: CLI version & help
emr-watermark --version
emr-watermark --help
emr-watermark watermark-keygen --help
emr-watermark watermark-embed  --help
emr-watermark watermark-extract --help
emr-watermark watermark-verify --help

# 1) Generate Ed25519 keypair (for PoC demo)
emr-watermark watermark-keygen --out-dir keys/

# 2) Embed dual-channel watermark (outputs signed.json)
emr-watermark watermark-embed \
    --text "患者入院后第3天出现低热，体温波动在37.4–37.8℃之间，咳嗽较前加重，咳少量白黏痰。" \
    --agent-id agent-rug-check-v1.7 \
    --prompt-hash 9f3c2e1a4b5d6f7081928374a5b6c7d8e9f0a1b2c3d4e5f60718293a4b5c6d7e \
    --hospital-id "H-<EXAMPLE_HOSPITAL>" \
    --paragraph-id para-demo-001 \
    --created-at 2026-07-07T10:00:00+08:00 \
    --output signed.json

# 3) Reverse-lookup after OCR print-scan
emr-watermark watermark-extract --signed signed.json --registry data/registry.yaml

# 4) Signature verification + RED / YELLOW / GREEN grading (requires keygen first)
emr-watermark watermark-verify \
    --signed signed.json \
    --public-key keys/ed25519-pub-*.pem \
    --registry data/registry.yaml

# 5) Monthly report (HTML / JSON / Markdown maintained by task 33)
emr-watermark watermark-report --jsonl logs/audit.jsonl --out-dir reports/

# 6) Audit chain + Merkle anchoring integrity (offline verification)
emr-watermark watermark-audit-verify --jsonl logs/audit.jsonl
emr-watermark watermark-merkle-build --jsonl logs/audit.jsonl --db data/merkle/roots.sqlite3 --ts 2026-07-07
emr-watermark watermark-merkle-verify --jsonl logs/audit.jsonl --db data/merkle/roots.sqlite3 --ts 2026-07-07
```

Exit code convention: `0` = pass / `1` = CLI invocation error / `2` = signature verification failure / RED verdict.

---

## 30-Second Demo Story Line

1. IT registers 1 agent in `data/registry.yaml` (e.g., `agent-antibiotic-v0.9`)
2. When HIS/EMR writes a progress note, AI paragraphs are embedded with a dual-channel watermark via `watermark-embed` (zero-width + paraphrase)
3. Note archiving: audit row anchored via Merkle; FHIR `DocumentReference` stores `extension.ai-watermark-*` fields
4. Quality control audit: print a paragraph → scan → OCR → `watermark-extract` reverse lookup → get `verdict=GREEN` + `matched_agent_id` + `matched_prompt_hash` + `matched_created_at` in 5 seconds
5. Month-end: `watermark-report` produces embed / extract / verify counts + verdict distribution → for hospital leadership / Medical Insurance Office review

---

## Project Structure

```
emr-ai-paragraph-watermark/
├── emr_ai_watermark/        # Core modules
│   ├── zwc.py               # M1 Zero-width character encoding
│   ├── zwc_decode.py        # M1 Zero-width character decoding
│   ├── paraphrase.py        # M1 Paraphrase rewriting (PEGASUS/T5 small model + rule fallback)
│   ├── paraphrase_diff.py   # M1 Paraphrase diff bidirectional reconstruction
│   ├── medical_terms.py     # M1 Medical term protection wordlist (≥ 200 terms)
│   ├── capacity.py          # M1 Dual-channel capacity estimation
│   ├── embed.py             # M1 Dual-channel embedder
│   ├── extract.py           # M4 Dual-channel extractor + 4-path fallback
│   ├── extract_zwc.py       # M4 Zero-width channel only extractor
│   ├── extract_paraphrase.py# M4 Paraphrase channel only extractor
│   ├── extract_ocr_degraded.py # M4 OCR-degraded text extractor
│   ├── cross_channel.py     # M9 Dual-channel consistency checker
│   ├── crypto.py            # M2 SM3 + Ed25519
│   ├── payload_canon.py     # M2 Payload canonicalization
│   ├── verdict.py           # M9 4-path verdict validator
│   ├── verify.py            # M9 Unauthorized rewrite red-card judgment
│   ├── ocr_sim.py           # M5 OCR print-scan simulator
│   ├── ocr_survival_bench.py# M5 Multi-DPI / multi-skew OCR survival rate
│   ├── baseline_stegcloak.py # M1 StegCloak baseline comparison
│   ├── bench_crypto.py      # M2 SM3 / Ed25519 microbenchmark
│   ├── registry.py          # M6 Prompt/Agent registration center
│   ├── config.py            # M6 Configuration loader
│   ├── audit.py             # M6 JSONL WORM audit chain
│   ├── merkle.py            # M7 Merkle tree
│   ├── merkle_cli.py        # M7 Merkle CLI subcommands
│   ├── fhir_adapter.py      # M3 FHIR R4 DocumentReference adapter
│   ├── paragraph_schema.py  # M8 Paragraph metadata schema
│   ├── report.py            # M8 Monthly report generator
│   └── cli.py               # typer CLI entry point (8 subcommands)
├── mock_emr/                # M3 mock EMR FastAPI service
│   ├── server.py
│   └── cases/               # 5 desensitized progress note samples
├── data/                    # Samples + reports + Merkle anchors
│   ├── registry.yaml
│   ├── prompts.yaml
│   ├── cases/
│   ├── baseline_report.json
│   ├── bench_crypto.json
│   ├── ocr_survival_report.json
│   ├── tamper_report.json
│   ├── groundtruth_report.json
│   └── merkle/
├── tests/                   # pytest test suite
├── demo.sh                  # One-shot keygen → embed → ocr → extract → verify → report
├── ACCEPTANCE.md            # Acceptance baseline summary
├── pyproject.toml
├── .gitignore
├── .env.example
├── qrcode.jpg
└── README.md
```

---

## ASCII Screenshot Placeholder (bash demo.sh run-through · actual terminal output)

```
$ bash demo.sh
============================================================
  30s Demo · AI paragraph-level watermark for progress notes
============================================================

── Step 1 · watermark-keygen  Generate Ed25519 private/public keypair ──
[OK] generated keypair
  private_path = demo/keys/ed25519-20260707T050039Z.pem
  public_path  = demo/keys/ed25519-pub-20260707T050039Z.pem

── Step 2 · watermark-embed   Dual-channel watermark embed + Ed25519 signing ──
[OK] embedded: demo/output/signed.json
  paragraph_id  = para-demo-XXXXX
  fallback_path = both
  signature     = signed

── Step 3 · OCR print-scan simulation ──
[OK] OCR-degraded text saved: demo/ocr_text.txt      ←  tesseract unavailable, fallback to passthrough

── Step 4 · Dual-channel reverse lookup ──
[OK] matched_agent_id = agent-rug-check-v1.7   matched_prompt_hash = 9f3c2e1a...

── Step 5 · watermark-verify  Signature verification ──
[OK] level=GREEN  signature_valid=True

── Step 6 · watermark-report   demo monthly report ──
[OK] reports/demo/{monthly_report.html,monthly_report.json,monthly_report.md}

============================================================
  Demo end state · spec.md §5 acceptance baseline (30s demo story line)
============================================================
```

verdict=GREEN card (ASCII box-drawing):

```
+----------------------------------------------------------+
|                                                          |
|   verdict = GREEN   ←  QC officer reverse-lookup 5s      |
|                                                          |
|   agent_id    = agent-rug-check-v1.7                     |
|   prompt_hash = 9f3c2e1a4b5d6f70…                       |
|   created_at  = 2026-04                                 |
|   fallback    = both   (zwc + paraphrase both channels)  |
|                                                          |
+----------------------------------------------------------+
```

Actual terminal run notes:

- `bash demo.sh` end-to-end takes **< 1 s** (far below the 30 s target, dependencies already installed in local venv)
- Runs the full pipeline: `keygen → embed → ocr(passthrough) → extract dual-channel → verify → report`
- End-state fields: `verdict=GREEN / matched_agent_id / matched_prompt_hash / matched_created_at` all hit

---

## 5-Step Script Placeholder

```bash
# 1) Generate Ed25519 keypair (for PoC demo; use HSM in production)
emr-watermark watermark-keygen --out-dir keys/

# 2) Embed dual-channel watermark
emr-watermark watermark-embed \
    --text "<Original AI paragraph from progress note>" \
    --agent-id agent-antibiotic-v0.9 \
    --prompt-hash "<SM3(prompt) hex>" \
    --private-key keys/ed25519-priv.pem \
    --output signed.json

# 3) Reverse lookup after OCR print-scan (5 seconds)
emr-watermark watermark-extract \
    --ocr-text "<OCR-degraded text>" \
    --registry data/registry.yaml

# 4) Signature verification + RED / YELLOW / GREEN grading
emr-watermark watermark-verify \
    --signed signed.json \
    --public-key keys/ed25519-pub.pem

# 5) Monthly report (HTML / JSON / Markdown trio)
emr-watermark watermark-report \
    --audit-log data/audit.jsonl \
    --period 2026-07 \
    --out-dir reports/2026-07/
```

---

## Mock EMR Demo (task 11 · in-process FastAPI)

`mock_emr/server.py` exposes 4 endpoints for offline demo (port configurable via `MOCK_EMR_PORT`):

```bash
# Start (default 127.0.0.1:8088; tests can also `uvicorn mock_emr.server:app` directly)
emr-mock-server   # or: python -m uvicorn mock_emr.server:app --port 8088

# Health check
curl -sS http://127.0.0.1:8088/healthz
# {"status":"ok","time":"2026-07-07T01:41:05Z"}

curl -sS http://127.0.0.1:8088/ready
# {"status":"ok","store_size":0,"registry_path_readable":true}

# POST an embedded paragraph → 201, extensions auto-fill 6 ai-watermark-* fields
curl -sS -X POST -H 'Content-Type: application/json' \
    --data @signed.json \
    http://127.0.0.1:8088/DocumentReference
# → {"resourceType":"DocumentReference","id":"para-...","paragraph_id":"para-...",
#     "extension":[{"url":"https://example.org/fhir/ai-watermark/ai-watermark-agent-id",...}, ...]}

# GET retrieval
curl -sS http://127.0.0.1:8088/DocumentReference/para-... | jq .
```

The complete end-to-end one-shot script is maintained as `demo.sh` by task 35 (includes the 6 steps: keygen → embed → ocr → extract → verify → report).

---

## Acceptance Baseline (spec.md §5 · task 36 · 5 Tables)

> A complete structured acceptance summary is in [`ACCEPTANCE.md`](ACCEPTANCE.md) (auto-generated by `tools/aggregate_reports.py`).
> This section provides **concise summaries of the 5 tables** + **human-readable interpretation for each report**; after any `data/*.json` report update, rerun:
>
> ```bash
> python tools/aggregate_reports.py --project-root .
> ```
>
> to refresh `ACCEPTANCE.md`.

### Table 1 · Baseline comparison: StegCloak single-channel vs dual-channel (task 20)

200 paragraphs run through both this project's dual-channel and the StegCloak equivalent baseline:

| Metric | baseline (StegCloak single-channel) | dual-channel (this project) |
| --- | --- | --- |
| Embed success rate | 100% | 100% |
| Extract success rate | 100% | 100% |
| Unauthorized rewrite detection rate | 0% | **100%** |
| prompt_hash binding capability | 0% | **100%** |

**Interpretation**: This project strictly meets or exceeds the baseline on the two core differentiating metrics "unauthorized rewrite detection rate" and "prompt_hash binding capability". StegCloak only protects a single channel via password, and cannot detect unauthorized rewrites or bind the watermark back to a specific prompt_hash; dual-channel fills these two gaps via SM3 signature + dual-channel cross-validation. Full report: `data/baseline_report.json`.

### Table 2 · Crypto Microbenchmark (SM3 + Ed25519 · task 22)

| Operation | n | mean (ms) | throughput (ops/s) | cross-check vs openssl |
| --- | --- | --- | --- | --- |
| SM3 digest | 200 | 0.3383 | 2,956 | ✅ Consistent |
| Ed25519 sign | 200 | 0.1463 | 6,834 | ✅ Consistent |
| Ed25519 verify | 200 | 0.1618 | 6,180 | ✅ Consistent |

**Interpretation**: The SM3 / Ed25519 output for all three operations are **bit-for-bit consistent** with openssl command-line output (cross-check all True), proving the cryptographic implementation does not deviate from the standard; throughput follows the in-memory direct-call path, **functional correctness takes precedence over raw ops/s**. Full report: `data/bench_crypto.json`.

### Table 3 · OCR Print-Scan Survival Rate (Multi-DPI × skew · task 26)

20 paragraphs × 2 DPI (300/600) × 3 skew (0°/0.5°/1°) = 120 embed + degrade + OCR + extract:

| DPI | skew° | n_total | n_survived | survival |
| --- | --- | --- | --- | --- |
| 300 | 0.0 | 20 | 20 | 100% |
| 300 | 0.5 | 20 | 20 | 100% |
| 300 | 1.0 | 20 | 20 | 100% |
| 600 | 0.0 | 20 | 20 | 100% |
| 600 | 0.5 | 20 | 20 | 100% |
| 600 | 1.0 | 20 | 20 | 100% |

**MVP tier (300 DPI × skew=0°) zero-width channel survival rate = 100% (baseline ≥ 80% → pass)**. Under print-scan degradation (noise + skew), zero-width character bits can still be preserved by OCR output, and the paraphrase channel acts as a fallback to keep `verdict=YELLOW` rather than RED. Full report: `data/ocr_survival_report.json`.

### Table 4 · JSONL Audit Chain: 4 Tampering Categories Detection (task 30)

4 tampering types × 10 injections = 40 attempts:

| Tampering Type | n | Injected Successfully | verify_chain Detected |
| --- | --- | --- | --- |
| modify_body | 10 | 10/10 | 10/10 |
| replace_chain_hash | 10 | 10/10 | 10/10 |
| delete_line | 10 | 10/10 | 10/10 |
| swap_adjacent_lines | 10 | 10/10 | 10/10 |

**Interpretation**: SM3 chained-hash detects any byte-level / sequence-level tampering at the exact index (40/40), and can serve as a "post-audit / compliance evidence" secondary evidence chain. Full report: `data/tamper_report.json`.

### Table 5 · 200-Paragraph Ground-truth Round-trip (task 34)

| Dimension | Value | Ratio / Baseline |
| --- | --- | --- |
| Total paragraphs | 200 | spec.md §5 baseline = ≥ 95% pass rate |
| **Pass (GREEN+YELLOW, signature_valid=True)** | **200/200** | **100% (baseline ≥ 95% → pass)** |
| GREEN (both channels hit) | 126 | 63% |
| YELLOW (single channel hit + signature passed) | 74 | 37% |
| RED (signature verification failed) | 0 | 0% |
| UNKNOWN (neither channel hit and unsigned) | 0 | 0% |
| agent_id hit | 200/200 | 100% |
| prompt_hash hit | 200/200 | 100% |
| created_at hit | 200/200 | 100% |

**fallback distribution**: both = 126 (63%) / zwc_only = 74 (37%) / paraphrase_only = 0 / neither = 0.

**Interpretation**: spec.md §5 MVP baseline = **pass rate ≥ 95%** (pass = GREEN or YELLOW, i.e., `signature_valid=True` and `matched_*` hit; RED/UNKNOWN considered fail). Measured pass rate = 100% (200/200), RED = 0, UNKNOWN = 0 → **MVP pass**. All registered agent items pass at 100% (5 agents × 40 paragraphs); the fallback chain has no "neither" cases, **dual-channel degradation is complete**. Full report: `data/groundtruth_report.json`.

---

### Auto-Aggregation Entry

```bash
# One-shot regenerate ACCEPTANCE.md
python tools/aggregate_reports.py --project-root .

# Self-check: are all 5 reports complete and non-empty?
python -m pytest tests/test_reports_aggregated.py -v
```

---

## Anti-Fabrication / Compliance Boundary

- Never generate any data resembling real **inpatient numbers, ID numbers, batch numbers, expiry dates**—all examples use placeholders like `<EXAMPLE_PATIENT_ID>` / a sample progress note paragraph
- No payment to external LLM services; all watermark + signature + extract + verify paths are **fully offline**
- PoC private keys go to `keys/`, which is **blocked by .gitignore**; production should integrate HSM / KMS

---

## Monthly Report Export (task 33 · Quality Control Monthly Report + Appeal Material Draft)

The watermark runtime monthly report for hospital leadership, Medical Insurance Office, and IT at month-end, three artifacts exported at once:

```bash
# Default current month (UTC); can explicitly set --period 2026-07
emr-watermark watermark-report \
    --jsonl logs/audit.jsonl \
    --out-dir reports/2026-07/
# Output trio:
#   reports/2026-07/monthly_report.html    → for hospital leadership / Medical Insurance Office reading
#   reports/2026-07/monthly_report.json    → for archiving and back-lookup
#   reports/2026-07/monthly_report.md      → as PR / ticket attachment
```

**Statistical fields (JSON / Markdown / HTML trio aligned):**

| Field | Description |
|---|---|
| `period` | YYYY-MM report period (default current month UTC) |
| `total_records` | Total audit rows in this period |
| `action_distribution` | embed / extract / verify action counts |
| `verdict_distribution` | green / yellow / red / unknown counts |
| `verdict_percent` | verdict percentage (2 decimal places) |
| `signature_valid_dist` | valid / invalid / unsigned three-tier |
| `top_agents` | Top-5 agent_id (sorted by occurrence, configurable via `--top-n-agents`) |
| `unique_agents` | Total unique agent_id count |
| `prompt_hash_changes` | Number of adjacent-row prompt_hash transitions (hints at prompt template upgrade) |
| `unique_prompt_hashes` | Number of unique prompt_hashes in this period |
| `first_timestamp / last_timestamp` | Audit row time span |

**Appeal Material Draft (RED rows only):**

- Section 5 "Appeal Material Draft" automatically collects all RED verdict rows in this period
- Fields: `line_index / paragraph_id / agent_id / timestamp / actor_id / signature_valid / notes`
- **Excludes** any original progress note body, contains only human-readable summary + paragraph_id placeholder
- Quality control staff can copy-paste Markdown Section 5 into Medical Insurance Office tickets with one click

**CLI Exception Handling:**

- Invalid `--period` format (e.g., `2026/07`, `2026-13`) → exit 1 + `[ERROR]`
- JSONL missing / parse failed → exit 1 + `[ERROR]`
- Write failure (out_dir not writable) → exit 1 + `[ERROR]`

Anti-fabrication discipline: the report **only** contains business fields from the audit JSONL, **never** pastes any real progress note paragraphs, patient names, inpatient numbers, ID numbers, batch numbers, expiry dates; all special characters in HTML are entity-escaped to prevent XSS.

---

## License

MIT

---

## Follow Us

Scan the QR code to follow our official account for updates and community access:

![Follow Us](qrcode.jpg)