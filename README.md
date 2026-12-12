# kmc-rag

Scrapes official notices from **Kathmandu Metropolitan City** ([kathmandu.gov.np/np/notices](https://kathmandu.gov.np/np/notices)),
OCRs them (most are scanned Nepali letters), embeds them with a multilingual model and stores them in
**Postgres + pgvector**, so an LLM or an **MCP server** can answer "what's happening at KMC today?" with citations.

```
kathmandu.gov.np ──scrape──▶ notices + attachments (Postgres)
                                 │
         files.kathmandu.gov.np ─┘──download──▶ data/files/*.jpg|pdf
                                                   │
                                   PDF text / Tesseract nep OCR
                                                   │
                                  chunk ─▶ bge-m3 embeddings ─▶ pgvector (HNSW)
                                                                     │
                                                  MCP server: latest_kmc_notices / search_kmc_notices
```

## What the site looks like (checked Dec 2026)

| Thing | Where |
|---|---|
| Notice list | `/np/notices?page=N`: server-rendered, 20 per page, ~178 pages (back to 2021) |
| Notice page | `/np/notices/<slug>`: title in `og:title`, timestamp in `article:published_time` |
| The actual notice | attachments on `files.kathmandu.gov.np/uploads/medias/YYYY/MM/<hash>.jpg|png|pdf`, **mostly scanned images** |
| robots.txt | allows pages and `/api/v1/files/`, disallows `/api/`, `*/search`, `*/dashboard`, `*/auth` |

The scraper reads robots.txt, identifies itself, waits `REQUEST_DELAY` seconds (default 2s) between requests, backs off on errors and
only fetches pages it hasn't seen. The first run backfills about 3,500 notices (~2-4 hours at 2s/request); daily runs take a minute.

## Setup (Windows)

1. **Python 3.11+** and **Docker Desktop**.
2. **Tesseract OCR with Nepali**: install the UB Mannheim build
   (https://github.com/UB-Mannheim/tesseract/wiki) and tick **Nepali** under "Additional language data".
   For better accuracy, replace `nep.traineddata` in `C:\Program Files\Tesseract-OCR\tessdata` with the one from
   https://github.com/tesseract-ocr/tessdata_best.
3. In `D:\kmc_rag`:
   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -e .[dev,embed]
   copy .env.example .env          # check TESSERACT_CMD
   docker compose up -d            # Postgres 17 + pgvector on localhost:5433
   kmc-rag init-db
   pytest                          # parser + chunking tests
   ```
   For a GPU (faster embeddings), install the CUDA build of PyTorch first:
   `pip install torch --index-url https://download.pytorch.org/whl/cu124`.

## Setup (Linux server, e.g. Ubuntu 24.04)

```bash
sudo apt install -y tesseract-ocr tesseract-ocr-nep python3-venv
python3 -m venv .venv && . .venv/bin/activate
pip install -e .[dev,server]
cp .env.example .env                       # TESSERACT_CMD empty, OCR_LANGS=nep
bash scripts/install_tessdata_best.sh     # better Nepali model into ./tessdata
docker compose up -d && kmc-rag init-db
```

## OCR notes

- Use `OCR_LANGS=nep` only. With `nep+eng`, Tesseract reads Nepali digits as Latin letters (`२०८३` → `RORR`).
  English words in notices still come through fine with the Nepali model.
- Images are converted to grayscale, small scans are upscaled about 2x, then denoised and binarised (Otsu) before OCR.
- PDFs whose text layer is mis-encoded (`महानगरपाǓलका`, `काय[पाǓलका`, Preeti gibberish) are detected and OCR'd page by page
  (at most `OCR_MAX_PAGES`, default 20).
- `.docx` attachments are read with python-docx. Other types (`.doc`, `.xls`) are marked `unsupported` so they don't block embedding.
- Re-process after changing OCR settings (this also deletes those notices' chunks so `embed` redoes them):
  ```bash
  kmc-rag extract --redo --only-method ocr        # all OCR results
  kmc-rag extract --redo --below-conf 75          # only weak ones
  kmc-rag extract --redo --only-method pdf-text   # re-check PDF text layers
  kmc-rag extract --redo --only-method failed
  kmc-rag embed
  ```

## Two-machine setup: server + Nitro worker

```
Ubuntu server (192.168.0.51, 4 GB)             Nitro laptop (GPU)
  Postgres + pgvector (Docker, :5433)  <──LAN──  kmc-rag worker
  daily: kmc-rag run --scrape-only                 claims new files in the server DB
  search / MCP server                              downloads them from KMC
                                                   OCR (Surya on GPU, or Tesseract)
                                                   embeds (bge-m3) -> writes chunks back
```

The server only scrapes. New attachments wait in the queue (`extracted_at IS NULL`) until the worker is online.
Files are claimed one batch at a time with `FOR UPDATE SKIP LOCKED`. A claim older than 30 minutes is treated as
abandoned, so if the laptop sleeps or leaves the network mid-batch those files are just picked up again.
While the server is unreachable the worker backs off (30 s up to 30 min) and keeps retrying.

**Server**
```bash
git pull && . .venv/bin/activate && pip install -e .[dev,server] && kmc-rag init-db   # adds the new columns
# let the Nitro connect (LAN only), and change the default DB password first
sudo ufw allow from 192.168.0.0/24 to any port 5433 proto tcp
# crontab -e:  0 7 * * *  cd /var/www/KMC-News && .venv/bin/kmc-rag run --scrape-only >> data/logs/cron.log 2>&1
```
`kmc-rag extract` still works on the server as a Tesseract fallback if the laptop is away for a long time.

**Nitro (Windows)**: `.env`
```
DATABASE_URL=postgresql://kmc:<password>@192.168.0.51:5433/kmc_rag
OCR_ENGINE=surya
EMBED_DEVICE=cpu            # leave the GPU to Surya's vLLM (or lower VLLM_GPU_MEMORY_UTILIZATION)
```
```powershell
pip install -e .[dev,embed,surya]
kmc-rag worker --once                 # drain the queue and exit
kmc-rag worker --redo-below-conf 70   # re-OCR weak Tesseract results with Surya
```

**Daily schedule (no always-on process).** The Nitro wakes up once a day, empties the queue and exits:
```powershell
powershell -ExecutionPolicy Bypass -File D:\kmc_rag\scripts\register_worker_task.ps1   # once
Start-ScheduledTask -TaskName "KMC-RAG worker"                                          # test run
```
It runs daily at 08:00, one hour after the server's 07:00 scrape, and also 10 minutes after you log on. If the laptop
was off at 08:00, it runs as soon as the laptop is back on. If Surya is the engine, `scripts/worker.ps1` starts Docker Desktop first.
It exits when the queue is empty, or straight away if the server can't be reached, for example when the laptop is away from home.
Logs go to `data\logs\worker-*.log`. Running `kmc-rag worker` without `--once` keeps it going and checks every 5 minutes instead.

### Surya on the Nitro

Surya 2.5 is a 689M-parameter OCR model. It runs as a small Python client, and the model itself runs in an inference server
that Surya starts on first use:
- **NVIDIA GPU (default):** vLLM in Docker. It needs Docker Desktop (WSL2 backend) with GPU support. Check with
  `docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi`. On a 4-6 GB card, set
  `VLLM_MAX_MODEL_LEN=8192` and `VLLM_GPU_MEMORY_UTILIZATION=0.7` in `.env`.
- **Fallback:** `SURYA_INFERENCE_BACKEND=llamacpp`, with a CUDA build of llama.cpp's `llama-server` on PATH.
- You can also start the server yourself and set `SURYA_INFERENCE_URL=http://127.0.0.1:PORT/v1`.

It is too heavy for the Celeron server (about 4 GB of RAM on its own and very slow on CPU), so keep Tesseract there.
Surya's Nepali score on its own benchmark is modest (61.6% pass rate), so measure it on KMC scans before switching.
The model weights are free for personal use, research and small startups. See Surya's license before commercial use.

## Measuring OCR (CER)

```bash
kmc-rag eval sample --n 15        # picks 15 scans from worst to best confidence -> eval/samples/
```
Open each `eval/samples/<id>.jpg` next to `<id>.gt.txt`. Correct the pre-filled text so it matches the notice exactly,
then delete the `# TODO` first line. Use `--blank` to type from scratch. Pre-filled text is faster, but it favours
Tesseract if you only skim it.
```bash
kmc-rag eval run --engine tesseract   # or surya, or db (text already stored)
kmc-rag eval run --engine surya --show
```
This prints CER (character error rate, length-weighted; whitespace is ignored) and date recall. Dates like
`२०८३/०८/२०` are counted as found only if the engine got all their digits right. Results are saved to `eval/results/*.csv`.
The ground-truth `.gt.txt` and `.json` files are committed. Images are not committed and are re-downloaded when needed.

## Kathmandu business-law knowledge base

"Postgres for facts, vectors for knowledge". All of it lives in the server's Postgres (192.168.0.51).

| Table | Holds |
|---|---|
| `legal_document` | One row per law, bylaw, directive or standard: type, issuer (federal, province or KMC), hierarchy `level_rank`, BS year, **status** (`in_force`, `amended`, `superseded`, `repealed` or `unknown`) and how the status was decided |
| `legal_relation` | Links between laws: amends, replaces, repeals, implements. Each link is `auto` or `manual` |
| `legal_provision` | The citable units: preamble, chapter (परिच्छेद), section (दफा) and sub-section (उपदफा), and schedule (अनुसूची). Each has `effective_to` and `superseded_by` |
| `legal_rule` | Numbers found in provisions, such as `३ फिट`, `रु. ५,०००` or `आषाढ मसान्तभित्र`. Each has a topic (signboard, building ...), an attribute (height, fee, fine ...) and the **verbatim sentence** it came from |
| `chunks` | Vectors (bge-m3), one per section, or per sub-section when a section is long. Each links to its provision and law |

**Pipeline.** The server runs `kmc-rag law scrape` weekly. It walks the 10 KMC law-library categories (about 270 items);
each item is an ordinary KMC notice page with a PDF. The Nitro worker then handles the rest:
- **Extract:** PDFs set in Preeti or Kantipur are converted to Unicode span by span (npttf2utf). Mixed files only convert
  the legacy-font parts. Only image-only scans are OCR'd.
- **Parse:** `law parse` splits each law into provisions, pulls out numeric rules and links versions.
- **Embed:** the provisions are embedded with bge-m3.

**Precedence.** Retrieval excludes `superseded` and `repealed` text by default. Pass `--include-superseded` to see what changed.
- **Automatic:** among laws with the same issuer, type and base title, the newer year `replaces` the older one, and
  the older one's provisions get `effective_to`. A title like "<X> लाई संशोधन गर्न बनेको ऐन" `amends` X, and X becomes `amended`.
- **Repeals:** a law's repeal section ("खारेजी": "... ऐन, २०५५ खारेज गरिएको छ") marks the named older law `repealed`.
  A short curated list (`KNOWN_REPEALS` in `laws.py`) covers federal repeals the KMC library does not show, such as
  स्थानीय स्वायत्त शासन ऐन, २०५५ (repealed by स्थानीय सरकार सञ्चालन ऐन, २०७४) and खाद्य ऐन, २०२३ (repealed by खाद्य
  स्वच्छता तथा गुणस्तर ऐन, २०८१). Unprefixed acts from before 2074 are classified as federal (rank 20), not KMC.
  With `--include-superseded`, old text ranks at half its score and carries a REPEALED/SUPERSEDED warning plus `replaced_by`.
- **Annual acts:** KMC's आर्थिक ऐन (and विनियोजन ऐन) is re-issued every fiscal year under changing titles. Each year's act
  replaces the previous one, so `कामपा आर्थिक ऐन २०७८` becomes `superseded` once the २०७९/२०८० act is in the library.
- **Duplicates:** when KMC publishes the same law twice (two pages, or the same PDF under two URLs), only one copy is
  kept. The other gets status `duplicate` and loses its provisions and chunks. Search also drops repeated text.
- **Existing data:** `kmc-rag law refresh` re-classifies, removes duplicates and re-links versions and repeals. It does no
  OCR or embedding, so it is safe to run on the server.
- **Manual decisions always win:**
  ```bash
  kmc-rag law list
  kmc-rag law relate 41 replaces 17 --note "Food Hygiene and Quality Act 2081 replaced Food Act 2023"
  kmc-rag law status 17 repealed --note "checked on lawcommission.gov.np 2026-12-11"
  kmc-rag law rules --topic signboard
  ```

**Hybrid search.** Results are fused (reciprocal rank fusion) from two rankings:
- **Vector:** bge-m3 similarity.
- **Keyword:** Postgres full-text with the `simple` config, which keeps Devanagari words whole, plus a large bonus for the
  exact phrase. This means an exact match no longer drops to 4th or 5th place.

```bash
kmc-rag search "साइनबोर्डको उचाइ" --scope laws
```

### Questions on the server (query embeddings)

Documents are embedded once on the Nitro. Every **question** has to be embedded with the same model when it's asked.
The Nitro isn't always on, so the server does this with the **int8 ONNX export of bge-m3** (`Xenova/bge-m3`,
`onnx/model_int8.onnx`, ~570 MB). It runs on onnxruntime with no PyTorch, so it fits the 4 GB Celeron. The
vectors land in the same space as the stored fp32 bge-m3 vectors. Int8 changes them very slightly, and
`query-model check` measures how much.

- The model is first loaded in a child process. If it can't run on this CPU, search falls back to keyword-only, and the
  MCP service stays up instead of crashing.
- `QUERY_EMBEDDER=off` gives keyword-only search on purpose.

```bash
# server
pip install -e .[dev,server]
kmc-rag query-model download
kmc-rag query-model bench         # load time, seconds per question, peak RAM
# Nitro (has both models)
kmc-rag query-model download
kmc-rag query-model check         # cosine of int8 vs fp32 vectors: expect about 0.98 or higher
```

### Always-on MCP server (on 192.168.0.51)

```bash
bash deploy/install_server.sh     # systemd kmc-mcp.service on :8765, plus cron: notices daily 07:00, laws Sunday 06:00
journalctl -u kmc-mcp -f
```
Tools: `ask_business_rule`, `search_kmc`, `list_rules`, `get_law` and `latest_kmc_notices`. The server's instructions tell
the model to cite law and section, quote numbers verbatim, show the law's status and any OCR warning, and end with
"not legal advice".

The endpoint is `http://192.168.0.51:8765/mcp`, open on the LAN only (ufw), with no login. To connect Claude Desktop on the
Nitro, use the `mcp-remote` bridge (needs Node.js):
```json
{ "mcpServers": { "kmc-knowledge": {
    "command": "npx", "args": ["-y", "mcp-remote", "http://192.168.0.51:8765/mcp", "--allow-http"] } } }
```

## Usage

```powershell
kmc-rag scrape --max-pages 2     # try it on the newest 40 notices first
kmc-rag extract                  # OCR / PDF text
kmc-rag embed                    # first time downloads bge-m3 (~2.3 GB)
kmc-rag latest --days 1          # what was published today
kmc-rag search "फोहोर व्यवस्थापन" --since-days 30
kmc-rag search "road construction tender" -k 5

kmc-rag run                      # scrape + extract + embed (what the daily job runs)
```

Check OCR quality before embedding everything:
```sql
SELECT left(text, 300), ocr_conf FROM attachments ORDER BY ocr_conf NULLS FIRST LIMIT 20;
```
Then `kmc-rag embed --min-conf 40` to skip unreadable scans (their titles are still indexed).

### Daily schedule

Task Scheduler → Create Basic Task → Daily, 7:00 → Start a program:
`powershell.exe` with arguments `-ExecutionPolicy Bypass -File D:\kmc_rag\scripts\daily.ps1`.
Docker Desktop must be running (enable "Start Docker Desktop when you sign in").

### MCP server (Claude Desktop)

Add to `%APPDATA%\Claude\claude_desktop_config.json`:
```json
{
  "mcpServers": {
    "kmc-notices": {
      "command": "D:\\kmc_rag\\.venv\\Scripts\\python.exe",
      "args": ["-m", "kmc_rag.mcp_server"],
      "cwd": "D:\\kmc_rag"
    }
  }
}
```
Tools: `latest_kmc_notices(days, limit)` and `search_kmc_notices(query, k, since_days)`. Every result carries the
source URL and publish time so answers can cite the original notice.

## Design notes

- **Incremental:** `notices.url` is unique; listing pages are walked newest-first and the crawl stops at the first page with
  nothing new. Only notices without chunks are embedded.
- **Citations:** each chunk stores `source_url` and `published_at`; each chunk is prefixed with the notice title, office and
  BS date so it makes sense on its own.
- **Nepali text:** Tesseract `nep` outputs Unicode Devanagari directly. Legacy-font (Preeti) PDFs are detected and OCR'd instead of
  trusting their broken text layer. The OCR step fixes `|` misread as the danda `।`.
- **Embeddings:** `BAAI/bge-m3` (1024-d, multilingual, handles Nepali and English queries). Change `EMBED_MODEL` and `EMBED_DIM` and the
  `vector(1024)` column together.

## Roadmap

- Compare more OCR engines with `kmc-rag eval` (PaddleOCR, a vision LLM)
- Query embeddings on the server: bge-m3 needs ~2.3 GB RAM; consider a small CPU model for queries only if
  memory is tight (it must match the model used for the stored chunks)
- BS ↔ AD date handling for date-range questions
- Hybrid search (Postgres full-text + vector) and a reranker
- More sources: OPMCM cabinet decisions (WordPress), Nepal Gazette (rajpatra.dop.gov.np), ministries

**Reranking.** Fused candidates are re-scored before the top k are returned (`RERANKER` in `.env`):
- `heuristic` (default): needs no model and takes about 0 ms. Chunks get lower scores for low text quality (many one- or
  two-word lines, words split by OCR) and higher scores when they actually contain the question's words. An OCR'd form
  that only matched on the vector side drops below real provisions. Each result shows `rerank: {quality, coverage}`.
- `onnx`: adds the bge-reranker-v2-m3 cross-encoder (int8, about 570 MB) on the top `RERANK_TOP` candidates. Export it on
  the Nitro with `kmc-rag reranker export`, copy `models/bge-reranker-onnx/` to the server, then run `kmc-rag reranker bench`.
  On a 2-core Celeron it is likely too slow. If one search exceeds `RERANK_BUDGET_MS`, it switches itself off until
  restart. A missing or broken model falls back to `heuristic`.
