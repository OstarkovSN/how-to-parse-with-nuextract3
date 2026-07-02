# How to parse a document with NuExtract3

A minimal, reproducible pipeline for turning documents (PDFs, scans, images)
into either **Markdown transcriptions** or **structured JSON** using
[`numind/NuExtract3`](https://huggingface.co/numind/NuExtract3) served on
[vLLM](https://docs.vllm.ai/).

NuExtract3 is a ~4B-parameter Qwen3-VL multimodal model: it reads a **rendered
image of each page** (not the extracted text), so it works equally on
born-digital and scanned documents, and it understands tables, figures, and
layout.

## Two modes

| Mode | What you get | How it's triggered |
|---|---|---|
| **markdown** | Faithful full-page transcription (tables as Markdown tables) | `chat_template_kwargs = {"mode": "markdown"}` |
| **template** | JSON matching a schema you supply | `chat_template_kwargs = {"template": "<schema json>"}` |

Both come from NuExtract3's custom processor (`apply_chat_template(mode=… / template=…)`).
vLLM's OpenAI server forwards those keyword arguments via the request field
`chat_template_kwargs`, so no custom prompt-building is needed on the client.

## 1. Rent a GPU

NuExtract3 needs **≥16 GB VRAM on an Ampere-or-newer GPU** (for bf16 +
FlashAttention-2). On [immers.cloud](https://immers.cloud) the choices are:

| Use case | Flavor | GPU | $/hr | Notes |
|---|---|---|---|---|
| **Dev / single doc / this how-to** | `teslaa10-1.4.16.60` | 1× A10 24 GB | **$0.41** | smallest that fits; what this repo was verified on |
| **Production batch (recommended)** | `rtx4090-4.16.128.160` ×N VMs | 4× 4090 24 GB each | $0.93/GPU | Ada, ~2× A10 throughput/GPU, big batch headroom |
| Alt production | `rtx3090-4.64.128.960` ×N | 4× 3090 24 GB | $0.75/GPU | Ampere; ~1.4× A10/GPU |
| ❌ Avoid | 3080 (10 GB) / 2080Ti (11 GB) | — | — | VRAM starves the vision prefill; Turing has no bf16/FA2 |

Throughput is roughly **linear in total GPU count** (cost/page ≈ fixed by
GPU-hours; GPU count sets wall-clock). Run a ~30-min calibration on one card
before committing a fleet. A single A10 processes on the order of a few hundred
pages/hour depending on page density.

## 2. Serve NuExtract3 on vLLM

On the GPU VM:

```bash
# copy serve/serve_vllm.sh to the VM, then:
bash serve_vllm.sh            # installs vllm + torchvision on first run, then serves
```

Or manually:

```bash
uv venv ~/vllm-env --python 3.12
uv pip install --python ~/vllm-env/bin/python vllm torchvision   # torchvision is REQUIRED
~/vllm-env/bin/vllm serve numind/NuExtract3 \
    --trust-remote-code --dtype bfloat16 \
    --port 8000 --max-model-len 8192 --limit-mm-per-prompt '{"image": 1}'
```

The server exposes an OpenAI-compatible API at `http://<vm-ip>:8000/v1`.
First boot downloads the model (~8 GB) from HuggingFace.

> **torchvision is required** — NuExtract3's Qwen3-VL processor imports it at
> load time; without it `--trust-remote-code` fails with an ImportError.

## 3. Parse a document

From any machine that can reach the server:

```bash
pip install click pymupdf requests   # or: uv pip install -r client/requirements.txt

# Markdown transcription of a whole PDF
python client/parse_document.py mydoc.pdf \
    --mode markdown \
    --base-url http://<vm-ip>:8000/v1 \
    --out mydoc.md

# Structured JSON extraction, first page only
python client/parse_document.py mydoc.pdf \
    --mode template \
    --template client/templates/extraction_template.json \
    --pages 0 \
    --base-url http://<vm-ip>:8000/v1 \
    --out mydoc.json
```

The client renders each page to PNG with PyMuPDF, base64-embeds it, and calls
the vLLM endpoint. See `client/parse_document.py --help` for all options
(`--pages 0-4`, `--dpi`, `--max-tokens`, …).

### Writing a template

A NuExtract3 template is a JSON skeleton where leaf values are **type hints**
(`"verbatim"`, `"number"`, `"date-time"`, …) and arrays denote repeated
records. See `client/templates/extraction_template.json` for a worked example.

## 4. ⚠️ Tear down the GPU when done

immers bills by the hour. **Do not leave the VM running.** From the
coordination host:

```bash
python scripts/provision_immers.py teardown
python scripts/provision_immers.py status   # confirm it's gone
```

## Repo layout

```
serve/serve_vllm.sh              # install + launch vLLM on the GPU VM
client/parse_document.py         # click CLI: PDF/image -> markdown or JSON
client/templates/                # example extraction schema
client/requirements.txt          # client deps
examples/                        # sample input + expected output
```
