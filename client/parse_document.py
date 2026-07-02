"""Parse a document with NuExtract3 served on vLLM.

Renders each page of a PDF (or a single image) to a PNG, sends it to a vLLM
OpenAI-compatible endpoint serving ``numind/NuExtract3``, and returns either a
Markdown transcription or a structured JSON extraction.

NuExtract3 has two modes, both driven by its custom processor's
``apply_chat_template`` call. vLLM exposes those keyword arguments through the
request field ``chat_template_kwargs``:

  * markdown mode  -> chat_template_kwargs = {"mode": "markdown"}
  * template mode  -> chat_template_kwargs = {"template": "<json schema string>"}

``enable_thinking`` is forced off for deterministic, low-latency extraction
(mirrors the verified transformers recipe: markdown ~18 s, template ~12 s on an
A10, greedy decode).

Example
-------
    # markdown transcription of a whole PDF
    python parse_document.py doc.pdf --mode markdown --base-url http://<vm-ip>:8000/v1

    # structured extraction, first page only, with a schema
    python parse_document.py doc.pdf --mode template \
        --template templates/extraction_template.json --pages 0
"""
import base64
import json
import logging
import sys
from pathlib import Path

import click
import fitz  # PyMuPDF
import requests

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("parse_document")

MODEL = "numind/NuExtract3"
# 150 DPI keeps born-digital pages legible for the vision encoder without
# ballooning the image past what the processor downsamples to anyway.
RENDER_DPI = 150
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def render_pdf_page(doc: "fitz.Document", index: int, dpi: int) -> bytes:
    """Render one PDF page to PNG bytes."""
    page = doc.load_page(index)
    pix = page.get_pixmap(dpi=dpi)
    return pix.tobytes("png")


def page_images(path: Path, pages: str, dpi: int):
    """Yield (page_index, png_bytes) for the requested pages of a PDF or image.

    ``pages`` is a comma/dash spec ("0", "0,2,5", "0-4") or "all".
    """
    if path.suffix.lower() in IMAGE_EXT:
        yield 0, path.read_bytes()
        return
    if path.suffix.lower() != ".pdf":
        raise click.ClickException(f"unsupported input type: {path.suffix}")

    with fitz.open(path) as doc:
        n = doc.page_count
        wanted = _parse_pages(pages, n)
        for i in wanted:
            yield i, render_pdf_page(doc, i, dpi)


def _parse_pages(spec: str, n: int) -> list[int]:
    """Turn a page spec into a sorted list of 0-based indices, clamped to [0, n)."""
    if spec.strip().lower() == "all":
        return list(range(n))
    out: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return sorted(i for i in out if 0 <= i < n)


def build_payload(png: bytes, mode: str, template_json: str | None, max_tokens: int) -> dict:
    """Build the vLLM /v1/chat/completions request body for one page image."""
    b64 = base64.b64encode(png).decode("ascii")
    # NuExtract3 modes are selected via the processor kwargs, forwarded by vLLM.
    if mode == "markdown":
        ct_kwargs = {"mode": "markdown", "enable_thinking": False}
    else:  # template
        ct_kwargs = {"template": template_json, "enable_thinking": False}
    return {
        "model": MODEL,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}
                ],
            }
        ],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "chat_template_kwargs": ct_kwargs,
    }


def call_vllm(base_url: str, payload: dict, timeout: int) -> str:
    """POST to the vLLM endpoint and return the assistant message content."""
    url = base_url.rstrip("/") + "/chat/completions"
    resp = requests.post(url, json=payload, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    return data["choices"][0]["message"]["content"]


@click.command()
@click.argument("input_path", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--mode", type=click.Choice(["markdown", "template"]), default="markdown",
              help="markdown = full-page transcription; template = structured JSON extraction.")
@click.option("--template", "template_path", type=click.Path(exists=True, dir_okay=False, path_type=Path),
              default=None, help="JSON schema file (required for --mode template).")
@click.option("--base-url", default="http://localhost:8000/v1", show_default=True,
              help="vLLM OpenAI-compatible base URL.")
@click.option("--pages", default="all", show_default=True,
              help='Which PDF pages: "all", "0", "0,2,5", or "0-4".')
@click.option("--dpi", default=RENDER_DPI, show_default=True, help="PDF render DPI.")
@click.option("--max-tokens", default=2048, show_default=True)
@click.option("--timeout", default=180, show_default=True, help="Per-request timeout (s).")
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), default=None,
              help="Write result here instead of stdout (.md for markdown, .json for template).")
def main(input_path, mode, template_path, base_url, pages, dpi, max_tokens, timeout, out):
    """Parse INPUT_PATH (a PDF or image) with NuExtract3 on vLLM."""
    template_json = None
    if mode == "template":
        if template_path is None:
            raise click.ClickException("--mode template requires --template <schema.json>")
        # Load + re-dump to validate JSON and normalize whitespace.
        template_json = json.dumps(json.loads(template_path.read_text()))

    results: list[dict] = []
    markdown_parts: list[str] = []
    for idx, png in page_images(input_path, pages, dpi):
        log.info("page %d: rendered %d bytes, calling vLLM (%s mode)", idx, len(png), mode)
        payload = build_payload(png, mode, template_json, max_tokens)
        content = call_vllm(base_url, payload, timeout)
        if mode == "markdown":
            markdown_parts.append(f"<!-- page {idx} -->\n{content}")
        else:
            try:
                parsed = json.loads(content)
            except json.JSONDecodeError:
                log.warning("page %d: model output was not valid JSON; keeping raw string", idx)
                parsed = {"_raw": content}
            results.append({"page": idx, "data": parsed})
        log.info("page %d: done (%d chars)", idx, len(content))

    if mode == "markdown":
        output = "\n\n".join(markdown_parts)
    else:
        output = json.dumps(results, ensure_ascii=False, indent=2)

    if out:
        out.write_text(output)
        log.info("wrote %s", out)
    else:
        click.echo(output)


if __name__ == "__main__":
    try:
        main()
    except requests.HTTPError as exc:
        log.error("vLLM returned an error: %s\n%s", exc, getattr(exc.response, "text", ""))
        sys.exit(1)
