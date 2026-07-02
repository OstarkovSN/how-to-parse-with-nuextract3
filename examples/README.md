# Example

`sample_page.png` — one real page from the Nornickel Task-2 public benchmark
corpus (a course-overview slide, table/figure dense, mixed Russian text).

Both outputs below were produced live against `numind/NuExtract3` on vLLM
(A10 GPU), using the client in `../client/parse_document.py`:

| File | Command | Latency |
|---|---|---|
| `sample_page.markdown.md` | `--mode markdown` | ~17 s |
| `sample_page.template.json` | `--mode template --template ../client/templates/extraction_template.json` | ~4 s |

Markdown mode transcribes the whole page (including `<figure>` blocks with
generated alt-text). Template mode returns JSON matching the supplied schema —
note it correctly pulled the title, the three authors, and numeric figures
(course duration 4.17 h, rating 4.9) straight from the page image.
