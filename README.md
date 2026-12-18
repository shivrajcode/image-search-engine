# Image Search Engine

A self-hosted visual search engine in the spirit of Google Lens. Point it at your own images
(a product catalog, a photo library, a collection of designs) and search them by:

- **Image**: upload, drop or paste a photo to find the most similar catalog images.
- **Region**: drag a box over part of the photo to search for just that object.
- **Text**: describe what you want ("red running shoes") and get matching images.
- **Similar items**: from any result, jump to the images most like it.
- **The web, via Google Lens** (optional): matching pages, related Google searches, and for
  products a **Where to buy** list with store, price, stock and a Buy link.

Each image search also **recognizes** what the photo shows, as a ranked list of labels from a
vocabulary you can replace with your own categories.

Your catalog is searched locally. Web results come from Google Lens through
[SerpApi](https://serpapi.com/google-lens-api) and are enabled by setting an API key.

## How it works

```
             ┌────────────── ingest (UI, API or CLI) ──────────────┐
 image ──► validate & decode ──► CLIP image encoder ──► 512-d vector ──► SQLite (metadata + vector)
                                                                        └► in-memory vector index
 query image / region ──► CLIP image encoder ─┐
 query text ───────────► CLIP text encoder ───┴─► cosine similarity over the index ──► top-k results
                                              └─► similarity to label prompts ──► "Looks like" labels
```

- **Embeddings:** [OpenCLIP](https://github.com/mlfoundations/open_clip) `ViT-B-32`
  (`laion2b_s34b_b79k` weights) maps images and text into one vector space, which is what
  makes image→image, text→image and zero-shot recognition work with a single model.
  No external API is called; the model runs locally (CPU, CUDA or Apple MPS).
- **Index:** exact cosine-similarity search over a contiguous NumPy matrix, with no approximation
  and no extra services.
- **Storage:** SQLite holds metadata *and* each image's vector, so it is the single source of
  truth; the index is rebuilt from it at startup. Image files are stored under their SHA-256,
  which also deduplicates uploads.
- **Recognition:** zero-shot classification of the query vector against prompts of the form
  "a photo of a {label}." for every label in [`labels.txt`](image_search/labels.txt).

## Quick start

Requires Python 3.10–3.12.

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e .

# Index a folder of images (the model, ~600 MB, downloads on first run)
image-search ingest ~/Pictures/products --recursive

# Start the web UI and API on http://127.0.0.1:8000
image-search serve
```

You can also add images from the **Add images** tab in the UI.

### Catalog with titles and links

For a product catalog, ingest a CSV manifest so results show a title and link to the product page:

```csv
path,title,source_url,tags
shoes/pegasus-red.jpg,Nike Pegasus 41 (red),https://shop.example.com/p/123,shoes|running|red
bags/tote-black.png,Leather tote (black),https://shop.example.com/p/456,bags|leather
```

```bash
image-search ingest --manifest catalog.csv
```

Paths are relative to the CSV file. Metadata is recorded when an image is first indexed;
re-ingesting identical image bytes reports it as already indexed and leaves it unchanged.

## Web search and shopping links (Google Lens)

1. Create a [SerpApi](https://serpapi.com) account and copy your API key.
2. Put it in a `.env` file next to where you run the server (see `.env.example`), or in the
   environment:

   ```bash
   IMAGE_SEARCH_SERPAPI_API_KEY=your-key
   ```
3. Restart `image-search serve`. Image searches now also show **From the web**.

How it works: the query image, or the selected region, is re-encoded as a JPEG under 450 KB,
uploaded to SerpApi's Image API, and searched with `engine=google_lens`. Matches that Google
shows with a price are listed under **Where to buy**; the rest are **Visual matches**.

- **Cost:** each new web search uses one SerpApi search credit (and possibly the upload, see
  SerpApi's pricing). Repeating the same image and region within an hour is served from a local
  cache at no cost. Text searches and "Similar" never call the web.
- **Privacy:** query images are sent to SerpApi and Google. Images you add to your catalog are
  never sent.
- Prices, stock and stores are whatever Google Lens returns; not every product shows a price.

## Docker

```bash
docker build -t image-search-engine .
docker run -p 8000:8000 -v image-search-data:/data \
    -e IMAGE_SEARCH_SERPAPI_API_KEY=your-key image-search-engine   # key optional
docker exec -it <container> image-search ingest /data/incoming --recursive
```

The image uses CPU-only PyTorch and has the model weights baked in, so containers start offline.

## HTTP API

Interactive docs are served at `/docs`.

| Method & path | Purpose |
| --- | --- |
| `POST /api/search/image` | Multipart `file`; optional `k` and a region `crop_x`, `crop_y`, `crop_w`, `crop_h` (fractions 0–1). Returns `labels` and `results`. |
| `POST /api/search/web` | Multipart `file` and optional region. Google Lens results: `products` (with `price`), `pages`, `related`, `google_lens_url`. `503` when no SerpApi key is set, `502` when the provider fails. |
| `GET /api/search/text?q=…&k=…` | Text-to-image search. |
| `GET /api/images/{id}/similar?k=…` | Images similar to an indexed one. |
| `POST /api/images` | Multipart `file`; optional `title`, `source_url` (http/https), `tags` (comma-separated). `201` when added, `200` when it was already indexed. |
| `GET /api/images?offset=&limit=` | List the catalog, newest first. |
| `GET /api/images/{id}` · `DELETE /api/images/{id}` | Read or remove one image. |
| `GET /api/health` | Status, model, image count and whether web search is enabled. |

Each result carries a `score` (cosine similarity) and the image's `url` under `/files/`.

```bash
curl -F file=@query.jpg -F crop_x=0.1 -F crop_y=0.2 -F crop_w=0.4 -F crop_h=0.5 \
     http://127.0.0.1:8000/api/search/image
```

## CLI

| Command | Purpose |
| --- | --- |
| `image-search serve [--host H] [--port P]` | Run the UI and API. |
| `image-search ingest PATH… [--recursive] [--manifest CSV]` | Add files and folders (JPEG, PNG, WebP, GIF, BMP). |
| `image-search reindex` | Re-embed the whole catalog after changing the model. |

## Configuration

Environment variables (or a `.env` file):

| Variable | Default | Meaning |
| --- | --- | --- |
| `IMAGE_SEARCH_DATA_DIR` | `data` | Image files and `metadata.sqlite3`. |
| `IMAGE_SEARCH_CLIP_MODEL` | `ViT-B-32` | Any OpenCLIP architecture, e.g. `ViT-L-14` for higher accuracy. |
| `IMAGE_SEARCH_CLIP_PRETRAINED` | `laion2b_s34b_b79k` | Weights tag for that architecture. |
| `IMAGE_SEARCH_DEVICE` | `auto` | `auto`, `cpu`, `cuda` or `mps`. |
| `IMAGE_SEARCH_EMBED_BATCH_SIZE` | `32` | Images per forward pass during ingestion. |
| `IMAGE_SEARCH_LABELS_FILE` | built-in list | One label per line, for recognition. |
| `IMAGE_SEARCH_MAX_UPLOAD_BYTES` | `15728640` | Upload size limit (15 MiB). |
| `IMAGE_SEARCH_MAX_IMAGE_PIXELS` | `40000000` | Rejects decompression bombs. |
| `IMAGE_SEARCH_DEFAULT_TOP_K` / `MAX_TOP_K` | `24` / `100` | Result counts. |
| `IMAGE_SEARCH_RECOGNITION_TOP_K` | `5` | Labels returned per image search. |
| `IMAGE_SEARCH_SERPAPI_API_KEY` | unset | Enables web search through Google Lens. |
| `IMAGE_SEARCH_WEB_LANGUAGE` / `WEB_COUNTRY` | `en` / `us` | Language and country of web results (affects stores and currency). |
| `IMAGE_SEARCH_WEB_TIMEOUT_SECONDS` | `30` | Timeout for each SerpApi request. |

Changing the model makes stored vectors incompatible. The server then refuses to start until
you run `image-search reindex`, which re-embeds every stored image.

## Operating notes

- **Run one server process.** The index lives in memory, so every write must go through the
  same process. Scale reads by giving that process more CPU or a GPU, not more workers.
- **Capacity:** about 2 KB per image in SQLite and in RAM (with ViT-B-32); a million images is ~2 GB and tens of
  milliseconds per query on a modern CPU. Past that, swap the index for an approximate one
  (HNSW/IVF); `VectorIndex` is the only class to change.
- **No authentication.** The API can add and delete images. Expose it beyond localhost only
  behind a reverse proxy that handles authentication and TLS.
- Uploads are validated (format allow-list, size and pixel limits), and source URLs must be
  http(s).

## Development

```bash
pip install -e ".[dev]"
ruff check . && ruff format --check .
pytest                                            # fast suite, uses a fake embedder
IMAGE_SEARCH_RUN_MODEL_TESTS=1 pytest -m model    # end-to-end with the real CLIP model
```
