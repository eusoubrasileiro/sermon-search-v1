# sermon-search v1: original hand-written version (2024–2025), kept as is

Full-text search over the transcribed sermon archive of Igreja Presbiteriana Peregrinos (Portuguese). Ask a question in plain words and get back the passages where it was preached, with links to the sermon on SoundCloud and Spotify.

**I (André L Ferreira) wrote this version by hand.** The history in this repository runs from the first commit (2024-11-09) to the last one (2025-05-04) and has not been edited since, except that a Spotify API key committed by mistake was replaced with `***REMOVED***`; the key has also been revoked. The current version, [sermon-search](https://github.com/eusoubrasileiro/sermon-search), is a rewrite built with AI coding agents to my specs and quality gates.

![Search page with results](docs/screenshots/results.png)

## How it worked

- **Transcription.** The audio comes from the church's SoundCloud through yt-dlp. It is cleaned with ffmpeg (loudness normalization, denoise, 150 Hz high-pass, 16 kHz mono), then transcribed with WhisperX `large-v3` (float16 on CUDA) and force-aligned. The first runs used whisper.cpp. (`sermons_ai/transcribex.py`, `transcribex_worker.py`)
- **Cleanup and metadata.** spaCy and LanguageTool repair the punctuation and sentence breaks that Whisper loses. rapidfuzz matches preacher names. Episode metadata comes from SoundCloud and Spotify. (`sermons_ai/doc_preproc.py`, `metadata.py`, `challenges/`)
- **Chunking and embeddings.** Each sermon is split into chunks of about 200 words with a 30-word overlap, and each chunk is embedded with `paraphrase-multilingual-MiniLM-L12-v2`. (`sermons_ai/doc_embedder.py`)
- **Hybrid search.** The search is a Haystack 2.x `Pipeline` (`queryserver/main.py`):
  - BM25 (`InMemoryBM25Retriever`, top 30) and embedding retrieval (`InMemoryEmbeddingRetriever`, top 30) run side by side;
  - their results are merged with `DocumentJoiner(join_mode="reciprocal_rank_fusion")`;
  - a cross-encoder reranks the merged list (`TransformersSimilarityRanker` with `BAAI/bge-reranker-v2-m3`).
- **Serving.** A small aiohttp server with one HTML page (`queryserver/index.html`), behind nginx and systemd (`querysermons.conf`, `querysermons.service`).
- **Notebooks.** The retrieval and the cleanup were designed and tested in Jupyter first. A second hybrid design with LlamaIndex and Milvus (BM25 sparse plus dense vectors, RRF, BGE reranker) was tried there too.

## Where it ran

It was self-hosted on my own notebook. The embeddings and the cross-encoder ran on its consumer GPU (a GTX 1060 6 GB), fused with BM25 for the lexical half, and the site was served at `ipp-sermons.talvez.site`. It was live for about two to three months, and the church members used it and liked it. I took it down when I needed the notebook back.

## Screenshots

These were taken on 2026-12-01 from a local run of this code: the same aiohttp server, HTML page, Haystack pipeline and models, on CPU. The index held a sample of 40 transcribed sermons, cut into plain 200-word chunks instead of the spaCy chunker. The only code changes for the run were the data path and `cuda:0` → `cpu`; neither change is committed.

| Empty page | Results | Phone width |
|---|---|---|
| ![Empty search page](docs/screenshots/empty.png) | ![Search results](docs/screenshots/results.png) | ![Phone width](docs/screenshots/mobile.png) |

## License and content

The code is MIT (`LICENSE`). The sermons belong to Igreja Presbiteriana Peregrinos and are published on the church's SoundCloud and Spotify channels.

The original 2024 README is kept as [`README-2024.md`](README-2024.md).
