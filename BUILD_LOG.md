# Ocean RAG: build log

A running record of the problems hit while building this project and how each was solved.
Each entry: the problem, how it was detected, the root cause, the fix, the alternatives considered, and the result.
Useful for explaining the build process (LinkedIn posts, interviews, README).

---

## 1. Chunks were silently truncated by the embedding model (2026-12-09)

**Stage:** Step 3, embedding (`rag-lab.ipynb`, TODO 19)

**Problem.** 25 of the 211 chunks were longer than the embedding model can read. `all-MiniLM-L6-v2` reads at most 256 tokens (`max_seq_length`); the longest chunk was 334 tokens. `sentence-transformers` raises no error: it keeps the first 256 tokens and drops the rest, so the tail of those chunks never influenced their vectors. A question about that tail text could not retrieve the chunk, even though the text was stored and would be shown to the LLM.

**How it was detected.** Before embedding, a check counted each chunk's tokens with the model's own tokenizer and compared against `model.max_seq_length`:
`tokens per chunk: max 334, limit 256, chunks over the limit: 25`.
Lesson: verify assumptions between pipeline stages explicitly; this bug would never show up as an error, only as slightly worse retrieval.

**Root cause.** Chunks were sized in **characters** (800 chars, 100 overlap), but the model's limit is in **tokens**. The "~4 characters per token" rule only holds for plain English prose. Scientific papers are full of numbers, DOIs, units, author lists and symbols, which the WordPiece tokenizer splits into many small pieces, so some 800-character chunks became 300+ tokens.

**Fix.** Token-based chunking with the model's own tokenizer (`chunk_text_tokens`):
- windows of 200 tokens (+2 special tokens `[CLS]`/`[SEP]` = 202, safely under 256), 30-token overlap;
- cut the original text using the tokenizer's `offset_mapping` instead of decoding tokens (the tokenizer is lowercase-only, so decoding would lose capitals and spacing);
- snap chunk edges to word boundaries using `word_ids()`, so a word split into sub-tokens (`sal` + `##inity`) is never cut in half.

**Alternatives considered.**
| Option | Why not (for now) |
|---|---|
| Shrink character chunks (e.g. 600) | Still a guess; number-heavy pages can still overflow, normal pages get needlessly small chunks |
| Longer-context embedding model (bge-m3, nomic-embed-text: 512-8,192 tokens) | Slower on CPU; long chunks mix several topics into one vector, which can hurt retrieval. Worth testing once evaluation exists |
| Accept truncation | Silently loses text from ~12% of chunks |

Token-based chunking was chosen because it fixes the cause (measuring in the wrong unit) and guarantees the limit by construction, and it keeps working with new PDFs or a different model since the limit comes from the model's tokenizer.

**Result.** 54 pages -> 221 chunks; tokens per chunk min 33, avg 181, max 202; **0 chunks over the 256 limit** (before: 211 chunks, 25 over).
