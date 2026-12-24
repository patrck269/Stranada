# Glimmer runner

Build the standalone CMake project one level above this directory. Keep
`tp_probe` beside `glimmer_runner` for peer access detection. CUDA ordinals
refer to the devices visible to the process.

## Plan mode

Run `build/glimmer_runner MODEL_ROOT PLAN.txt`. Each non-comment line is
`topology mode precision wire max_tokens token_file`. Whitespace separates
the fields. The token file contains integer IDs as a flat JSON array or
whitespace-separated text. Example plans for each device count follow.

```text
1 graph a8 fp32 1024 input.json
2 graph mix bf16 1024 input.json
4 graph mix bf16 1024 input.json
```

For multi-GPU plans set `GLIMMER_DRAFT_TP=2`. The equivalent single-case
invocation is `build/glimmer_runner MODEL_ROOT 1 graph a8 fp32 1024 input.json`.
Use `serial` instead of `graph` for single-token target decoding. Plan mode
keeps its original minimum of two output tokens. In both modes the graph
captures one round per device and may be recaptured as the context grows.

## Resident mode

```sh
build/glimmer_runner MODEL_ROOT --serve-stdio --gpus 1 --capacity 12288
```

The runner first verifies and packs the weights, then emits a JSON ready
record. Send a single object per line on stdin. For example, the following
is a transport check with a beginning-of-text token. Use the Python
frontend for chat formatting.

```json
{"ids":[200000],"max_tokens":16}
```

Every response is a JSON line. A successful line includes the generated
`ids`, input length `n`, `setup_s`, `pp_s`, decode `seconds`, `rounds`,
`ms` per round, `tok_s`, and total `wall_s`. Decode timing excludes the
first token. Statistics exclude the initial weight load. Invalid input
returns an error object. An inference failure exits the process. Diagnostics
go to stderr. Send a line containing `QUIT` between requests or close stdin to release all ranks.

A request may start with a number, `{"id":7,"ids":...`. Every line about it
then carries `"id":7`, and replies name it: `next 7`, `stop 7`. With
`--slots 2` (one GPU) two requests run at the same time, each with the full
`--capacity`; further ones wait in order, and every request needs an id. The
runner reads stdin while it generates. When both slots decode, one pass of the
target serves both (`joint_rounds`): on an RTX 3090 about 1.2 to 1.3 times the
speed of taking turns. While one slot still reads its prompt, the GPU time is
split evenly between them. Neither changes a token: each reply equals the one
the request gets alone. A client that answers slowly delays only its own slot.
`stop` also ends a request whose prompt is still being read; the final line
then has no ids, and the part already read is kept for a retry. A second slot
costs its global KV (4160 bytes per position) plus about 150 MiB.

Use 1 to 16384 output tokens. Input length plus the output budget plus
16 speculative slots must fit the configured capacity. Use `--capacity`
or `--max-context` (32 to 1048576, default 12288). Above 32768 the runner uses
the tiled global attention fallback and checks free VRAM on each device
before allocating the split workspace. If startup fails, choose a smaller
capacity. A single RTX 3090 ran a 36864-token input at capacity 65536.
This checks allocation and execution, not long-context answer quality.
At capacity 524288 with `GLIMMER_PREFILL=128 GLIMMER_CHUNK=1024` an RTX 3090
recalled three codes from the start of 207083-token and 414283-token prompts
(prefill 248 s and 756 s); longer prompts are untested.

The image encoder keeps its weights on the GPU in their stored 4-bit and 8-bit
form and expands one matrix at a time: about 3.0 GiB held after a 4096-token
image, with the same output bytes as expanded weights. `--vision-preload` loads
it at startup and keeps its working memory, so a later image cannot find the
card full.

On one rank with the default 512-row prefill and 256-token chunks, global KV
uses 4160 bytes per capacity slot (13 layers, two heads, K and V, 80 bytes
each). The attention workspace uses 8519680 bytes per split (512 rows, 32
heads, 520 bytes per partial), with `ceil(max(capacity, 2432) / 256)` splits.
With `GLIMMER_PREFILL=128` and more than 32768 positions it holds 32 rows, and
contexts that need more take the rows of a block in turns.
At capacities up to 32768 the decoded K/V buffers also use 1024 bytes per slot.
The prompt ID buffer adds four bytes per slot. These figures exclude the
weights, fixed rings, other scratch, graphs and the optional image encoder.

Supply the full history for each request. The runner keeps several earlier
prompts in host RAM, picks the one with the longest common prefix, by token
IDs and image rows, and continues from there. At least one input token always
runs to recover next-token logits. Every completed 2048-token window of a
prompt is copied to a host page: local target KV, draft KV and global KV,
about 64 KiB per token on one rank. Speculative and generated rows are left
out. A switch uploads the last 2048 local rows and the global rows the card
does not already hold, about 0.4 GB per 100,000 tokens.

Prompts with a common prefix share its pages. A prompt that continues an
earlier one replaces it, unless 1024 or more tokens of the old one would be
lost; prompts under 1024 tokens are kept only until the next request.
`GLIMMER_PARK_MIB` (default 32768) limits the host pages and image rows, least
recently used prompts first. The running prompt always keeps its own pages,
also above the limit. If host memory runs out, earlier prompts are dropped and
the request goes on. Use `"reuse":false` for a cold pass. The resulting prompt
still becomes a cache entry. `cached_tokens` reports the match used,
`restored_tokens` the part uploaded from host pages, `parked` and `parked_mib`
the prompts and memory held. `setup_s` includes restoration, `pp_s` includes
new snapshots.

The following JSON fields are optional.

- `temperature` defaults to 0 (greedy DFlash-2). Positive values through
  2 switch to serial target decoding. The host samples from the complete
  soft-capped vocabulary across ranks. Filters are `top_k` (0 to vocabulary
  size), `min_p` (0 to 1), `top_p` (greater than 0 through 1), in that order.
  `seed` sets a per-request integer RNG seed.
- With `GLIMMER_SAMPLED_SPEC=1` in the runner's environment (single GPU
  only), sampled requests stay on the DFlash-2 graph. The host samples
  each verified row in order with the same sampler and RNG and accepts
  drafted tokens while they equal the sample. The first mismatch, an
  end token or the output limit ends the round. For a given seed the IDs
  equal the serial path's.
- `stream:true` sends a `{"delta":[...]}` line after the first token and
  each decode round, followed by the normal final record with all IDs.
  With `feedback:true` the runner waits for a line containing `next` or
  `stop` after **every** delta. The HTTP frontend uses feedback for stop
  strings and client disconnects. Drain the final record before the next request.
- For local parity tests, setting `GLIMMER_STDIO_LOGITS` to a writable file
  appends 202048 FP32 first-token scores per greedy request. Use a fresh
  file and disable this diagnostic for normal serving.

The [Python frontend](../glimmer_serve.py) renders tool definitions and
assistant/tool history with the installed chat template. The template
supports `low`, `medium`, `high` and `xhigh`. Recipient priming implements
`enable_thinking`. Self messages become `reasoning_content`, commentary and
user messages become `content`, and ATEM invocations become `tool_calls`.
The frontend accepts auto, none, required and named tool choices. It
runs `--slots` requests at a time, queues the rest and can stream SSE deltas while the model runs. See
the [HTTP examples](../../../../README.md#local-openai-compatible-api).

## Image prefill

For HTTP, pass user content parts of type `image_url` with an `image_url.url`
containing a base64 PNG, JPEG, or WebP data URL. Use `--vision-device auto`,
`gpu`, or `cpu`. Text-only requests do not load the image encoder. The frontend
uses the native template, expands each patch marker between the image start and
end tokens, and runs the packed 50-layer vision tower, adapter, projection and
perception RMS norm on demand. The CPU path computes in FP32 with BF16-rounded
weights. The GPU path uses BF16. Both send normalized BF16 rows to the runner.

For a direct stdio client include `image_rows` from 1 to 65536. The prompt
must contain exactly that many patch IDs (200092). Wait for the runner's
`{"image_bytes":N}` line, then write exactly N bytes with no delimiter:
6656 little-endian BF16 values per row, in prompt order. Do not send binary
data on a validation error. The rows stay in host memory; each rank uploads
the ones in the current prefill chunk and scatters them before the target.
The prefix match compares the row bytes as well as token IDs.
The frontend also keeps up to 1 GiB of encoded images in host memory; `prefix_cache: false`
disables KV reuse, not reuse of these independent image features.

## Optional projection

Both modes accept `--cvec FILE.gguf`, `--cvec-scale 1.0` and
`--cvec-layers 1:51`. Their environment equivalents are `GLIMMER_CVEC`,
`GLIMMER_CVEC_SCALE` and `GLIMMER_CVEC_LAYERS`. Explicit flags take
precedence. Settings stay fixed for the life of the process.

Use a little-endian GGUF v3 controlvector with 32-byte alignment and
51 contiguous F32 vectors of length 6656 named `direction.1` through
`direction.51`. The loader requires the architecture and layer count,
checks the optional model hint (`muse-glimmer`) and accepts string or
uint32 metadata. NCV1 files are unsupported.

The block index is zero-based. The inclusive range starts at index 1
(the second block). The host normalizes each direction once. For each
selected block the GPU computes `h -= scale * dot(h, v) * v` in FP32,
rounds to the BF16 residual format and recomputes the next normalized
input and quantization before the draft taps or final head. Each rank
uses the replicated residual after the existing sum. No extra transfer
is needed. With no vector or zero scale, no projection kernel is captured.
