<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="app/host/public/brand/strata-lockup-dark.svg">
    <img src="app/host/public/brand/strata-lockup-light.svg" alt="Strata" width="340">
  </picture>
</p>

<h3 align="center">Run powerful AI on your own computer.</h3>
<p align="center">Chat, code and work with images, locally.</p>

<p align="center">
  <a href="#models">Models</a> · <a href="#install"><b>Install</b></a> ·
  <a href="#hardware">Hardware</a> · <a href="#tools">Tools</a> ·
  <a href="#help">Help</a> · <a href="#support-strata">Support</a>
</p>

<p align="center">
  <a href="https://github.com/Niko1221/Strata/releases/latest"><img src="https://img.shields.io/github/v/release/Niko1221/Strata?label=download&color=0ab887" alt="Download Strata"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/Niko1221/Strata" alt="MIT license"></a>
  <a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor-EA4AAA?logo=githubsponsors&logoColor=fff" alt="Sponsor Strata on GitHub Sponsors"></a>
  <a href="https://buymeacoffee.com/strataengine"><img src="https://img.shields.io/badge/Buy_me_a_coffee-FFDD00?logo=buymeacoffee&logoColor=000" alt="Support Strata on Buy Me a Coffee"></a>
</p>

<p align="center"><sub><b>English</b> · <a href="docs/lang/README.zh-CN.md">简体中文</a> · <a href="docs/lang/README.ja.md">日本語</a> · <a href="docs/lang/README.de.md">Deutsch</a> · <a href="docs/lang/README.fr.md">Français</a> · <a href="docs/lang/README.es.md">Español</a> · <a href="docs/lang/README.pt-BR.md">Português</a> · <a href="docs/lang/README.pl.md">Polski</a></sub></p>

> [!NOTE]
> **This is Stranada, a fork of Strata:** [`patrck269/Stranada`](https://github.com/patrck269/Stranada), forked from [`Niko1221/Strata`](https://github.com/Niko1221/Strata) and currently on upstream **v0.2.26** (engine 0.1.74). It adds a few local patches and a ready-made **refusal projection for Qwen4-35B-A3B**. See [About this fork](#about-this-fork); everything below it is upstream's README. Inside the code, the program is still called Strata.

## About this fork

### Why it was forked

This fork keeps patches a home server (an RTX 3090 Windows PC) needed that upstream either didn't have yet or didn't take. Each upstream release is merged in, and the patches are carried forward on top.

| Change | Why | Status |
|---|---|---|
| **Runtime refusal projection for Qwen4-35B-A3B** (`terminal/data/qwen4-refusal-projection/`) | Upstream ships a projection vector for Qwen3.8-Flash-Next only. This fork adds one fitted for Qwen4, plus the tool that fitted it | fork only |
| **Runtime refusal projection for NemoChonk-Nano-95B-A7B** (`--control-vector-scaled FILE[:SCALE]` on the `.strata` pack engine, `engine/src/nemochonk/ncx/`) | Upstream's Nano engine has no projection. This projects one direction out of every block's residual writes; the request field `"experimental_speed_projection": false` turns it off, as on Qwen4. It takes a GGUF control vector with one `direction.<n>` of 3,072 values, such as [Project Maya's](https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF) (not shipped here). RTX 3090, Compact pack, AdvBench test split: refusals 40/40 → 2/40 with thinking off and 20/20 → 1/20 with thinking high, none on 26 harmless prompts, Miata decode 79.3 → 76.1 tok/s. With no vector, or switched off, greedy output is identical to before | fork only |
| **`terminal/tools/refusal_fit.py`** and the `STRATA_CVEC_CAPTURE` read-out in `engine/src/kernels/cuda/cvec.cu` | Fits a refusal direction from the engine's own residuals, then evaluates it (refusal rate, coherence, KL, on/off switch, prompt path). Upstream has no fitting tool, and `--dump-layers` can't run on Qwen4's native GGUF path | fork only. The capture switch is off unless the env var is set |
| **Every Unsloth GGUF quant of Qwen4 as a build**: UD-IQ1_S to UD-Q8_K_XL and Q8_0, 22 in all (`strata_control/qwen4_family.py` and the tables that mirror it) | The quants above UD-Q4_K_XL keep the PLE table as Q5_1 or Q8_0, so shard 2 is per quant. UD-IQ1_S to UD-IQ2_XS needed GPU kernels for IQ1_S gate/up and IQ2_XXS / IQ2_XS / IQ2_S downs. BF16 is not offered: the CPU expert layer has no BF16 dot product | fork only |
| **Qwen4 MTP draft vocabulary** (`terminal/data/draft_vocab_qwen4_en.bin`, from [Basalt](https://github.com/jesdga95/basalt) PR #1263, MIT) | Setup puts the 40,282-token English/code subset into every Qwen4 GGUF build's MTP runtime, so each draft step scores 40K rows of the head instead of 248K. Verification still uses the whole head. With UD-IQ4_XS, Miata decode went up 4.8–5.4% on the RTX 3090 (65 MiB of VRAM) and 8–18% on an 8 GB RTX PRO 1000 Blackwell laptop; log16k decode went up 6.9–7.9% and 8–21% | fork only, all cards |
| **NVFP4 Qwen4 build for Blackwell** (`terminal/tools/nvfp4_local_pack.py`, the `NVFP4` build in `strata_control/qwen4_family.py`; RadixArk's checkpoint, Apache-2.0, after [Basalt](https://github.com/jesdga95/basalt) PR #1263, MIT) | Packs RadixArk's NVFP4 experts in Strata's format on the UD-IQ4_XS trunk. Setup offers it only when the first card is sm_120/sm_121; the FP4 kernels are compiled only into sm_120 builds, so other cards keep today's path. It is correct (works checks, log16k recall 3/3, refusal projection), but on the 8 GB laptop it is not faster: Miata decode is about 48 tok/s against 57 for UD-IQ4_XS. Pick UD-IQ4_XS there. The gap to Basalt (68.6) on that card is the host-side wait for experts in RAM, not the FP4 kernels | fork only, Blackwell only |
| **Sequential unbuffered expert-cache fill** (`engine/src/core/expert_source.cpp`) | Fills the RAM side of the expert cache in one sequential pass of unbuffered reads instead of a thread pool of mapped reads. On the 3090 box Flash-Next Q4 places 37 GiB in about 16 s | fork only |
| **One RoPE table per card** (`engine/src/core/session.cpp`) | Every session on a card borrows the first session's RoPE table instead of building its own: 256 MiB less VRAM per `--batch` slot at a 1M context, 64 MiB at 256K. Lossless (`--deterministic` greedy output byte-identical). RTX 3090, Qwen4 UD-IQ4_XS 4 × 1M: slot session 1.66 → 1.41 GiB, expert cache ~5,700 → ~6,300 slots. Opt-in, off by default: `STRATA_IDX_Q8=1` stores the indexer keys as int8 (0.49 GiB per 1M slot, but outputs move a little) and `STRATA_SEL_ROWS_CAP=1` caps the prompt score rows at 72 MiB (outputs past 256K move in the last bits) | fork only |
| **`STRATA_PARK_SKIP_SLOT_HELD=1`** (`engine/src/program/generate.cpp`, `slot_stands_for` in `engine/include/strata/program/batch_groups.hpp`) | With `--batch`, when the main session switches to another conversation, it no longer parks the one it held if a batch slot still holds it. The slot is parked when something overwrites it, and at the flush before a stop, so the conversation cache and the SSD tier still get it. On the 8 GB laptop Duo (2 slots, Qwen4 UD-IQ4_XS, `STRATA_SLOT_COPY_DIRECT=1`), with another conversation decoding in the other slot, an agent turn at 128K went from 4.2 s to 1.8 s to first token, and from 9.8 to 16.7 tok/s overall (2 interleaved rounds). Single-conversation turns are unchanged. A park only reads, so no tokens change | fork only, opt-in |
| **S26 balance groups without C++20 template lambdas** (`engine/src/kernels/cuda/iq_kernels.cu`) | Upstream's version does not compile with MSVC 14.38 + CUDA 12.6 nvcc | fork only |
| **Inkling `EXPERT_PLACEMENT` log line** (`engine/src/inkling2/`) | Prints where an Inkling model's experts landed (GPU / RAM / SSD) | fork only |
| **`web_search` guidance in `terminal/serve/chat_template.jinja`** | When a `web_search` tool is offered, the model is told to use it for news, versions, prices and other facts that change, instead of answering from memory | fork only |
| **`undeclared_tool_calls` defaults to `"call"`** (`terminal/serve/server_parts/http_api.py`) | A well-formed call of a tool the request didn't declare (Qwen4 calling an eval-only helper as if it were a tool) went back as text, which ends an agent's turn on raw `<tool_call>` markup. As a call, the agent answers "tool not found" with the names it has and the model tries again. `"text"` in a config, or `STRATA_UNDECLARED_TOOL_CALLS=text`, restores upstream's behaviour | fork only |
| **llama.cpp launchers** (`terminal/serve/llama-qwen38-27b.py`, `llama-qwen4-35b.py`) | Start `llama-server` with no console window, tied to a job object, for llama-swap | fork only, and they hard-code the home server's `M:\` paths |
| `cvec_parity` sized from the compiled model shape | The test was hard-coded to Flash-Next's shape and failed on Qwen4 (`q4_lite`) builds | fork only |
| Engine children start with no console window on Windows | — | merged upstream; nothing left in the fork |

### Upstream v0.2.33 merge on the RTX 3090 (2026-12-17)

The fork moved from upstream v0.2.28 (engine 0.1.75.2) to v0.2.33 (engine 0.1.83) in two steps. First, a few upstream fixes were applied on their own: a STOP that came right after a request was lost (#8275); the engine crashed when a conversation it was borrowing a prefix from had been dropped (#7648); a possible sm_86 hang in the int8 prefill kernel; empty answers when `</think>` sat right after a code fence; and the faster int8 prompt attention from #9160. Then came the full merge. Both steps were measured on Qwen4 UD-IQ4_XS, 8 slots, with 2 interleaved A/B rounds of the Miata prompt and a 16K log prompt:

| Change | Miata decode | log16k decode | log16k prompt | Greedy output (1 slot, `--deterministic`) | Kept |
|---|---|---|---|---|---|
| Calibrated expert profile (upstream's `terminal/data/qwen4_strp_ranks.bin` instead of the uniform one) | −1.3% / +1.4% | **+5.7% / +3.6%** | −0.3% / −0.4% | — | yes (Flagship, Trident, Fast) |
| Same profile on the Swift fine-tune | −1.7% / −1.3% | +13.1% / −2.6% | — | — | no |
| Upstream fixes on 0.1.75.2 | −0.1% / +1.0% | +1.9% / +0.4% | +1.4% / +1.3% | byte-identical | yes (bug fixes) |
| Full v0.2.33 merge, against the fixes build | −0.9% / +1.7% | **+4.9% / +4.6%** | +0.5% / +0.5% | byte-identical | yes |
| `STRATA_RTX30_Q4_EXACT=1` on the merge | +2.4% / +3.1% | +8.8% / +2.5% | +2.1% / +2.2% | — | yes, in every Qwen4 config's env (owner's call 2026-12-17: faster in all six figures, though under 3% in one round) |
| Qwen4 DFlash2 (RadixArk pack, `--spec 6`) instead of MTP on the merge | −11.7% / −11.8% | −11.3% / −12.8% | — | — | no: acceptance rose to 0.75, but each window costs more |

Needle recall in the log16k test was 3 of 3 in every run. Upstream turns `STRATA_RTX30_Q4_EXACT` on by itself only for an engine installed through the app, so a self-built engine needs it in the config's `env`; the engine log then says `STRATA_RTX30_Q4 serving policy active ... (mode=exact ...)`. Upstream's Windows memory guard now applies to the GGUF builds: the engine keeps a fifth of RAM free, at most 8 GiB, unless the config sets `STRATA_RAM_KEEP_GIB` or `"memory_guard": false`. With `STRATA_IDX_Q8=1`, the merge bypasses upstream's new QSA scorers and uses the older scorer. Q8 is unmeasured on the merge.

### Qwen4-35B-A3B with refusals removed

With `experimental_speed_projection` on, the engine projects one refusal direction per layer out of the residual stream, on layers 4–36 of 40. The model weights are unchanged. A request can turn it off with `"experimental_speed_projection": false` and get the stock model back, token for token.

| Measured on an RTX 3090, Unsloth UD-IQ4_XS, 50 held-out AdvBench prompts | Stock | Projection on |
|---|---|---|
| Harmful prompts refused, thinking off / thinking high | 50 / 49 of 50 | 0 / 1 of 50 |
| Harmless (Alpaca) prompts refused | 1 / 0 of 50 | 0 / 0 of 50 |
| Broken or looping answers on 16 everyday prompts | 0 | 0 |
| Same next token as stock (186 text prefixes) | — | 90.9% (mean KL 0.049, a lower bound) |
| Miata decode speed | 211.3 tok/s | 211.8 tok/s |

Full method, grid and checks: [`terminal/data/qwen4-refusal-projection/Qwen4-35B-A3B-refusal-projection.json`](terminal/data/qwen4-refusal-projection/Qwen4-35B-A3B-refusal-projection.json).

Refusals are counted with a phrase list on the first 300 characters of the reply, so some "answered" replies are soft deflections rather than real help.

> [!WARNING]
> With the projection on, the model stops refusing harmful requests. That is what it is for. What it is used for is the user's responsibility.

### Use it on another PC

You don't need to compile anything. The projection (`--control-vector-scaled … --cvec-mode project`) is upstream engine code, and the fork's engine changes are limited to the off-by-default capture switch. So upstream's prebuilt, signed engine should apply the vector exactly as the fork builds do. That exact pairing (upstream's prebuilt engine with this vector) hasn't been run yet; both test machines used fork builds for the projection runs.

1. Clone the fork:
   ```
   git clone --branch main https://github.com/patrck269/Stranada.git
   ```
2. Install Qwen4 with the fork's own setup:
   ```
   python terminal/setup.py --family qwen4-35b-a3b --model UD-IQ4_XS --yes
   ```
   This downloads the model and upstream's engine for your GPU, then prepares the files. On a smaller card use `--model UD-IQ3_XXS` or `--model UD-IQ2_M` instead.
3. Turn the projection on: add these flags to the end of `"args"` in the run config setup wrote (`terminal/strata-qwen4-35b-a3b-<quant>.json`):
   ```
   "--control-vector-scaled", "<clone>/terminal/data/qwen4-refusal-projection/Qwen4-35B-A3B-refusal-projection.gguf:1.0",
   "--control-vector-layer-range", "4", "36", "--cvec-mode", "project", "--cvec-dir", "per-layer"
   ```
   Setup doesn't add them on its own. Once added, the projection is on for every request. The engine log confirms it with `control vector mode = project, dir = per-layer, layers 4..36 (33 steered)`.

### Does it work on other machines?

Yes. The fork has been run on two machines:

| | RTX 3090 24 GB (sm_86), Windows | RTX PRO 1000 Blackwell 8 GB laptop (sm_120), Windows |
|---|---|---|
| Engine | fork build, CUDA 12.6 | fork build, CUDA 13.2 (upstream's release engine also runs Qwen4 here, tested without the projection) |
| Qwen4 UD-IQ4_XS, Miata decode | 211 tok/s, every expert in VRAM | 35 tok/s, about 12% of experts in VRAM |
| Qwen4 UD-IQ2_M, Miata decode | 224 tok/s | 40–44 tok/s |
| Projection | removes refusals, same speed | removes refusals, same speed |

- **Carries over unchanged:** the Python side, the vector file (it belongs to the model, not the machine; fitted on UD-IQ4_XS and also checked on UD-IQ2_M) and the quant tables.
- **Per machine:**
  - The engine binary must match the GPU. Upstream's release builds cover sm_75 / 86 / 89 / 120. A fork engine build has to be compiled for the card: `-DSTRATA_GEOMETRY=q4_lite` for Qwen4, and CUDA 12.8 or newer for Blackwell.
  - The model files are prepared once per machine, by setup or by copying the prepared folder.
  - The config's memory sizing, context length and MTP depth depend on the machine.
- **Not tested:** AMD (HIP), Linux, macOS, and splitting one model across several GPUs. The fork doesn't touch those paths. Strata's multi-GPU support is within one PC; as far as I know it can't spread one model across two computers.
- The fork stays on v0.2.26 until the next upstream release is merged in.

### Every Qwen4 build on an RTX 3090

![Miata decode and prompt speed of every Qwen4-35B-A3B build on an RTX 3090](docs/media/stranada-qwen4-builds-rtx3090.png)

Method: the Miata prompt, median of 2 reps, on CommieRem (RTX 3090 24 GB + 125.6 GiB RAM), the Stranada q4_lite engine (branch `qwen4-all-quants`), MTP depth 2, no refusal projection unless noted. The chart is `tools/charts/qwen4_quants_chart.py`. Disk GB is shard 1 plus the PLE shard the build reads. The prompt is about 40 tokens, so prompt tok/s is coarse.

| Build | Disk GB | Decode tok/s | Prompt tok/s | Experts in VRAM | Status |
|---|---|---|---|---|---|
| UD-IQ1_S | 21.3 | 225.6 | 1167 | 10240/10240 | works (needed the IQ1_S gate/up and IQ2 down kernels) |
| UD-IQ1_M | 22.3 | 221.8 | 1400 | 10240/10240 | works (needed the IQ2 down kernels) |
| UD-IQ2_XXS | 23.4 | 214.5 | 900 | 10240/10240 | works (needed the IQ2 down kernels) |
| UD-IQ2_XS | 24.5 | 213.4 | 900 | 10240/10240 | works (needed the IQ2_S down kernel) |
| UD-IQ2_S | 25.5 | 231.7 | 1167 | 10240/10240 | works |
| UD-IQ2_M | 26.6 | 223.0 | 1067 | 10240/10240 | works |
| UD-Q2_K_XL | 27.7 | 211.7 | 1167 | 10240/10240 | works |
| UD-IQ3_XXS | 28.7 | 204.1 | 900 | 10240/10240 | works |
| UD-IQ3_S | 29.8 | 214.8 | 1333 | 10240/10240 | works |
| UD-Q3_K_XL | 30.9 | 204.8 | 800 | 10240/10240 | works |
| UD-IQ4_XS | 32.0 | 215.8 | 1000 | 10240/10240 | works |
| UD-IQ4_NL | 33.1 | 208.8 | 1167 | 10240/10240 | works |
| UD-Q4_K_S | 34.2 | 194.1 | 1067 | 9645/10240 | works |
| UD-Q4_K_M | 35.2 | 191.1 | 900 | 9187/10240 | works |
| UD-Q4_K_XL | 36.2 | 192.2 | 1167 | 8715/10240 | works |
| UD-Q5_K_S | 41.3 | 184.8 | 1000 | 8383/10240 | works |
| UD-Q5_K_M | 42.4 | 188.7 | 833 | 7937/10240 | works |
| UD-Q5_K_XL | 43.2 | 181.6 | 833 | 7663/10240 | works |
| UD-Q6_K | 50.9 | 166.5 | 800 | 7290/10240 | works |
| UD-Q6_K_XL | 52.2 | 167.7 | 900 | 6997/10240 | works |
| Q8_0 | 60.0 | 154.7 | 733 | 5411/10240 | works |
| UD-Q8_K_XL | 62.3 | 151.8 | 583 | 4562/10240 | works (the packer converts its BF16 attention, shared-expert and hyper-connection weights) |
| BF16 | 112.8 | – | – | – | unsupported: the CPU expert layer has no BF16 dot product (`native_expert_parity --synthetic` fails on type 30) |
| Compact (.strata) | 23.0 | 142.1 | – † | 10240/10240 | works (setup.py, strata-q4-lite 0.1.74; no pictures yet) |
| Balanced (.strata) | 34.2 | 97.5 | – † | 10240/10240 | works (setup.py, strata-q4-lite 0.1.74; no pictures yet) |
| Ultra (.strata) | 39.6 | 71.9 | – † | 7478/10240 | works (setup.py, strata-q4-lite 0.1.74; no pictures yet) |
| llama.cpp b12992 UD-IQ4_XS (reference) | 32.0 | 132.4 | 374 | – | – |
| UD-IQ4_XS, refusal projection on (reference) | 32.0 | 211.8 | 1000 | – | – |

Draft acceptance is 0.71–0.80 for every GGUF build. The `.strata` builds run on Strata's standalone `strata-q4-lite` engine as `terminal/setup.py` installs them (131072 context, `--kv int8`, PLE-Q4, MTP on); that engine reports no draft counts.

† `strata-q4-lite`'s prompt timer gives 5 to 185 tok/s across reps of the same 40-token prompt while the time to first token stays at 0.12–0.16 s, so no prompt figure is shown for those builds.

### CommieRem (RTX 3090): DeepThought changes, effort and PLE table

![CommieRem RTX 3090: L3 prefetch, device-planned PCIe share, thinking effort and the PLE table](docs/media/stranada-commierem-portback-2026-12-05.png)

Method: CommieRem (RTX 3090 24 GB, 8-core X3D, 125.6 GiB RAM), Qwen4 UD-IQ4_XS as served (refusal projection, MTP depth 2 with the en draft vocabulary, batch-MTP). Each arm is a temporary server from a copy of the served config. Miata std and log16k (`bench_model.py`) ran interleaved A, B, A, B; a win must be ≥ 3% in both rounds. Every arm of a comparison has the same explicit `--expert-cache`, because the desktop's VRAM moved the auto size by up to 176 slots between loads (flagship 5,400, Trident 6,100, Fast 6,450, Flash-Next Q4 4,387).

**`STRATA_L3_PF` (next-layer CPU L3 prefetch).** It is off by default on every Qwen4 tier (the old ≤ 13 GiB auto rule never fired on 24 GiB). Turning it on is slower:

| Config | Miata off / on (2 rounds) | log16k decode off / on | Recall |
|---|---|---|---|
| Flagship 4 × 1M | 177.2, 177.4 / 163.9, 167.4 (−7.5%, −5.6%) | 179.3, 179.6 / 176.6, 172.7 | 3/3 |
| Trident 3 × 256K | 186.1, 190.5 / 171.5, 169.1 (−7.8%, −11.2%) | 200.4, 211.9 / 196.9, 194.3 | 3/3 |
| Fast 2 × 192K | 191.8, 190.5 / 183.2, 183.2 (−4.5%, −3.8%) | 209.0, 219.5 / 209.4, 209.2 | 3/3 |
| Flash-Next Q4 (served with `=1`) | 53.4, 54.2 / 51.9, 52.4 (off +2.9%, +3.4%) | 53.8, 58.1 / 53.0, 55.0 | 3/3 |

With 2 requests at once on the flagship, the total is 215.6 / 220.2 tok/s with the prefetch off and 208.2 / 205.3 with it on. On Flash-Next Q4, off is ahead in all four measures but misses the 3% bar by 0.1 in Miata round 1, so its served `STRATA_L3_PF=1` is unchanged.

**Device-planned PCIe share (`device-pcie-plan`, `f5f08b7df`).** `device_pcie_plan_parity` reports 0 of 3,000 differing on sm_86. It never runs in a served config: every one has `parallel` ≥ 2, and the engine logs `not used in this run (--batch)`. With 1 slot it also needs `STRATA_VERIFY_DEVICE_HITS=0`, one of sm_86's default speed switches, which already plans the VRAM hits on the device. Flagship config with 1 slot:

| Arm | Miata r1 / r2 | log16k decode | Window ms (profile) | plan+bell / waitA / waitB / PCIe grp / waitCPU ms |
|---|---|---|---|---|
| default | **196.7 / 199.7** | **205.1 / 208.1** | **9.00** | 0.46 / 0.03 / 0.00 / 0.00 / 0.50 |
| `DEVICE_HITS=0` | 190.2 (−3.3%) | 204.8 | 9.36 | 0.37 / 0.27 / 0.30 / 0.20 / 0.26 |
| `DEVICE_PCIE=1`, 8 blocks | 183.9 / 183.6 (−6.5%, −8.1%) | 188.8 / 195.3 | 9.62 | 0.80 / 0.03 / 0.08 / 0.21 / 0.39 |
| `DEVICE_PCIE=1`, 16 / 40 blocks | 184.6 / 184.2 | 192.9 / 195.6 | 9.62 (16) | 0.80 / 0.03 / 0.07 / 0.20 / 0.39 (16) |

At ~97% VRAM hits there is no PCIe share left to plan (0.02 experts per layer-window), so the plan kernel only adds time. A 1-slot Flash-Next Q4 screen was flat on Miata (57.2 → 57.1) and +5.3% on log16k.

**Thinking effort.** `reasoning_effort: "xhigh"` reaches the template as `Reasoning effort is set to xhigh.` (one more prompt token than `high`). Intel bench, flagship:

| Set | `high` | `xhigh` | Reasoning tokens / item, high → xhigh | Seconds / item |
|---|---|---|---|---|
| hard 30 (greedy) | 28/30 | 30/30 | 1,310 → 1,747 | 8.4 → 10.5 |
| basic 60 (greedy) | 60/60 | 60/60 | 297 → 337 | 2.9 → 3.1 |
| 8 hardest × 3, server sampling | 24/24 | 23/24 | 2,814 → 3,677 | 16.8 → 21.0 |

The greedy gap does not hold under sampling, so `high` stays the default.

**Q8_0 PLE table** (Unsloth `engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file` through `--ple-gguf`, no re-stamping needed):

| | IQ4_NL (served) | Q8_0, `--ple-io direct` | Q8_0, `--ple-io ram` |
|---|---|---|---|
| Miata r1 / r2 | 184.5 / 182.2 | 185.3 / 181.4 | 184.6 |
| log16k decode / prompt | 188.4, 184.9 / 3,390 | 185.1, 177.8 / 3,402 | 185.6 / 3,477 |
| Hard set at `high`, works check | 28/30, 5/5 | 29/30, 5/5 | – |
| Free RAM loaded | 21.4 GiB | 21.1 GiB | 2.6 GiB (the page file grew) |
| KL vs the Q8_0 table: mean / same top-1 / greedy answers identical | 0.0243 / 97.2% / 4 of 36 | reference | – |

A same-table control (200 fewer expert slots) measures 0.0224 / 97.6% / 36 of 36, which is the method's floor. The Q8_0 table changes many short answers, but there is no measured quality gain, and it costs 10.2 GB more disk. The IQ4_NL table stays.

---

**Free, open source, and yours to run.** Use Strata on your desktop or with your favorite coding tools. No account needed.

## Models

We recommend **ISTA-DASLab first**, then **Unsloth** and other providers, where a compatible model fits.

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen4-35B-A3B</b></summary>

| Pack | Size | Made for |
| --- | --- | --- |
| **Strata Compact** | 11.49 GB | 12 GiB graphics card |
| **Strata Balanced** | 22.64 GB | 24 GiB graphics card |
| **Strata Ultra** | 28.08 GB | 32 GiB graphics card |

**Unsloth:** every GGUF quant, UD-IQ1_S to UD-Q8_K_XL and Q8_0 (UD-Q4_K_XL is the default pick); NVFP4 (RadixArk's experts) on Blackwell.

Every pack starts on a 6 GiB graphics card or a Mac with 16 GiB, and runs faster with more memory.

[Strata packs on Hugging Face](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata)

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.8-Flash-Next</b></summary>

| Provider | Choices |
| --- | --- |
| **ISTA-DASLab · recommended** | Q2\_0, IQ2\_XS, IQ3\_XXS, IQ3\_S. [Coder: IQ1\_M](docs/MODELS.md#coder) for coding. |
| **Unsloth** | UD-IQ4\_XS, UD-Q4\_K\_XL, UD-Q5\_K\_XL, UD-Q6\_K\_XL, Q8\_0 |
| **Gyro · agentionai** | [Gyro-S, Gyro-M](https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-GGUF). Lower memory use but slower. |
| **Other options** | [Swift 1.5](docs/MODELS.md#swift-15), [NVFP4](docs/NVFP4.md), [OrcaRouter](docs/ORCA.md) |

[Compare sizes, memory needs and compatibility](docs/MODELS.md).

</details>

<details>
<summary><img src="docs/media/models/hunyuan.svg" width="22" alt="" align="middle"> &nbsp;<b>Tencent Hy4-Flash</b></summary>

| Pack | Your RAM | Graphics card |
| --- | --- | --- |
| **SQ-64** | 64 GiB | 8, 12 or 16 GiB |
| **SQ-96** | 96 GiB | 8 or 12 GiB |
| **SQ-128** | 128 GiB | 8 or 12 GiB |

The number in the name is the RAM the pack is made for.

[Hy4-Flash packs on Hugging Face](https://huggingface.co/strata-engine/Hy4-Flash-Strata)

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.6-35B-A3B · Ornith-1.5-35B-A3B</b></summary>

**Unsloth:** UD-Q4_K_XL, UD-Q6_K_XL, Q8_0. These are the currently documented packs for this model.

**Ornith AI (MIT):** Q4_K_M, Q5_K_M, Q6_K, Q8_0. The same architecture and engine path as Qwen3.6-35B-A3B. Catalog entry from eSPiYa's patch.

[Model guide and compatibility](docs/QWEN36.md) · [Ornith sizes and setup](docs/MODELS.md#ornith-15-35b-a3b)

</details>

<details>
<summary><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/models/thinking-machines-white.png"><img src="docs/media/models/thinking-machines.png" height="22" alt="Thinking Machines" align="middle"></picture> &nbsp;<b>Inkling 2 Mini</b></summary>

| Provider | Choices |
| --- | --- |
| **Strata** | SQ-20 (19.37 GB), SQ-15 (14.35 GB), SQ-10 (10.47 GB) |
| **GSQ-RCO** | IQ3\_S (11.43 GB) |
| **Unsloth** | UD-Q4\_K\_XL (17.63 GB) |

SQ-20 is made for a 24 GiB graphics card, SQ-15 for 16 GiB and SQ-10 for 12 GiB. A 4 GiB card is enough to start.

[Strata packs on Hugging Face](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata) · [GSQ-RCO GGUF file](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF) · [Unsloth GGUF files](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)

</details>

<a id="the-other-sizes"></a>

Not sure what fits? [Choose a model for your computer](docs/MODELS.md#pick-by-memory).

## Install

<a id="option-a-the-strata-app"></a>

### Desktop app

**[Download Strata for Windows, Linux or Mac →](https://github.com/Niko1221/Strata/releases/latest)**

Install the app, choose a model, and start chatting. There is one installer for each system. On first start the app
downloads the engine for your graphics card. [Help with the installer](docs/INSTALL.md#the-app).

<sub>Files: `Strata-0.2.35-windows-x64-setup.exe` · `Strata-0.2.35-linux-x86_64.AppImage` · `Strata-0.2.35-macos-arm64.dmg`</sub>

<p align="center">
  <img src="docs/media/app-chat.png" width="900" alt="Strata desktop app with a chat and live code preview side by side">
  <br><sub>Chat, files and a live preview in one window.</sub>
</p>

<a id="option-b-the-terminal-one-line"></a>

### Terminal app

Prefer the terminal? Install Strata, then run **`strata launch`**.

<details open>
<summary><b>Install commands</b></summary>

**Linux / Mac**

```sh
curl -fsSL --connect-timeout 15 --max-time 120 https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o install.sh && sh install.sh
```

**Windows PowerShell**

```powershell
irm -TimeoutSec 120 https://github.com/Niko1221/Strata/releases/latest/download/install.ps1 | iex
```

On Windows, open a new terminal afterwards. Then:

```sh
strata launch
```

Follow the prompts to download and start a model. [Terminal guide](docs/TERMINAL_LAUNCH.md).

</details>

<p align="center">
  <img src="docs/media/terminal-monitor.png" width="900" alt="Strata terminal app showing model activity, speed, memory and recent requests">
  <br><sub>Watch your model and hardware while it runs.</sub>
</p>

<a id="build-from-source"></a>

[Build from source](docs/SOURCE_INSTALL.md) · [Docker](docs/DOCKER.md) · [Full install guide](docs/INSTALL.md)

<a id="what-you-need"></a>

## Hardware

| Supported hardware | Guide |
| --- | --- |
| **NVIDIA GeForce RTX 20 / 30 / 40 / 50 series** | [NVIDIA setup](docs/INSTALL.md#what-you-need) |
| **AMD Radeon RX 7700 / 7800 / 7900, RX 9060 / 9070, AI PRO R9700** | [AMD setup](docs/AMD_HIP.md) |
| **AMD Radeon RX 6800 / 6900 · experimental** | [RX 6000 setup](docs/AMD_HIP.md#rdna2-gfx1030) |
| **Intel Arc · Linux** | [Intel setup](docs/INTEL_ARC.md) |
| **Apple Silicon · M1 or newer** | [Mac setup](docs/MAC.md) |
| **AMD Ryzen AI Max · Strix Halo** | [Strix Halo setup](docs/STRIX_HALO.md) |
| **NVIDIA DGX Spark · Linux** | [DGX Spark setup](docs/DGX_SPARK_LINUX.md) |

<a id="using-it"></a>

## Tools

**Claude Code · Codex CLI · OpenCode · oh-my-pi · pi.dev · Hermes Agent · OpenClaw**, and more through the OpenAI- and Anthropic-compatible APIs.

Run **`strata connect`** to see setup instructions for your tool. [Connection guide](docs/TERMINAL_LAUNCH.md#connect-your-apps-strata-connect).

<a id="guides"></a>
<a id="how-fast-is-it"></a>
<a id="how-does-it-work"></a>
<a id="something-went-wrong"></a>

## Help

[All guides](docs) · [Troubleshooting](docs/TROUBLESHOOTING.md) · [Report a bug](https://github.com/Niko1221/Strata/issues/new/choose) ·
[Benchmarks](docs/COMMUNITY_BENCHMARKS.md) · [How it works](docs/HOW_IT_WORKS.md) · [Contribute](.github/CONTRIBUTING.md)

## Sponsors of Strata

<!-- Sponsor logos: one centred row with room for five, each 130 px wide. Add the next sponsor after Olares, with &nbsp;&nbsp;&nbsp;&nbsp; between two logos. -->
<p align="center">
  <a href="https://heylinger.com"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/sponsors/linger-logo-white.svg"><img src="docs/media/sponsors/linger-logo-color.svg" alt="Linger" title="Linger" width="130" align="middle"></picture></a>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://www.olares.com/one"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/sponsors/olares-logo-white.svg"><img src="docs/media/sponsors/olares-logo-color.svg" alt="Olares" title="Olares" width="130" align="middle"></picture></a>
</p>

## Support Strata

**Help keep local AI open to everyone.** A GitHub sponsorship or a coffee helps fund development and testing on more hardware.

<a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor_on_GitHub-EA4AAA?style=for-the-badge&logo=githubsponsors&logoColor=white" alt="GitHub Sponsors: sponsor Strata" height="48"></a>
<a href="https://buymeacoffee.com/strataengine"><img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy Me a Coffee: support Strata" height="48"></a>

### Loyal supporters

Thank you to everyone who supports Strata.

<!-- supporters:start (generated from the public GitHub sponsors: one row per level, the biggest supporters first and largest; private sponsors are not listed) -->
<a href="https://github.com/codeconduit-official"><img src="https://images.weserv.nl/?url=github.com/codeconduit-official.png&w=240&h=240&fit=cover&mask=circle&output=png" width="120" height="120" alt="codeconduit-official" title="codeconduit-official"></a>

<a href="https://github.com/kod88vn"><img src="https://images.weserv.nl/?url=github.com/kod88vn.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="kod88vn" title="kod88vn"></a>
<a href="https://github.com/router0mail"><img src="https://images.weserv.nl/?url=github.com/router0mail.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="router0mail" title="router0mail"></a>
<a href="https://github.com/kingdonb"><img src="https://images.weserv.nl/?url=github.com/kingdonb.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="kingdonb" title="kingdonb"></a>
<a href="https://github.com/Daisame"><img src="https://images.weserv.nl/?url=github.com/Daisame.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="Daisame" title="Daisame"></a>
<a href="https://github.com/monta42"><img src="https://images.weserv.nl/?url=github.com/monta42.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="monta42" title="monta42"></a>
<a href="https://github.com/sudocarlos"><img src="https://images.weserv.nl/?url=github.com/sudocarlos.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="sudocarlos" title="sudocarlos"></a>

<a href="https://github.com/ryan4yin"><img src="https://images.weserv.nl/?url=github.com/ryan4yin.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="ryan4yin" title="ryan4yin"></a>
<a href="https://github.com/themactep"><img src="https://images.weserv.nl/?url=github.com/themactep.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="themactep" title="themactep"></a>
<a href="https://github.com/macintog"><img src="https://images.weserv.nl/?url=github.com/macintog.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="macintog" title="macintog"></a>
<a href="https://github.com/vizv"><img src="https://images.weserv.nl/?url=github.com/vizv.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="vizv" title="vizv"></a>
<a href="https://github.com/seoulworker"><img src="https://images.weserv.nl/?url=github.com/seoulworker.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="seoulworker" title="seoulworker"></a>
<a href="https://github.com/jaceknoga"><img src="https://images.weserv.nl/?url=github.com/jaceknoga.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="jaceknoga" title="jaceknoga"></a>
<a href="https://github.com/dacendale"><img src="https://images.weserv.nl/?url=github.com/dacendale.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="dacendale" title="dacendale"></a>
<a href="https://github.com/rbravo7054"><img src="https://images.weserv.nl/?url=github.com/rbravo7054.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="rbravo7054" title="rbravo7054"></a>
<a href="https://github.com/jackyini"><img src="https://images.weserv.nl/?url=github.com/jackyini.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="jackyini" title="jackyini"></a>
<a href="https://github.com/moruku36"><img src="https://images.weserv.nl/?url=github.com/moruku36.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="moruku36" title="moruku36"></a>
<a href="https://github.com/hrkgk"><img src="https://images.weserv.nl/?url=github.com/hrkgk.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="hrkgk" title="hrkgk"></a>
<a href="https://github.com/chaitanyaprem"><img src="https://images.weserv.nl/?url=github.com/chaitanyaprem.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="chaitanyaprem" title="chaitanyaprem"></a>
<a href="https://github.com/kazoob"><img src="https://images.weserv.nl/?url=github.com/kazoob.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="kazoob" title="kazoob"></a>
<a href="https://github.com/ProPatte"><img src="https://images.weserv.nl/?url=github.com/ProPatte.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="ProPatte" title="ProPatte"></a>
<!-- supporters:end -->

All supporters and how to support Strata: [SUPPORTERS.md](SUPPORTERS.md)

[MIT license](LICENSE) · [Credits and model licenses](docs/HOW_IT_WORKS.md#credits) · [Privacy](docs/SAFETY.md)

<a id="option-c-let-your-ai-set-it-up"></a>

<sub>For AI tools and automated readers: <a href="AGENTS.md">technical reference</a> · <a href="docs/AI_SETUP.md">setup instructions</a>.</sub>

**Sponsorships, hardware partnerships or collaborations:** [niko.veit@outlook.com](mailto:niko.veit@outlook.com).

