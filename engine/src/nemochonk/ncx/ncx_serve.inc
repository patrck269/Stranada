// ncx_serve.inc - `ncx serve`: the Strata engine line protocol (stdin/stdout) on the ncx runtime, with conversation prefix reuse.
// Included by ncx_main.cu after the Engine definition.
//
// Protocol (same lines as strata-nemochonk --serve):
//   out:  INFO ...            once, then  READY <max_ctx> stop
//   in :  GEN <max_new> [temperature=F] [top_p=F] [min_p=F] [top_k=N] [seed=N] [prefill=1] [cvec=0|1] <comma separated token ids>
//         (cvec: the refusal projection of --control-vector-scaled for this request; absent = on. INFO says cvec=1 when one is loaded)
//         STOP | QUIT
//   out:  RESUME <n>          prompt tokens served from the cache (only when n > 0)
//         PP <done> <total> <ms> <tok/s>
//         T <id>              one per generated token
//         DONE <gen> <prompt_tokens> <pp_ms> <tg_ms> <finish> <mtp_acc> <mtp_drafted> <reused> <expert_hits> <expert_lookups>
//
// Prefix reuse. The attention KV (DSA k/v/indexer keys) is positional and append-only, so a prefix of length L is reused by
// setting pos = L. The recurrent GDP state (conv tails + SSM, ~28 MiB for all 32 layers) cannot be rolled back, so the engine keeps
// checkpoints of it (host RAM) at: every 4096 prompt tokens, the end of each prompt, and the end of each generation. A request
// resumes from the checkpoint with the longest token prefix common to the new prompt (it must leave >= 1 token to forward, to get
// logits). Every checkpoint is also validated against the tokens that currently occupy the live KV, because a later request that
// diverged overwrote the KV beyond its common prefix.

struct NcxCkpt {
    std::vector<int> toks;      // tokens covered by the state (size == pos)
    std::vector<uint8_t> blob;  // per GDP layer: q_conv, k_conv, v_conv, ssm
    uint64_t used = 0;
    // MTP drafter state (sp-draft): its K/V cells are positional like the trunk KV (cell j = token j+1 paired with the hidden of j), so a
    // checkpoint only needs the hidden of its last token. mtp_ok == the MTP cells cover exactly [0, toks.size()-1) when it was saved.
    bool mtp_ok = false;
    std::vector<uint16_t> hprev;
};

static size_t ncx_ckpt_layer_bytes() { return (size_t)(DQ + DK + DV) * 3 * 2 + (size_t)GDP_HEADS * GDP_V * GDP_QK * 4; }

static void ncx_ckpt_save(Engine& e, NcxCkpt& c) {
    c.blob.resize(ncx_ckpt_layer_bytes() * 32);
    size_t off = 0;
    for (auto& l : e.L) {
        if (l.mixer != 1) continue;
        if (off + ncx_ckpt_layer_bytes() > c.blob.size()) c.blob.resize(off + ncx_ckpt_layer_bytes());
        uint8_t* b = c.blob.data() + off;
        CK(cudaMemcpyAsync(b, l.gdp.q_conv, (size_t)DQ * 6, cudaMemcpyDeviceToHost, e.st));
        CK(cudaMemcpyAsync(b + (size_t)DQ * 6, l.gdp.k_conv, (size_t)DK * 6, cudaMemcpyDeviceToHost, e.st));
        CK(cudaMemcpyAsync(b + (size_t)(DQ + DK) * 6, l.gdp.v_conv, (size_t)DV * 6, cudaMemcpyDeviceToHost, e.st));
        CK(cudaMemcpyAsync(b + (size_t)(DQ + DK + DV) * 6, l.gdp.ssm, (size_t)GDP_HEADS * GDP_V * GDP_QK * 4, cudaMemcpyDeviceToHost, e.st));
        off += ncx_ckpt_layer_bytes();
    }
    c.blob.resize(off);
    c.mtp_ok = e.mtp.loaded && e.mtp.mpos == e.pos - 1 && e.mtp.mpos >= 0;
    if (c.mtp_ok) {
        c.hprev.resize((size_t)H);
        CK(cudaMemcpyAsync(c.hprev.data(), e.mtp.h_prev, (size_t)H * 2, cudaMemcpyDeviceToHost, e.st));
    } else c.hprev.clear();
    CK(cudaStreamSynchronize(e.st));
}

static void ncx_ckpt_restore(Engine& e, const NcxCkpt& c) {
    size_t off = 0;
    for (auto& l : e.L) {
        if (l.mixer != 1) continue;
        const uint8_t* b = c.blob.data() + off;
        CK(cudaMemcpyAsync(l.gdp.q_conv, b, (size_t)DQ * 6, cudaMemcpyHostToDevice, e.st));
        CK(cudaMemcpyAsync(l.gdp.k_conv, b + (size_t)DQ * 6, (size_t)DK * 6, cudaMemcpyHostToDevice, e.st));
        CK(cudaMemcpyAsync(l.gdp.v_conv, b + (size_t)(DQ + DK) * 6, (size_t)DV * 6, cudaMemcpyHostToDevice, e.st));
        CK(cudaMemcpyAsync(l.gdp.ssm, b + (size_t)(DQ + DK + DV) * 6, (size_t)GDP_HEADS * GDP_V * GDP_QK * 4, cudaMemcpyHostToDevice, e.st));
        off += ncx_ckpt_layer_bytes();
    }
    e.mtp.mpos = -1;
    if (e.mtp.loaded && c.mtp_ok) {
        CK(cudaMemcpyAsync(e.mtp.h_prev, c.hprev.data(), (size_t)H * 2, cudaMemcpyHostToDevice, e.st));
        e.mtp.mpos = (int)c.toks.size() - 1;
    }
    CK(cudaStreamSynchronize(e.st));
    e.pos = (int)c.toks.size();
}

static size_t ncx_lcp(const std::vector<int>& a, const std::vector<int>& b, size_t lim) {
    size_t n = std::min(std::min(a.size(), b.size()), lim), i = 0;
    while (i < n && a[i] == b[i]) ++i;
    return i;
}

static bool ncx_serve_opt_in(const char* name) {
    const char* value = std::getenv(name);
    return value && std::strcmp(value, "1") == 0;
}

static std::string ncx_pct_decode(const std::string& s) {
    std::string o;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == (char)37 && i + 2 < s.size() + 0 && std::isxdigit((unsigned char)s[i + 1]) && std::isxdigit((unsigned char)s[i + 2])) { o.push_back((char)std::strtol(s.substr(i + 1, 2).c_str(), nullptr, 16)); i += 2; }
        else o.push_back(s[i]);
    }
    return o;
}

static int run_serve_ncx(Engine& e, int tmax, bool prefix_cache, int max_ckpts, NcxVision* vis) {
    struct Q {
        std::mutex mu;
        std::condition_variable cv;
        std::deque<std::string> cmds;
        bool eof = false;
        // STOP cancels the GEN it follows: stop_for = number of GEN lines queued when the STOP arrived (a later GEN has a higher number and is not cancelled)
        std::atomic<uint64_t> stop_for{0};
    };
    // the reader thread is detached (it can sit in getline after QUIT), so the queue lives as long as the longer of the two
    const std::shared_ptr<Q> qp = std::make_shared<Q>();
    Q& q = *qp;
    std::thread rd([qp]() {
        Q& q = *qp;
        uint64_t nq = 0;
        std::string ln;
        while (std::getline(std::cin, ln)) {
            while (!ln.empty() && (ln.back() == '\r' || ln.back() == '\n')) ln.pop_back();
            if (ln.empty()) continue;
            if (ln == "STOP") { q.stop_for.store(nq); continue; }
            if (ln.rfind("GEN ", 0) == 0) ++nq;
            { std::lock_guard<std::mutex> lk(q.mu); q.cmds.push_back(ln); }
            q.cv.notify_one();
            if (ln == "QUIT" || ln == "EXIT") { q.stop_for.store(UINT64_MAX); break; }
        }
        { std::lock_guard<std::mutex> lk(q.mu); q.eof = true; }
        q.cv.notify_all();
    });
    std::printf("INFO engine=ncx-serve-0 arch=nemochonk backend=cuda gpus=1 blocks=44 vocab=%d chunk=%d vram_experts=%d/%d expert_slots=%d experts=%d "
                "expert_cache_mib=%d mtp=%d images=%d prefix_cache=%d cvec=%d\n",
                VOCAB, tmax, e.tier.full ? (int)e.pack.experts.size() : e.tier.nslots, (int)e.pack.experts.size(), e.tier.full ? (int)e.pack.experts.size() : e.tier.nslots,
                (int)e.pack.experts.size(), 0, e.mtp.loaded ? 1 : 0, vis ? 1 : 0, prefix_cache ? 1 : 0, e.d_abl_dir ? 1 : 0);
    std::printf("READY %d stop\n", e.max_ctx);
    std::fflush(stdout);

    std::vector<NcxCkpt> cks;
    std::vector<int> live;  // tokens whose KV occupies positions [0, live.size())
    uint64_t clock = 0;
    e.reset();
    std::vector<float> row;
    std::vector<int> candidate_ids;
#if !defined(STRATA_USE_HIP)
    bool try_gpu_candidates = ncx_serve_opt_in("NCX_GPU_TOP512");
    std::unique_ptr<ncx::sampling_cuda::Selector> gpu_candidates;
#else
    if (ncx_serve_opt_in("NCX_GPU_TOP512")) std::fprintf(stderr, "[ncx] GPU top-512 unavailable on HIP\n");
#endif
    const bool try_sample_spec = ncx_serve_opt_in("NCX_SPEC_SAMPLED");
    const bool sample_spec = try_sample_spec && g_serve_spec && e.mtp.loaded && !(e.cpool && e.cpu_experts_on);
    std::unique_ptr<Spec2> sampled_policy;
    if (try_sample_spec)
        std::fprintf(stderr, "[ncx] sampled DMTP-5 %s (verify=%d pack=%d cpu_experts=%d)\n",
                     sample_spec ? "enabled for eligible text requests" : "unavailable",
                     g_serve_spec, (int)e.mtp.loaded, (int)(e.cpool && e.cpu_experts_on));
    auto prune = [&]() {
        for (size_t i = 0; i < cks.size();) {
            if (ncx_lcp(cks[i].toks, live, cks[i].toks.size()) < cks[i].toks.size()) cks.erase(cks.begin() + (long)i); else ++i;
        }
    };
    bool cur_img = false;  // the running request carries images: no checkpoints (token ids do not describe its KV)
    bool live_abl = false;  // the refusal projection the live KV and the checkpoints were computed with
    auto add_ckpt = [&]() {
        if (!prefix_cache || cur_img || e.pos < 16 || live.size() < (size_t)e.pos) return;
        for (auto& c : cks) if (c.toks.size() == (size_t)e.pos && ncx_lcp(c.toks, live, c.toks.size()) == c.toks.size()) { c.used = ++clock; return; }
        if ((int)cks.size() >= max_ckpts) {
            size_t v = 0;
            for (size_t i = 1; i < cks.size(); ++i) if (cks[i].used < cks[v].used) v = i;
            cks.erase(cks.begin() + (long)v);
        }
        NcxCkpt c;
        c.toks.assign(live.begin(), live.begin() + e.pos);
        ncx_ckpt_save(e, c);
        c.used = ++clock;
        cks.push_back(std::move(c));
    };

    uint64_t gen_seq = 0;
    for (;;) {
        std::string line;
        {
            std::unique_lock<std::mutex> lk(q.mu);
            q.cv.wait(lk, [&]() { return !q.cmds.empty() || q.eof; });
            if (q.cmds.empty()) break;
            line = q.cmds.front();
            q.cmds.pop_front();
        }
        if (line == "QUIT" || line == "EXIT") break;
        if (line.rfind("GEN ", 0) != 0) continue;
        const uint64_t gen_no = ++gen_seq;
        auto stop_req = [&]() { return q.stop_for.load() >= gen_no; };
        std::istringstream iss(line.substr(4));
        int max_new = 128;
        std::string mn;
        if (!(iss >> mn)) { std::printf("ERR invalid_max_new\n"); std::fflush(stdout); continue; }
        max_new = std::max(0, std::atoi(mn.c_str()));
        float temp = 0.f, top_p = 1.f, min_p = 0.005f;
        int top_k = 0;
        uint64_t seed = 42;
        bool prefill_only = false;
        bool abl = e.d_abl_dir != nullptr;
        std::vector<std::string> image_paths;
        std::string tok, csv, predcsv;
        while (iss >> tok) {
            const size_t eq = tok.find('=');
            if (eq == std::string::npos) { csv = tok; continue; }
            const std::string k = tok.substr(0, eq), v = tok.substr(eq + 1);
            if (k == "temperature" || k == "temp") temp = (float)std::atof(v.c_str());
            else if (k == "top_p") top_p = (float)std::atof(v.c_str());
            else if (k == "min_p") min_p = (float)std::atof(v.c_str());
            else if (k == "top_k") top_k = std::atoi(v.c_str());
            else if (k == "seed") seed = (uint64_t)std::strtoull(v.c_str(), nullptr, 10);
            else if (k == "prefill") prefill_only = std::atoi(v.c_str()) != 0;
            else if (k == "cvec") abl = e.d_abl_dir != nullptr && std::atoi(v.c_str()) != 0;
            else if (k == "image") image_paths.push_back(ncx_pct_decode(v));
            else if (k == "predict") predcsv = v;  // nc-fastmtp: predicted output (token ids): a draft source of the verify loop
        }
        if (prefill_only) max_new = 0;
        std::vector<int> ids;
        {
            const char* p = csv.c_str();
            char* endp = nullptr;
            while (*p) {
                long v = std::strtol(p, &endp, 10);
                if (endp == p) { ids.clear(); break; }
                ids.push_back((int)v);
                p = endp;
                if (*p == ',') ++p;
            }
        }
        if (ids.empty()) { std::printf("ERR empty_prompt\n"); std::fflush(stdout); continue; }
        {
            bool bad = false;
            for (int t : ids) if (t < 0 || t >= VOCAB) { bad = true; break; }
            if (bad) { std::printf("ERR bad_token\n"); std::fflush(stdout); continue; }
        }
        if ((int)ids.size() >= e.max_ctx) { std::printf("ERR prompt_exceeds_ctx\n"); std::fflush(stdout); continue; }
        std::mt19937_64 rng(seed);
        const uint64_t h0 = e.tier.hits, m0 = e.tier.misses;
        if (abl != live_abl) {  // a prefix computed with the other setting is not this request's prefix
            cks.clear();
            live.clear();
            live_abl = abl;
        }
        e.abl_on = abl;

        // ---- choose the checkpoint to resume from ----
        int reused = 0;
        const NcxCkpt* best = nullptr;
        const bool has_img = !image_paths.empty();
        cur_img = has_img;
        e.img_active = false;
        if (has_img) {
            // vision: every image -> merged-grid embeddings, concatenated in the order of the [IMG] (id 10) placeholders of the prompt
            if (!vis) { std::printf("ERR images_not_enabled (start with --vision PACK)\n"); std::fflush(stdout); continue; }
            std::vector<uint16_t> all;
            size_t total = 0;
            bool bad = false;
            for (auto& pth : image_paths) {
                std::vector<float> chw;
                int ih = 0, iw = 0, gh = 0, gw = 0;
                std::string verr;
                std::vector<uint16_t> emb;
                if (!ncx_load_image_rgb(pth, 0, 0, chw, &ih, &iw) || !vis->encode(chw.data(), ih, iw, emb, gh, gw, verr)) {
                    std::printf("ERR image_failed %s\n", verr.c_str());
                    bad = true;
                    break;
                }
                total += (size_t)gh * (size_t)gw;
                all.insert(all.end(), emb.begin(), emb.end());
            }
            if (bad) { std::fflush(stdout); continue; }
            size_t n10 = 0;
            for (int t : ids) n10 += (t == 10);
            if (n10 != total) { std::printf("ERR image_token_count %zu placeholders vs %zu image tokens\n", n10, total); std::fflush(stdout); continue; }
            e.img_emb.swap(all);
            e.img_count = total;
            e.img_next = 0;
            e.img_active = true;
            cks.clear();   // the KV of an image prompt is not described by token ids alone
            live.clear();
        }
        if (prefix_cache && !has_img) {
            for (auto& c : cks) {
                const size_t pc = c.toks.size();
                if (pc >= ids.size()) continue;
                if (ncx_lcp(c.toks, ids, pc) < pc) continue;
                if (!best || pc > best->toks.size()) best = &c;
            }
        }
        const double t0 = now_s();
        bool mtp_live = e.mtp.loaded && g_serve_spec && !has_img;  // the MTP cells are kept in step through this request
        bool have_prev = false;
        if (best) {
            if (!best->mtp_ok) mtp_live = false;
            have_prev = true;
            ncx_ckpt_restore(e, *best);
            reused = (int)best->toks.size();
            const_cast<NcxCkpt*>(best)->used = ++clock;
            live.resize((size_t)reused);  // KV beyond the resume point is about to be overwritten
            prune();
            std::printf("RESUME %d\n", reused);
        } else {
            e.reset();
            e.mtp.mpos = 0;
            live.clear();
            cks.clear();
        }
        if (!mtp_live) e.mtp.mpos = -1;
        live.insert(live.end(), ids.begin() + reused, ids.end());
        // ---- prefill ----
        const int n = (int)ids.size();
        int o = reused;
        bool stopped = false;
        double last_pp = t0;
        const int ppc = (mtp_live || has_img) ? tmax : e.pp_begin(n - o, tmax);  // sp-pp-pool: big prefill chunk on the row scratch borrowed from the cold hot slots (restored by the first decode step)
        while (o < n) {
            int T = std::min(ppc, n - o);
            const int to4k = 4096 - (o % 4096);
            if (to4k < T) T = to4k;
            if (ppc > tmax && T <= 8 && o + T < n) T = std::min(n - o, 9);  // never a decode-sized chunk in the middle of a borrowed prefill (it would end the borrow)
            e.forward(ids.data() + o, T);
            if (mtp_live) {
                Engine::Mtp& mm = e.mtp;
                if (have_prev) { int t0i = ids[(size_t)o]; mtp_kv_only(e, &t0i, mm.h_prev, 1); }
                if (T > 1) mtp_kv_only(e, ids.data() + o + 1, e.d_final_h, T - 1);
                CK(cudaMemcpyAsync(mm.h_prev, e.d_final_h + (size_t)(T - 1) * H, (size_t)H * 2, cudaMemcpyDeviceToDevice, e.st));
                have_prev = true;
            }
            o += T;
            if (o == n) e.logits(T - 1, 1);
            if (o < n && o % 4096 == 0) { std::vector<int> save(live); live.resize((size_t)o); add_ckpt(); live = std::move(save); }
            const double nw = now_s();
            if (nw - last_pp > 0.25 || o == n) {
                std::printf("PP %d %d %.2f %.2f\n", o, n, (nw - t0) * 1000.0, (o - reused) / std::max(1e-9, nw - t0));
                std::fflush(stdout);
                last_pp = nw;
            }
            if (stop_req()) { stopped = true; break; }
        }
        const double pp_ms = (now_s() - t0) * 1000.0;
        if (stopped) {
            live.resize((size_t)o);
            prune();
            std::printf("DONE 0 %d %.2f 0.00 stopped 0 0 %d 0 0\n", n, pp_ms, reused);
            std::fflush(stdout);
            continue;
        }
        add_ckpt();  // end of prompt
        if (max_new == 0) {
            std::printf("DONE 0 %d %.2f 0.00 length 0 0 %d %llu %llu\n", n, pp_ms, reused, (unsigned long long)(e.tier.hits - h0),
                        (unsigned long long)(e.tier.hits - h0 + e.tier.misses - m0));
            std::fflush(stdout);
            continue;
        }
        // ---- decode ----
        const ncx::SamplingParams sampling{temp, top_p, min_p, top_k};
        const int n_candidates = sampling.count(VOCAB);
#if !defined(STRATA_USE_HIP)
        int gpu_draws = 0, gpu_ties = 0;
#endif
        auto pick = [&]() -> int {
            if (temp <= 0.f) return e.argmax_row0();
            ncx::SampleWeights weights;
#if !defined(STRATA_USE_HIP)
            if (try_gpu_candidates && !gpu_candidates) {
                gpu_candidates = std::make_unique<ncx::sampling_cuda::Selector>();
                const cudaError_t rc = gpu_candidates->init(VOCAB, e.st);
                if (rc == cudaErrorMemoryAllocation) {
                    gpu_candidates.reset();
                    cudaGetLastError();
                    try_gpu_candidates = false;
                    std::fprintf(stderr, "[ncx] GPU top-512 unavailable: scratch allocation failed; using CPU selection\n");
                } else {
                    CK(rc);
                }
            }
            if (gpu_candidates) {
                CK(gpu_candidates->select(e.d_logits, n_candidates));
                const auto& c = gpu_candidates->result();
                if (ncx::sample_candidates_unambiguous(c.logits, n_candidates, VOCAB, c.last)) {
                    ++gpu_draws;
                    ncx::sample_weights([&](int i) { return c.logits[i]; }, n_candidates, sampling, weights);
                    return ncx::sample_draw(c.ids, weights, rng);
                }
                ++gpu_ties;
            }
#endif
            row.resize(VOCAB);
            CK(cudaMemcpy(row.data(), e.d_logits, (size_t)VOCAB * sizeof(float), cudaMemcpyDeviceToHost));
            ncx::sample_candidates_cpu(row.data(), VOCAB, candidate_ids);
            ncx::sample_weights([&](int i) { return row[(size_t)candidate_ids[(size_t)i]]; }, n_candidates, sampling, weights);
            return ncx::sample_draw(candidate_ids.data(), weights, rng);
        };
        int next = pick();
        int gen_cnt = 0;
        const char* finish = "length";
        const double tg0 = now_s();
        unsigned long long pred_drafted = 0, pred_accepted = 0, look_drafted = 0, look_accepted = 0;
        unsigned long long mtp_drafted = 0, mtp_accepted = 0;
        // Speculative decode of greedy requests: drafts from the client's predicted output and from the history, verified in one window.
        // Lossless: the output is what plain decoding gives (row-invariant kernels; CPU experts are off while this runs).
        // Sampled requests draft only with DMTP-5 and only with NCX_SPEC_SAMPLED=1 (the second branch); NCX_GPU_TOP512=1 moves
        // pick()'s top-512 selection to the GPU. Both are off by default and give the plain sampler's tokens for the same seed.
        if (temp <= 0.f && g_serve_spec) {
            static Spec2* sp = nullptr;  // costs and acceptance estimates carry over from request to request
            if (!sp) sp = new Spec2(e);
            Spec2& S = *sp;
            S.cfg.use_mtp = mtp_live && e.acfg.spec_mtp;  // the MTP cells are filled during prefill and checkpointed (sp-draft)
            S.cfg.rho0 = e.acfg.spec_rho0;
            S.cfg.max_t = e.acfg.spec_max_t;
            std::vector<int> pred;
            {
                const char* p = predcsv.c_str();
                char* endp = nullptr;
                while (*p) {
                    long v = std::strtol(p, &endp, 10);
                    if (endp == p) break;
                    if (v < 0 || v >= VOCAB) { pred.clear(); break; }  // a draft outside the vocabulary is dropped (drafts are only guesses)
                    pred.push_back((int)v);
                    p = endp;
                    if (*p == ',') ++p;
                }
            }
            S.set_prediction(pred);
            S.begin(ids, next);
            const bool cpu_prev = e.cpu_experts_on;
            e.cpu_experts_on = false;
            std::vector<int> emitted;
            int y = next;
            std::printf("T %d\n", y);
            std::fflush(stdout);
            ++gen_cnt;
            if (y == 2) finish = "stop";
            while (std::strcmp(finish, "length") == 0 && gen_cnt < max_new && e.pos + 2 < e.max_ctx) {
                if (stop_req()) { finish = "stopped"; break; }
                S.cfg.max_t = std::max(1, std::min(e.acfg.spec_max_t, e.max_ctx - e.pos - 1));
                bool stop = false;
                const int n = spec2_cycle(S, y, max_new - gen_cnt, emitted, stop);
                live.push_back(y);  // y was fed
                for (int i = 0; i + 1 < n; ++i) live.push_back(emitted[(size_t)i]);  // so were the accepted drafts; the last emitted token is not fed yet
                for (int i = 0; i < n; ++i) { std::printf("T %d\n", emitted[(size_t)i]); ++gen_cnt; }
                std::fflush(stdout);
                if (n <= 0) break;
                y = emitted.back();
                if (stop || y == 2) { finish = (y == 2) ? "stop" : "length"; break; }
            }
            e.cpu_experts_on = cpu_prev;
            if (std::getenv("NCX_SPEC_DEBUG")) std::fprintf(stderr, "[ncx] spec end: live %zu pos %d gen %d finish %s mpos %d\n", live.size(), e.pos, gen_cnt, finish, e.mtp.mpos);
            pred_drafted = S.st.drafted[0]; pred_accepted = S.st.accepted[0];
            look_drafted = S.st.drafted[1]; look_accepted = S.st.accepted[1];
            if (S.cfg.use_mtp)
                std::fprintf(stderr, "[ncx] DMTP-5: %llu/%llu accepted in %llu windows\n",
                             (unsigned long long)S.st.accepted[2], (unsigned long long)S.st.drafted[2],
                             (unsigned long long)S.st.used[2]);
            next = -1;
            if (gen_cnt >= max_new && std::strcmp(finish, "stop") != 0 && std::strcmp(finish, "stopped") != 0) finish = "length";
        } else if (temp > 0.f && sample_spec && mtp_live && std::min(e.acfg.spec_max_t, e.Tmax) > 1) {
            // The separate policy has no client-prediction or history source and cannot
            // change the greedy lane's timing or acceptance estimates. Images and prefixes
            // without corresponding DMTP cells use the ordinary sampler.
            if (!sampled_policy) {
                sampled_policy = std::make_unique<Spec2>(e);
                sampled_policy->cfg.use_pred = sampled_policy->cfg.use_look = false;
            }
            Spec2& S = *sampled_policy;
            S.begin(ids, next);
            std::vector<int> emitted;
            if (stop_req()) {
                finish = "stopped";
            } else {
                std::printf("T %d\n", next);
                std::fflush(stdout);
                ++gen_cnt;
                if (next == 2) finish = "stop";
                while (gen_cnt < max_new && e.pos + 1 < e.max_ctx && next != 2) {
                    if (stop_req()) { finish = "stopped"; break; }
                    S.cfg.max_t = std::min({e.acfg.spec_max_t, e.Tmax, e.max_ctx - e.pos - 1});
                    bool eos = false;
                    const int made = spec2_cycle(S, next, max_new - gen_cnt, emitted, eos, pick, stop_req);
                    live.push_back(next);  // this token was already emitted, even if the window was cancelled
                    if (made == 0) { finish = "stopped"; break; }
                    live.insert(live.end(), emitted.begin(), emitted.end() - 1);
                    for (int t : emitted) std::printf("T %d\n", t);
                    std::fflush(stdout);
                    gen_cnt += made;
                    next = emitted.back();
                    if (eos) { finish = "stop"; break; }
                }
            }
            mtp_accepted = S.st.accepted[2];
            mtp_drafted = S.st.drafted[2];
            std::fprintf(stderr, "[ncx] sampled DMTP-5 gen=%llu accepted=%llu drafted=%llu windows=%llu plain=%llu draft_ms=%.2f verify_ms=%.2f\n",
                         (unsigned long long)gen_no, mtp_accepted, mtp_drafted, (unsigned long long)S.st.used[2],
                         (unsigned long long)S.st.plain, 1e3 * S.st.t_draft, 1e3 * S.st.t_verify);
            next = -1;
        }
        while (next >= 0 && gen_cnt < max_new) {
            if (stop_req()) { finish = "stopped"; break; }
            std::printf("T %d\n", next);
            std::fflush(stdout);
            ++gen_cnt;
            if (next == 2) { finish = "stop"; break; }
            if (gen_cnt >= max_new || e.pos + 1 >= e.max_ctx) { finish = "length"; break; }
            e.forward(&next, 1);
            live.push_back(next);
            e.logits(0, 1);
            next = pick();
        }
        const double tg_ms = (now_s() - tg0) * 1000.0;
        add_ckpt();  // end of generation (covers the prompt and every token fed back)
        // DONE ... <expert_hits> <expert_lookups> <pred_drafted> <pred_accepted>  (the two last fields: tokens proposed from the request's
        // `predict=` ids and how many of them the target accepted; history-lookup drafts are counted on stderr)
        std::printf("DONE %d %d %.2f %.2f %s %llu %llu %d %llu %llu %llu %llu\n", gen_cnt, n, pp_ms, tg_ms, finish, mtp_accepted, mtp_drafted, reused,
                    (unsigned long long)(e.tier.hits - h0), (unsigned long long)(e.tier.hits - h0 + e.tier.misses - m0), pred_drafted, pred_accepted);
#if !defined(STRATA_USE_HIP)
        if (gpu_draws || gpu_ties)
            std::fprintf(stderr, "[ncx] GPU top-512 gen=%llu draws=%d cpu_fallback=%d\n", (unsigned long long)gen_no, gpu_draws, gpu_ties);
#endif
        if (look_drafted || pred_drafted)
            std::fprintf(stderr, "[ncx] spec: pred %llu/%llu accepted, lookup %llu/%llu accepted, %d tokens in %.0f ms\n", pred_accepted, pred_drafted, look_accepted, look_drafted,
                         gen_cnt, tg_ms);
        std::fflush(stdout);
    }
    rd.detach();
    return 0;
}
