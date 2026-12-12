// dump_logits: run llama.cpp on a token-id file and write logits for every position (f32, [n_tok][n_vocab]),
// then optionally greedy-decode N tokens and print the ids. Reference side of the lfm3-rs parity checks.
// usage: dump-logits model.gguf tokens.txt out.f32 [n_gen=0] [threads=16]
#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <fstream>
int main(int argc, char ** argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s model tokens.txt out.f32 [n_gen] [threads]\n", argv[0]); return 1; }
    int n_gen = argc > 4 ? atoi(argv[4]) : 0;
    int nt    = argc > 5 ? atoi(argv[5]) : 16;
    std::vector<llama_token> toks; { std::ifstream f(argv[2]); int t; while (f >> t) toks.push_back(t); }
    llama_backend_init();
    ggml_backend_load_all();
    auto mp = llama_model_default_params(); mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 2;
    auto cp = llama_context_default_params();
    cp.n_ctx = toks.size() + n_gen + 16; cp.n_batch = cp.n_ctx; cp.n_ubatch = 512; cp.n_threads = nt; cp.n_threads_batch = nt;
    llama_context * ctx = llama_init_from_model(model, cp);
    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(model));
    FILE * out = fopen(argv[3], "wb");
    // one token at a time: every position's logits, decode-path numerics (same as the runner's decode)
    for (size_t i = 0; i < toks.size(); ++i) {
        llama_batch b = llama_batch_get_one(&toks[i], 1);
        if (llama_decode(ctx, b)) { fprintf(stderr, "decode failed at %zu\n", i); return 3; }
        fwrite(llama_get_logits_ith(ctx, -1), sizeof(float), nv, out);
    }
    fclose(out);
    llama_token cur = 0;
    { const float * l = llama_get_logits_ith(ctx, -1); int best = 0; for (int v = 1; v < nv; ++v) if (l[v] > l[best]) best = v; cur = best; }
    printf("gen:");
    for (int g = 0; g < n_gen; ++g) {
        printf(" %d", cur);
        llama_batch b = llama_batch_get_one(&cur, 1);
        if (llama_decode(ctx, b)) return 4;
        const float * l = llama_get_logits_ith(ctx, -1); int best = 0; for (int v = 1; v < nv; ++v) if (l[v] > l[best]) best = v; cur = best;
    }
    printf("\n");
    llama_free(ctx); llama_model_free(model);
    return 0;
}
