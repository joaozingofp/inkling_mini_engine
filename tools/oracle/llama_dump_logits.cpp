// tools/oracle/llama_dump_logits.cpp
// Build against a local llama.cpp checkout ($LLAMA_DIR):
//   g++ -O3 -std=c++17 tools/oracle/llama_dump_logits.cpp \
//     -I"$LLAMA_DIR/include" -I"$LLAMA_DIR/ggml/include" \
//     -L"$LLAMA_DIR/build/bin" -Wl,-rpath,"$LLAMA_DIR/build/bin" \
//     -lllama -lggml -o build/llama_dump_logits
//
// Usage:
//   ./build/llama_dump_logits <model.gguf> <tokens.u32> <logits_out.bin> [ngl=0] [threads=5] [n_batch=256]

#include "llama.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr,
            "Usage: %s <model.gguf> <tokens.u32> <logits_out.bin> [ngl=0] [threads=5] [n_batch=256]\n",
            argv[0]);
        return 1;
    }

    const char* model_path  = argv[1];
    const char* tokens_path = argv[2];
    const char* logits_path = argv[3];
    const int32_t ngl       = (argc > 4) ? std::atoi(argv[4]) : 0;
    const int32_t n_threads = (argc > 5) ? std::atoi(argv[5]) : 5;
    const int32_t n_batch   = (argc > 6) ? std::atoi(argv[6]) : 256;

    // 1. Load canonical uint32 token stream
    std::ifstream tf(tokens_path, std::ios::binary | std::ios::ate);
    if (!tf) {
        std::fprintf(stderr, "ERROR: cannot open %s\n", tokens_path);
        return 1;
    }
    const std::streamsize fbytes = tf.tellg();
    if (fbytes < 8 || (fbytes % 4) != 0) {
        std::fprintf(stderr, "ERROR: invalid token file size %lld B\n", static_cast<long long>(fbytes));
        return 1;
    }
    const int32_t n_tokens = static_cast<int32_t>(fbytes / 4);
    const int32_t n_eval   = n_tokens - 1; // logits[i] predicts tokens[i + 1]
    std::vector<uint32_t> tokens(static_cast<size_t>(n_tokens));
    tf.seekg(0);
    tf.read(reinterpret_cast<char*>(tokens.data()), fbytes);

    // 2. Init llama.cpp backends & mmap model
    ggml_backend_load_all();
    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers       = ngl;
    mparams.load_mode          = LLAMA_LOAD_MODE_MMAP;

    llama_model* model = llama_model_load_from_file(model_path, mparams);
    if (!model) {
        std::fprintf(stderr, "ERROR: failed to load GGUF %s\n", model_path);
        llama_backend_free();
        return 1;
    }

    const llama_vocab* vocab = llama_model_get_vocab(model);
    const int32_t n_vocab    = llama_vocab_n_tokens(vocab);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx                = std::max<uint32_t>(512u, static_cast<uint32_t>(n_eval + 16));
    cparams.n_batch              = static_cast<uint32_t>(n_batch);
    cparams.n_ubatch             = static_cast<uint32_t>(n_batch);
    cparams.n_threads            = n_threads;
    cparams.n_threads_batch      = n_threads;

    llama_context* ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        std::fprintf(stderr, "ERROR: failed to create llama_context\n");
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    std::ofstream out(logits_path, std::ios::binary | std::ios::trunc);
    if (!out) {
        std::fprintf(stderr, "ERROR: cannot open output %s\n", logits_path);
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    // 3. Chunked decode over tokens[0 .. n_eval - 1], dumping full FP32 logits per position
    llama_batch batch = llama_batch_init(n_batch, 0, 1);
    for (int32_t off = 0; off < n_eval; off += n_batch) {
        const int32_t chunk = std::min<int32_t>(n_batch, n_eval - off);
        batch.n_tokens = chunk;
        for (int32_t i = 0; i < chunk; ++i) {
            batch.token[i]     = static_cast<llama_token>(tokens[static_cast<size_t>(off + i)]);
            batch.pos[i]       = static_cast<llama_pos>(off + i);
            batch.n_seq_id[i]  = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i]    = 1;
        }
        if (llama_decode(ctx, batch) != 0) {
            std::fprintf(stderr, "ERROR: llama_decode failed at offset %d\n", off);
            llama_batch_free(batch);
            llama_free(ctx);
            llama_model_free(model);
            llama_backend_free();
            return 1;
        }
        for (int32_t i = 0; i < chunk; ++i) {
            const float* logits = llama_get_logits_ith(ctx, i);
            if (!logits) {
                std::fprintf(stderr, "ERROR: null logits at pos %d\n", off + i);
                return 1;
            }
            out.write(reinterpret_cast<const char*>(logits),
                      static_cast<std::streamsize>(n_vocab) * static_cast<std::streamsize>(sizeof(float)));
        }
    }

    std::fprintf(stderr, "[llama_dump_logits] wrote %d x %d FP32 logits -> %s\n",
                 n_eval, n_vocab, logits_path);

    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return out.good() ? 0 : 1;
}
