// llama-mtmd-embd: one image through an mmproj, as the fork reads it, written out
//
// The image file is decoded by the helper that llama-mtmd-cli and llama-server use, preprocessed by the model's own
// preprocessor, and encoded by the model's vision graph, in one batch, as mtmd_encode() encodes the image chunk of a
// single-image prompt. What the preprocessor made (the pixels) and what the graph made (the embeddings) are written
// so that another implementation can be fed the same pixels and compared, token by token.
//
// Usage: llama-mtmd-embd --mmproj FILE --image FILE --out DIR [-t N] [-fa on|off|auto] [--gpu]
//
// DIR/pixels.f32  the preprocessor's entries, one after another: ny rows of nx pixels of 3 floats (R, G, B), as the
//                 graph's input takes them (normalized by the mmproj's mean and std)
// DIR/embd.f32    n_tokens rows of n_embd floats: the image's embeddings, the rows the text model is given
// DIR/embd.json   the image's size, each entry's size, n_tokens, n_embd, the projector and the settings
//
// No text model is loaded: the embeddings depend on the mmproj alone.

#include "debug/mtmd-debug.h"
#include "ggml-backend.h"
#include "mtmd-helper.h"
#include "mtmd.h"

#include <clocale>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static void usage(const char * prog) {
    fprintf(stderr, "usage: %s --mmproj FILE --image FILE --out DIR [-t N] [-fa on|off|auto] [--gpu]\n", prog);
}

static bool write_floats(const std::string & path, const float * data, size_t n) {
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) {
        fprintf(stderr, "cannot write %s\n", path.c_str());
        return false;
    }
    const bool ok = fwrite(data, sizeof(float), n, f) == n;
    return fclose(f) == 0 && ok;
}

static std::string json_string(const std::string & s) {
    std::string out = "\"";
    for (const char c : s) {
        if (c == '"' || c == '\\') {
            out += '\\';
            out += c;
        } else if ((unsigned char) c < 0x20) {
            char buf[8];
            snprintf(buf, sizeof(buf), "\\u%04x", (unsigned char) c);
            out += buf;
        } else {
            out += c;
        }
    }
    return out + "\"";
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    std::string mmproj, image, out, fa = "auto";
    int  n_threads = 4;
    bool use_gpu   = false;
    for (int i = 1; i < argc; i++) {
        const std::string arg = argv[i];
        const bool has_value = i + 1 < argc;
        if (arg == "--mmproj" && has_value) {
            mmproj = argv[++i];
        } else if (arg == "--image" && has_value) {
            image = argv[++i];
        } else if (arg == "--out" && has_value) {
            out = argv[++i];
        } else if ((arg == "-t" || arg == "--threads") && has_value) {
            n_threads = atoi(argv[++i]);
        } else if ((arg == "-fa" || arg == "--flash-attn") && has_value) {
            fa = argv[++i];
        } else if (arg == "--gpu") {
            use_gpu = true;
        } else {
            usage(argv[0]);
            return 2;
        }
    }
    if (mmproj.empty() || image.empty() || out.empty() || n_threads <= 0 || (fa != "on" && fa != "off" && fa != "auto")) {
        usage(argv[0]);
        return 2;
    }

    ggml_backend_load_all();

    mtmd_context_params params = mtmd_context_params_default();
    params.use_gpu         = use_gpu;
    params.n_threads       = n_threads;
    params.print_timings   = false;
    params.warmup          = false;
    params.flash_attn_type = fa == "on" ? LLAMA_FLASH_ATTN_TYPE_ENABLED
                           : fa == "off" ? LLAMA_FLASH_ATTN_TYPE_DISABLED
                                         : LLAMA_FLASH_ATTN_TYPE_AUTO;
    mtmd_context * ctx = mtmd_init_from_file(mmproj.c_str(), nullptr, params);
    if (!ctx) {
        fprintf(stderr, "cannot load the mmproj %s\n", mmproj.c_str());
        return 1;
    }
    if (!mtmd_support_vision(ctx)) {
        fprintf(stderr, "the mmproj %s has no vision encoder\n", mmproj.c_str());
        mtmd_free(ctx);
        return 1;
    }

    mtmd_helper_bitmap_wrapper wrapped = mtmd_helper_bitmap_init_from_file(ctx, image.c_str(), false, mtmd_helper_init_opt_default());
    if (!wrapped.bitmap || mtmd_bitmap_is_audio(wrapped.bitmap)) {
        fprintf(stderr, "cannot read the image %s\n", image.c_str());
        mtmd_free(ctx);
        return 1;
    }
    const int nx = (int) mtmd_bitmap_get_nx(wrapped.bitmap);
    const int ny = (int) mtmd_bitmap_get_ny(wrapped.bitmap);
    const unsigned char * data = mtmd_bitmap_get_data(wrapped.bitmap);
    std::vector<uint8_t> rgb(data, data + (size_t) nx * ny * 3);
    mtmd_bitmap_free(wrapped.bitmap);

    std::vector<mtmd_debug_image_entry> entries;
    std::vector<float> embd;
    int n_tokens = 0;
    int n_embd   = 0;
    if (!mtmd_debug_image_embd(ctx, rgb, nx, ny, entries, embd, n_tokens, n_embd)) {
        fprintf(stderr, "cannot encode the image %s\n", image.c_str());
        mtmd_free(ctx);
        return 1;
    }
    mtmd_free(ctx);

    std::vector<float> pixels;
    for (const auto & e : entries) {
        pixels.insert(pixels.end(), e.pixels.begin(), e.pixels.end());
    }
    if (!write_floats(out + "/pixels.f32", pixels.data(), pixels.size()) ||
        !write_floats(out + "/embd.f32", embd.data(), embd.size())) {
        return 1;
    }

    std::string json = "{\"mmproj\": " + json_string(mmproj) + ", \"image\": " + json_string(image);
    json += ", \"image_nx\": " + std::to_string(nx) + ", \"image_ny\": " + std::to_string(ny);
    json += ", \"entries\": [";
    for (size_t i = 0; i < entries.size(); i++) {
        json += (i ? ", " : "") + std::string("{\"nx\": ") + std::to_string(entries[i].nx) +
                ", \"ny\": " + std::to_string(entries[i].ny) + "}";
    }
    json += "], \"n_tokens\": " + std::to_string(n_tokens) + ", \"n_embd\": " + std::to_string(n_embd);
    json += ", \"threads\": " + std::to_string(n_threads) + ", \"flash_attn\": " + json_string(fa);
    json += ", \"gpu\": " + std::string(use_gpu ? "true" : "false") + "}\n";
    FILE * f = fopen((out + "/embd.json").c_str(), "w");
    if (!f || fputs(json.c_str(), f) < 0 || fclose(f) != 0) {
        fprintf(stderr, "cannot write %s/embd.json\n", out.c_str());
        return 1;
    }
    printf("%s", json.c_str());
    return 0;
}
