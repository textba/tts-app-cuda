/*
 * main.cu -- Text-to-Speech web application server in CUDA C
 *
 * Hybrid architecture: mongoose HTTP server in C, with CUDA kernels for
 * parallelisable text processing (sentence splitting, character counting,
 * chunk boundary detection).  API calls (Inworld TTS, OpenAI) use curl CLI.
 * Image rendering delegated to render_helper.py (Pillow/Pygments).
 *
 * Compile with nvcc (GPU) or gcc (CPU fallback with stubs) -- see Makefile.
 *
 * Port: 5017
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <sys/stat.h>
#include <ctype.h>

#include "mongoose.h"

/* --------------------------------------------------------------------------
 * Build mode: real CUDA or CPU stubs
 * -------------------------------------------------------------------------- */
#ifdef USE_CUDA
  #include <cuda_runtime.h>
#else
  /* CPU-only stubs so the code compiles with plain gcc/clang */
  #define __global__
  #define __device__
  #define __host__
  #define cudaMalloc(p, sz)        (*(p) = malloc(sz), 0)
  #define cudaFree(p)              free(p)
  #define cudaMemcpy(d,s,n,k)     memcpy(d,s,n)
  #define cudaMemcpyHostToDevice   0
  #define cudaMemcpyDeviceToHost   1
  #define cudaDeviceSynchronize()  ((void)0)
  #define cudaSuccess              0
  typedef int cudaError_t;
  /* Stub kernel launch -- just calls the function directly (single-thread) */
  #define KERNEL_LAUNCH(fn, blocks, threads, ...) fn(__VA_ARGS__)
#endif

#ifdef USE_CUDA
  #define KERNEL_LAUNCH(fn, blocks, threads, ...) \
      fn<<<blocks, threads>>>(__VA_ARGS__); cudaDeviceSynchronize()
#endif

/* --------------------------------------------------------------------------
 * Limits
 * -------------------------------------------------------------------------- */
#define MAX_TEXT        65536
#define MAX_SENTENCES   2048
#define MAX_CHUNKS       128
#define CHUNK_LIMIT     1000
#define MAX_BODY      (2*1024*1024)
#define MAX_HISTORY       50
#define HISTORY_FILE    "question_history.json"
#define AUDIO_DIR       "static/audio"
#define TEMPLATE_PATH   "templates/index.html"
#define RENDER_HELPER   "python3 render_helper.py"
#define APP_ROOT_DIR    "/Users/n/tts-app-cuda"

/* --------------------------------------------------------------------------
 * Environment keys (loaded from .env at startup)
 * -------------------------------------------------------------------------- */
static char g_openai_key[512]  = {0};
static char g_inworld_key[512] = {0};

static void load_env(void) {
    FILE *f = fopen(".env", "r");
    if (!f) return;
    char line[1024];
    while (fgets(line, sizeof(line), f)) {
        line[strcspn(line, "\r\n")] = 0;
        if (strncmp(line, "OPENAI_API_KEY=", 15) == 0)
            strncpy(g_openai_key, line + 15, sizeof(g_openai_key) - 1);
        else if (strncmp(line, "INWORLD_API_KEY=", 16) == 0)
            strncpy(g_inworld_key, line + 16, sizeof(g_inworld_key) - 1);
    }
    fclose(f);
}

/* --------------------------------------------------------------------------
 * Utility: UUID-like hex string
 * -------------------------------------------------------------------------- */
static void gen_hex_id(char *buf, int len) {
    static const char hex[] = "0123456789abcdef";
    static int seeded = 0;
    if (!seeded) { srand((unsigned)time(NULL) ^ (unsigned)getpid()); seeded = 1; }
    for (int i = 0; i < len; i++)
        buf[i] = hex[rand() % 16];
    buf[len] = '\0';
}

/* --------------------------------------------------------------------------
 * Utility: read entire file into malloc'd buffer
 * -------------------------------------------------------------------------- */
static char *read_file(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *buf = (char *)malloc(sz + 1);
    fread(buf, 1, sz, f);
    buf[sz] = '\0';
    fclose(f);
    if (out_len) *out_len = (size_t)sz;
    return buf;
}

/* --------------------------------------------------------------------------
 * Utility: simple JSON string extraction (no nesting)
 * -------------------------------------------------------------------------- */
static int json_get_string(const char *json, const char *key,
                            char *out, int out_sz) {
    char pattern[256];
    snprintf(pattern, sizeof(pattern), "\"%s\"", key);
    const char *p = strstr(json, pattern);
    if (!p) { out[0] = 0; return 0; }
    p += strlen(pattern);
    while (*p && (*p == ' ' || *p == ':' || *p == '\t')) p++;
    if (*p != '"') { out[0] = 0; return 0; }
    p++;
    int i = 0;
    while (*p && *p != '"' && i < out_sz - 1) {
        if (*p == '\\' && *(p+1)) { p++; }
        out[i++] = *p++;
    }
    out[i] = '\0';
    return i;
}

static int json_get_int(const char *json, const char *key, int def) {
    char pattern[256];
    snprintf(pattern, sizeof(pattern), "\"%s\"", key);
    const char *p = strstr(json, pattern);
    if (!p) return def;
    p += strlen(pattern);
    while (*p && (*p == ' ' || *p == ':' || *p == '\t')) p++;
    if (!isdigit(*p) && *p != '-') return def;
    return atoi(p);
}

static int json_get_bool(const char *json, const char *key, int def) {
    char pattern[256];
    snprintf(pattern, sizeof(pattern), "\"%s\"", key);
    const char *p = strstr(json, pattern);
    if (!p) return def;
    p += strlen(pattern);
    while (*p && (*p == ' ' || *p == ':' || *p == '\t')) p++;
    if (strncmp(p, "true", 4) == 0) return 1;
    if (strncmp(p, "false", 5) == 0) return 0;
    return def;
}

/* --------------------------------------------------------------------------
 * Utility: JSON-escape a string
 * -------------------------------------------------------------------------- */
static void json_escape(const char *src, char *dst, int dst_sz) {
    int j = 0;
    for (int i = 0; src[i] && j < dst_sz - 2; i++) {
        char c = src[i];
        if (c == '"' || c == '\\') { dst[j++] = '\\'; }
        else if (c == '\n') { dst[j++] = '\\'; dst[j++] = 'n'; continue; }
        else if (c == '\r') { dst[j++] = '\\'; dst[j++] = 'r'; continue; }
        else if (c == '\t') { dst[j++] = '\\'; dst[j++] = 't'; continue; }
        if (j < dst_sz - 1) dst[j++] = c;
    }
    dst[j] = '\0';
}

/* --------------------------------------------------------------------------
 * Utility: URL-decode in place
 * -------------------------------------------------------------------------- */
static void url_decode(char *s) {
    char *o = s;
    while (*s) {
        if (*s == '%' && isxdigit(s[1]) && isxdigit(s[2])) {
            char h[3] = {s[1], s[2], 0};
            *o++ = (char)strtol(h, NULL, 16);
            s += 3;
        } else if (*s == '+') {
            *o++ = ' '; s++;
        } else {
            *o++ = *s++;
        }
    }
    *o = '\0';
}

/* --------------------------------------------------------------------------
 * Utility: shell-escape a string (single-quote wrap, escape inner quotes)
 * -------------------------------------------------------------------------- */
static void shell_escape(const char *src, char *dst, int dst_sz) {
    int j = 0;
    dst[j++] = '\'';
    for (int i = 0; src[i] && j < dst_sz - 5; i++) {
        if (src[i] == '\'') {
            dst[j++] = '\''; dst[j++] = '\\';
            dst[j++] = '\''; dst[j++] = '\'';
        } else {
            dst[j++] = src[i];
        }
    }
    dst[j++] = '\'';
    dst[j] = '\0';
}

/* --------------------------------------------------------------------------
 * Utility: run command and capture stdout
 * -------------------------------------------------------------------------- */
static char *run_cmd(const char *cmd, size_t *out_len) {
    FILE *fp = popen(cmd, "r");
    if (!fp) return NULL;
    size_t cap = 4096, len = 0;
    char *buf = (char *)malloc(cap);
    while (1) {
        size_t n = fread(buf + len, 1, cap - len - 1, fp);
        if (n == 0) break;
        len += n;
        if (len >= cap - 1) { cap *= 2; buf = (char *)realloc(buf, cap); }
    }
    buf[len] = '\0';
    pclose(fp);
    if (out_len) *out_len = len;
    return buf;
}

/* ==========================================================================
 * CUDA KERNELS -- parallelisable text processing
 * ==========================================================================
 *
 * These run on the GPU when compiled with nvcc, or fall back to single-
 * threaded CPU execution otherwise.
 * ========================================================================== */

/* Kernel 1: character counting
 * Each thread counts characters in its assigned block of text.
 * Results are summed to get total non-whitespace character count.
 */
__global__ void kernel_char_count(const char *text, int text_len,
                                   int *counts, int block_size) {
#ifdef USE_CUDA
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
#else
    /* CPU stub: single pass */
    for (int tid = 0; tid * block_size < text_len; tid++) {
#endif
        int start = tid * block_size;
        if (start >= text_len) {
#ifdef USE_CUDA
            return;
#else
            break;
#endif
        }
        int end = start + block_size;
        if (end > text_len) end = text_len;
        int count = 0;
        for (int i = start; i < end; i++) {
            if (text[i] != ' ' && text[i] != '\n' &&
                text[i] != '\r' && text[i] != '\t')
                count++;
        }
        counts[tid] = count;
#ifndef USE_CUDA
    }
#endif
}

/* Kernel 2: sentence boundary detection
 * Each thread scans a block of text looking for sentence-ending punctuation
 * followed by whitespace.  Writes 1 at each boundary position.
 */
__global__ void kernel_sentence_boundaries(const char *text, int text_len,
                                            int *boundaries, int block_size) {
#ifdef USE_CUDA
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
#else
    for (int tid = 0; tid * block_size < text_len; tid++) {
#endif
        int start = tid * block_size;
        if (start >= text_len) {
#ifdef USE_CUDA
            return;
#else
            break;
#endif
        }
        int end = start + block_size;
        if (end > text_len) end = text_len;
        for (int i = start; i < end; i++) {
            if ((text[i] == '.' || text[i] == '!' || text[i] == '?') &&
                i + 1 < text_len &&
                (text[i+1] == ' ' || text[i+1] == '\n' || text[i+1] == '\r')) {
                boundaries[i] = 1;
            }
        }
#ifndef USE_CUDA
    }
#endif
}

/* Kernel 3: chunk boundary computation
 * Given sentence boundary positions, determine ~1000-char chunk splits.
 * Each thread checks one sentence boundary to see if it should be a chunk split.
 */
__global__ void kernel_chunk_boundaries(const int *sent_starts, int n_sents,
                                         const int *sent_lens,
                                         int *chunk_flags, int chunk_limit) {
#ifdef USE_CUDA
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_sents) return;
#else
    for (int tid = 0; tid < n_sents; tid++) {
#endif
        /* Mark where cumulative length since last chunk start exceeds limit */
        int cumul = 0;
        int last_chunk = 0;
        /* This is a sequential dependency so each thread re-scans up to its
           index -- wasteful on GPU but correct.  For short texts (<2048
           sentences) the overhead is negligible. */
        for (int i = 0; i <= tid; i++) {
            cumul += sent_lens[i];
            if (cumul > chunk_limit && i > last_chunk) {
                if (i == tid) chunk_flags[tid] = 1;
                cumul = sent_lens[i];
                last_chunk = i;
            }
        }
#ifndef USE_CUDA
    }
#endif
}


/* --------------------------------------------------------------------------
 * Host-side text processing that uses the CUDA kernels
 * -------------------------------------------------------------------------- */

/* Count non-whitespace characters using GPU */
static int cuda_char_count(const char *text, int text_len) {
    if (text_len <= 0) return 0;
    int block_size = 256;
    int n_blocks = (text_len + block_size - 1) / block_size;

    char *d_text;
    int *d_counts;
    int *h_counts = (int *)calloc(n_blocks, sizeof(int));

    cudaMalloc((void **)&d_text, text_len);
    cudaMalloc((void **)&d_counts, n_blocks * sizeof(int));
    cudaMemcpy(d_text, text, text_len, cudaMemcpyHostToDevice);
    cudaMemcpy(d_counts, h_counts, n_blocks * sizeof(int), cudaMemcpyHostToDevice);

    int threads = 256;
    int grid_ = (n_blocks + threads - 1) / threads;
    (void)grid_; (void)threads;
    KERNEL_LAUNCH(kernel_char_count, grid_, threads, d_text, text_len, d_counts, block_size);

    cudaMemcpy(h_counts, d_counts, n_blocks * sizeof(int), cudaMemcpyDeviceToHost);

    int total = 0;
    for (int i = 0; i < n_blocks; i++) total += h_counts[i];

    cudaFree(d_text);
    cudaFree(d_counts);
    free(h_counts);
    return total;
}

/* Split text into sentences using GPU boundary detection */
static int cuda_split_sentences(const char *text, int text_len,
                                 int *starts, int *lens) {
    if (text_len <= 0) return 0;

    int *d_boundaries;
    int *h_boundaries = (int *)calloc(text_len, sizeof(int));

    char *d_text;
    cudaMalloc((void **)&d_text, text_len);
    cudaMalloc((void **)&d_boundaries, text_len * sizeof(int));
    cudaMemcpy(d_text, text, text_len, cudaMemcpyHostToDevice);
    cudaMemcpy(d_boundaries, h_boundaries, text_len * sizeof(int), cudaMemcpyHostToDevice);

    int block_size = 256;
    int n_blocks = (text_len + block_size - 1) / block_size;
    int threads = 256;
    int grid_ = (n_blocks + threads - 1) / threads;
    (void)grid_; (void)threads;
    KERNEL_LAUNCH(kernel_sentence_boundaries, grid_, threads,
                  d_text, text_len, d_boundaries, block_size);

    cudaMemcpy(h_boundaries, d_boundaries, text_len * sizeof(int), cudaMemcpyDeviceToHost);

    /* Collect sentence starts and lengths */
    int n = 0;
    int sent_start = 0;
    /* Skip leading whitespace */
    while (sent_start < text_len &&
           (text[sent_start] == ' ' || text[sent_start] == '\n'))
        sent_start++;

    for (int i = 0; i < text_len && n < MAX_SENTENCES; i++) {
        if (h_boundaries[i]) {
            /* End of sentence at position i; next sentence starts after whitespace */
            int end = i + 1;
            starts[n] = sent_start;
            lens[n] = end - sent_start;
            n++;
            sent_start = end;
            while (sent_start < text_len &&
                   (text[sent_start] == ' ' || text[sent_start] == '\n'))
                sent_start++;
        }
    }
    /* Remainder */
    if (sent_start < text_len && n < MAX_SENTENCES) {
        starts[n] = sent_start;
        lens[n] = text_len - sent_start;
        if (lens[n] > 0) n++;
    }

    cudaFree(d_text);
    cudaFree(d_boundaries);
    free(h_boundaries);
    return n;
}

/* Build TTS chunks (~1000 chars each) from sentences using GPU */
static int cuda_build_chunks(const char *text, int text_len,
                              int *sent_starts, int *sent_lens, int n_sents,
                              char chunks[][CHUNK_LIMIT + 256], int max_chunks) {
    if (n_sents == 0) {
        int clen = text_len < CHUNK_LIMIT + 255 ? text_len : CHUNK_LIMIT + 255;
        memcpy(chunks[0], text, clen);
        chunks[0][clen] = '\0';
        return 1;
    }

    int *d_sent_lens, *d_chunk_flags;
    int *h_chunk_flags = (int *)calloc(n_sents, sizeof(int));

    cudaMalloc((void **)&d_sent_lens, n_sents * sizeof(int));
    cudaMalloc((void **)&d_chunk_flags, n_sents * sizeof(int));
    cudaMemcpy(d_sent_lens, sent_lens, n_sents * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_chunk_flags, h_chunk_flags, n_sents * sizeof(int), cudaMemcpyHostToDevice);

    /* Not needed on device but pass a dummy for sent_starts */
    int threads = 256;
    int grid_ = (n_sents + threads - 1) / threads;
    (void)grid_; (void)threads;
    KERNEL_LAUNCH(kernel_chunk_boundaries, grid_, threads,
                  NULL, n_sents, d_sent_lens, d_chunk_flags, CHUNK_LIMIT);

    cudaMemcpy(h_chunk_flags, d_chunk_flags, n_sents * sizeof(int), cudaMemcpyDeviceToHost);

    /* Assemble chunks */
    int nc = 0;
    int chunk_start_sent = 0;
    for (int i = 0; i < n_sents && nc < max_chunks; i++) {
        if (h_chunk_flags[i] && i > chunk_start_sent) {
            /* Flush sentences chunk_start_sent..i-1 into chunks[nc] */
            int pos = 0;
            for (int j = chunk_start_sent; j < i; j++) {
                int clen = sent_lens[j];
                if (pos + clen + 1 < CHUNK_LIMIT + 256) {
                    memcpy(chunks[nc] + pos, text + sent_starts[j], clen);
                    pos += clen;
                    chunks[nc][pos++] = ' ';
                }
            }
            if (pos > 0) pos--;
            chunks[nc][pos] = '\0';
            nc++;
            chunk_start_sent = i;
        }
    }
    /* Final chunk */
    if (chunk_start_sent < n_sents && nc < max_chunks) {
        int pos = 0;
        for (int j = chunk_start_sent; j < n_sents; j++) {
            int clen = sent_lens[j];
            if (pos + clen + 1 < CHUNK_LIMIT + 256) {
                memcpy(chunks[nc] + pos, text + sent_starts[j], clen);
                pos += clen;
                chunks[nc][pos++] = ' ';
            }
        }
        if (pos > 0) pos--;
        chunks[nc][pos] = '\0';
        nc++;
    }

    cudaFree(d_sent_lens);
    cudaFree(d_chunk_flags);
    free(h_chunk_flags);
    return nc;
}

/* ==========================================================================
 * Voice list -- fetch from Inworld API via curl
 * ========================================================================== */

typedef struct { char id[128]; char name[128]; } Voice;
static Voice g_voices[256];
static int g_nvoices = 0;

static void fetch_voices(void) {
    if (!g_inworld_key[0]) return;
    char cmd[1024];
    snprintf(cmd, sizeof(cmd),
        "curl -s -H 'Authorization: Basic %s' "
        "'https://api.inworld.ai/tts/v1/voices'",
        g_inworld_key);
    size_t len;
    char *resp = run_cmd(cmd, &len);
    if (!resp) return;

    /* Simple parse: find "voiceId":"..." and "displayName":"..." pairs */
    g_nvoices = 0;
    const char *p = resp;
    while ((p = strstr(p, "\"voiceId\"")) && g_nvoices < 256) {
        char vid[128] = {0}, dname[128] = {0};
        json_get_string(p, "voiceId", vid, sizeof(vid));
        json_get_string(p, "displayName", dname, sizeof(dname));
        if (vid[0] && strncmp(vid, "default-", 8) != 0) {
            strncpy(g_voices[g_nvoices].id, vid, 127);
            strncpy(g_voices[g_nvoices].name, dname[0] ? dname : vid, 127);
            g_nvoices++;
        }
        p++;
    }
    free(resp);
}

/* ==========================================================================
 * History management (JSON file)
 * ========================================================================== */

static char *load_history_raw(void) {
    size_t len;
    char *data = read_file(HISTORY_FILE, &len);
    if (!data) return strdup("[]");
    return data;
}

static void save_history_raw(const char *json) {
    FILE *f = fopen(HISTORY_FILE, "w");
    if (!f) return;
    fputs(json, f);
    fclose(f);
}

/* ==========================================================================
 * Template rendering: replace placeholder markers
 * ========================================================================== */

static char *render_index(void) {
    size_t tpl_len;
    char *tpl = read_file(TEMPLATE_PATH, &tpl_len);
    if (!tpl) return strdup("<h1>Template not found</h1>");

    /* Build voice options HTML */
    char voices_html[32768] = {0};
    int vpos = 0;
    for (int i = 0; i < g_nvoices && vpos < (int)sizeof(voices_html) - 256; i++) {
        int is_cedric = (strcmp(g_voices[i].id, "Cedric") == 0);
        vpos += snprintf(voices_html + vpos, sizeof(voices_html) - vpos,
            "<option value=\"%s\"%s>%s</option>\n",
            g_voices[i].id, is_cedric ? " selected" : "", g_voices[i].name);
    }
    if (g_nvoices == 0) {
        vpos += snprintf(voices_html + vpos, sizeof(voices_html) - vpos,
            "<option value=\"Brian\" selected>Brian</option>\n");
    }

    /* Replace <!--VOICE_OPTIONS--> */
    char *result = (char *)malloc(tpl_len + sizeof(voices_html) + 1024);
    char *vp = strstr(tpl, "<!--VOICE_OPTIONS-->");
    if (vp) {
        int before = (int)(vp - tpl);
        memcpy(result, tpl, before);
        int rpos = before;
        memcpy(result + rpos, voices_html, strlen(voices_html));
        rpos += strlen(voices_html);
        char *after = vp + strlen("<!--VOICE_OPTIONS-->");
        strcpy(result + rpos, after);
    } else {
        strcpy(result, tpl);
    }

    /* Remove OpenAI sections if no key */
    if (!g_openai_key[0]) {
        /* Strip content between HAS_OPENAI markers */
        char *s;
        while ((s = strstr(result, "<!--HAS_OPENAI_START-->")) != NULL) {
            char *e = strstr(s, "<!--HAS_OPENAI_END-->");
            if (!e) break;
            e += strlen("<!--HAS_OPENAI_END-->");
            memmove(s, e, strlen(e) + 1);
        }
    } else {
        /* Just remove the markers themselves */
        char *markers[] = {"<!--HAS_OPENAI_START-->", "<!--HAS_OPENAI_END-->"};
        for (int m = 0; m < 2; m++) {
            char *s;
            while ((s = strstr(result, markers[m])) != NULL) {
                memmove(s, s + strlen(markers[m]), strlen(s + strlen(markers[m])) + 1);
            }
        }
    }

    free(tpl);
    return result;
}

/* ==========================================================================
 * TTS via Inworld API (curl)
 * ========================================================================== */

static int inworld_tts_chunk(const char *text, const char *voice,
                              const char *out_path) {
    /* Write text to a temp file to avoid shell escaping issues */
    char tmpfile[512];
    snprintf(tmpfile, sizeof(tmpfile), "%s/tts_req_%d.json", AUDIO_DIR, rand());
    FILE *f = fopen(tmpfile, "w");
    if (!f) return -1;
    /* JSON-escape text */
    char *escaped = (char *)malloc(strlen(text) * 2 + 1);
    json_escape(text, escaped, strlen(text) * 2 + 1);
    fprintf(f, "{\"text\":\"%s\",\"voiceId\":\"%s\",\"modelId\":\"inworld-tts-1.5-max\"}",
            escaped, voice);
    free(escaped);
    fclose(f);

    char cmd[2048];
    snprintf(cmd, sizeof(cmd),
        "curl -s -X POST "
        "-H 'Authorization: Basic %s' "
        "-H 'Content-Type: application/json' "
        "-d @%s "
        "'https://api.inworld.ai/tts/v1/voice'",
        g_inworld_key, tmpfile);

    size_t resp_len;
    char *resp = run_cmd(cmd, &resp_len);
    remove(tmpfile);
    if (!resp) return -1;

    /* Extract audioContent (base64) */
    char *ac_start = strstr(resp, "\"audioContent\"");
    if (!ac_start) { free(resp); return -1; }
    ac_start = strchr(ac_start + 14, '"');
    if (!ac_start) { free(resp); return -1; }
    ac_start++;
    char *ac_end = strchr(ac_start, '"');
    if (!ac_end) { free(resp); return -1; }
    *ac_end = '\0';

    /* Decode base64 via command */
    char b64_path[512];
    snprintf(b64_path, sizeof(b64_path), "%s.b64", out_path);
    FILE *b64f = fopen(b64_path, "w");
    if (b64f) {
        fwrite(ac_start, 1, ac_end - ac_start, b64f);
        fclose(b64f);
    }
    free(resp);

    char decode_cmd[1024];
    snprintf(decode_cmd, sizeof(decode_cmd),
        "base64 -d < '%s' > '%s' && rm '%s'", b64_path, out_path, b64_path);
    system(decode_cmd);
    return 0;
}

/* ==========================================================================
 * Route handlers
 * ========================================================================== */

/* --- GET / --- */
static void handle_index(struct mg_connection *c, struct mg_http_message *hm) {
    char *html = render_index();
    mg_http_reply(c, 200, "Content-Type: text/html\r\n", "%s", html);
    free(html);
}

/* --- GET /static/... --- */
static void handle_static(struct mg_connection *c, struct mg_http_message *hm) {
    struct mg_http_serve_opts opts = {0};
    opts.root_dir = ".";
    mg_http_serve_dir(c, hm, &opts);
}

/* --- POST /synthesize --- */
static void handle_synthesize(struct mg_connection *c, struct mg_http_message *hm) {
    char text[MAX_TEXT] = {0};
    char voice[128] = "Brian";
    char tts_engine[64] = "elevenlabs";
    char image_path[512] = {0};
    char orientation[16] = "portrait";
    char resolution[16] = "1080p";
    int generate_text_video = 0;

    if (hm->body.len > 0 && hm->body.len < MAX_BODY) {
        char *body = (char *)malloc(hm->body.len + 1);
        memcpy(body, hm->body.buf, hm->body.len);
        body[hm->body.len] = '\0';

        json_get_string(body, "text", text, sizeof(text));
        json_get_string(body, "el_voice_id", voice, sizeof(voice));
        if (!voice[0]) json_get_string(body, "iw_voice", voice, sizeof(voice));
        if (!voice[0]) strcpy(voice, "Brian");
        json_get_string(body, "tts_engine", tts_engine, sizeof(tts_engine));
        json_get_string(body, "image_path", image_path, sizeof(image_path));
        json_get_string(body, "orientation", orientation, sizeof(orientation));
        json_get_string(body, "resolution", resolution, sizeof(resolution));
        generate_text_video = json_get_bool(body, "generate_text_video", 0);
        free(body);
    }

    if (!text[0]) {
        mg_http_reply(c, 400, "Content-Type: application/json\r\n",
                      "{\"error\":\"Text is required\"}");
        return;
    }

    char base[64];
    gen_hex_id(base, 32);

    char mp3_path[512], wav_path[512];
    snprintf(mp3_path, sizeof(mp3_path), "%s/%s.mp3", AUDIO_DIR, base);
    snprintf(wav_path, sizeof(wav_path), "%s/%s.wav", AUDIO_DIR, base);

    int text_len = (int)strlen(text);

    /* Use CUDA kernels to split text into sentences and build chunks */
    int sent_starts[MAX_SENTENCES], sent_lens[MAX_SENTENCES];
    int n_sents = cuda_split_sentences(text, text_len, sent_starts, sent_lens);

    /* Log CUDA-computed stats */
    int char_count = cuda_char_count(text, text_len);
    fprintf(stderr, "[CUDA] Text: %d chars, %d non-ws chars, %d sentences\n",
            text_len, char_count, n_sents);

    /* Build chunks via CUDA */
    static char chunks[MAX_CHUNKS][CHUNK_LIMIT + 256];
    int n_chunks = cuda_build_chunks(text, text_len,
                                      sent_starts, sent_lens, n_sents,
                                      chunks, MAX_CHUNKS);
    fprintf(stderr, "[CUDA] Split into %d TTS chunks\n", n_chunks);

    /* Generate TTS for each chunk via Inworld */
    char chunk_files[MAX_CHUNKS][512];
    for (int i = 0; i < n_chunks; i++) {
        snprintf(chunk_files[i], sizeof(chunk_files[i]),
                 "%s/%s_chunk%d.mp3", AUDIO_DIR, base, i);
        if (inworld_tts_chunk(chunks[i], voice, chunk_files[i]) != 0) {
            mg_http_reply(c, 500, "Content-Type: application/json\r\n",
                          "{\"error\":\"TTS API failed\"}");
            return;
        }
    }

    /* Concatenate chunks */
    if (n_chunks == 1) {
        rename(chunk_files[0], mp3_path);
    } else {
        char concat_path[512];
        snprintf(concat_path, sizeof(concat_path), "%s/%s_concat.txt", AUDIO_DIR, base);
        FILE *cf = fopen(concat_path, "w");
        for (int i = 0; i < n_chunks; i++)
            fprintf(cf, "file '%s'\n", chunk_files[i]);
        fclose(cf);

        char cmd[2048];
        snprintf(cmd, sizeof(cmd),
            "ffmpeg -y -f concat -safe 0 -i '%s' -c copy '%s' 2>/dev/null",
            concat_path, mp3_path);
        system(cmd);
        remove(concat_path);
        for (int i = 0; i < n_chunks; i++) remove(chunk_files[i]);
    }

    /* Convert to WAV */
    {
        char cmd[1024];
        snprintf(cmd, sizeof(cmd), "ffmpeg -y -i '%s' '%s' 2>/dev/null",
                 mp3_path, wav_path);
        system(cmd);
    }

    char video_url[512] = {0};

    /* Image-based video */
    if (image_path[0]) {
        char full_img[512];
        snprintf(full_img, sizeof(full_img), "%s/%s", AUDIO_DIR, image_path);
        struct stat st;
        if (stat(full_img, &st) == 0) {
            char video_path[512];
            snprintf(video_path, sizeof(video_path), "%s/%s.mp4", AUDIO_DIR, base);

            int out_w = 1080, out_h = 1920;
            if (strcmp(orientation, "landscape") == 0) {
                out_w = (strcmp(resolution, "720p") == 0) ? 1280 : 1920;
                out_h = (strcmp(resolution, "720p") == 0) ? 720 : 1080;
            } else {
                out_w = (strcmp(resolution, "720p") == 0) ? 720 : 1080;
                out_h = (strcmp(resolution, "720p") == 0) ? 1280 : 1920;
            }

            /* Get audio duration */
            char probe_cmd[1024];
            snprintf(probe_cmd, sizeof(probe_cmd),
                "ffprobe -v error -show_entries format=duration "
                "-of default=noprint_wrappers=1:nokey=1 '%s'", wav_path);
            char *dur_out = run_cmd(probe_cmd, NULL);
            double audio_dur = dur_out ? atof(dur_out) : 30.0;
            free(dur_out);
            double target_dur = audio_dur < 150 ? audio_dur : 150;

            /* Get image dimensions via identify or ffprobe */
            char id_cmd[1024];
            snprintf(id_cmd, sizeof(id_cmd),
                "ffprobe -v error -select_streams v:0 "
                "-show_entries stream=width,height "
                "-of csv=p=0 '%s'", full_img);
            char *dims = run_cmd(id_cmd, NULL);
            int img_w = out_w, img_h = out_h;
            if (dims) { sscanf(dims, "%d,%d", &img_w, &img_h); free(dims); }

            double scale_factor = (double)out_w / img_w;
            int scaled_h = (int)(img_h * scale_factor);

            char vf[1024];
            if (scaled_h <= out_h) {
                snprintf(vf, sizeof(vf),
                    "scale=%d:%d,pad=%d:%d:(ow-iw)/2:(oh-ih)/2:black,format=yuv420p",
                    out_w, scaled_h, out_w, out_h);
            } else {
                int scroll_dist = scaled_h - out_h;
                snprintf(vf, sizeof(vf),
                    "scale=%d:%d,crop=%d:%d:0:'min(%d,(%d)*t/%.2f)',format=yuv420p",
                    out_w, scaled_h, out_w, out_h, scroll_dist, scroll_dist, target_dur);
            }

            char cmd[4096];
            snprintf(cmd, sizeof(cmd),
                "ffmpeg -y -loop 1 -i '%s' -i '%s' "
                "-c:v libx264 -preset fast -crf 23 "
                "-c:a aac -b:a 128k -vf '%s' -r 30 -shortest '%s' 2>/dev/null",
                full_img, wav_path, vf, video_path);
            system(cmd);
            snprintf(video_url, sizeof(video_url), "/static/audio/%s.mp4", base);
        }
    }

    /* AI text video with highlighting */
    if (generate_text_video && !video_url[0]) {
        int out_w = 1080, out_h = 1920;
        if (strcmp(orientation, "landscape") == 0) {
            out_w = (strcmp(resolution, "720p") == 0) ? 1280 : 1920;
            out_h = (strcmp(resolution, "720p") == 0) ? 720 : 1080;
        } else {
            out_w = (strcmp(resolution, "720p") == 0) ? 720 : 1080;
            out_h = (strcmp(resolution, "720p") == 0) ? 1280 : 1920;
        }

        /* Get audio duration */
        char probe_cmd[1024];
        snprintf(probe_cmd, sizeof(probe_cmd),
            "ffprobe -v error -show_entries format=duration "
            "-of default=noprint_wrappers=1:nokey=1 '%s'", wav_path);
        char *dur_out = run_cmd(probe_cmd, NULL);
        double audio_dur = dur_out ? atof(dur_out) : 30.0;
        free(dur_out);

        char video_path[512];
        snprintf(video_path, sizeof(video_path), "%s/%s.mp4", AUDIO_DIR, base);

        /* Write text to temp file for render_helper */
        char text_tmp[512];
        snprintf(text_tmp, sizeof(text_tmp), "%s/%s_text.txt", AUDIO_DIR, base);
        FILE *tf = fopen(text_tmp, "w");
        if (tf) { fputs(text, tf); fclose(tf); }

        /* Call render_helper to generate highlighted frames */
        char escaped_text[MAX_TEXT * 2];
        shell_escape(text, escaped_text, sizeof(escaped_text));
        char cmd[MAX_TEXT * 2 + 1024];
        snprintf(cmd, sizeof(cmd),
            "cd '%s' && %s render_highlight %s %d %d %.4f '%s' '%s'",
            APP_ROOT_DIR, RENDER_HELPER, escaped_text,
            out_w, out_h, audio_dur, AUDIO_DIR, base);
        char *frames_json = run_cmd(cmd, NULL);

        if (frames_json && frames_json[0] == '[') {
            /* Call make_video */
            char escaped_frames[32768];
            shell_escape(frames_json, escaped_frames, sizeof(escaped_frames));
            char vid_cmd[65536];
            snprintf(vid_cmd, sizeof(vid_cmd),
                "cd '%s' && %s make_video %s '%s' '%s'",
                APP_ROOT_DIR, RENDER_HELPER, escaped_frames, wav_path, video_path);
            system(vid_cmd);
            snprintf(video_url, sizeof(video_url), "/static/audio/%s.mp4", base);
        }
        free(frames_json);
        remove(text_tmp);
    }

    /* Build response */
    char resp[2048];
    if (video_url[0]) {
        snprintf(resp, sizeof(resp),
            "{\"url\":\"/static/audio/%s.wav\","
            "\"mp3_url\":\"/static/audio/%s.mp3\","
            "\"video_url\":\"%s\"}",
            base, base, video_url);
    } else {
        snprintf(resp, sizeof(resp),
            "{\"url\":\"/static/audio/%s.wav\","
            "\"mp3_url\":\"/static/audio/%s.mp3\"}",
            base, base);
    }
    mg_http_reply(c, 200, "Content-Type: application/json\r\n", "%s", resp);
}

/* --- POST /ask-ai --- */
static void handle_ask_ai(struct mg_connection *c, struct mg_http_message *hm) {
    if (!g_openai_key[0]) {
        mg_http_reply(c, 400, "Content-Type: application/json\r\n",
                      "{\"error\":\"OpenAI API key not configured\"}");
        return;
    }

    char question[MAX_TEXT] = {0};
    int target_chars = 1700;
    int target_duration = 0;

    if (hm->body.len > 0) {
        char *body = (char *)malloc(hm->body.len + 1);
        memcpy(body, hm->body.buf, hm->body.len);
        body[hm->body.len] = '\0';
        json_get_string(body, "question", question, sizeof(question));
        target_chars = json_get_int(body, "target_chars", 0);
        target_duration = json_get_int(body, "target_duration", 0);
        free(body);
    }

    if (!question[0]) {
        mg_http_reply(c, 400, "Content-Type: application/json\r\n",
                      "{\"error\":\"Question is required\"}");
        return;
    }

    if (target_duration > 0) target_chars = target_duration * 15;
    if (target_chars <= 0) target_chars = 1700;
    if (target_chars < 200) target_chars = 200;
    if (target_chars > 20000) target_chars = 20000;

    /* Write request JSON to temp file */
    char tmpfile[512];
    snprintf(tmpfile, sizeof(tmpfile), "%s/ai_req_%d.json", AUDIO_DIR, rand());
    FILE *f = fopen(tmpfile, "w");
    if (!f) {
        mg_http_reply(c, 500, "Content-Type: application/json\r\n",
                      "{\"error\":\"Failed to create temp file\"}");
        return;
    }

    char escaped_q[MAX_TEXT * 2];
    json_escape(question, escaped_q, sizeof(escaped_q));

    fprintf(f,
        "{\"model\":\"gpt-4o\",\"messages\":["
        "{\"role\":\"system\",\"content\":\"You are a helpful assistant. "
        "Provide detailed, thorough answers suitable for being read aloud as speech. "
        "Your response must be approximately %d characters long. "
        "Elaborate with examples, context, and explanation to reach the target length. "
        "Do not use markdown, bullet points, or special formatting.\"},"
        "{\"role\":\"user\",\"content\":\"%s\"}"
        "]}",
        target_chars, escaped_q);
    fclose(f);

    char cmd[2048];
    snprintf(cmd, sizeof(cmd),
        "curl -s -X POST 'https://api.openai.com/v1/chat/completions' "
        "-H 'Authorization: Bearer %s' "
        "-H 'Content-Type: application/json' "
        "-d @%s",
        g_openai_key, tmpfile);

    char *resp = run_cmd(cmd, NULL);
    remove(tmpfile);

    if (!resp) {
        mg_http_reply(c, 500, "Content-Type: application/json\r\n",
                      "{\"error\":\"OpenAI API call failed\"}");
        return;
    }

    /* Extract content from response */
    char answer[MAX_TEXT] = {0};
    /* Find "content":"..." in the response */
    char *cp = strstr(resp, "\"content\"");
    if (cp) {
        /* Skip to the value */
        cp = strchr(cp + 9, ':');
        if (cp) {
            cp++;
            while (*cp == ' ' || *cp == '\t') cp++;
            if (*cp == '"') {
                cp++;
                int i = 0;
                while (*cp && i < MAX_TEXT - 1) {
                    if (*cp == '\\' && *(cp+1) == '"') { answer[i++] = '"'; cp += 2; }
                    else if (*cp == '\\' && *(cp+1) == 'n') { answer[i++] = '\n'; cp += 2; }
                    else if (*cp == '\\' && *(cp+1) == 'r') { cp += 2; }
                    else if (*cp == '\\' && *(cp+1) == 't') { answer[i++] = '\t'; cp += 2; }
                    else if (*cp == '\\' && *(cp+1) == '\\') { answer[i++] = '\\'; cp += 2; }
                    else if (*cp == '"') break;
                    else answer[i++] = *cp++;
                }
                answer[i] = '\0';
            }
        }
    }
    free(resp);

    if (!answer[0]) {
        mg_http_reply(c, 500, "Content-Type: application/json\r\n",
                      "{\"error\":\"Failed to parse AI response\"}");
        return;
    }

    /* Save to history */
    char *history = load_history_raw();
    char item_id[16];
    gen_hex_id(item_id, 8);
    char escaped_answer[MAX_TEXT * 2];
    json_escape(answer, escaped_answer, sizeof(escaped_answer));

    /* Build new history array */
    size_t new_hist_sz = strlen(history) + strlen(escaped_q) + strlen(escaped_answer) + 512;
    char *new_hist = (char *)malloc(new_hist_sz);
    if (history[0] == '[' && history[1] == ']') {
        snprintf(new_hist, new_hist_sz,
            "[{\"id\":\"%s\",\"question\":\"%s\",\"answer\":\"%s\",\"target_chars\":%d}]",
            item_id, escaped_q, escaped_answer, target_chars);
    } else {
        /* Prepend to existing array */
        snprintf(new_hist, new_hist_sz,
            "[{\"id\":\"%s\",\"question\":\"%s\",\"answer\":\"%s\",\"target_chars\":%d},%s",
            item_id, escaped_q, escaped_answer, target_chars, history + 1);
    }
    save_history_raw(new_hist);
    free(new_hist);
    free(history);

    /* Return answer */
    char resp_buf[MAX_TEXT * 2 + 128];
    snprintf(resp_buf, sizeof(resp_buf), "{\"text\":\"%s\"}", escaped_answer);
    mg_http_reply(c, 200, "Content-Type: application/json\r\n", "%s", resp_buf);
}

/* --- POST /code-walkthrough --- */
static void handle_code_walkthrough(struct mg_connection *c, struct mg_http_message *hm) {
    if (!g_openai_key[0]) {
        mg_http_reply(c, 400, "Content-Type: application/json\r\n",
                      "{\"error\":\"OpenAI API key required\"}");
        return;
    }

    char voice[128] = "Cedric";
    char orientation[16] = "landscape";
    char resolution[16] = "1080p";

    if (hm->body.len > 0) {
        char *body = (char *)malloc(hm->body.len + 1);
        memcpy(body, hm->body.buf, hm->body.len);
        body[hm->body.len] = '\0';
        json_get_string(body, "el_voice_id", voice, sizeof(voice));
        json_get_string(body, "orientation", orientation, sizeof(orientation));
        json_get_string(body, "resolution", resolution, sizeof(resolution));
        free(body);
    }
    if (!voice[0]) strcpy(voice, "Cedric");

    /* Read main.cu source code */
    size_t code_len;
    char *code = read_file("main.cu", &code_len);
    if (!code) {
        mg_http_reply(c, 500, "Content-Type: application/json\r\n",
                      "{\"error\":\"Could not read source code\"}");
        return;
    }

    /* Write code to temp for escaping */
    char code_tmp[512];
    snprintf(code_tmp, sizeof(code_tmp), "%s/code_tmp_%d.txt", AUDIO_DIR, rand());
    FILE *ctf = fopen(code_tmp, "w");
    if (ctf) { fwrite(code, 1, code_len, ctf); fclose(ctf); }

    /* Ask OpenAI for narration */
    char ai_tmp[512];
    snprintf(ai_tmp, sizeof(ai_tmp), "%s/cw_req_%d.json", AUDIO_DIR, rand());
    FILE *af = fopen(ai_tmp, "w");
    if (!af) { free(code); mg_http_reply(c, 500, "Content-Type: application/json\r\n",
        "{\"error\":\"temp file error\"}"); return; }

    char *escaped_code = (char *)malloc(code_len * 2 + 1);
    json_escape(code, escaped_code, code_len * 2 + 1);

    fprintf(af,
        "{\"model\":\"gpt-4o\",\"messages\":["
        "{\"role\":\"system\",\"content\":\"You are narrating a code walkthrough video. "
        "The viewer is watching syntax-highlighted CUDA C code scroll by on screen. "
        "Describe what the code does section by section, as if you're presenting it. "
        "Be engaging and clear. Do not use markdown or special formatting. "
        "Speak naturally as if talking to a developer watching the video. "
        "Your response should be approximately 3000 characters to create a roughly "
        "2-3 minute video.\"},"
        "{\"role\":\"user\",\"content\":\"Narrate this CUDA C code:\\n\\n%s\"}"
        "]}", escaped_code);
    free(escaped_code);
    fclose(af);

    char cmd[2048];
    snprintf(cmd, sizeof(cmd),
        "curl -s -X POST 'https://api.openai.com/v1/chat/completions' "
        "-H 'Authorization: Bearer %s' "
        "-H 'Content-Type: application/json' "
        "-d @%s",
        g_openai_key, ai_tmp);

    char *ai_resp = run_cmd(cmd, NULL);
    remove(ai_tmp);

    char narration[MAX_TEXT] = {0};
    if (ai_resp) {
        char *cp = strstr(ai_resp, "\"content\"");
        if (cp) {
            cp = strchr(cp + 9, ':');
            if (cp) {
                cp++;
                while (*cp == ' ' || *cp == '\t') cp++;
                if (*cp == '"') {
                    cp++;
                    int i = 0;
                    while (*cp && i < MAX_TEXT - 1) {
                        if (*cp == '\\' && *(cp+1) == '"') { narration[i++] = '"'; cp += 2; }
                        else if (*cp == '\\' && *(cp+1) == 'n') { narration[i++] = '\n'; cp += 2; }
                        else if (*cp == '\\' && *(cp+1) == 'r') { cp += 2; }
                        else if (*cp == '\\' && *(cp+1) == 't') { narration[i++] = '\t'; cp += 2; }
                        else if (*cp == '\\' && *(cp+1) == '\\') { narration[i++] = '\\'; cp += 2; }
                        else if (*cp == '"') break;
                        else narration[i++] = *cp++;
                    }
                    narration[i] = '\0';
                }
            }
        }
        free(ai_resp);
    }

    if (!narration[0]) {
        free(code);
        mg_http_reply(c, 500, "Content-Type: application/json\r\n",
                      "{\"error\":\"AI narration failed\"}");
        return;
    }

    /* Generate TTS audio from narration using CUDA chunking */
    char base[64];
    gen_hex_id(base, 32);
    char mp3_path[512], wav_path[512];
    snprintf(mp3_path, sizeof(mp3_path), "%s/%s.mp3", AUDIO_DIR, base);
    snprintf(wav_path, sizeof(wav_path), "%s/%s.wav", AUDIO_DIR, base);

    int narr_len = (int)strlen(narration);
    int sent_starts[MAX_SENTENCES], sent_lens[MAX_SENTENCES];
    int n_sents = cuda_split_sentences(narration, narr_len, sent_starts, sent_lens);

    static char chunks[MAX_CHUNKS][CHUNK_LIMIT + 256];
    int n_chunks = cuda_build_chunks(narration, narr_len,
                                      sent_starts, sent_lens, n_sents,
                                      chunks, MAX_CHUNKS);

    char chunk_files[MAX_CHUNKS][512];
    for (int i = 0; i < n_chunks; i++) {
        snprintf(chunk_files[i], sizeof(chunk_files[i]),
                 "%s/%s_cw_chunk%d.mp3", AUDIO_DIR, base, i);
        inworld_tts_chunk(chunks[i], voice, chunk_files[i]);
    }

    if (n_chunks == 1) {
        rename(chunk_files[0], mp3_path);
    } else {
        char concat_path[512];
        snprintf(concat_path, sizeof(concat_path), "%s/%s_cw_concat.txt", AUDIO_DIR, base);
        FILE *cf = fopen(concat_path, "w");
        for (int i = 0; i < n_chunks; i++)
            fprintf(cf, "file '%s'\n", chunk_files[i]);
        fclose(cf);
        char ccmd[2048];
        snprintf(ccmd, sizeof(ccmd),
            "ffmpeg -y -f concat -safe 0 -i '%s' -c copy '%s' 2>/dev/null",
            concat_path, mp3_path);
        system(ccmd);
        remove(concat_path);
        for (int i = 0; i < n_chunks; i++) remove(chunk_files[i]);
    }

    /* WAV conversion */
    {
        char ccmd[1024];
        snprintf(ccmd, sizeof(ccmd), "ffmpeg -y -i '%s' '%s' 2>/dev/null", mp3_path, wav_path);
        system(ccmd);
    }

    /* Get audio duration */
    char probe_cmd[1024];
    snprintf(probe_cmd, sizeof(probe_cmd),
        "ffprobe -v error -show_entries format=duration "
        "-of default=noprint_wrappers=1:nokey=1 '%s'", wav_path);
    char *dur_out = run_cmd(probe_cmd, NULL);
    double audio_dur = dur_out ? atof(dur_out) : 30.0;
    free(dur_out);

    /* Render code image via Python helper */
    int out_w = 1920, out_h = 1080;
    if (strcmp(orientation, "landscape") == 0) {
        out_w = (strcmp(resolution, "720p") == 0) ? 1280 : 1920;
        out_h = (strcmp(resolution, "720p") == 0) ? 720 : 1080;
    } else {
        out_w = (strcmp(resolution, "720p") == 0) ? 720 : 1080;
        out_h = (strcmp(resolution, "720p") == 0) ? 1280 : 1920;
    }

    char code_img_path[512];
    snprintf(code_img_path, sizeof(code_img_path), "%s/%s_code.png", AUDIO_DIR, base);

    char render_cmd[2048];
    snprintf(render_cmd, sizeof(render_cmd),
        "cd '%s' && %s render_code '%s' %d %d '%s' c",
        APP_ROOT_DIR, RENDER_HELPER, code_tmp, out_w, out_h, code_img_path);
    char *render_out = run_cmd(render_cmd, NULL);
    int img_w = out_w, img_h = out_h;
    if (render_out) {
        sscanf(render_out, "%d %d", &img_w, &img_h);
        free(render_out);
    }
    remove(code_tmp);

    /* Generate scrolling video */
    char video_path[512];
    snprintf(video_path, sizeof(video_path), "%s/%s.mp4", AUDIO_DIR, base);

    char vf[1024];
    if (img_h <= out_h) {
        snprintf(vf, sizeof(vf), "format=yuv420p");
    } else {
        int scroll_dist = img_h - out_h;
        snprintf(vf, sizeof(vf),
            "crop=%d:%d:0:'min(%d,%d*t/%.2f)',format=yuv420p",
            out_w, out_h, scroll_dist, scroll_dist, audio_dur);
    }

    char vid_cmd[4096];
    snprintf(vid_cmd, sizeof(vid_cmd),
        "ffmpeg -y -loop 1 -i '%s' -i '%s' "
        "-c:v libx264 -preset fast -crf 23 "
        "-c:a aac -b:a 128k -vf '%s' -r 30 -shortest '%s' 2>/dev/null",
        code_img_path, wav_path, vf, video_path);
    system(vid_cmd);
    remove(code_img_path);

    /* Build response */
    char escaped_narr[MAX_TEXT * 2];
    json_escape(narration, escaped_narr, sizeof(escaped_narr));

    size_t resp_sz = strlen(escaped_narr) + 1024;
    char *resp_buf = (char *)malloc(resp_sz);
    snprintf(resp_buf, resp_sz,
        "{\"url\":\"/static/audio/%s.wav\","
        "\"mp3_url\":\"/static/audio/%s.mp3\","
        "\"video_url\":\"/static/audio/%s.mp4\","
        "\"narration\":\"%s\"}",
        base, base, base, escaped_narr);

    mg_http_reply(c, 200, "Content-Type: application/json\r\n", "%s", resp_buf);
    free(resp_buf);
    free(code);
}

/* --- GET /history --- */
static void handle_history_get(struct mg_connection *c, struct mg_http_message *hm) {
    char *history = load_history_raw();
    mg_http_reply(c, 200, "Content-Type: application/json\r\n", "%s", history);
    free(history);
}

/* --- DELETE /history/:id --- */
static void handle_history_delete(struct mg_connection *c, struct mg_http_message *hm) {
    /* Extract ID from URI: /history/XXXXXXXX */
    char id[64] = {0};
    const char *p = hm->uri.buf + strlen("/history/");
    int i = 0;
    while (*p && *p != ' ' && *p != '?' && i < 63)
        id[i++] = *p++;
    id[i] = '\0';

    if (!id[0]) {
        mg_http_reply(c, 400, "Content-Type: application/json\r\n",
                      "{\"error\":\"ID required\"}");
        return;
    }

    /* Simple approach: load, find and remove the item, save */
    char *history = load_history_raw();
    /* Find "id":"XXXX" and remove that object */
    char pattern[128];
    snprintf(pattern, sizeof(pattern), "\"id\":\"%s\"", id);
    char *found = strstr(history, pattern);

    if (found) {
        /* Find the start of this object (search backwards for '{') */
        char *obj_start = found;
        while (obj_start > history && *obj_start != '{') obj_start--;
        /* Find the end of this object (find matching '}') */
        char *obj_end = found;
        int depth = 0;
        /* Move to start of object first */
        char *scan = obj_start;
        while (*scan) {
            if (*scan == '{') depth++;
            if (*scan == '}') { depth--; if (depth == 0) { obj_end = scan; break; } }
            scan++;
        }
        /* Remove the object and any trailing/leading comma */
        char *del_start = obj_start;
        char *del_end = obj_end + 1;
        if (*del_end == ',') del_end++;
        else if (del_start > history && *(del_start - 1) == ',') del_start--;

        memmove(del_start, del_end, strlen(del_end) + 1);
    }

    save_history_raw(history);
    free(history);
    mg_http_reply(c, 200, "Content-Type: application/json\r\n", "{\"ok\":true}");
}

/* --- POST /ocr --- */
static void handle_ocr(struct mg_connection *c, struct mg_http_message *hm) {
    /* Parse multipart form data to extract the image */
    struct mg_http_part part;
    size_t pos = 0;
    char save_path[512] = {0};
    char filename[256] = {0};

    while ((pos = mg_http_next_multipart(hm->body, pos, &part)) > 0) {
        if (part.name.len > 0 && mg_strcmp(part.name, mg_str("image")) == 0) {
            /* Generate filename */
            char hex[32];
            gen_hex_id(hex, 16);
            const char *orig = part.filename.buf;
            int orig_len = (int)part.filename.len;
            if (orig_len > 200) orig_len = 200;
            char orig_name[256] = {0};
            memcpy(orig_name, orig, orig_len);
            snprintf(filename, sizeof(filename), "%s_%s", hex, orig_name);
            snprintf(save_path, sizeof(save_path), "%s/%s", AUDIO_DIR, filename);

            /* Write image data */
            FILE *f = fopen(save_path, "wb");
            if (f) {
                fwrite(part.body.buf, 1, part.body.len, f);
                fclose(f);
            }
            break;
        }
    }

    if (!save_path[0]) {
        mg_http_reply(c, 400, "Content-Type: application/json\r\n",
                      "{\"error\":\"No image uploaded\"}");
        return;
    }

    /* Run OCR via Python helper */
    char cmd[1024];
    snprintf(cmd, sizeof(cmd),
        "cd '%s' && %s ocr '%s'", APP_ROOT_DIR, RENDER_HELPER, save_path);
    char *ocr_text = run_cmd(cmd, NULL);

    if (!ocr_text || !ocr_text[0]) {
        free(ocr_text);
        mg_http_reply(c, 400, "Content-Type: application/json\r\n",
                      "{\"error\":\"No text found in image\"}");
        return;
    }

    /* Trim trailing newline */
    int tlen = strlen(ocr_text);
    while (tlen > 0 && (ocr_text[tlen-1] == '\n' || ocr_text[tlen-1] == '\r'))
        ocr_text[--tlen] = '\0';

    char escaped[MAX_TEXT * 2];
    json_escape(ocr_text, escaped, sizeof(escaped));

    char escaped_fn[1024];
    json_escape(filename, escaped_fn, sizeof(escaped_fn));

    char resp[MAX_TEXT * 2 + 256];
    snprintf(resp, sizeof(resp),
        "{\"text\":\"%s\",\"image_path\":\"%s\"}", escaped, escaped_fn);

    mg_http_reply(c, 200, "Content-Type: application/json\r\n", "%s", resp);
    free(ocr_text);
}

/* ==========================================================================
 * Main event handler
 * ========================================================================== */

static void ev_handler(struct mg_connection *c, int ev, void *ev_data) {
    if (ev != MG_EV_HTTP_MSG) return;
    struct mg_http_message *hm = (struct mg_http_message *)ev_data;

    if (mg_match(hm->uri, mg_str("/"), NULL)) {
        handle_index(c, hm);
    } else if (mg_match(hm->uri, mg_str("/synthesize"), NULL)) {
        handle_synthesize(c, hm);
    } else if (mg_match(hm->uri, mg_str("/ask-ai"), NULL)) {
        handle_ask_ai(c, hm);
    } else if (mg_match(hm->uri, mg_str("/code-walkthrough"), NULL)) {
        handle_code_walkthrough(c, hm);
    } else if (mg_match(hm->uri, mg_str("/history"), NULL) &&
               mg_strcmp(hm->method, mg_str("GET")) == 0) {
        handle_history_get(c, hm);
    } else if (mg_match(hm->uri, mg_str("/history/*"), NULL) &&
               mg_strcmp(hm->method, mg_str("DELETE")) == 0) {
        handle_history_delete(c, hm);
    } else if (mg_match(hm->uri, mg_str("/ocr"), NULL)) {
        handle_ocr(c, hm);
    } else if (mg_match(hm->uri, mg_str("/static/**"), NULL)) {
        handle_static(c, hm);
    } else {
        mg_http_reply(c, 404, "Content-Type: application/json\r\n",
                      "{\"error\":\"Not found\"}");
    }
}

/* ==========================================================================
 * main()
 * ========================================================================== */

int main(int argc, char *argv[]) {
    /* Change to app directory */
    chdir(APP_ROOT_DIR);

    /* Load environment */
    load_env();
    fprintf(stderr, "OpenAI key: %s\n", g_openai_key[0] ? "configured" : "not set");
    fprintf(stderr, "Inworld key: %s\n", g_inworld_key[0] ? "configured" : "not set");

    /* Create audio directory */
    mkdir(AUDIO_DIR, 0755);

    /* Fetch voice list */
    fprintf(stderr, "Fetching voice list from Inworld...\n");
    fetch_voices();
    fprintf(stderr, "Found %d voices\n", g_nvoices);

    /* Test CUDA */
#ifdef USE_CUDA
    int device_count = 0;
    cudaGetDeviceCount(&device_count);
    fprintf(stderr, "CUDA devices: %d\n", device_count);
#else
    fprintf(stderr, "Running in CPU-stub mode (no CUDA)\n");
#endif

    /* Quick CUDA kernel test */
    const char *test = "Hello world. This is a test. How are you?";
    int cc = cuda_char_count(test, strlen(test));
    fprintf(stderr, "[CUDA test] char_count(\"%s\") = %d\n", test, cc);

    /* Start mongoose server */
    struct mg_mgr mgr;
    mg_mgr_init(&mgr);

    const char *url = "http://0.0.0.0:5017";
    struct mg_connection *c = mg_http_listen(&mgr, url, ev_handler, NULL);
    if (!c) {
        fprintf(stderr, "Failed to bind to %s\n", url);
        return 1;
    }

    fprintf(stderr, "\n=== TTS-App CUDA C server running on http://localhost:5017 ===\n\n");

    for (;;) mg_mgr_poll(&mgr, 100);

    mg_mgr_free(&mgr);
    return 0;
}
