// Batch SDDL2 compression driver for the OpenZL spike.
//
// The OpenZL 0.3.0 Python bindings cannot carry SDDL2 bytecode: the
// binding takes it as a text string, and any bytecode byte >= 0x80 is
// corrupted by the text encoding, after which the segmenter rejects
// the bytecode as malformed. This driver is the workaround: it links
// the C library directly, registers an SDDL2 graph (compiled from a
// description by the tree's sddl2_compiler + sddl2_assembler) with the
// generic graph as successor, and compresses every file pair listed
// in a manifest.
//
// Usage: sddl2_driver BYTECODE MANIFEST [FORMAT_VERSION]
//   MANIFEST lines: input_path <TAB> output_path
//   FORMAT_VERSION defaults to 27, the max format version the spike's
//   Python bindings (openzl 0.3.0 wheel) can decode; this source tree
//   goes to 28, and frames written at 28 are rejected by the wheel's
//   decoder, which is how the spike verifies round-trips.
// Prints one line: total_in total_out elapsed_ms (compression only).

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "openzl/zl_compress.h"
#include "openzl/zl_compressor.h"
#include "openzl/zl_errors.h"
#include "openzl/zl_version.h"
#include "openzl/codecs/zl_generic.h"
#include "openzl/codecs/zl_sddl2.h"

static void* read_file(const char* path, size_t* out_size)
{
    FILE* f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "cannot open %s\n", path);
        exit(1);
    }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    void* buf = malloc(n > 0 ? (size_t)n : 1);
    if (n > 0 && fread(buf, 1, (size_t)n, f) != (size_t)n) {
        fprintf(stderr, "cannot read %s\n", path);
        exit(1);
    }
    fclose(f);
    *out_size = (size_t)n;
    return buf;
}

static void write_file(const char* path, const void* buf, size_t size)
{
    FILE* f = fopen(path, "wb");
    if (!f) {
        fprintf(stderr, "cannot write %s\n", path);
        exit(1);
    }
    if (size > 0 && fwrite(buf, 1, size, f) != size) {
        fprintf(stderr, "cannot write %s\n", path);
        exit(1);
    }
    fclose(f);
}

static double now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

int main(int argc, char** argv)
{
    if (argc < 3 || argc > 4) {
        fprintf(stderr, "usage: sddl2_driver BYTECODE MANIFEST [FORMAT_VERSION]\n");
        return 1;
    }
    int format_version = argc == 4 ? atoi(argv[3]) : 27;
    size_t bc_size;
    void* bc = read_file(argv[1], &bc_size);

    ZL_Compressor* comp = ZL_Compressor_create();
    if (ZL_isError(ZL_Compressor_setParameter(
                comp, ZL_CParam_formatVersion, format_version))) {
        fprintf(stderr, "setParameter failed\n");
        return 1;
    }
    ZL_GraphID graph = ZL_Compressor_registerSDDL2Graph_advanced(
            comp, bc, bc_size, ZL_GRAPH_COMPRESS_GENERIC, 0);
    if (!ZL_GraphID_isValid(graph)) {
        fprintf(stderr, "SDDL2 graph registration failed\n");
        return 1;
    }
    if (ZL_isError(ZL_Compressor_selectStartingGraphID(comp, graph))) {
        fprintf(stderr, "selectStartingGraphID failed\n");
        return 1;
    }
    FILE* mf = fopen(argv[2], "r");
    if (!mf) {
        fprintf(stderr, "cannot open manifest %s\n", argv[2]);
        return 1;
    }
    char line[8192];
    size_t total_in = 0, total_out = 0;
    double elapsed = 0;
    while (fgets(line, sizeof(line), mf)) {
        char* tab = strchr(line, '\t');
        if (!tab)
            continue;
        *tab = '\0';
        char* out_path = tab + 1;
        out_path[strcspn(out_path, "\r\n")] = '\0';
        size_t src_size;
        void* src = read_file(line, &src_size);
        size_t cap = ZL_compressBound(src_size);
        void* dst = malloc(cap);
        ZL_TypedRef* ref = ZL_TypedRef_createSerial(src, src_size);
        // A fresh CCtx per input: a CCtx retains the bound starting
        // graph after a compression, and reusing it makes the next
        // compressTypedRef fail its graph-not-set precondition.
        ZL_CCtx* cctx = ZL_CCtx_create();
        ZL_CCtx_refCompressor(cctx, comp);
        double t0 = now_ms();
        ZL_Report rep = ZL_CCtx_compressTypedRef(cctx, dst, cap, ref);
        elapsed += now_ms() - t0;
        if (ZL_isError(rep)) {
            fprintf(stderr,
                    "compression failed for %s: %s\n",
                    line,
                    ZL_CCtx_getErrorContextString(cctx, rep));
            ZL_CCtx_free(cctx);
            return 1;
        }
        ZL_CCtx_free(cctx);
        write_file(out_path, dst, ZL_validResult(rep));
        total_in += src_size;
        total_out += ZL_validResult(rep);
        ZL_TypedRef_free(ref);
        free(src);
        free(dst);
    }
    fclose(mf);
    printf("%zu %zu %.1f\n", total_in, total_out, elapsed);
    return 0;
}
