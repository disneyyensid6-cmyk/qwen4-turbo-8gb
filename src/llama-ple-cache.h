#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

struct llama_model;

// Direct row-granular hot-row RAM cache + async direct I/O reader for lazy PLE / Engram tables
// (e.g., Qwen4-35B per_layer_token_embd.weight in IQ4_NL on Windows SATA/NVMe SSDs).
// Eliminates OS page-cache 57x bloat, 32 KiB clustered page-fault read amplification,
// single-threaded GGML_OP_GET_ROWS serialization, and Windows Standby List eviction.
class llama_ple_cache {
public:
    explicit llama_ple_cache(const llama_model & model);
    ~llama_ple_cache();

    bool active() const;

    // Gather and dequantize n_rows rows into dst [n_rows * ne0] F32, multiplying by scale if != 1.0f.
    // Returns false only on unrecoverable I/O failure (caller should abort or fallback).
    bool gather_f32(const int32_t * rows, size_t n_rows, float * dst, float scale = 1.0f);

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};
