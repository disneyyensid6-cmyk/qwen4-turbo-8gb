#include "llama-ple-cache.h"

#include "llama-impl.h"
#include "llama-mmap.h"
#include "llama-model.h"

#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#ifdef _WIN32
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#    include <io.h>
#    include <malloc.h>
#endif

namespace {

static inline uint32_t mix32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

static int64_t parse_env_i64(const char * name, int64_t def_val) {
    const char * env = std::getenv(name);
    if (!env || !*env) {
        return def_val;
    }
    char * end = nullptr;
    const long long val = std::strtoll(env, &end, 10);
    if (end == env) {
        return def_val;
    }
    return (int64_t) val;
}

} // namespace

struct llama_ple_cache::impl {
    static constexpr size_t N_WAYS = 4;

    struct slot_meta {
        int32_t  row_id = -1;
        uint32_t stamp  = 0;
    };

    struct miss_ref {
        int32_t  row_id;
        uint32_t out_pos;
    };

    struct unique_miss {
        int32_t  row_id;
        uint32_t ref_start;
        uint32_t ref_count;
    };

    bool        is_active      = false;
    bool        verify_once    = false;
    ggml_type   type           = GGML_TYPE_COUNT;
    ggml_to_float_t to_float   = nullptr;
    int64_t     ne0            = 0;
    int64_t     n_rows_total   = 0;
    size_t      row_bytes      = 0;
    uint64_t    base_file_offs = 0;
    const uint8_t * mmap_base  = nullptr;

    // 4-way set-associative row-granular cache
    size_t                 n_sets   = 0;
    size_t                 set_mask = 0;
    uint32_t               clock    = 1;
    std::vector<slot_meta> meta;
    std::vector<uint8_t>   data;

    // Reusable scratch buffers
    std::vector<miss_ref>    miss_refs;
    std::vector<unique_miss> uniq_misses;
    std::vector<float>       tmp_f32;
    std::mutex               mtx;

    // Telemetry
    uint64_t total_lookups    = 0;
    uint64_t total_hits       = 0;
    uint64_t total_disk_reads = 0;
    uint64_t total_batches    = 0;
    double   total_io_ms      = 0.0;

#ifdef _WIN32
    struct io_slot {
        OVERLAPPED ov      = {};
        uint8_t *  buf     = nullptr;
        size_t     lead    = 0;
        size_t     u_idx   = 0;
        bool       in_use  = false;
    };

    HANDLE               h_file         = INVALID_HANDLE_VALUE;
    HANDLE               h_iocp         = NULL;
    size_t               align          = 4096;
    size_t               slot_buf_bytes = 0;
    size_t               qd             = 32;
    std::vector<io_slot> io_slots;
    std::vector<OVERLAPPED_ENTRY> completions;
#endif

    explicit impl(const llama_model & model) {
#ifndef _WIN32
        GGML_UNUSED(model);
        return;
#else
        const ggml_tensor * ple = model.per_layer_tok_embd;
        if (!ple || !ple->data) {
            return;
        }
        // Only engage when PLE table is lazy-mapped (in can_prefetch)
        if (model.can_prefetch.count(ple) == 0) {
            return;
        }

        const int64_t cache_mib = parse_env_i64("LLAMA_PLE_CACHE_MIB", 320);
        if (cache_mib <= 0) {
            LLAMA_LOG_INFO("%s: disabled via LLAMA_PLE_CACHE_MIB=%" PRId64 "\n", __func__, cache_mib);
            return;
        }

        qd = (size_t) std::clamp<int64_t>(parse_env_i64("LLAMA_PLE_CACHE_QD", 32), 1, 64);
        verify_once = parse_env_i64("LLAMA_PLE_CACHE_VERIFY", 0) != 0;

        type = ple->type;
        ne0  = ple->ne[0];
        n_rows_total = ple->ne[1];
        row_bytes = ggml_row_size(type, ne0);

        if (ne0 <= 0 || n_rows_total <= 0 || row_bytes == 0 || row_bytes != (size_t) ple->nb[1]) {
            return;
        }
        if (type != GGML_TYPE_F32) {
            const ggml_type_traits * traits = ggml_get_type_traits(type);
            if (!traits || !traits->to_float) {
                return;
            }
            to_float = traits->to_float;
        }

        // Locate backing file and byte offset from model mappings
        const uint8_t * ptr = (const uint8_t *) ple->data;
        const size_t total_bytes = ggml_nbytes(ple);
        std::string backing_path;
        for (const auto & m : model.get_mappings()) {
            const uint8_t * base = (const uint8_t *) m.addr;
            if (ptr >= base && ptr + total_bytes <= base + m.size) {
                backing_path   = m.path;
                base_file_offs = (uint64_t) (ptr - base);
                mmap_base      = ptr;
                break;
            }
        }
        if (backing_path.empty()) {
            LLAMA_LOG_WARN("%s: could not locate mapped backing file for '%s', using fallback\n", __func__, ple->name);
            return;
        }

        // Open direct async Windows handle using llama_file alignment detection
        try {
            llama_file probe(backing_path.c_str(), "rb", true);
            if (!probe.has_direct_io()) {
                LLAMA_LOG_WARN("%s: direct I/O unavailable for %s, using fallback\n", __func__, backing_path.c_str());
                return;
            }
            align = probe.read_alignment();
            if (align < 512 || (align & (align - 1)) != 0 || align > 65536) {
                align = 4096;
            }
            h_file = ReOpenFile(
                (HANDLE) _get_osfhandle(probe.file_id()),
                GENERIC_READ,
                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS);
        } catch (const std::exception & e) {
            LLAMA_LOG_WARN("%s: failed to open %s for direct I/O (%s), using fallback\n", __func__, backing_path.c_str(), e.what());
            return;
        }

        if (h_file == INVALID_HANDLE_VALUE) {
            LLAMA_LOG_WARN("%s: ReOpenFile direct I/O failed (err=%lu), using fallback\n", __func__, (unsigned long) GetLastError());
            return;
        }

        h_iocp = CreateIoCompletionPort(h_file, NULL, 1, 1);
        if (!h_iocp) {
            LLAMA_LOG_WARN("%s: CreateIoCompletionPort failed (err=%lu), using fallback\n", __func__, (unsigned long) GetLastError());
            CloseHandle(h_file);
            h_file = INVALID_HANDLE_VALUE;
            return;
        }

        // Allocate aligned scratch buffers for QD in-flight reads (enough for sector-straddling rows)
        slot_buf_bytes = ((row_bytes + align - 1) / align + 1) * align;
        io_slots.resize(qd);
        for (size_t i = 0; i < qd; ++i) {
            io_slots[i].buf = (uint8_t *) _aligned_malloc(slot_buf_bytes, align);
            if (!io_slots[i].buf) {
                cleanup_win32();
                return;
            }
        }
        completions.resize(qd);

        // Allocate power-of-2 4-way set-associative row cache
        const size_t budget_bytes = (size_t) cache_mib * 1024ull * 1024ull;
        const size_t bytes_per_set = N_WAYS * (sizeof(slot_meta) + row_bytes);
        size_t sets = 1024;
        while ((sets << 1) * bytes_per_set <= budget_bytes) {
            sets <<= 1;
        }
        n_sets   = sets;
        set_mask = n_sets - 1;

        try {
            meta.resize(n_sets * N_WAYS);
            data.resize(n_sets * N_WAYS * row_bytes);
            tmp_f32.resize((size_t) ne0);
        } catch (const std::bad_alloc &) {
            LLAMA_LOG_WARN("%s: OOM allocating %.1f MiB PLE hot-row cache, using fallback\n",
                __func__, (double)(n_sets * bytes_per_set) / (1024.0 * 1024.0));
            meta.clear();
            data.clear();
            cleanup_win32();
            return;
        }

        is_active = true;
        LLAMA_LOG_INFO("llama_ple_cache: active for '%s' (%s, %zu B/row): %zu slots (%zu sets x 4, %.1f MiB RAM), direct IOCP align=%zu B, QD=%zu\n",
            ple->name, ggml_type_name(type), row_bytes,
            n_sets * N_WAYS, n_sets,
            (double)(n_sets * bytes_per_set) / (1024.0 * 1024.0),
            align, qd);
#endif
    }

    ~impl() {
        if (is_active && total_lookups > 0) {
            const double hit_pct = 100.0 * (double) total_hits / (double) total_lookups;
            const double ms_per_read = total_disk_reads > 0 ? total_io_ms / (double) total_disk_reads : 0.0;
            LLAMA_LOG_INFO("llama_ple_cache: stats: lookups=%" PRIu64 ", hit=%.1f%%, disk_reads=%" PRIu64 ", io=%.1f ms (%.3f ms/read across %" PRIu64 " batches)\n",
                total_lookups, hit_pct, total_disk_reads, total_io_ms, ms_per_read, total_batches);
        }
#ifdef _WIN32
        cleanup_win32();
#endif
    }

#ifdef _WIN32
    void cleanup_win32() {
        for (auto & s : io_slots) {
            if (s.buf) {
                _aligned_free(s.buf);
                s.buf = nullptr;
            }
        }
        io_slots.clear();
        if (h_iocp) {
            CloseHandle(h_iocp);
            h_iocp = NULL;
        }
        if (h_file != INVALID_HANDLE_VALUE) {
            CloseHandle(h_file);
            h_file = INVALID_HANDLE_VALUE;
        }
    }
#endif

    inline void dequant_row(const uint8_t * src_row, float * dst_row, float scale) const {
        if (type == GGML_TYPE_F32) {
            std::memcpy(dst_row, src_row, row_bytes);
        } else {
            to_float(src_row, dst_row, ne0);
        }
        if (scale != 1.0f) {
            for (int64_t j = 0; j < ne0; ++j) {
                dst_row[j] *= scale;
            }
        }
    }

    inline const uint8_t * lookup_cached(int32_t row_id) {
        const size_t base = (size_t) (mix32((uint32_t) row_id) & set_mask) * N_WAYS;
        for (size_t w = 0; w < N_WAYS; ++w) {
            if (meta[base + w].row_id == row_id) {
                meta[base + w].stamp = ++clock;
                return data.data() + (base + w) * row_bytes;
            }
        }
        return nullptr;
    }

    inline void insert_cached(int32_t row_id, const uint8_t * src_row) {
        const size_t base = (size_t) (mix32((uint32_t) row_id) & set_mask) * N_WAYS;
        size_t victim = 0;
        uint32_t min_stamp = 0xffffffffu;
        for (size_t w = 0; w < N_WAYS; ++w) {
            const int32_t cur_id = meta[base + w].row_id;
            if (cur_id == row_id || cur_id < 0) {
                victim = w;
                break;
            }
            if (meta[base + w].stamp < min_stamp) {
                min_stamp = meta[base + w].stamp;
                victim = w;
            }
        }
        meta[base + victim].row_id = row_id;
        meta[base + victim].stamp  = ++clock;
        std::memcpy(data.data() + (base + victim) * row_bytes, src_row, row_bytes);
    }

    void emit_row_to_refs(const unique_miss & u, const uint8_t * raw_row, float * dst, float scale) {
        insert_cached(u.row_id, raw_row);
        if (u.ref_count == 1) {
            dequant_row(raw_row, dst + (size_t) miss_refs[u.ref_start].out_pos * (size_t) ne0, scale);
        } else {
            dequant_row(raw_row, tmp_f32.data(), scale);
            const size_t f32_bytes = (size_t) ne0 * sizeof(float);
            for (uint32_t k = 0; k < u.ref_count; ++k) {
                const uint32_t pos = miss_refs[u.ref_start + k].out_pos;
                std::memcpy(dst + (size_t) pos * (size_t) ne0, tmp_f32.data(), f32_bytes);
            }
        }
    }

    bool gather_f32(const int32_t * rows, size_t n_rows, float * dst, float scale) {
#ifndef _WIN32
        GGML_UNUSED(rows); GGML_UNUSED(n_rows); GGML_UNUSED(dst); GGML_UNUSED(scale);
        return false;
#else
        if (!is_active) {
            return false;
        }
        std::lock_guard<std::mutex> lock(mtx);

        total_batches++;
        total_lookups += n_rows;

        // Protect against clock wraparound (~4B lookups)
        if (clock > 0xf0000000u) {
            for (auto & m : meta) {
                m.stamp >>= 1;
            }
            clock >>= 1;
        }

        miss_refs.clear();
        miss_refs.reserve(n_rows);

        for (size_t i = 0; i < n_rows; ++i) {
            const int32_t r = rows[i];
            GGML_ASSERT(r >= 0 && r < n_rows_total);
            const uint8_t * cached = lookup_cached(r);
            if (cached) {
                total_hits++;
                dequant_row(cached, dst + i * (size_t) ne0, scale);
            } else {
                miss_refs.push_back({ r, (uint32_t) i });
            }
        }

        if (!miss_refs.empty()) {
            const auto t0 = std::chrono::steady_clock::now();

            // Sort misses by row_id: deduplicates identical n-grams AND orders disk LBAs ascending for SATA NCQ
            std::sort(miss_refs.begin(), miss_refs.end(), [](const miss_ref & a, const miss_ref & b) {
                return a.row_id < b.row_id;
            });

            uniq_misses.clear();
            for (uint32_t i = 0; i < (uint32_t) miss_refs.size(); ) {
                uint32_t j = i + 1;
                while (j < (uint32_t) miss_refs.size() && miss_refs[j].row_id == miss_refs[i].row_id) {
                    ++j;
                }
                uniq_misses.push_back({ miss_refs[i].row_id, i, j - i });
                i = j;
            }

            const size_t n_uniq = uniq_misses.size();
            total_disk_reads += n_uniq;

            size_t next_submit = 0;
            size_t in_flight   = 0;

            auto submit_on_slot = [&](size_t s_idx) {
                while (next_submit < n_uniq) {
                    const size_t u_idx = next_submit++;
                    const unique_miss & u = uniq_misses[u_idx];
                    const uint64_t file_offs    = base_file_offs + (uint64_t) u.row_id * (uint64_t) row_bytes;
                    const uint64_t aligned_offs = file_offs & ~((uint64_t) align - 1ull);
                    const size_t   lead         = (size_t) (file_offs - aligned_offs);
                    const size_t   read_len     = ((lead + row_bytes + align - 1) / align) * align;

                    io_slot & s = io_slots[s_idx];
                    std::memset(&s.ov, 0, sizeof(s.ov));
                    s.ov.Offset     = (DWORD) (aligned_offs & 0xffffffffull);
                    s.ov.OffsetHigh = (DWORD) (aligned_offs >> 32);
                    s.lead   = lead;
                    s.u_idx  = u_idx;
                    s.in_use = true;

                    const BOOL ok = ReadFile(h_file, s.buf, (DWORD) read_len, NULL, &s.ov);
                    if (ok || GetLastError() == ERROR_IO_PENDING) {
                        in_flight++;
                        return;
                    }
                    // Fallback to mmap pointer on unexpected ReadFile error
                    s.in_use = false;
                    emit_row_to_refs(u, mmap_base + (size_t) u.row_id * row_bytes, dst, scale);
                }
            };

            // Prime the QD sliding window
            for (size_t s = 0; s < qd && next_submit < n_uniq; ++s) {
                submit_on_slot(s);
            }

            // Drain IOCP completions and refill immediately
            while (in_flight > 0) {
                ULONG n_done = 0;
                const BOOL got = GetQueuedCompletionStatusEx(
                    h_iocp,
                    completions.data(),
                    (ULONG) completions.size(),
                    &n_done,
                    INFINITE,
                    FALSE);
                if (!got || n_done == 0) {
                    // Should not happen with INFINITE timeout; recover remaining via mmap
                    break;
                }
                for (ULONG c = 0; c < n_done; ++c) {
                    const OVERLAPPED_ENTRY & ent = completions[c];
                    // Compute slot index from OVERLAPPED address (ov is first member of io_slot)
                    const size_t s_idx = (size_t) (reinterpret_cast<const io_slot *>(ent.lpOverlapped) - io_slots.data());
                    io_slot & s = io_slots[s_idx];
                    s.in_use = false;
                    in_flight--;

                    const unique_miss & u = uniq_misses[s.u_idx];
                    if (ent.dwNumberOfBytesTransferred >= s.lead + row_bytes) {
                        emit_row_to_refs(u, s.buf + s.lead, dst, scale);
                    } else {
                        // Safe fallback if short read / unexpected error
                        emit_row_to_refs(u, mmap_base + (size_t) u.row_id * row_bytes, dst, scale);
                    }

                    if (next_submit < n_uniq) {
                        submit_on_slot(s_idx);
                    }
                }
            }

            // Safety recovery if loop exited abnormally
            if (in_flight > 0 || next_submit < n_uniq) {
                CancelIoEx(h_file, NULL);
                for (auto & s : io_slots) {
                    if (s.in_use) {
                        DWORD dummy = 0;
                        GetOverlappedResult(h_file, &s.ov, &dummy, TRUE);
                        const unique_miss & u = uniq_misses[s.u_idx];
                        emit_row_to_refs(u, mmap_base + (size_t) u.row_id * row_bytes, dst, scale);
                        s.in_use = false;
                    }
                }
                while (next_submit < n_uniq) {
                    const unique_miss & u = uniq_misses[next_submit++];
                    emit_row_to_refs(u, mmap_base + (size_t) u.row_id * row_bytes, dst, scale);
                }
            }

            const auto t1 = std::chrono::steady_clock::now();
            total_io_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        }

        if (verify_once && mmap_base) {
            verify_once = false;
            float max_diff = 0.0f;
            std::vector<float> ref((size_t) ne0);
            for (size_t i = 0; i < n_rows; ++i) {
                dequant_row(mmap_base + (size_t) rows[i] * row_bytes, ref.data(), scale);
                const float * got = dst + i * (size_t) ne0;
                for (int64_t j = 0; j < ne0; ++j) {
                    max_diff = std::max(max_diff, std::fabs(got[j] - ref[j]));
                }
            }
            LLAMA_LOG_INFO("llama_ple_cache: bit-exact verify on %zu rows: max_abs_diff = %.9g\n", n_rows, (double) max_diff);
            GGML_ASSERT(max_diff == 0.0f && "llama_ple_cache mismatch vs mmap!");
        }

        return true;
#endif
    }
};

llama_ple_cache::llama_ple_cache(const llama_model & model) : pimpl(std::make_unique<impl>(model)) {}
llama_ple_cache::~llama_ple_cache() = default;

bool llama_ple_cache::active() const {
    return pimpl && pimpl->is_active;
}

bool llama_ple_cache::gather_f32(const int32_t * rows, size_t n_rows, float * dst, float scale) {
    return pimpl && pimpl->gather_f32(rows, n_rows, dst, scale);
}
