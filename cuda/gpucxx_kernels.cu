#include <stdint.h>

extern "C" {

// ============================================================================
// Phase 1: 9-State DFA Monoid Parallel C++ Lexer (matches gpucxx-lexer)
// ============================================================================
struct DfaTrans {
    uint8_t t[9];
};

static __device__ __forceinline__ DfaTrans dfa_for_byte(uint8_t b) {
    bool is_alpha = (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') || b == '_';
    bool is_digit = (b >= '0' && b <= '9');

    uint8_t normal_next = is_alpha ? 1 : (is_digit ? 2 : (b == '"' ? 3 : (b == '/' ? 5 : 0)));
    uint8_t ident_next  = (is_alpha || is_digit) ? 1 : normal_next;
    uint8_t num_next    = (is_digit || is_alpha) ? 2 : normal_next;
    uint8_t str_next    = (b == '\\') ? 4 : (b == '"' ? 0 : 3);
    uint8_t slash_next  = (b == '/') ? 6 : (b == '*' ? 7 : normal_next);
    uint8_t line_next   = (b == '\n') ? 0 : 6;
    uint8_t blk_next    = (b == '*') ? 8 : 7;
    uint8_t star_next   = (b == '/') ? 0 : (b == '*' ? 8 : 7);

    DfaTrans r;
    r.t[0] = normal_next;
    r.t[1] = ident_next;
    r.t[2] = num_next;
    r.t[3] = str_next;
    r.t[4] = 3; // ST_STRING_ESC -> ST_STRING
    r.t[5] = slash_next;
    r.t[6] = line_next;
    r.t[7] = blk_next;
    r.t[8] = star_next;
    return r;
}

static __device__ __forceinline__ DfaTrans dfa_identity() {
    DfaTrans r;
    #pragma unroll
    for (int s = 0; s < 9; ++s) {
        r.t[s] = (uint8_t)s;
    }
    return r;
}

static __device__ __forceinline__ DfaTrans dfa_compose(DfaTrans a, DfaTrans b) {
    DfaTrans r;
    #pragma unroll
    for (int s = 0; s < 9; ++s) {
        r.t[s] = b.t[a.t[s]];
    }
    return r;
}

// 256-thread block inclusive prefix scan over DfaTrans in shared memory.
// Preserves exact left-to-right non-commutative composition order.
static __device__ __forceinline__ DfaTrans block_inclusive_scan_256(
    DfaTrans val,
    DfaTrans s_buf[2][256],
    uint32_t tid
) {
    int cur = 0;
    s_buf[0][tid] = val;
    __syncthreads();
    #pragma unroll
    for (uint32_t offset = 1; offset < 256; offset <<= 1) {
        int nxt = cur ^ 1;
        DfaTrans v = s_buf[cur][tid];
        if (tid >= offset) {
            v = dfa_compose(s_buf[cur][tid - offset], v);
        }
        s_buf[nxt][tid] = v;
        __syncthreads();
        cur = nxt;
    }
    return s_buf[cur][tid];
}

// Pass 1: Each 256-thread block loads 1024 bytes coalesced (4 bytes/thread),
// reduces its 4 bytes in registers, runs a 256-element shared-memory scan,
// and writes the block's total DfaTrans to block_totals[blockIdx.x].
__global__ void k_dfa_block_scan(
    const uint8_t *src,
    DfaTrans *block_totals,
    uint32_t n
) {
    __shared__ uint8_t s_src[1024];
    __shared__ DfaTrans s_buf[2][256];

    uint32_t tid = threadIdx.x;
    uint32_t base = blockIdx.x * 1024u;

    // Coalesced load of 1024 bytes into shared memory
    #pragma unroll
    for (uint32_t k = 0; k < 4; ++k) {
        uint32_t off = tid + k * 256u;
        uint32_t idx = base + off;
        s_src[off] = (idx < n) ? src[idx] : 0;
    }
    __syncthreads();

    // Compose 4 consecutive bytes per thread in registers
    uint32_t local_off = tid * 4u;
    DfaTrans acc = dfa_identity();
    #pragma unroll
    for (uint32_t k = 0; k < 4; ++k) {
        if (base + local_off + k < n) {
            acc = dfa_compose(acc, dfa_for_byte(s_src[local_off + k]));
        }
    }

    DfaTrans scanned = block_inclusive_scan_256(acc, s_buf, tid);
    if (tid == 255) {
        block_totals[blockIdx.x] = scanned;
    }
}

// Pass 2: Single-block (256 threads) inclusive prefix scan over block_totals[0..num_blocks].
__global__ void k_dfa_scan_blocks(
    DfaTrans *block_totals,
    uint32_t num_blocks
) {
    __shared__ DfaTrans s_buf[2][256];

    uint32_t tid = threadIdx.x;
    uint32_t chunk = (num_blocks + 255u) / 256u;
    uint32_t start = tid * chunk;
    uint32_t end = start + chunk;
    if (end > num_blocks) end = num_blocks;

    DfaTrans acc = dfa_identity();
    for (uint32_t i = start; i < end; ++i) {
        acc = dfa_compose(acc, block_totals[i]);
        block_totals[i] = acc;
    }

    block_inclusive_scan_256(acc, s_buf, tid);

    if (tid > 0 && start < end) {
        DfaTrans prefix = s_buf[0][tid - 1];
        for (uint32_t i = start; i < end; ++i) {
            block_totals[i] = dfa_compose(prefix, block_totals[i]);
        }
    }
}

// Pass 3: Each 256-thread block applies block_totals[blockIdx.x - 1] (initial state)
// across its 1024 bytes via shared-memory scan and writes final uint8_t states[i] coalesced.
__global__ void k_dfa_apply_prefix(
    const uint8_t *src,
    const DfaTrans *block_totals,
    uint8_t *states,
    uint32_t n
) {
    __shared__ uint8_t s_src[1024];
    __shared__ uint8_t s_out[1024];
    __shared__ DfaTrans s_buf[2][256];

    uint32_t tid = threadIdx.x;
    uint32_t base = blockIdx.x * 1024u;

    // Coalesced load of 1024 bytes
    #pragma unroll
    for (uint32_t k = 0; k < 4; ++k) {
        uint32_t off = tid + k * 256u;
        uint32_t idx = base + off;
        s_src[off] = (idx < n) ? src[idx] : 0;
    }
    __syncthreads();

    uint32_t local_off = tid * 4u;
    DfaTrans t0 = (base + local_off + 0 < n) ? dfa_for_byte(s_src[local_off + 0]) : dfa_identity();
    DfaTrans t1 = (base + local_off + 1 < n) ? dfa_for_byte(s_src[local_off + 1]) : dfa_identity();
    DfaTrans t2 = (base + local_off + 2 < n) ? dfa_for_byte(s_src[local_off + 2]) : dfa_identity();
    DfaTrans t3 = (base + local_off + 3 < n) ? dfa_for_byte(s_src[local_off + 3]) : dfa_identity();

    DfaTrans acc = dfa_compose(dfa_compose(t0, t1), dfa_compose(t2, t3));
    block_inclusive_scan_256(acc, s_buf, tid);

    uint8_t init_state = (blockIdx.x == 0) ? 0u : block_totals[blockIdx.x - 1].t[0];
    uint8_t st = (tid == 0) ? init_state : s_buf[0][tid - 1].t[init_state];

    st = t0.t[st]; s_out[local_off + 0] = st;
    st = t1.t[st]; s_out[local_off + 1] = st;
    st = t2.t[st]; s_out[local_off + 2] = st;
    st = t3.t[st]; s_out[local_off + 3] = st;
    __syncthreads();

    // Coalesced store of 1024 final states
    #pragma unroll
    for (uint32_t k = 0; k < 4; ++k) {
        uint32_t off = tid + k * 256u;
        uint32_t idx = base + off;
        if (idx < n) {
            states[idx] = s_out[off];
        }
    }
}

// ============================================================================
// Phase 1b: GPU-side Parallel C++ Token & Keyword Scanner
// Runs directly on (src, states, n) already in VRAM after k_dfa_apply_prefix.
// Reduces [total_tokens, class_count, struct_count, namespace_count] in shared
// memory and accumulates into stats_out[4] via atomicAdd.
// Matches gpucxx-lexer::dfa_token_stats bit-for-bit.
// ============================================================================
__global__ void k_token_stats_gpu(
    const uint8_t *src,
    const uint8_t *states,
    uint32_t n,
    uint64_t *stats_out
) {
    __shared__ uint32_t s_tok[256];
    __shared__ uint32_t s_class[256];
    __shared__ uint32_t s_struct[256];
    __shared__ uint32_t s_ns[256];

    uint32_t tid = threadIdx.x;
    uint32_t base = blockIdx.x * 1024u;

    uint32_t local_tok = 0u;
    uint32_t local_class = 0u;
    uint32_t local_struct = 0u;
    uint32_t local_ns = 0u;

    #pragma unroll
    for (uint32_t k = 0; k < 4; ++k) {
        uint32_t idx = base + tid + k * 256u;
        if (idx < n) {
            uint8_t st = states[idx];
            uint8_t prev_st = (idx == 0u) ? 0u : states[idx - 1u];
            uint8_t b = src[idx];

            if (st == 1u) {
                // ST_IDENT start
                if (prev_st != 1u) {
                    local_tok += 1u;
                    if (b == 'c' && idx + 5u <= n
                        && src[idx + 1u] == 'l' && src[idx + 2u] == 'a'
                        && src[idx + 3u] == 's' && src[idx + 4u] == 's'
                        && (idx + 5u == n || states[idx + 5u] != 1u)) {
                        local_class += 1u;
                    } else if (b == 's' && idx + 6u <= n
                        && src[idx + 1u] == 't' && src[idx + 2u] == 'r'
                        && src[idx + 3u] == 'u' && src[idx + 4u] == 'c'
                        && src[idx + 5u] == 't'
                        && (idx + 6u == n || states[idx + 6u] != 1u)) {
                        local_struct += 1u;
                    } else if (b == 'n' && idx + 9u <= n
                        && src[idx + 1u] == 'a' && src[idx + 2u] == 'm'
                        && src[idx + 3u] == 'e' && src[idx + 4u] == 's'
                        && src[idx + 5u] == 'p' && src[idx + 6u] == 'a'
                        && src[idx + 7u] == 'c' && src[idx + 8u] == 'e'
                        && (idx + 9u == n || states[idx + 9u] != 1u)) {
                        local_ns += 1u;
                    }
                }
            } else if (st == 2u) {
                // ST_NUMBER start
                if (prev_st != 2u) {
                    local_tok += 1u;
                }
            } else if (st == 3u) {
                // ST_STRING start (opening '"')
                if (prev_st != 3u && prev_st != 4u) {
                    local_tok += 1u;
                }
            } else if (st == 5u) {
                // ST_SLASH: count as punct only if not starting '//' or '/*'
                if (idx + 1u >= n || (src[idx + 1u] != '/' && src[idx + 1u] != '*')) {
                    local_tok += 1u;
                }
            } else if (st == 0u) {
                // ST_NORMAL: punct if not whitespace, not closing '"', not closing '*/'
                bool is_ws = (b == ' ' || b == '\t' || b == '\n' || b == '\r' || b == 0x0B || b == 0x0C);
                bool is_str_close = (b == '"' && prev_st == 3u);
                bool is_blk_close = (b == '/' && prev_st == 8u);
                if (!is_ws && !is_str_close && !is_blk_close) {
                    local_tok += 1u;
                }
            }
        }
    }

    s_tok[tid] = local_tok;
    s_class[tid] = local_class;
    s_struct[tid] = local_struct;
    s_ns[tid] = local_ns;
    __syncthreads();

    #pragma unroll
    for (uint32_t stride = 128u; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            s_tok[tid]    += s_tok[tid + stride];
            s_class[tid]  += s_class[tid + stride];
            s_struct[tid] += s_struct[tid + stride];
            s_ns[tid]     += s_ns[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0u) {
        if (s_tok[0])    atomicAdd((unsigned long long *)&stats_out[0], (unsigned long long)s_tok[0]);
        if (s_class[0])  atomicAdd((unsigned long long *)&stats_out[1], (unsigned long long)s_class[0]);
        if (s_struct[0]) atomicAdd((unsigned long long *)&stats_out[2], (unsigned long long)s_struct[0]);
        if (s_ns[0])     atomicAdd((unsigned long long *)&stats_out[3], (unsigned long long)s_ns[0]);
    }
}

// ============================================================================
// Phase 1c: Deterministic Zero-Sort C++ Function Span Discovery (0 spills)
// Runs directly on (src, states, n) already in VRAM after k_dfa_apply_prefix.
// Matches every depth 0->1 `{` preceded by `)` (skipping whitespace/comments)
// and every depth 1->0 `}` using block + intra-block prefix sums (zero atomics,
// zero host sort).
// ============================================================================
static __device__ __forceinline__ int32_t block_inclusive_scan_i32_256(
    int32_t val,
    int32_t s_buf[2][256],
    uint32_t tid
) {
    int cur = 0;
    s_buf[0][tid] = val;
    __syncthreads();
    #pragma unroll
    for (uint32_t offset = 1u; offset < 256u; offset <<= 1) {
        int nxt = cur ^ 1;
        int32_t v = s_buf[cur][tid];
        if (tid >= offset) {
            v += s_buf[cur][tid - offset];
        }
        s_buf[nxt][tid] = v;
        __syncthreads();
        cur = nxt;
    }
    return s_buf[cur][tid];
}

static __device__ __forceinline__ uint32_t block_inclusive_scan_u32_256(
    uint32_t val,
    uint32_t s_buf[2][256],
    uint32_t tid
) {
    int cur = 0;
    s_buf[0][tid] = val;
    __syncthreads();
    #pragma unroll
    for (uint32_t offset = 1u; offset < 256u; offset <<= 1) {
        int nxt = cur ^ 1;
        uint32_t v = s_buf[cur][tid];
        if (tid >= offset) {
            v += s_buf[cur][tid - offset];
        }
        s_buf[nxt][tid] = v;
        __syncthreads();
        cur = nxt;
    }
    return s_buf[cur][tid];
}

// Pass 1c-1: Each 256-thread block sums net brace delta (+1 '{', -1 '}' when
// states[i] == 0) across 1024 bytes and writes block_deltas[blockIdx.x].
__global__ void k_brace_block_scan(
    const uint8_t *src,
    const uint8_t *states,
    int32_t *block_deltas,
    uint32_t n
) {
    __shared__ int32_t s_delta[256];

    uint32_t tid = threadIdx.x;
    uint32_t base = blockIdx.x * 1024u;
    int32_t local_delta = 0;

    #pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        uint32_t idx = base + tid + k * 256u;
        if (idx < n && states[idx] == 0u) {
            uint8_t b = src[idx];
            if (b == '{') {
                local_delta += 1;
            } else if (b == '}') {
                local_delta -= 1;
            }
        }
    }

    s_delta[tid] = local_delta;
    __syncthreads();

    #pragma unroll
    for (uint32_t stride = 128u; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            s_delta[tid] += s_delta[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0u) {
        block_deltas[blockIdx.x] = s_delta[0];
    }
}

// Pass 1c-2: Single-block (256 threads) inclusive prefix sum over block_deltas[0..num_blocks].
__global__ void k_brace_scan_blocks(
    int32_t *block_deltas,
    uint32_t num_blocks
) {
    __shared__ int32_t s_buf[2][256];

    uint32_t tid = threadIdx.x;
    uint32_t chunk = (num_blocks + 255u) / 256u;
    uint32_t start = tid * chunk;
    uint32_t end = start + chunk;
    if (end > num_blocks) end = num_blocks;

    int32_t acc = 0;
    for (uint32_t i = start; i < end; ++i) {
        acc += block_deltas[i];
        block_deltas[i] = acc;
    }

    block_inclusive_scan_i32_256(acc, s_buf, tid);

    if (tid > 0u && start < end) {
        int32_t prefix = s_buf[0][tid - 1u];
        for (uint32_t i = start; i < end; ++i) {
            block_deltas[i] += prefix;
        }
    }
}

static __device__ __forceinline__ bool gp_is_ws(uint8_t b) {
    return b == ' ' || b == '\t' || b == '\n' || b == '\r' || b == 0x0B || b == 0x0C;
}

static __device__ __forceinline__ bool gp_is_comment_byte(
    const uint8_t *src,
    const uint8_t *states,
    uint32_t p,
    uint32_t n
) {
    uint8_t st = states[p];
    if (st == 6u || st == 7u || st == 8u) return true;
    if (st == 5u) {
        return (p + 1u < n) && (src[p + 1u] == '/' || src[p + 1u] == '*');
    }
    if (st == 0u && src[p] == '/' && p > 0u && states[p - 1u] == 8u) {
        return true;
    }
    return false;
}

// Returns true iff `idx` (already known to be a depth 0->1 `{`) is preceded
// (ignoring whitespace and comments) by `)`, uniquely identifying a top-level
// C/C++ function body and rejecting `extern "C" {`, `namespace {`, `struct {`, etc.
static __device__ __forceinline__ bool is_cxx_fn_open_brace(
    const uint8_t *src,
    const uint8_t *states,
    const uint8_t *s_src,
    const uint8_t *s_st,
    uint32_t base,
    uint32_t idx,
    uint32_t n
) {
    if (idx == 0u) return false;
    uint32_t p = idx;
    uint32_t min_p = (idx > 64u) ? (idx - 64u) : 0u;
    while (p > min_p) {
        p--;
        bool in_s = (p >= base && p < base + 1024u);
        uint8_t b = in_s ? s_src[p - base] : src[p];
        uint8_t st = in_s ? s_st[p - base] : states[p];
        if (st == 0u) {
            if (gp_is_ws(b)) continue;
            if (b == '/' && p > 0u) {
                uint32_t pm = p - 1u;
                uint8_t pst = (pm >= base && pm < base + 1024u) ? s_st[pm - base] : states[pm];
                if (pst == 8u) continue;
            }
            return (b == ')');
        }
        if (st == 6u || st == 7u || st == 8u) continue;
        if (st == 5u) {
            uint32_t pp = p + 1u;
            uint8_t nb = (pp < n)
                ? ((pp >= base && pp < base + 1024u) ? s_src[pp - base] : src[pp])
                : 0u;
            if (nb == '/' || nb == '*') continue;
            return false;
        }
        return false;
    }
    return false;
}

// Scans backward from a function body `{` (up to 256 bytes) to locate the exact
// first byte of the top-level C++ function signature.
static __device__ __forceinline__ uint32_t find_cxx_fn_start(
    const uint8_t *src,
    const uint8_t *states,
    uint32_t brace_idx,
    uint32_t n
) {
    uint32_t min_p = (brace_idx > 256u) ? (brace_idx - 256u) : 0u;
    uint32_t p = brace_idx;
    uint32_t cand = min_p;

    while (p > min_p) {
        p--;
        if (states[p] == 0u) {
            uint8_t b = src[p];
            if (b == '}' || b == ';') {
                cand = p + 1u;
                break;
            }
            if (b == '#') {
                if (p + 8u <= brace_idx
                    && src[p + 1u] == 'i' && src[p + 2u] == 'n' && src[p + 3u] == 'c'
                    && src[p + 4u] == 'l' && src[p + 5u] == 'u' && src[p + 6u] == 'd'
                    && src[p + 7u] == 'e') {
                    uint32_t q = p + 8u;
                    while (q < brace_idx && src[q] != '\n') q++;
                    cand = (q < brace_idx) ? (q + 1u) : q;
                } else {
                    cand = p;
                }
                break;
            }
        }
    }

    while (cand < brace_idx) {
        uint8_t st = states[cand];
        uint8_t b = src[cand];
        if (st == 0u && gp_is_ws(b)) {
            cand++;
        } else if (gp_is_comment_byte(src, states, cand, n)) {
            cand++;
        } else {
            break;
        }
    }
    return cand;
}

// Pass 1c-2b: Each 256-thread block resolves per-byte brace depth over 1024 bytes
// and counts top-level C++ function body opens (`)` -> `{` at depth 0->1) and
// depth 1->0 closing `}` into block_start_counts[b] and block_end_counts[b].
__global__ void k_cxx_span_count_blocks(
    const uint8_t *src,
    const uint8_t *states,
    const int32_t *block_deltas,
    uint32_t n,
    uint32_t *block_start_counts,
    uint32_t *block_end_counts
) {
    __shared__ uint8_t s_src[1024];
    __shared__ uint8_t s_st[1024];
    __shared__ int32_t s_scan[2][256];

    uint32_t tid = threadIdx.x;
    uint32_t base = blockIdx.x * 1024u;

    #pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        uint32_t off = tid + k * 256u;
        uint32_t idx = base + off;
        if (idx < n) {
            s_src[off] = src[idx];
            s_st[off] = states[idx];
        } else {
            s_src[off] = 0u;
            s_st[off] = 0u;
        }
    }
    __syncthreads();

    uint32_t local_off = tid * 4u;
    int32_t acc = 0;
    #pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        uint32_t off = local_off + k;
        if (base + off < n && s_st[off] == 0u) {
            uint8_t b = s_src[off];
            if (b == '{') acc += 1;
            else if (b == '}') acc -= 1;
        }
    }

    block_inclusive_scan_i32_256(acc, s_scan, tid);

    int32_t block_init = (blockIdx.x == 0u) ? 0 : block_deltas[blockIdx.x - 1u];
    int32_t depth = block_init + ((tid == 0u) ? 0 : s_scan[0][tid - 1u]);

    uint32_t local_starts = 0u;
    uint32_t local_ends = 0u;
    #pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        uint32_t off = local_off + k;
        uint32_t idx = base + off;
        if (idx >= n) break;

        uint8_t b = s_src[off];
        uint8_t st = s_st[off];
        int32_t d_before = depth;
        int32_t delta = (st == 0u) ? ((b == '{') ? 1 : ((b == '}') ? -1 : 0)) : 0;
        depth = d_before + delta;

        if (d_before == 0 && depth == 1) {
            if (is_cxx_fn_open_brace(src, states, s_src, s_st, base, idx, n)) {
                local_starts += 1u;
            }
        }
        if (d_before == 1 && depth == 0) {
            local_ends += 1u;
        }
    }

    __syncthreads();
    uint32_t *s_starts = (uint32_t *)s_scan[0];
    uint32_t *s_ends = (uint32_t *)s_scan[1];
    s_starts[tid] = local_starts;
    s_ends[tid] = local_ends;
    __syncthreads();

    #pragma unroll
    for (uint32_t stride = 128u; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            s_starts[tid] += s_starts[tid + stride];
            s_ends[tid] += s_ends[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0u) {
        block_start_counts[blockIdx.x] = s_starts[0];
        block_end_counts[blockIdx.x] = s_ends[0];
    }
}

// Pass 1c-2c: Single-block (256 threads) inclusive prefix sum over both
// block_start_counts[0..num_blocks] and block_end_counts[0..num_blocks].
// Writes total counts [total_starts, total_ends] into totals_out[0..2].
__global__ void k_u32_scan_blocks(
    uint32_t *block_start_counts,
    uint32_t *block_end_counts,
    uint32_t num_blocks,
    uint32_t *totals_out
) {
    __shared__ uint32_t s_buf[2][256];

    uint32_t tid = threadIdx.x;
    uint32_t chunk = (num_blocks + 255u) / 256u;
    uint32_t start = tid * chunk;
    uint32_t end = start + chunk;
    if (end > num_blocks) end = num_blocks;

    uint32_t acc_s = 0u;
    for (uint32_t i = start; i < end; ++i) {
        acc_s += block_start_counts[i];
        block_start_counts[i] = acc_s;
    }
    block_inclusive_scan_u32_256(acc_s, s_buf, tid);
    if (tid > 0u && start < end) {
        uint32_t prefix_s = s_buf[0][tid - 1u];
        for (uint32_t i = start; i < end; ++i) {
            block_start_counts[i] += prefix_s;
        }
    }
    __syncthreads();

    uint32_t acc_e = 0u;
    for (uint32_t i = start; i < end; ++i) {
        acc_e += block_end_counts[i];
        block_end_counts[i] = acc_e;
    }
    block_inclusive_scan_u32_256(acc_e, s_buf, tid);
    if (tid > 0u && start < end) {
        uint32_t prefix_e = s_buf[0][tid - 1u];
        for (uint32_t i = start; i < end; ++i) {
            block_end_counts[i] += prefix_e;
        }
    }
    __syncthreads();

    if (tid == 0u && totals_out != nullptr) {
        totals_out[0] = (num_blocks > 0u) ? block_start_counts[num_blocks - 1u] : 0u;
        totals_out[1] = (num_blocks > 0u) ? block_end_counts[num_blocks - 1u] : 0u;
    }
}

// Pass 1c-3 (Deterministic Ordered): Emits strictly ascending byte-sorted
// fn_starts (signature start byte) and fn_ends (closing `}` byte) directly in
// VRAM using block + intra-block prefix sums (ZERO atomicAdd, ZERO host sort).
__global__ void k_find_cxx_spans_ordered(
    const uint8_t *src,
    const uint8_t *states,
    const int32_t *block_deltas,
    const uint32_t *block_start_counts,
    const uint32_t *block_end_counts,
    uint32_t n,
    uint32_t *fn_starts,
    uint32_t *fn_ends,
    uint32_t max_fns
) {
    uint32_t b_start_base = (blockIdx.x == 0u) ? 0u : block_start_counts[blockIdx.x - 1u];
    uint32_t b_start_end  = block_start_counts[blockIdx.x];
    uint32_t b_end_base   = (blockIdx.x == 0u) ? 0u : block_end_counts[blockIdx.x - 1u];
    uint32_t b_end_end    = block_end_counts[blockIdx.x];
    if (b_start_base == b_start_end && b_end_base == b_end_end) {
        return;
    }

    __shared__ uint8_t s_src[1024];
    __shared__ uint8_t s_st[1024];
    __shared__ int32_t s_scan[2][256];

    uint32_t tid = threadIdx.x;
    uint32_t base = blockIdx.x * 1024u;

    #pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        uint32_t off = tid + k * 256u;
        uint32_t idx = base + off;
        if (idx < n) {
            s_src[off] = src[idx];
            s_st[off] = states[idx];
        } else {
            s_src[off] = 0u;
            s_st[off] = 0u;
        }
    }
    __syncthreads();

    uint32_t local_off = tid * 4u;
    int32_t acc = 0;
    #pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        uint32_t off = local_off + k;
        if (base + off < n && s_st[off] == 0u) {
            uint8_t b = s_src[off];
            if (b == '{') acc += 1;
            else if (b == '}') acc -= 1;
        }
    }

    block_inclusive_scan_i32_256(acc, s_scan, tid);

    int32_t block_init = (blockIdx.x == 0u) ? 0 : block_deltas[blockIdx.x - 1u];
    int32_t depth = block_init + ((tid == 0u) ? 0 : s_scan[0][tid - 1u]);

    uint8_t start_mask = 0u;
    uint8_t end_mask = 0u;
    uint32_t local_starts = 0u;
    uint32_t local_ends = 0u;

    #pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        uint32_t off = local_off + k;
        uint32_t idx = base + off;
        if (idx >= n) break;

        uint8_t b = s_src[off];
        uint8_t st = s_st[off];
        int32_t d_before = depth;
        int32_t delta = (st == 0u) ? ((b == '{') ? 1 : ((b == '}') ? -1 : 0)) : 0;
        depth = d_before + delta;

        if (d_before == 0 && depth == 1) {
            if (is_cxx_fn_open_brace(src, states, s_src, s_st, base, idx, n)) {
                start_mask |= (uint8_t)(1u << k);
                local_starts += 1u;
            }
        }
        if (d_before == 1 && depth == 0) {
            end_mask |= (uint8_t)(1u << k);
            local_ends += 1u;
        }
    }

    __syncthreads();
    uint32_t (*s_uscan)[256] = (uint32_t (*)[256])s_scan;

    block_inclusive_scan_u32_256(local_starts, s_uscan, tid);
    uint32_t s_rank = (tid == 0u) ? 0u : s_uscan[0][tid - 1u];
    __syncthreads();

    block_inclusive_scan_u32_256(local_ends, s_uscan, tid);
    uint32_t e_rank = (tid == 0u) ? 0u : s_uscan[0][tid - 1u];

    uint32_t s_pos = b_start_base + s_rank;
    uint32_t e_pos = b_end_base + e_rank;

    #pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        uint32_t idx = base + local_off + k;
        if ((start_mask >> k) & 1u) {
            if (s_pos < max_fns) {
                fn_starts[s_pos] = find_cxx_fn_start(src, states, idx, n);
            }
            s_pos += 1u;
        }
        if ((end_mask >> k) & 1u) {
            if (e_pos < max_fns) {
                fn_ends[e_pos] = idx;
            }
            e_pos += 1u;
        }
    }
}

// ============================================================================
// Phase 3: Massively Parallel Per-Function x86-64 Codegen (1 thread / fn)
// Matches gpucxx-ir & gpucxx-codegen byte-for-byte across all IrOp 0..=47!
// ============================================================================
struct GpuIrInst {
    uint16_t op;
    uint16_t dst;
    uint16_t lhs;
    uint16_t rhs;
    int64_t  imm;
};

struct GpuIrFunc {
    uint32_t inst_offset;
    uint32_t inst_count;
    uint32_t reg_count;
    uint32_t param_count;
};

struct GpuCodegenMeta {
    uint32_t code_offset;
    uint32_t code_len;
    uint32_t status;
    uint32_t reserved;
};

struct GpuCodeReloc {
    uint32_t code_offset;
    uint32_t symbol_idx;
    uint32_t kind;
};

} // extern "C"

template <bool Small>
struct VregLocType { using type = int16_t; };
template <>
struct VregLocType<true> { using type = uint8_t; };

static __device__ __forceinline__ void emit_u8(uint8_t *buf, uint32_t &pos, uint32_t cap, uint8_t v, uint32_t &err) {
    if (pos < cap) buf[pos++] = v; else err = 2;
}

static __device__ __forceinline__ void emit_i32(uint8_t *buf, uint32_t &pos, uint32_t cap, int32_t v, uint32_t &err) {
    uint32_t u = (uint32_t)v;
    emit_u8(buf, pos, cap, (uint8_t)(u & 0xFF), err);
    emit_u8(buf, pos, cap, (uint8_t)((u >> 8) & 0xFF), err);
    emit_u8(buf, pos, cap, (uint8_t)((u >> 16) & 0xFF), err);
    emit_u8(buf, pos, cap, (uint8_t)((u >> 24) & 0xFF), err);
}

static __device__ __forceinline__ void emit_i64(uint8_t *buf, uint32_t &pos, uint32_t cap, int64_t v, uint32_t &err) {
    uint64_t u = (uint64_t)v;
    for (int k = 0; k < 8; ++k) {
        emit_u8(buf, pos, cap, (uint8_t)((u >> (k * 8)) & 0xFF), err);
    }
}

static __device__ __forceinline__ void emit_push(uint8_t *buf, uint32_t &pos, uint32_t cap, uint8_t reg, uint32_t &err) {
    if (reg < 8) {
        emit_u8(buf, pos, cap, (uint8_t)(0x50 + reg), err);
    } else {
        emit_u8(buf, pos, cap, 0x41, err);
        emit_u8(buf, pos, cap, (uint8_t)(0x50 + (reg & 7)), err);
    }
}

static __device__ __forceinline__ void emit_pop(uint8_t *buf, uint32_t &pos, uint32_t cap, uint8_t reg, uint32_t &err) {
    if (reg < 8) {
        emit_u8(buf, pos, cap, (uint8_t)(0x58 + reg), err);
    } else {
        emit_u8(buf, pos, cap, 0x41, err);
        emit_u8(buf, pos, cap, (uint8_t)(0x58 + (reg & 7)), err);
    }
}

static __device__ __forceinline__ void emit_alu_rr(uint8_t *buf, uint32_t &pos, uint32_t cap, uint8_t op_mr, uint8_t dst, uint8_t src, uint32_t &err) {
    uint8_t rex = (uint8_t)(0x48 | (((src >> 3) & 1) << 2) | ((dst >> 3) & 1));
    uint8_t modrm = (uint8_t)(0xC0 | ((src & 7) << 3) | (dst & 7));
    emit_u8(buf, pos, cap, rex, err);
    emit_u8(buf, pos, cap, op_mr, err);
    emit_u8(buf, pos, cap, modrm, err);
}

static __device__ __forceinline__ void emit_alu_imm(uint8_t *buf, uint32_t &pos, uint32_t cap, uint8_t reg, uint8_t ext, int32_t imm, uint32_t &err) {
    uint8_t rex = (uint8_t)(0x48 | ((reg >> 3) & 1));
    uint8_t modrm = (uint8_t)(0xC0 | (ext << 3) | (reg & 7));
    if (imm >= -128 && imm <= 127) {
        emit_u8(buf, pos, cap, rex, err);
        emit_u8(buf, pos, cap, 0x83, err);
        emit_u8(buf, pos, cap, modrm, err);
        emit_u8(buf, pos, cap, (uint8_t)(int8_t)imm, err);
    } else {
        emit_u8(buf, pos, cap, rex, err);
        emit_u8(buf, pos, cap, 0x81, err);
        emit_u8(buf, pos, cap, modrm, err);
        emit_i32(buf, pos, cap, imm, err);
    }
}

static __device__ __forceinline__ void emit_shift_imm(uint8_t *buf, uint32_t &pos, uint32_t cap, uint8_t reg, uint8_t ext_base, uint8_t imm, uint32_t &err) {
    uint8_t rex = (uint8_t)(0x48 | ((reg >> 3) & 1));
    uint8_t modrm = (uint8_t)(ext_base | (reg & 7));
    if (imm == 1) {
        emit_u8(buf, pos, cap, rex, err);
        emit_u8(buf, pos, cap, 0xD1, err);
        emit_u8(buf, pos, cap, modrm, err);
    } else {
        emit_u8(buf, pos, cap, rex, err);
        emit_u8(buf, pos, cap, 0xC1, err);
        emit_u8(buf, pos, cap, modrm, err);
        emit_u8(buf, pos, cap, imm, err);
    }
}

static __device__ __forceinline__ void emit_imul_imm(uint8_t *buf, uint32_t &pos, uint32_t cap, uint8_t dst, uint8_t src, int32_t imm, uint32_t &err) {
    uint8_t rex = (uint8_t)(0x48 | (((dst >> 3) & 1) << 2) | ((src >> 3) & 1));
    uint8_t modrm = (uint8_t)(0xC0 | ((dst & 7) << 3) | (src & 7));
    if (imm >= -128 && imm <= 127) {
        emit_u8(buf, pos, cap, rex, err);
        emit_u8(buf, pos, cap, 0x6B, err);
        emit_u8(buf, pos, cap, modrm, err);
        emit_u8(buf, pos, cap, (uint8_t)(int8_t)imm, err);
    } else {
        emit_u8(buf, pos, cap, rex, err);
        emit_u8(buf, pos, cap, 0x69, err);
        emit_u8(buf, pos, cap, modrm, err);
        emit_i32(buf, pos, cap, imm, err);
    }
}

static __device__ __forceinline__ void emit_mov_rr(uint8_t *buf, uint32_t &pos, uint32_t cap, uint8_t dst, uint8_t src, uint32_t &err) {
    emit_alu_rr(buf, pos, cap, 0x89, dst, src, err);
}

static __device__ __forceinline__ void emit_rbp_mem(uint8_t *buf, uint32_t &pos, uint32_t cap, uint8_t op, uint8_t reg, int32_t disp, uint32_t &err) {
    uint8_t rex = (uint8_t)(0x48 | (((reg >> 3) & 1) << 2));
    if (disp >= -128 && disp <= 127) {
        uint8_t modrm = (uint8_t)(0x45 | ((reg & 7) << 3));
        emit_u8(buf, pos, cap, rex, err);
        emit_u8(buf, pos, cap, op, err);
        emit_u8(buf, pos, cap, modrm, err);
        emit_u8(buf, pos, cap, (uint8_t)(int8_t)disp, err);
    } else {
        uint8_t modrm = (uint8_t)(0x85 | ((reg & 7) << 3));
        emit_u8(buf, pos, cap, rex, err);
        emit_u8(buf, pos, cap, op, err);
        emit_u8(buf, pos, cap, modrm, err);
        emit_i32(buf, pos, cap, disp, err);
    }
}

static __device__ __forceinline__ void emit_rsp_store_rax(uint8_t *buf, uint32_t &pos, uint32_t cap, int32_t disp, uint32_t &err) {
    if (disp >= 0 && disp <= 127) {
        emit_u8(buf, pos, cap, 0x48, err);
        emit_u8(buf, pos, cap, 0x89, err);
        emit_u8(buf, pos, cap, 0x44, err);
        emit_u8(buf, pos, cap, 0x24, err);
        emit_u8(buf, pos, cap, (uint8_t)disp, err);
    } else {
        emit_u8(buf, pos, cap, 0x48, err);
        emit_u8(buf, pos, cap, 0x89, err);
        emit_u8(buf, pos, cap, 0x84, err);
        emit_u8(buf, pos, cap, 0x24, err);
        emit_i32(buf, pos, cap, disp, err);
    }
}

static __device__ __forceinline__ void emit_imul_rr(uint8_t *buf, uint32_t &pos, uint32_t cap, uint8_t dst, uint8_t src, uint32_t &err) {
    uint8_t rex = (uint8_t)(0x48 | (((dst >> 3) & 1) << 2) | ((src >> 3) & 1));
    uint8_t modrm = (uint8_t)(0xC0 | ((dst & 7) << 3) | (src & 7));
    emit_u8(buf, pos, cap, rex, err);
    emit_u8(buf, pos, cap, 0x0F, err);
    emit_u8(buf, pos, cap, 0xAF, err);
    emit_u8(buf, pos, cap, modrm, err);
}

static __device__ __forceinline__ void emit_imul_rm_rbp(uint8_t *buf, uint32_t &pos, uint32_t cap, uint8_t dst, int32_t disp, uint32_t &err) {
    uint8_t rex = (uint8_t)(0x48 | (((dst >> 3) & 1) << 2));
    if (disp >= -128 && disp <= 127) {
        uint8_t modrm = (uint8_t)(0x45 | ((dst & 7) << 3));
        emit_u8(buf, pos, cap, rex, err);
        emit_u8(buf, pos, cap, 0x0F, err);
        emit_u8(buf, pos, cap, 0xAF, err);
        emit_u8(buf, pos, cap, modrm, err);
        emit_u8(buf, pos, cap, (uint8_t)(int8_t)disp, err);
    } else {
        uint8_t modrm = (uint8_t)(0x85 | ((dst & 7) << 3));
        emit_u8(buf, pos, cap, rex, err);
        emit_u8(buf, pos, cap, 0x0F, err);
        emit_u8(buf, pos, cap, 0xAF, err);
        emit_u8(buf, pos, cap, modrm, err);
        emit_i32(buf, pos, cap, disp, err);
    }
}

static __device__ __forceinline__ void emit_lock_cmpxchg_rcx_rdx(uint8_t *buf, uint32_t &pos, uint32_t cap, uint8_t width, uint32_t &err) {
    emit_u8(buf, pos, cap, 0xF0, err);
    if (width == 8u) emit_u8(buf, pos, cap, 0x48, err);
    emit_u8(buf, pos, cap, 0x0F, err);
    emit_u8(buf, pos, cap, (width == 1u) ? 0xB0 : 0xB1, err);
    emit_u8(buf, pos, cap, 0x11, err);
}

static __device__ __forceinline__ void emit_mov_imm64_reg(uint8_t *buf, uint32_t &pos, uint32_t cap, uint8_t dst, int64_t imm, uint32_t &err) {
    if (imm == 0) {
        if (dst < 8) {
            emit_u8(buf, pos, cap, 0x31, err);
            emit_u8(buf, pos, cap, (uint8_t)(0xC0 | (dst << 3) | dst), err);
        } else {
            uint8_t d = dst & 7;
            emit_u8(buf, pos, cap, 0x45, err);
            emit_u8(buf, pos, cap, 0x31, err);
            emit_u8(buf, pos, cap, (uint8_t)(0xC0 | (d << 3) | d), err);
        }
    } else if (imm > 0 && imm <= 0xFFFFFFFFLL) {
        if (dst < 8) {
            emit_u8(buf, pos, cap, (uint8_t)(0xB8 + dst), err);
        } else {
            emit_u8(buf, pos, cap, 0x41, err);
            emit_u8(buf, pos, cap, (uint8_t)(0xB8 + (dst & 7)), err);
        }
        emit_i32(buf, pos, cap, (int32_t)(uint32_t)imm, err);
    } else if (imm >= -2147483648LL && imm < 0) {
        uint8_t rex = (uint8_t)(0x48 | ((dst >> 3) & 1));
        emit_u8(buf, pos, cap, rex, err);
        emit_u8(buf, pos, cap, 0xC7, err);
        emit_u8(buf, pos, cap, (uint8_t)(0xC0 | (dst & 7)), err);
        emit_i32(buf, pos, cap, (int32_t)imm, err);
    } else {
        uint8_t rex = (uint8_t)(0x48 | ((dst >> 3) & 1));
        emit_u8(buf, pos, cap, rex, err);
        emit_u8(buf, pos, cap, (uint8_t)(0xB8 + (dst & 7)), err);
        emit_i64(buf, pos, cap, imm, err);
    }
}

template <int MAX_REGS>
struct GpuRegAlloc {
    static constexpr bool SMALL_LOC = (MAX_REGS <= 64);
    using LocT = typename VregLocType<SMALL_LOC>::type;

    // 2-bit saturating use counter per vreg (0, 1, 2, 3+): exact for ==0, >0, ==2 checks.
    uint32_t reg_uses_bits[MAX_REGS / 16];
    // Combined phys/spill location:
    //   SMALL_LOC: 0..15 = phys reg, 16..79 = spill slot (v - 16), 0xFF = unassigned
    //   LARGE_LOC: 0..15 = phys reg, -1 = unassigned, <= -2 = spill slot (-v - 2)
    LocT vreg_loc[MAX_REGS];
    uint8_t saved_regs[8];
    uint32_t n_saved;
    int32_t n_spills_tracked;
    int32_t alloca_base_disp;
    int32_t sub_rsp;

    __device__ __forceinline__ void init() {
        #pragma unroll
        for (int i = 0; i < MAX_REGS / 16; ++i) {
            reg_uses_bits[i] = 0u;
        }
        const LocT none = SMALL_LOC ? (LocT)0xFFu : (LocT)-1;
        for (int r = 0; r < MAX_REGS; ++r) {
            vreg_loc[r] = none;
        }
        n_saved = 0;
        n_spills_tracked = 0;
        alloca_base_disp = 0;
        sub_rsp = 0;
    }

    __device__ __forceinline__ uint32_t uses(uint16_t r) const {
        return (reg_uses_bits[r >> 4] >> ((r & 15u) * 2u)) & 3u;
    }

    __device__ __forceinline__ void inc_use(uint16_t r) {
        uint32_t word = r >> 4;
        uint32_t shift = (r & 15u) * 2u;
        uint32_t v = (reg_uses_bits[word] >> shift) & 3u;
        if (v < 3u) {
            reg_uses_bits[word] = (reg_uses_bits[word] & ~(3u << shift)) | ((v + 1u) << shift);
        }
    }

    __device__ __forceinline__ bool is_unassigned(int r) const {
        return SMALL_LOC ? (vreg_loc[r] == (LocT)0xFFu) : (vreg_loc[r] == (LocT)-1);
    }

    __device__ __forceinline__ void set_phys(int r, uint8_t p) {
        vreg_loc[r] = (LocT)p;
    }

    __device__ __forceinline__ void set_spill(int r, int32_t slot) {
        vreg_loc[r] = SMALL_LOC ? (LocT)(16 + slot) : (LocT)(-2 - slot);
    }

    __device__ __forceinline__ int8_t phys(uint16_t reg) const {
        if (reg >= MAX_REGS) return (int8_t)-1;
        if (SMALL_LOC) {
            uint8_t v = (uint8_t)vreg_loc[reg];
            return (v < 16u) ? (int8_t)v : (int8_t)-1;
        } else {
            int16_t v = (int16_t)vreg_loc[reg];
            return (v >= 0) ? (int8_t)v : (int8_t)-1;
        }
    }

    __device__ __forceinline__ int32_t spill_disp(uint16_t reg) const {
        int32_t slot;
        if (reg < MAX_REGS) {
            if (SMALL_LOC) {
                uint8_t v = (uint8_t)vreg_loc[reg];
                slot = (v >= 16u && v != 0xFFu) ? ((int32_t)v - 16) : -1;
            } else {
                int16_t v = (int16_t)vreg_loc[reg];
                slot = (v <= -2) ? (-(int32_t)v - 2) : -1;
            }
        } else {
            slot = n_spills_tracked + ((int32_t)reg - MAX_REGS);
        }
        return -(((int32_t)n_saved + slot + 1) * 8);
    }
};

template <int MAX_REGS>
static __device__ __forceinline__ bool is_foldable_const(
    const GpuIrInst *insts,
    uint32_t inst_offset,
    uint32_t inst_count,
    uint32_t k,
    const GpuRegAlloc<MAX_REGS> &ra
) {
    if (k + 1 >= inst_count) return false;
    GpuIrInst cur = insts[inst_offset + k];
    if (cur.op != 1) return false;
    uint16_t c = cur.dst;
    if (c >= MAX_REGS || ra.uses(c) != 2u) return false;
    GpuIrInst nxt = insts[inst_offset + k + 1];
    if (nxt.rhs != c || nxt.lhs == c) return false;
    switch (nxt.op) {
    case 3: case 4: case 5: case 8: case 9: case 10:
    case 14: case 15: case 16: case 17: case 18: case 19:
        return cur.imm >= -2147483648LL && cur.imm <= 2147483647LL;
    case 11: case 12:
        return cur.imm >= 0 && cur.imm <= 63;
    default:
        return false;
    }
}

template <int MAX_REGS>
static __device__ __forceinline__ bool can_elide_spill_store(
    const GpuIrInst *insts,
    uint32_t inst_offset,
    uint32_t inst_count,
    uint32_t k,
    uint16_t dst,
    const GpuRegAlloc<MAX_REGS> &ra
) {
    if (dst >= MAX_REGS || ra.uses(dst) != 2u) return false;
    uint32_t nk = k + 1;
    if (nk < inst_count && is_foldable_const(insts, inst_offset, inst_count, nk, ra)) {
        nk += 1;
    }
    if (nk >= inst_count) return false;
    GpuIrInst nxt = insts[inst_offset + nk];
    if (nxt.lhs == dst) {
        return (nxt.op >= 2 && nxt.op <= 19) || nxt.op == 22 || nxt.op == 23 || (nxt.op >= 27 && nxt.op <= 39);
    } else if (nxt.rhs == dst && nk == k + 1) {
        return nxt.op == 3 || nxt.op == 5 || nxt.op == 8 || nxt.op == 9 || nxt.op == 10;
    }
    return false;
}

template <int MAX_REGS>
static __device__ __forceinline__ void ra_emit_load(const GpuRegAlloc<MAX_REGS> &ra, uint8_t *buf, uint32_t &pos, uint32_t cap, uint8_t dst_phys, uint16_t vreg, int32_t &rax_vreg, uint32_t &err) {
    if (dst_phys == 0 && rax_vreg == (int32_t)vreg) {
        return;
    }
    int8_t p = ra.phys(vreg);
    if (p >= 0) {
        if ((uint8_t)p != dst_phys) {
            emit_mov_rr(buf, pos, cap, dst_phys, (uint8_t)p, err);
        }
    } else {
        emit_rbp_mem(buf, pos, cap, 0x8B, dst_phys, ra.spill_disp(vreg), err);
    }
    if (dst_phys == 0) {
        rax_vreg = (int32_t)vreg;
    }
}

template <int MAX_REGS>
static __device__ __forceinline__ void ra_emit_store(const GpuRegAlloc<MAX_REGS> &ra, uint8_t *buf, uint32_t &pos, uint32_t cap, uint16_t vreg, uint8_t src_phys, uint32_t &err) {
    int8_t p = ra.phys(vreg);
    if (p >= 0) {
        if ((uint8_t)p != src_phys) {
            emit_mov_rr(buf, pos, cap, (uint8_t)p, src_phys, err);
        }
    } else {
        emit_rbp_mem(buf, pos, cap, 0x89, src_phys, ra.spill_disp(vreg), err);
    }
}

template <int MAX_REGS>
static __device__ __forceinline__ void ra_emit_store_rax_or_elide(
    const GpuRegAlloc<MAX_REGS> &ra,
    uint8_t *buf,
    uint32_t &pos,
    uint32_t cap,
    const GpuIrInst *insts,
    uint32_t inst_offset,
    uint32_t inst_count,
    uint32_t k,
    uint16_t dst,
    int32_t &rax_vreg,
    uint32_t &err
) {
    int8_t pd = ra.phys(dst);
    if (pd >= 0) {
        emit_mov_rr(buf, pos, cap, (uint8_t)pd, 0, err);
    } else if (!can_elide_spill_store(insts, inst_offset, inst_count, k, dst, ra)) {
        emit_rbp_mem(buf, pos, cap, 0x89, 0, ra.spill_disp(dst), err);
    }
    rax_vreg = (int32_t)dst;
}

template <int MAX_REGS>
static __device__ __forceinline__ void bump_use(GpuRegAlloc<MAX_REGS> &ra, uint32_t *scores, uint16_t r, uint32_t w) {
    if (r < MAX_REGS) {
        ra.inc_use(r);
        uint32_t ns = scores[r] + w;
        scores[r] = (ns < scores[r]) ? 0xFFFFFFFFu : ns;
    }
}

template <int MAX_REGS, int MAX_LABELS, int MAX_FIXUPS, typename OffsetT>
static __device__ __forceinline__ void ir_to_x86_64_impl(
    const GpuIrFunc *funcs,
    const GpuIrInst *insts,
    uint32_t num_funcs,
    uint32_t abi,
    uint32_t stride_bytes,
    uint8_t *code_out,
    GpuCodegenMeta *meta_out,
    const uint32_t *fn_reloc_offsets,
    GpuCodeReloc *relocs_out
) {
    uint32_t fid = blockIdx.x * blockDim.x + threadIdx.x;
    if (fid >= num_funcs) return;

    GpuIrFunc fn = funcs[fid];
    uint32_t base_off = fid * stride_bytes;
    uint8_t *buf = code_out + base_off;
    uint32_t pos = 0;
    uint32_t err = 0;

    // 1-pass loop-weighted frequency physical register allocation (matches CPU oracle byte-for-byte).
    // Phase-A (regalloc) and Phase-B (codegen label/fixup) scratch arrays share a single union
    // to minimize per-thread local memory stack frame.
    GpuRegAlloc<MAX_REGS> ra;
    ra.init();

    union Scratch {
        struct {
            union {
                OffsetT label_idx[MAX_LABELS];
                uint32_t reg_score[MAX_REGS];
            } u;
            OffsetT loop_start[16];
            OffsetT loop_end[16];
        } ra;
        struct {
            OffsetT label_pos[MAX_LABELS];
            OffsetT fix_patch[MAX_FIXUPS];
            uint8_t fix_lbl[MAX_FIXUPS];
        } cg;
    } sc;

    const OffsetT NO_LBL = (OffsetT)(~0u);
    for (int l = 0; l < MAX_LABELS; ++l) sc.ra.u.label_idx[l] = NO_LBL;
    uint32_t n_loops = 0;
    for (uint32_t k = 0; k < fn.inst_count; ++k) {
        GpuIrInst in = insts[fn.inst_offset + k];
        if (in.op == 20) {
            if (in.imm >= 0 && in.imm < MAX_LABELS) sc.ra.u.label_idx[in.imm] = (OffsetT)k;
        } else if (in.op == 21) {
            if (in.imm >= 0 && in.imm < MAX_LABELS && sc.ra.u.label_idx[in.imm] != NO_LBL && (uint32_t)sc.ra.u.label_idx[in.imm] < k && n_loops < 16) {
                sc.ra.loop_start[n_loops] = sc.ra.u.label_idx[in.imm];
                sc.ra.loop_end[n_loops] = (OffsetT)k;
                n_loops++;
            }
        }
    }

    for (int r = 0; r < MAX_REGS; ++r) sc.ra.u.reg_score[r] = 0u;

    bool has_call = false;
    int64_t max_param = -1;
    uint32_t max_call_args = 0u;
    uint32_t local_alloca_bytes = 0u;
    for (uint32_t k = 0; k < fn.inst_count; ++k) {
        uint32_t w = 1;
        for (uint32_t l = 0; l < n_loops; ++l) {
            if (k >= (uint32_t)sc.ra.loop_start[l] && k <= (uint32_t)sc.ra.loop_end[l] && w < 64) {
                w *= 8;
            }
        }
        GpuIrInst in = insts[fn.inst_offset + k];
        bool b_dst = false, b_lhs = false, b_rhs = false;
        if (in.op >= 41u) {
            if (in.op == 41u) {
                has_call = true; b_dst = true;
            } else if (in.op == 42u) {
                b_dst = true;
            } else if (in.op == 43u) {
                has_call = true; b_dst = true; b_lhs = true;
            } else if (in.op == 44u) {
                b_dst = true; b_lhs = true; b_rhs = true;
            } else if (in.op == 45u) {
                bump_use(ra, sc.ra.u.reg_score, (uint16_t)(((uint64_t)in.imm >> 16) & 0xFFFFu), w);
                b_dst = true; b_lhs = true; b_rhs = true;
            } else if (in.op == 47u) {
                b_dst = true; b_lhs = true;
            }
        } else switch (in.op) {
        case 0: case 20: case 21: break;
        case 1: b_dst = true; break;
        case 2: case 13: case 29: case 31: case 37: case 38:
            b_dst = true; b_lhs = true; break;
        case 30: case 32:
            b_lhs = true; b_rhs = true; break;
        case 3: case 4: case 5: case 6: case 7: case 8: case 9: case 10: case 11: case 12:
        case 14: case 15: case 16: case 17: case 18: case 19:
        case 27: case 28: case 33: case 34: case 35: case 36: case 39:
            b_dst = true; b_lhs = true; b_rhs = true; break;
        case 22: case 23:
            b_lhs = true; break;
        case 24:
            if (in.imm > max_param) max_param = in.imm;
            b_dst = true; break;
        case 25:
            has_call = true;
            if (in.imm >= 0) {
                uint32_t cnt = (uint32_t)(in.imm + 1);
                if (cnt > 16u) cnt = 16u;
                if (cnt > max_call_args) max_call_args = cnt;
            }
            b_lhs = true; break;
        case 26:
            has_call = true; b_dst = true; break;
        case 40:
            if (in.imm >= 0) {
                uint32_t sz = (in.lhs > 0u) ? (uint32_t)in.lhs : 1u;
                uint32_t end = (uint32_t)in.imm + sz;
                if (end > local_alloca_bytes) local_alloca_bytes = end;
            }
            b_dst = true; break;
        default: break;
        }
        if (b_dst) bump_use(ra, sc.ra.u.reg_score, in.dst, w);
        if (b_lhs) bump_use(ra, sc.ra.u.reg_score, in.lhs, w);
        if (b_rhs) bump_use(ra, sc.ra.u.reg_score, in.rhs, w);
    }

    uint8_t pool[12];
    uint32_t pool_len = 0;
    if (!has_call) {
        pool[pool_len++] = 10; // r10
        pool[pool_len++] = 11; // r11
        if ((abi == 0 && max_param < 2) || (abi != 0 && max_param < 4)) {
            pool[pool_len++] = 8; // r8
            pool[pool_len++] = 9; // r9
        }
    }
    pool[pool_len++] = 3;  // rbx
    pool[pool_len++] = 12; // r12
    pool[pool_len++] = 13; // r13
    pool[pool_len++] = 14; // r14
    pool[pool_len++] = 15; // r15
    if (abi == 0) {
        pool[pool_len++] = 6; // rsi
        pool[pool_len++] = 7; // rdi
    }

    ra.n_saved = 0;
    for (uint32_t s = 0; s < pool_len; ++s) {
        uint8_t phys = pool[s];
        int best_r = MAX_REGS;
        uint32_t best_s = 0;
        for (int r = 0; r < MAX_REGS; ++r) {
            if (ra.is_unassigned(r) && sc.ra.u.reg_score[r] > best_s) {
                best_s = sc.ra.u.reg_score[r];
                best_r = r;
            }
        }
        if (best_r == MAX_REGS) break;
        ra.set_phys(best_r, phys);
        if (phys == 3 || phys == 6 || phys == 7 || phys >= 12) {
            ra.saved_regs[ra.n_saved++] = phys;
        }
    }

    int32_t n_spills_tracked = 0;
    for (int r = 0; r < MAX_REGS; ++r) {
        if (ra.is_unassigned(r) && ra.uses((uint16_t)r) > 0u) {
            ra.set_spill(r, n_spills_tracked);
            n_spills_tracked++;
        }
    }
    ra.n_spills_tracked = n_spills_tracked;

    int32_t extra_spills = (fn.reg_count > (uint32_t)MAX_REGS) ? ((int32_t)fn.reg_count - MAX_REGS) : 0;
    int32_t n_spills = n_spills_tracked + extra_spills;
    int32_t local_alloca_aligned = (int32_t)((local_alloca_bytes + 15u) & ~15u);
    int32_t out_call_bytes = 0;
    if (has_call) {
        if (abi == 0) {
            uint32_t stack_args = (max_call_args > 4u) ? (max_call_args - 4u) : 0u;
            uint32_t raw = 32u + stack_args * 8u;
            out_call_bytes = (int32_t)((raw + 15u) & ~15u);
        } else {
            uint32_t stack_args = (max_call_args > 6u) ? (max_call_args - 6u) : 0u;
            uint32_t raw = stack_args * 8u;
            out_call_bytes = (int32_t)((raw + 15u) & ~15u);
        }
    }
    ra.alloca_base_disp = -(((int32_t)ra.n_saved + n_spills) * 8 + local_alloca_aligned);
    int32_t total_needed = ((int32_t)ra.n_saved + n_spills) * 8 + local_alloca_aligned + out_call_bytes;
    int32_t total_aligned = (total_needed + 15) & ~15;
    ra.sub_rsp = total_aligned - (int32_t)ra.n_saved * 8;

    // Prologue: push rbp; mov rbp, rsp; push saved_regs...; sub rsp, sub_rsp
    emit_u8(buf, pos, stride_bytes, 0x55, err);
    emit_u8(buf, pos, stride_bytes, 0x48, err);
    emit_u8(buf, pos, stride_bytes, 0x89, err);
    emit_u8(buf, pos, stride_bytes, 0xE5, err);
    for (uint32_t i = 0; i < ra.n_saved; ++i) {
        emit_push(buf, pos, stride_bytes, ra.saved_regs[i], err);
    }
    if (ra.sub_rsp > 0) {
        if (ra.sub_rsp <= 127) {
            emit_u8(buf, pos, stride_bytes, 0x48, err);
            emit_u8(buf, pos, stride_bytes, 0x83, err);
            emit_u8(buf, pos, stride_bytes, 0xEC, err);
            emit_u8(buf, pos, stride_bytes, (uint8_t)ra.sub_rsp, err);
        } else {
            emit_u8(buf, pos, stride_bytes, 0x48, err);
            emit_u8(buf, pos, stride_bytes, 0x81, err);
            emit_u8(buf, pos, stride_bytes, 0xEC, err);
            emit_i32(buf, pos, stride_bytes, ra.sub_rsp, err);
        }
    }

    uint32_t n_fix = 0;
    int32_t rax_vreg = -1;
    bool has_folded_imm = false;
    int64_t folded_imm = 0;
    uint32_t r_idx = (relocs_out != nullptr && fn_reloc_offsets != nullptr) ? fn_reloc_offsets[fid] : 0u;

    uint32_t k = 0;
    while (k < fn.inst_count && !err) {
        GpuIrInst in = insts[fn.inst_offset + k];
        if (!has_folded_imm && is_foldable_const(insts, fn.inst_offset, fn.inst_count, k, ra)) {
            has_folded_imm = true;
            folded_imm = in.imm;
            k += 1;
            continue;
        }
        bool use_imm = has_folded_imm;
        int64_t imm_val = folded_imm;
        has_folded_imm = false;
        bool need_store_rax = false;

        switch (in.op) {
        case 0: break; // Nop
        case 24: { // Param (imm=0..15)
            if (in.imm < 0 || in.imm >= 16) { err = 3; break; }
            int8_t src_reg = -1;
            if (abi == 0) { // Win64
                if (in.imm == 0) src_reg = 1;
                else if (in.imm == 1) src_reg = 2;
                else if (in.imm == 2) src_reg = 8;
                else if (in.imm == 3) src_reg = 9;
            } else { // SysV
                if (in.imm == 0) src_reg = 7;
                else if (in.imm == 1) src_reg = 6;
                else if (in.imm == 2) src_reg = 2;
                else if (in.imm == 3) src_reg = 1;
                else if (in.imm == 4) src_reg = 8;
                else if (in.imm == 5) src_reg = 9;
            }
            if (src_reg >= 0) {
                ra_emit_store(ra, buf, pos, stride_bytes, in.dst, (uint8_t)src_reg, err);
                if (rax_vreg == (int32_t)in.dst) rax_vreg = -1;
            } else {
                int32_t disp = (abi == 0)
                    ? (48 + ((int32_t)in.imm - 4) * 8)
                    : (16 + ((int32_t)in.imm - 6) * 8);
                int8_t pd = ra.phys(in.dst);
                if (pd >= 0) {
                    emit_rbp_mem(buf, pos, stride_bytes, 0x8B, (uint8_t)pd, disp, err);
                    if (rax_vreg == (int32_t)in.dst) rax_vreg = -1;
                } else {
                    emit_rbp_mem(buf, pos, stride_bytes, 0x8B, 0, disp, err);
                    need_store_rax = true;
                }
            }
            break;
        }
        case 1: { // ConstI64
            int8_t pd = ra.phys(in.dst);
            if (pd >= 0) {
                emit_mov_imm64_reg(buf, pos, stride_bytes, (uint8_t)pd, in.imm, err);
                if (rax_vreg == (int32_t)in.dst) rax_vreg = -1;
            } else if (in.imm >= -2147483648LL && in.imm <= 2147483647LL) {
                emit_rbp_mem(buf, pos, stride_bytes, 0xC7, 0, ra.spill_disp(in.dst), err);
                emit_i32(buf, pos, stride_bytes, (int32_t)in.imm, err);
                if (rax_vreg == (int32_t)in.dst) rax_vreg = -1;
            } else {
                emit_mov_imm64_reg(buf, pos, stride_bytes, 0, in.imm, err);
                need_store_rax = true;
            }
            break;
        }
        case 2: { // Copy
            if (in.dst != in.lhs) {
                int8_t pd = ra.phys(in.dst);
                int8_t pl = ra.phys(in.lhs);
                if (rax_vreg == (int32_t)in.lhs) {
                    need_store_rax = true;
                } else if (pd >= 0 && pl >= 0) {
                    emit_mov_rr(buf, pos, stride_bytes, (uint8_t)pd, (uint8_t)pl, err);
                    if (rax_vreg == (int32_t)in.dst) rax_vreg = -1;
                } else if (pd >= 0) {
                    emit_rbp_mem(buf, pos, stride_bytes, 0x8B, (uint8_t)pd, ra.spill_disp(in.lhs), err);
                    if (rax_vreg == (int32_t)in.dst) rax_vreg = -1;
                } else if (pl >= 0) {
                    emit_rbp_mem(buf, pos, stride_bytes, 0x89, (uint8_t)pl, ra.spill_disp(in.dst), err);
                    if (rax_vreg == (int32_t)in.dst) rax_vreg = -1;
                } else {
                    ra_emit_load(ra, buf, pos, stride_bytes, 0, in.lhs, rax_vreg, err);
                    need_store_rax = true;
                }
            }
            break;
        }
        case 3: case 4: case 8: case 9: case 10: { // Add, Sub, BitAnd, BitOr, BitXor
            uint8_t op_mr   = (in.op == 3) ? 0x01 : (in.op == 4) ? 0x29 : (in.op == 8) ? 0x21 : (in.op == 9) ? 0x09 : 0x31;
            uint8_t op_rm   = (in.op == 3) ? 0x03 : (in.op == 4) ? 0x2B : (in.op == 8) ? 0x23 : (in.op == 9) ? 0x0B : 0x33;
            uint8_t imm_ext = (in.op == 3) ? 0    : (in.op == 4) ? 5    : (in.op == 8) ? 4    : (in.op == 9) ? 1    : 6;
            bool is_comm = (in.op != 4);
            int8_t pd = ra.phys(in.dst);
            if (use_imm) {
                if (in.dst == in.lhs && pd >= 0) {
                    emit_alu_imm(buf, pos, stride_bytes, (uint8_t)pd, imm_ext, (int32_t)imm_val, err);
                    if (rax_vreg == (int32_t)in.dst) rax_vreg = -1;
                } else {
                    ra_emit_load(ra, buf, pos, stride_bytes, 0, in.lhs, rax_vreg, err);
                    emit_alu_imm(buf, pos, stride_bytes, 0, imm_ext, (int32_t)imm_val, err);
                    need_store_rax = true;
                }
            } else {
                uint16_t lhs = in.lhs;
                uint16_t rhs = in.rhs;
                if (in.dst == lhs && pd >= 0) {
                    int8_t pr = ra.phys(rhs);
                    if (pr >= 0) {
                        emit_alu_rr(buf, pos, stride_bytes, op_mr, (uint8_t)pd, (uint8_t)pr, err);
                    } else if (rax_vreg == (int32_t)rhs) {
                        emit_alu_rr(buf, pos, stride_bytes, op_mr, (uint8_t)pd, 0, err);
                    } else {
                        emit_rbp_mem(buf, pos, stride_bytes, op_rm, (uint8_t)pd, ra.spill_disp(rhs), err);
                    }
                    if (rax_vreg == (int32_t)in.dst) rax_vreg = -1;
                } else {
                    if (is_comm && rax_vreg == (int32_t)rhs && rax_vreg != (int32_t)lhs) {
                        uint16_t tmp = lhs; lhs = rhs; rhs = tmp;
                    }
                    ra_emit_load(ra, buf, pos, stride_bytes, 0, lhs, rax_vreg, err);
                    int8_t pr = ra.phys(rhs);
                    if (pr >= 0) {
                        emit_alu_rr(buf, pos, stride_bytes, op_mr, 0, (uint8_t)pr, err);
                    } else {
                        emit_rbp_mem(buf, pos, stride_bytes, op_rm, 0, ra.spill_disp(rhs), err);
                    }
                    need_store_rax = true;
                }
            }
            break;
        }
        case 5: { // Mul
            int8_t pd = ra.phys(in.dst);
            if (use_imm) {
                if (in.dst == in.lhs && pd >= 0) {
                    emit_imul_imm(buf, pos, stride_bytes, (uint8_t)pd, (uint8_t)pd, (int32_t)imm_val, err);
                    if (rax_vreg == (int32_t)in.dst) rax_vreg = -1;
                } else {
                    int8_t pl = ra.phys(in.lhs);
                    if (pd >= 0 && pl >= 0) {
                        emit_imul_imm(buf, pos, stride_bytes, (uint8_t)pd, (uint8_t)pl, (int32_t)imm_val, err);
                        if (rax_vreg == (int32_t)in.dst) rax_vreg = -1;
                    } else {
                        ra_emit_load(ra, buf, pos, stride_bytes, 0, in.lhs, rax_vreg, err);
                        emit_imul_imm(buf, pos, stride_bytes, 0, 0, (int32_t)imm_val, err);
                        need_store_rax = true;
                    }
                }
            } else {
                uint16_t lhs = in.lhs;
                uint16_t rhs = in.rhs;
                if (in.dst == lhs && pd >= 0) {
                    int8_t pr = ra.phys(rhs);
                    if (pr >= 0) {
                        emit_imul_rr(buf, pos, stride_bytes, (uint8_t)pd, (uint8_t)pr, err);
                    } else if (rax_vreg == (int32_t)rhs) {
                        emit_imul_rr(buf, pos, stride_bytes, (uint8_t)pd, 0, err);
                    } else {
                        emit_imul_rm_rbp(buf, pos, stride_bytes, (uint8_t)pd, ra.spill_disp(rhs), err);
                    }
                    if (rax_vreg == (int32_t)in.dst) rax_vreg = -1;
                } else {
                    if (rax_vreg == (int32_t)rhs && rax_vreg != (int32_t)lhs) {
                        uint16_t tmp = lhs; lhs = rhs; rhs = tmp;
                    }
                    ra_emit_load(ra, buf, pos, stride_bytes, 0, lhs, rax_vreg, err);
                    int8_t pr = ra.phys(rhs);
                    if (pr >= 0) {
                        emit_imul_rr(buf, pos, stride_bytes, 0, (uint8_t)pr, err);
                    } else {
                        emit_imul_rm_rbp(buf, pos, stride_bytes, 0, ra.spill_disp(rhs), err);
                    }
                    need_store_rax = true;
                }
            }
            break;
        }
        case 6: // Div
            ra_emit_load(ra, buf, pos, stride_bytes, 0, in.lhs, rax_vreg, err);
            ra_emit_load(ra, buf, pos, stride_bytes, 1, in.rhs, rax_vreg, err);
            emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x99, err);
            emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0xF7, err); emit_u8(buf, pos, stride_bytes, 0xF9, err);
            need_store_rax = true;
            break;
        case 7: // Rem
            ra_emit_load(ra, buf, pos, stride_bytes, 0, in.lhs, rax_vreg, err);
            ra_emit_load(ra, buf, pos, stride_bytes, 1, in.rhs, rax_vreg, err);
            emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x99, err);
            emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0xF7, err); emit_u8(buf, pos, stride_bytes, 0xF9, err);
            rax_vreg = -1;
            ra_emit_store(ra, buf, pos, stride_bytes, in.dst, 2, err);
            break;
        case 11: case 12: { // Shl, Shr
            uint8_t ext = (in.op == 11) ? 0xE0 : 0xF8;
            int8_t pd = ra.phys(in.dst);
            if (use_imm) {
                if (in.dst == in.lhs && pd >= 0) {
                    emit_shift_imm(buf, pos, stride_bytes, (uint8_t)pd, ext, (uint8_t)imm_val, err);
                    if (rax_vreg == (int32_t)in.dst) rax_vreg = -1;
                } else {
                    ra_emit_load(ra, buf, pos, stride_bytes, 0, in.lhs, rax_vreg, err);
                    emit_shift_imm(buf, pos, stride_bytes, 0, ext, (uint8_t)imm_val, err);
                    need_store_rax = true;
                }
            } else if (in.dst == in.lhs && pd >= 0) {
                ra_emit_load(ra, buf, pos, stride_bytes, 1, in.rhs, rax_vreg, err);
                uint8_t p = (uint8_t)pd;
                uint8_t rex = (uint8_t)(0x48 | ((p >> 3) & 1));
                emit_u8(buf, pos, stride_bytes, rex, err);
                emit_u8(buf, pos, stride_bytes, 0xD3, err);
                emit_u8(buf, pos, stride_bytes, (uint8_t)(ext | (p & 7)), err);
                if (rax_vreg == (int32_t)in.dst) rax_vreg = -1;
            } else {
                ra_emit_load(ra, buf, pos, stride_bytes, 0, in.lhs, rax_vreg, err);
                ra_emit_load(ra, buf, pos, stride_bytes, 1, in.rhs, rax_vreg, err);
                emit_u8(buf, pos, stride_bytes, 0x48, err);
                emit_u8(buf, pos, stride_bytes, 0xD3, err);
                emit_u8(buf, pos, stride_bytes, ext, err);
                need_store_rax = true;
            }
            break;
        }
        case 13: { // Neg
            int8_t pd = ra.phys(in.dst);
            if (in.dst == in.lhs && pd >= 0) {
                uint8_t p = (uint8_t)pd;
                uint8_t rex = (uint8_t)(0x48 | ((p >> 3) & 1));
                emit_u8(buf, pos, stride_bytes, rex, err);
                emit_u8(buf, pos, stride_bytes, 0xF7, err);
                emit_u8(buf, pos, stride_bytes, (uint8_t)(0xD8 | (p & 7)), err);
                if (rax_vreg == (int32_t)in.dst) rax_vreg = -1;
            } else {
                ra_emit_load(ra, buf, pos, stride_bytes, 0, in.lhs, rax_vreg, err);
                emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0xF7, err); emit_u8(buf, pos, stride_bytes, 0xD8, err);
                need_store_rax = true;
            }
            break;
        }
        case 14: case 15: case 16: case 17: case 18: case 19: {
            uint8_t setcc = (in.op == 14) ? 0x94 : (in.op == 15) ? 0x95 : (in.op == 16) ? 0x9C :
                            (in.op == 17) ? 0x9E : (in.op == 18) ? 0x9F : 0x9D;
            int8_t pl = ra.phys(in.lhs);
            if (use_imm) {
                if (pl >= 0) {
                    emit_alu_imm(buf, pos, stride_bytes, (uint8_t)pl, 7, (int32_t)imm_val, err);
                } else {
                    ra_emit_load(ra, buf, pos, stride_bytes, 0, in.lhs, rax_vreg, err);
                    emit_alu_imm(buf, pos, stride_bytes, 0, 7, (int32_t)imm_val, err);
                }
            } else {
                int8_t pr = ra.phys(in.rhs);
                if (pl >= 0) {
                    if (pr >= 0) {
                        emit_alu_rr(buf, pos, stride_bytes, 0x39, (uint8_t)pl, (uint8_t)pr, err);
                    } else if (rax_vreg == (int32_t)in.rhs) {
                        emit_alu_rr(buf, pos, stride_bytes, 0x39, (uint8_t)pl, 0, err);
                    } else {
                        emit_rbp_mem(buf, pos, stride_bytes, 0x3B, (uint8_t)pl, ra.spill_disp(in.rhs), err);
                    }
                } else {
                    ra_emit_load(ra, buf, pos, stride_bytes, 0, in.lhs, rax_vreg, err);
                    if (pr >= 0) {
                        emit_alu_rr(buf, pos, stride_bytes, 0x39, 0, (uint8_t)pr, err);
                    } else {
                        emit_rbp_mem(buf, pos, stride_bytes, 0x3B, 0, ra.spill_disp(in.rhs), err);
                    }
                }
            }
            if (k + 1 < fn.inst_count) {
                GpuIrInst nxt = insts[fn.inst_offset + k + 1];
                if (nxt.op == 22 && nxt.lhs == in.dst && in.dst < MAX_REGS && ra.uses(in.dst) == 2u) {
                    uint8_t inv_jcc = (uint8_t)((setcc - 0x10) ^ 1);
                    emit_u8(buf, pos, stride_bytes, 0x0F, err);
                    emit_u8(buf, pos, stride_bytes, inv_jcc, err);
                    if (nxt.imm < 0 || nxt.imm >= MAX_LABELS) err = 4;
                    else if (n_fix < MAX_FIXUPS) { sc.cg.fix_patch[n_fix] = (OffsetT)pos; sc.cg.fix_lbl[n_fix] = (uint8_t)nxt.imm; n_fix++; }
                    else err = 5;
                    emit_i32(buf, pos, stride_bytes, 0, err);
                    k += 2;
                    continue;
                }
            }
            emit_u8(buf, pos, stride_bytes, 0x0F, err); emit_u8(buf, pos, stride_bytes, setcc, err); emit_u8(buf, pos, stride_bytes, 0xC0, err);
            emit_u8(buf, pos, stride_bytes, 0x0F, err); emit_u8(buf, pos, stride_bytes, 0xB6, err); emit_u8(buf, pos, stride_bytes, 0xC0, err);
            need_store_rax = true;
            break;
        }
        case 20: // Label
            if (in.imm >= 0 && in.imm < MAX_LABELS) sc.cg.label_pos[in.imm] = (OffsetT)pos; else err = 4;
            rax_vreg = -1;
            break;
        case 21: // Jmp
            emit_u8(buf, pos, stride_bytes, 0xE9, err);
            if (in.imm < 0 || in.imm >= MAX_LABELS) err = 4;
            else if (n_fix < MAX_FIXUPS) { sc.cg.fix_patch[n_fix] = (OffsetT)pos; sc.cg.fix_lbl[n_fix] = (uint8_t)in.imm; n_fix++; }
            else err = 5;
            emit_i32(buf, pos, stride_bytes, 0, err);
            rax_vreg = -1;
            break;
        case 22: { // BrIfZero
            int8_t pl = ra.phys(in.lhs);
            if (pl >= 0) {
                emit_alu_rr(buf, pos, stride_bytes, 0x85, (uint8_t)pl, (uint8_t)pl, err);
            } else {
                ra_emit_load(ra, buf, pos, stride_bytes, 0, in.lhs, rax_vreg, err);
                emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x85, err); emit_u8(buf, pos, stride_bytes, 0xC0, err);
            }
            emit_u8(buf, pos, stride_bytes, 0x0F, err); emit_u8(buf, pos, stride_bytes, 0x84, err);
            if (in.imm < 0 || in.imm >= MAX_LABELS) err = 4;
            else if (n_fix < MAX_FIXUPS) { sc.cg.fix_patch[n_fix] = (OffsetT)pos; sc.cg.fix_lbl[n_fix] = (uint8_t)in.imm; n_fix++; }
            else err = 5;
            emit_i32(buf, pos, stride_bytes, 0, err);
            break;
        }
        case 23: // Ret
            ra_emit_load(ra, buf, pos, stride_bytes, 0, in.lhs, rax_vreg, err);
            if (ra.sub_rsp > 0) {
                if (ra.n_saved == 0) {
                    emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x89, err); emit_u8(buf, pos, stride_bytes, 0xEC, err);
                } else {
                    int8_t disp = (int8_t)(-((int32_t)ra.n_saved * 8));
                    emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x8D, err); emit_u8(buf, pos, stride_bytes, 0x65, err);
                    emit_u8(buf, pos, stride_bytes, (uint8_t)disp, err);
                }
            }
            for (int i = (int)ra.n_saved - 1; i >= 0; --i) {
                emit_pop(buf, pos, stride_bytes, ra.saved_regs[i], err);
            }
            emit_u8(buf, pos, stride_bytes, 0x5D, err); emit_u8(buf, pos, stride_bytes, 0xC3, err);
            rax_vreg = -1;
            break;
        case 25: { // Arg (lhs=reg, imm=arg_idx 0..15)
            if (in.imm < 0 || in.imm >= 16) { err = 3; break; }
            int8_t dst_reg = -1;
            if (abi == 0) { // Win64: rcx, rdx, r8, r9
                if (in.imm == 0) dst_reg = 1;
                else if (in.imm == 1) dst_reg = 2;
                else if (in.imm == 2) dst_reg = 8;
                else if (in.imm == 3) dst_reg = 9;
            } else { // SysV: rdi, rsi, rdx, rcx, r8, r9
                if (in.imm == 0) dst_reg = 7;
                else if (in.imm == 1) dst_reg = 6;
                else if (in.imm == 2) dst_reg = 2;
                else if (in.imm == 3) dst_reg = 1;
                else if (in.imm == 4) dst_reg = 8;
                else if (in.imm == 5) dst_reg = 9;
            }
            if (dst_reg >= 0) {
                ra_emit_load(ra, buf, pos, stride_bytes, (uint8_t)dst_reg, in.lhs, rax_vreg, err);
            } else {
                int32_t disp = (abi == 0)
                    ? (32 + ((int32_t)in.imm - 4) * 8)
                    : (((int32_t)in.imm - 6) * 8);
                ra_emit_load(ra, buf, pos, stride_bytes, 0, in.lhs, rax_vreg, err);
                emit_rsp_store_rax(buf, pos, stride_bytes, disp, err);
            }
            break;
        }
        case 26: { // Call (dst=ret_reg, imm=target_func_idx)
            if (in.imm < 0 || (uint64_t)in.imm >= (uint64_t)num_funcs) {
                err = 7;
                break;
            }
            emit_u8(buf, pos, stride_bytes, 0xE8, err);
            uint32_t call_patch_pos = pos;
            int32_t rel = (int32_t)((uint32_t)in.imm * stride_bytes) - (int32_t)(base_off + call_patch_pos + 4u);
            emit_i32(buf, pos, stride_bytes, rel, err);
            need_store_rax = true;
            break;
        }
        case 27: // Load64 (dst, lhs=base_ptr_reg, rhs=index_reg)
            ra_emit_load(ra, buf, pos, stride_bytes, 0, in.lhs, rax_vreg, err);
            ra_emit_load(ra, buf, pos, stride_bytes, 1, in.rhs, rax_vreg, err);
            emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x8B, err); emit_u8(buf, pos, stride_bytes, 0x04, err); emit_u8(buf, pos, stride_bytes, 0xC8, err);
            need_store_rax = true;
            break;
        case 28: // Store64 (dst=val_reg, lhs=base_ptr_reg, rhs=index_reg)
            ra_emit_load(ra, buf, pos, stride_bytes, 0, in.lhs, rax_vreg, err);
            ra_emit_load(ra, buf, pos, stride_bytes, 1, in.rhs, rax_vreg, err);
            emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x8D, err); emit_u8(buf, pos, stride_bytes, 0x04, err); emit_u8(buf, pos, stride_bytes, 0xC8, err);
            rax_vreg = -1;
            ra_emit_load(ra, buf, pos, stride_bytes, 1, in.dst, rax_vreg, err);
            emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x89, err); emit_u8(buf, pos, stride_bytes, 0x08, err);
            break;
        case 29: // Load8 (dst, lhs=ptr)
            ra_emit_load(ra, buf, pos, stride_bytes, 0, in.lhs, rax_vreg, err);
            emit_u8(buf, pos, stride_bytes, 0x0F, err); emit_u8(buf, pos, stride_bytes, 0xB6, err); emit_u8(buf, pos, stride_bytes, 0x00, err);
            need_store_rax = true;
            break;
        case 30: // Store8 (lhs=ptr, rhs=val)
            ra_emit_load(ra, buf, pos, stride_bytes, 0, in.lhs, rax_vreg, err);
            ra_emit_load(ra, buf, pos, stride_bytes, 1, in.rhs, rax_vreg, err);
            emit_u8(buf, pos, stride_bytes, 0x88, err); emit_u8(buf, pos, stride_bytes, 0x08, err);
            break;
        case 31: // Load32 (dst, lhs=ptr)
            ra_emit_load(ra, buf, pos, stride_bytes, 0, in.lhs, rax_vreg, err);
            emit_u8(buf, pos, stride_bytes, 0x8B, err); emit_u8(buf, pos, stride_bytes, 0x00, err);
            need_store_rax = true;
            break;
        case 32: // Store32 (lhs=ptr, rhs=val)
            ra_emit_load(ra, buf, pos, stride_bytes, 0, in.lhs, rax_vreg, err);
            ra_emit_load(ra, buf, pos, stride_bytes, 1, in.rhs, rax_vreg, err);
            emit_u8(buf, pos, stride_bytes, 0x89, err); emit_u8(buf, pos, stride_bytes, 0x08, err);
            break;
        case 33: case 34: case 35: case 36: { // FAdd64, FSub64, FMul64, FDiv64
            uint8_t sse_op = (in.op == 33) ? 0x58 : (in.op == 34) ? 0x5C : (in.op == 35) ? 0x59 : 0x5E;
            ra_emit_load(ra, buf, pos, stride_bytes, 0, in.lhs, rax_vreg, err);
            ra_emit_load(ra, buf, pos, stride_bytes, 1, in.rhs, rax_vreg, err);
            emit_u8(buf, pos, stride_bytes, 0x66, err); emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x0F, err); emit_u8(buf, pos, stride_bytes, 0x6E, err); emit_u8(buf, pos, stride_bytes, 0xC0, err);
            emit_u8(buf, pos, stride_bytes, 0x66, err); emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x0F, err); emit_u8(buf, pos, stride_bytes, 0x6E, err); emit_u8(buf, pos, stride_bytes, 0xC9, err);
            emit_u8(buf, pos, stride_bytes, 0xF2, err); emit_u8(buf, pos, stride_bytes, 0x0F, err); emit_u8(buf, pos, stride_bytes, sse_op, err); emit_u8(buf, pos, stride_bytes, 0xC1, err);
            emit_u8(buf, pos, stride_bytes, 0x66, err); emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x0F, err); emit_u8(buf, pos, stride_bytes, 0x7E, err); emit_u8(buf, pos, stride_bytes, 0xC0, err);
            need_store_rax = true;
            break;
        }
        case 37: // I64ToF64
            ra_emit_load(ra, buf, pos, stride_bytes, 0, in.lhs, rax_vreg, err);
            emit_u8(buf, pos, stride_bytes, 0xF2, err); emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x0F, err); emit_u8(buf, pos, stride_bytes, 0x2A, err); emit_u8(buf, pos, stride_bytes, 0xC0, err);
            emit_u8(buf, pos, stride_bytes, 0x66, err); emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x0F, err); emit_u8(buf, pos, stride_bytes, 0x7E, err); emit_u8(buf, pos, stride_bytes, 0xC0, err);
            need_store_rax = true;
            break;
        case 38: // F64ToI64
            ra_emit_load(ra, buf, pos, stride_bytes, 0, in.lhs, rax_vreg, err);
            emit_u8(buf, pos, stride_bytes, 0x66, err); emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x0F, err); emit_u8(buf, pos, stride_bytes, 0x6E, err); emit_u8(buf, pos, stride_bytes, 0xC0, err);
            emit_u8(buf, pos, stride_bytes, 0xF2, err); emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x0F, err); emit_u8(buf, pos, stride_bytes, 0x2C, err); emit_u8(buf, pos, stride_bytes, 0xC0, err);
            need_store_rax = true;
            break;
        case 39: // FCmpLt64
            ra_emit_load(ra, buf, pos, stride_bytes, 0, in.lhs, rax_vreg, err);
            ra_emit_load(ra, buf, pos, stride_bytes, 1, in.rhs, rax_vreg, err);
            emit_u8(buf, pos, stride_bytes, 0x66, err); emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x0F, err); emit_u8(buf, pos, stride_bytes, 0x6E, err); emit_u8(buf, pos, stride_bytes, 0xC0, err);
            emit_u8(buf, pos, stride_bytes, 0x66, err); emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x0F, err); emit_u8(buf, pos, stride_bytes, 0x6E, err); emit_u8(buf, pos, stride_bytes, 0xC9, err);
            emit_u8(buf, pos, stride_bytes, 0x31, err); emit_u8(buf, pos, stride_bytes, 0xC0, err);
            emit_u8(buf, pos, stride_bytes, 0x66, err); emit_u8(buf, pos, stride_bytes, 0x0F, err); emit_u8(buf, pos, stride_bytes, 0x2E, err); emit_u8(buf, pos, stride_bytes, 0xC8, err);
            emit_u8(buf, pos, stride_bytes, 0x0F, err); emit_u8(buf, pos, stride_bytes, 0x97, err); emit_u8(buf, pos, stride_bytes, 0xC0, err);
            need_store_rax = true;
            break;
        case 40: { // StackAddr (dst = &local_alloca[imm], lhs = byte size >= 1)
            if (in.imm < 0) { err = 8; break; }
            int32_t disp = ra.alloca_base_disp + (int32_t)in.imm;
            int8_t pd = ra.phys(in.dst);
            if (pd >= 0) {
                emit_rbp_mem(buf, pos, stride_bytes, 0x8D, (uint8_t)pd, disp, err);
                if (rax_vreg == (int32_t)in.dst) rax_vreg = -1;
            } else {
                emit_rbp_mem(buf, pos, stride_bytes, 0x8D, 0, disp, err);
                need_store_rax = true;
            }
            break;
        }
        case 41: case 42: { // CallExtern (41) / GlobalAddr (42)
            if (in.imm < 0) { err = 9; break; }
            if (in.op == 41) {
                emit_u8(buf, pos, stride_bytes, 0xE8, err);
            } else {
                emit_u8(buf, pos, stride_bytes, 0x48, err);
                emit_u8(buf, pos, stride_bytes, 0x8D, err);
                emit_u8(buf, pos, stride_bytes, 0x05, err);
            }
            uint32_t disp_pos = pos;
            emit_i32(buf, pos, stride_bytes, 0, err);
            if (relocs_out != nullptr && !err) {
                uint32_t ri = r_idx++;
                relocs_out[ri].code_offset = base_off + disp_pos;
                relocs_out[ri].symbol_idx = (uint32_t)in.imm;
                relocs_out[ri].kind = (in.op == 41) ? 1u : 2u;
            }
            need_store_rax = true;
            break;
        }
        case 43: { // CallIndirect (dst=ret_reg, lhs=fn_ptr_reg)
            ra_emit_load(ra, buf, pos, stride_bytes, 10, in.lhs, rax_vreg, err);
            emit_u8(buf, pos, stride_bytes, 0x41, err);
            emit_u8(buf, pos, stride_bytes, 0xFF, err);
            emit_u8(buf, pos, stride_bytes, 0xD2, err);
            need_store_rax = true;
            break;
        }
        case 44: { // AtomicRmw
            uint8_t width = (uint8_t)(in.imm & 0xFF);
            uint8_t subop = (uint8_t)((in.imm >> 8) & 0xFF);
            if (!(width == 1u || width == 4u || width == 8u) || subop > 5u) {
                err = 10;
                break;
            }
            if (subop <= 2u) {
                ra_emit_load(ra, buf, pos, stride_bytes, 1, in.lhs, rax_vreg, err);
                ra_emit_load(ra, buf, pos, stride_bytes, 0, in.rhs, rax_vreg, err);
                if (subop == 1u) {
                    emit_u8(buf, pos, stride_bytes, 0x48, err);
                    emit_u8(buf, pos, stride_bytes, 0xF7, err);
                    emit_u8(buf, pos, stride_bytes, 0xD8, err);
                }
                if (subop <= 1u) {
                    emit_u8(buf, pos, stride_bytes, 0xF0, err);
                    if (width == 8u) emit_u8(buf, pos, stride_bytes, 0x48, err);
                    emit_u8(buf, pos, stride_bytes, 0x0F, err);
                    emit_u8(buf, pos, stride_bytes, (width == 1u) ? 0xC0 : 0xC1, err);
                    emit_u8(buf, pos, stride_bytes, 0x01, err);
                } else {
                    if (width == 8u) emit_u8(buf, pos, stride_bytes, 0x48, err);
                    emit_u8(buf, pos, stride_bytes, (width == 1u) ? 0x86 : 0x87, err);
                    emit_u8(buf, pos, stride_bytes, 0x01, err);
                }
            } else {
                uint8_t alu_op = (subop == 3u) ? 0x21 : ((subop == 4u) ? 0x09 : 0x31);
                ra_emit_load(ra, buf, pos, stride_bytes, 1, in.lhs, rax_vreg, err);
                ra_emit_load(ra, buf, pos, stride_bytes, 2, in.rhs, rax_vreg, err);
                emit_u8(buf, pos, stride_bytes, 0x66, err);
                emit_u8(buf, pos, stride_bytes, 0x48, err);
                emit_u8(buf, pos, stride_bytes, 0x0F, err);
                emit_u8(buf, pos, stride_bytes, 0x6E, err);
                emit_u8(buf, pos, stride_bytes, 0xC2, err);
                if (width == 8u) {
                    emit_u8(buf, pos, stride_bytes, 0x48, err);
                    emit_u8(buf, pos, stride_bytes, 0x8B, err);
                    emit_u8(buf, pos, stride_bytes, 0x01, err);
                } else if (width == 4u) {
                    emit_u8(buf, pos, stride_bytes, 0x8B, err);
                    emit_u8(buf, pos, stride_bytes, 0x01, err);
                } else {
                    emit_u8(buf, pos, stride_bytes, 0x0F, err);
                    emit_u8(buf, pos, stride_bytes, 0xB6, err);
                    emit_u8(buf, pos, stride_bytes, 0x01, err);
                }
                uint32_t loop_top = pos;
                emit_u8(buf, pos, stride_bytes, 0x66, err);
                emit_u8(buf, pos, stride_bytes, 0x48, err);
                emit_u8(buf, pos, stride_bytes, 0x0F, err);
                emit_u8(buf, pos, stride_bytes, 0x7E, err);
                emit_u8(buf, pos, stride_bytes, 0xC2, err);
                emit_u8(buf, pos, stride_bytes, 0x48, err);
                emit_u8(buf, pos, stride_bytes, alu_op, err);
                emit_u8(buf, pos, stride_bytes, 0xC2, err);
                emit_lock_cmpxchg_rcx_rdx(buf, pos, stride_bytes, width, err);
                emit_u8(buf, pos, stride_bytes, 0x75, err);
                uint8_t rel8 = (uint8_t)(int8_t)((int32_t)loop_top - ((int32_t)pos + 1));
                emit_u8(buf, pos, stride_bytes, rel8, err);
            }
            if (width == 1u) {
                emit_u8(buf, pos, stride_bytes, 0x0F, err);
                emit_u8(buf, pos, stride_bytes, 0xB6, err);
                emit_u8(buf, pos, stride_bytes, 0xC0, err);
            }
            need_store_rax = true;
            break;
        }
        case 45: { // AtomicCmpXchg
            uint8_t width = (uint8_t)(in.imm & 0xFF);
            bool want_flag = (((uint64_t)in.imm >> 8) & 1ull) != 0ull;
            uint16_t desired = (uint16_t)(((uint64_t)in.imm >> 16) & 0xFFFFu);
            if (!(width == 1u || width == 4u || width == 8u)) {
                err = 10;
                break;
            }
            ra_emit_load(ra, buf, pos, stride_bytes, 1, in.lhs, rax_vreg, err);
            ra_emit_load(ra, buf, pos, stride_bytes, 2, desired, rax_vreg, err);
            ra_emit_load(ra, buf, pos, stride_bytes, 0, in.rhs, rax_vreg, err);
            emit_lock_cmpxchg_rcx_rdx(buf, pos, stride_bytes, width, err);
            if (want_flag) {
                emit_u8(buf, pos, stride_bytes, 0x0F, err);
                emit_u8(buf, pos, stride_bytes, 0x94, err);
                emit_u8(buf, pos, stride_bytes, 0xC0, err);
                emit_u8(buf, pos, stride_bytes, 0x0F, err);
                emit_u8(buf, pos, stride_bytes, 0xB6, err);
                emit_u8(buf, pos, stride_bytes, 0xC0, err);
            } else if (width == 1u) {
                emit_u8(buf, pos, stride_bytes, 0x0F, err);
                emit_u8(buf, pos, stride_bytes, 0xB6, err);
                emit_u8(buf, pos, stride_bytes, 0xC0, err);
            } else if (width == 4u) {
                emit_u8(buf, pos, stride_bytes, 0x89, err);
                emit_u8(buf, pos, stride_bytes, 0xC0, err);
            }
            need_store_rax = true;
            break;
        }
        case 46: { // Fence (mfence)
            emit_u8(buf, pos, stride_bytes, 0x0F, err);
            emit_u8(buf, pos, stride_bytes, 0xAE, err);
            emit_u8(buf, pos, stride_bytes, 0xF0, err);
            rax_vreg = -1;
            break;
        }
        case 47: { // FSqrt64 (sqrtsd)
            ra_emit_load(ra, buf, pos, stride_bytes, 0, in.lhs, rax_vreg, err);
            emit_u8(buf, pos, stride_bytes, 0x66, err); emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x0F, err); emit_u8(buf, pos, stride_bytes, 0x6E, err); emit_u8(buf, pos, stride_bytes, 0xC0, err);
            emit_u8(buf, pos, stride_bytes, 0xF2, err); emit_u8(buf, pos, stride_bytes, 0x0F, err); emit_u8(buf, pos, stride_bytes, 0x51, err); emit_u8(buf, pos, stride_bytes, 0xC0, err);
            emit_u8(buf, pos, stride_bytes, 0x66, err); emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x0F, err); emit_u8(buf, pos, stride_bytes, 0x7E, err); emit_u8(buf, pos, stride_bytes, 0xC0, err);
            need_store_rax = true;
            break;
        }
        default:
            err = 6;
            break;
        }
        if (need_store_rax) {
            ra_emit_store_rax_or_elide(ra, buf, pos, stride_bytes, insts, fn.inst_offset, fn.inst_count, k, in.dst, rax_vreg, err);
        }
        k += 1;
    }

    if (!err) {
        for (uint32_t f = 0; f < n_fix; ++f) {
            uint32_t p = (uint32_t)sc.cg.fix_patch[f];
            int32_t rel = (int32_t)(uint32_t)sc.cg.label_pos[sc.cg.fix_lbl[f]] - (int32_t)(p + 4);
            uint32_t u = (uint32_t)rel;
            buf[p + 0] = (uint8_t)(u & 0xFF);
            buf[p + 1] = (uint8_t)((u >> 8) & 0xFF);
            buf[p + 2] = (uint8_t)((u >> 16) & 0xFF);
            buf[p + 3] = (uint8_t)((u >> 24) & 0xFF);
        }
    }

    meta_out[fid].code_offset = base_off;
    meta_out[fid].code_len = pos;
    meta_out[fid].status = err;
    meta_out[fid].reserved = 0;
}

extern "C" {

// Fast-path specialized kernel for functions with <= 64 vregs, < 64 labels, <= 128 fixups,
// and stride <= 65535 bytes (~6x smaller per-thread local memory stack frame, 0 spills).
__global__ __launch_bounds__(64, 8) void k_ir_to_x86_64_small(
    const GpuIrFunc *funcs,
    const GpuIrInst *insts,
    uint32_t num_funcs,
    uint32_t abi,
    uint32_t stride_bytes,
    uint8_t *code_out,
    GpuCodegenMeta *meta_out,
    const uint32_t *fn_reloc_offsets,
    GpuCodeReloc *relocs_out
) {
    ir_to_x86_64_impl<64, 64, 128, uint16_t>(funcs, insts, num_funcs, abi, stride_bytes, code_out, meta_out, fn_reloc_offsets, relocs_out);
}

// Full-range kernel supporting up to 256 tracked vregs, 256 labels, 512 fixups,
// and >64 KiB per-function stride (0 spills).
__global__ __launch_bounds__(64, 8) void k_ir_to_x86_64(
    const GpuIrFunc *funcs,
    const GpuIrInst *insts,
    uint32_t num_funcs,
    uint32_t abi,
    uint32_t stride_bytes,
    uint8_t *code_out,
    GpuCodegenMeta *meta_out,
    const uint32_t *fn_reloc_offsets,
    GpuCodeReloc *relocs_out
) {
    ir_to_x86_64_impl<256, 256, 512, uint32_t>(funcs, insts, num_funcs, abi, stride_bytes, code_out, meta_out, fn_reloc_offsets, relocs_out);
}

} // extern "C"

// ============================================================================
// Phase 2: 0-Spill VRAM-Resident Per-Function C++ Parser (1 thread / fn)
// Parses &src[fn_starts[fid] ..= fn_ends[fid]] directly into GpuIrFunc +
// GpuIrInst[] with zero recursion and compact local state (<= 16 locals,
// <= 64 vregs, <= 8 control-flow stack frames), feeding k_optimize_ir_gpu and
// k_ir_to_x86_64_small back-to-back in VRAM. On any unsupported C++ construct
// (calls, pointers, double/float, classes/methods, switch, break/continue,
// > 16 locals, > 64 vregs), sets atomicOr(fail_flag, 1u) for seamless CPU fallback.
// ============================================================================

enum GpuCxxTokKind : uint8_t {
    CT_EOF = 0,
    CT_IDENT,
    CT_INT,
    CT_STR_C,
    CT_KW_EXTERN,
    CT_KW_QUAL,
    CT_KW_TYPE,
    CT_KW_VOID,
    CT_KW_IF,
    CT_KW_ELSE,
    CT_KW_WHILE,
    CT_KW_FOR,
    CT_KW_RETURN,
    CT_KW_TRUE,
    CT_KW_FALSE,
    CT_LPAREN,
    CT_RPAREN,
    CT_LBRACE,
    CT_RBRACE,
    CT_COMMA,
    CT_SEMI,
    CT_PLUS,
    CT_MINUS,
    CT_STAR,
    CT_SLASH,
    CT_PERCENT,
    CT_AMP,
    CT_PIPE,
    CT_CARET,
    CT_TILDE,
    CT_BANG,
    CT_SHL,
    CT_SHR,
    CT_EQ,
    CT_EQEQ,
    CT_NE,
    CT_LT,
    CT_LE,
    CT_GT,
    CT_GE,
    CT_PLUSPLUS,
    CT_MINUSMINUS,
    CT_PLUSEQ,
    CT_MINUSEQ,
    CT_STAREQ,
    CT_SLASHEQ,
    CT_PERCENTEQ,
    CT_AMPEQ,
    CT_PIPEEQ,
    CT_CARETEQ,
    CT_SHLEQ,
    CT_SHREQ,
    CT_UNKNOWN
};

struct GpuCxxTok {
    uint32_t start;
    uint16_t len;
    uint8_t  kind;
};

static __device__ __forceinline__ bool gp_is_alpha(uint8_t b) {
    return (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') || b == '_';
}

static __device__ __forceinline__ bool gp_is_digit(uint8_t b) {
    return b >= '0' && b <= '9';
}

static __device__ __forceinline__ bool gp_eq_lit(const uint8_t *src, uint32_t s, const char *lit, uint32_t len) {
    for (uint32_t i = 0u; i < len; ++i) {
        if (src[s + i] != (uint8_t)lit[i]) return false;
    }
    return true;
}

static __device__ __forceinline__ void gp_skip_ws(const uint8_t *src, uint32_t &pos, uint32_t end) {
    while (pos < end) {
        uint8_t b = src[pos];
        if (gp_is_ws(b)) {
            pos++;
        } else if (b == '/' && pos + 1u < end && src[pos + 1u] == '/') {
            pos += 2u;
            while (pos < end && src[pos] != '\n') pos++;
        } else if (b == '/' && pos + 1u < end && src[pos + 1u] == '*') {
            pos += 2u;
            while (pos + 1u < end && !(src[pos] == '*' && src[pos + 1u] == '/')) pos++;
            pos = (pos + 2u <= end) ? (pos + 2u) : end;
        } else {
            break;
        }
    }
}

static __device__ __noinline__ GpuCxxTok gp_next_tok(const uint8_t *src, uint32_t &pos, uint32_t end) {
    gp_skip_ws(src, pos, end);
    GpuCxxTok t;
    t.start = pos;
    t.len = 0u;
    t.kind = CT_EOF;
    if (pos >= end) return t;

    uint8_t b = src[pos];
    if (gp_is_alpha(b)) {
        uint32_t s = pos;
        pos++;
        while (pos < end && (gp_is_alpha(src[pos]) || gp_is_digit(src[pos]))) pos++;
        uint32_t len = pos - s;
        if (len > 255u) {
            t.kind = CT_UNKNOWN;
            return t;
        }
        t.len = (uint16_t)len;
        uint8_t kind = CT_IDENT;
        if (len == 2u) {
            if (b == 'i' && src[s + 1u] == 'f') kind = CT_KW_IF;
            else if (b == 'd' && src[s + 1u] == 'o') kind = CT_UNKNOWN;
        } else if (len == 3u) {
            if (gp_eq_lit(src, s, "for", 3u)) kind = CT_KW_FOR;
            else if (gp_eq_lit(src, s, "int", 3u)) kind = CT_KW_TYPE;
            else if (gp_eq_lit(src, s, "new", 3u) || gp_eq_lit(src, s, "try", 3u)) kind = CT_UNKNOWN;
        } else if (len == 4u) {
            if (gp_eq_lit(src, s, "else", 4u)) kind = CT_KW_ELSE;
            else if (gp_eq_lit(src, s, "true", 4u)) kind = CT_KW_TRUE;
            else if (gp_eq_lit(src, s, "void", 4u)) kind = CT_KW_VOID;
            else if (gp_eq_lit(src, s, "long", 4u) || gp_eq_lit(src, s, "auto", 4u)
                || gp_eq_lit(src, s, "bool", 4u) || gp_eq_lit(src, s, "char", 4u)) kind = CT_KW_TYPE;
            else if (gp_eq_lit(src, s, "case", 4u) || gp_eq_lit(src, s, "this", 4u)
                || gp_eq_lit(src, s, "goto", 4u)) kind = CT_UNKNOWN;
        } else if (len == 5u) {
            if (gp_eq_lit(src, s, "while", 5u)) kind = CT_KW_WHILE;
            else if (gp_eq_lit(src, s, "false", 5u)) kind = CT_KW_FALSE;
            else if (gp_eq_lit(src, s, "const", 5u)) kind = CT_KW_QUAL;
            else if (gp_eq_lit(src, s, "short", 5u)) kind = CT_KW_TYPE;
            else if (gp_eq_lit(src, s, "break", 5u) || gp_eq_lit(src, s, "float", 5u)
                || gp_eq_lit(src, s, "class", 5u) || gp_eq_lit(src, s, "using", 5u)) kind = CT_UNKNOWN;
        } else if (len == 6u) {
            if (gp_eq_lit(src, s, "return", 6u)) kind = CT_KW_RETURN;
            else if (gp_eq_lit(src, s, "extern", 6u)) kind = CT_KW_EXTERN;
            else if (gp_eq_lit(src, s, "static", 6u) || gp_eq_lit(src, s, "inline", 6u)) kind = CT_KW_QUAL;
            else if (gp_eq_lit(src, s, "signed", 6u) || gp_eq_lit(src, s, "size_t", 6u)
                || gp_eq_lit(src, s, "int8_t", 6u)) kind = CT_KW_TYPE;
            else if (gp_eq_lit(src, s, "double", 6u) || gp_eq_lit(src, s, "switch", 6u)
                || gp_eq_lit(src, s, "struct", 6u) || gp_eq_lit(src, s, "sizeof", 6u)) kind = CT_UNKNOWN;
        } else if (len == 7u) {
            if (gp_eq_lit(src, s, "int64_t", 7u) || gp_eq_lit(src, s, "int32_t", 7u)
                || gp_eq_lit(src, s, "int16_t", 7u) || gp_eq_lit(src, s, "uint8_t", 7u)
                || gp_eq_lit(src, s, "ssize_t", 7u)) kind = CT_KW_TYPE;
            else if (gp_eq_lit(src, s, "default", 7u) || gp_eq_lit(src, s, "typedef", 7u)
                || gp_eq_lit(src, s, "nullptr", 7u)) kind = CT_UNKNOWN;
        } else if (len == 8u) {
            if (gp_eq_lit(src, s, "uint64_t", 8u) || gp_eq_lit(src, s, "uint32_t", 8u)
                || gp_eq_lit(src, s, "uint16_t", 8u) || gp_eq_lit(src, s, "unsigned", 8u)
                || gp_eq_lit(src, s, "intptr_t", 8u)) kind = CT_KW_TYPE;
            else if (gp_eq_lit(src, s, "continue", 8u) || gp_eq_lit(src, s, "template", 8u)
                || gp_eq_lit(src, s, "typename", 8u)) kind = CT_UNKNOWN;
        } else if (len == 9u) {
            if (gp_eq_lit(src, s, "constexpr", 9u)) kind = CT_KW_QUAL;
            else if (gp_eq_lit(src, s, "ptrdiff_t", 9u) || gp_eq_lit(src, s, "uintptr_t", 9u)) kind = CT_KW_TYPE;
            else if (gp_eq_lit(src, s, "namespace", 9u)) kind = CT_UNKNOWN;
        }
        t.kind = kind;
        return t;
    }

    if (gp_is_digit(b)) {
        uint32_t s = pos;
        pos++;
        while (pos < end && (gp_is_digit(src[pos]) || gp_is_alpha(src[pos]))) pos++;
        uint32_t len = pos - s;
        if (len > 255u) {
            t.kind = CT_UNKNOWN;
            return t;
        }
        t.len = (uint16_t)len;
        t.kind = CT_INT;
        return t;
    }

    if (b == '"') {
        if (pos + 2u < end && src[pos + 1u] == 'C' && src[pos + 2u] == '"') {
            pos += 3u;
            t.len = 3u;
            t.kind = CT_STR_C;
            return t;
        }
        pos++;
        t.len = 1u;
        t.kind = CT_UNKNOWN;
        return t;
    }

    uint8_t b1 = (pos + 1u < end) ? src[pos + 1u] : 0u;
    uint8_t b2 = (pos + 2u < end) ? src[pos + 2u] : 0u;
    pos++;
    t.len = 1u;
    switch (b) {
    case '(': t.kind = CT_LPAREN; break;
    case ')': t.kind = CT_RPAREN; break;
    case '{': t.kind = CT_LBRACE; break;
    case '}': t.kind = CT_RBRACE; break;
    case ',': t.kind = CT_COMMA; break;
    case ';': t.kind = CT_SEMI; break;
    case '~': t.kind = CT_TILDE; break;
    case '+':
        if (b1 == '+') { pos++; t.len = 2u; t.kind = CT_PLUSPLUS; }
        else if (b1 == '=') { pos++; t.len = 2u; t.kind = CT_PLUSEQ; }
        else t.kind = CT_PLUS;
        break;
    case '-':
        if (b1 == '-') { pos++; t.len = 2u; t.kind = CT_MINUSMINUS; }
        else if (b1 == '=') { pos++; t.len = 2u; t.kind = CT_MINUSEQ; }
        else if (b1 == '>') { pos++; t.len = 2u; t.kind = CT_UNKNOWN; }
        else t.kind = CT_MINUS;
        break;
    case '*':
        if (b1 == '=') { pos++; t.len = 2u; t.kind = CT_STAREQ; }
        else t.kind = CT_STAR;
        break;
    case '/':
        if (b1 == '=') { pos++; t.len = 2u; t.kind = CT_SLASHEQ; }
        else t.kind = CT_SLASH;
        break;
    case '%':
        if (b1 == '=') { pos++; t.len = 2u; t.kind = CT_PERCENTEQ; }
        else t.kind = CT_PERCENT;
        break;
    case '&':
        if (b1 == '&') { pos++; t.len = 2u; t.kind = CT_UNKNOWN; }
        else if (b1 == '=') { pos++; t.len = 2u; t.kind = CT_AMPEQ; }
        else t.kind = CT_AMP;
        break;
    case '|':
        if (b1 == '|') { pos++; t.len = 2u; t.kind = CT_UNKNOWN; }
        else if (b1 == '=') { pos++; t.len = 2u; t.kind = CT_PIPEEQ; }
        else t.kind = CT_PIPE;
        break;
    case '^':
        if (b1 == '=') { pos++; t.len = 2u; t.kind = CT_CARETEQ; }
        else t.kind = CT_CARET;
        break;
    case '=':
        if (b1 == '=') { pos++; t.len = 2u; t.kind = CT_EQEQ; }
        else t.kind = CT_EQ;
        break;
    case '!':
        if (b1 == '=') { pos++; t.len = 2u; t.kind = CT_NE; }
        else t.kind = CT_BANG;
        break;
    case '<':
        if (b1 == '<') {
            if (b2 == '=') { pos += 2u; t.len = 3u; t.kind = CT_SHLEQ; }
            else { pos++; t.len = 2u; t.kind = CT_SHL; }
        } else if (b1 == '=') { pos++; t.len = 2u; t.kind = CT_LE; }
        else t.kind = CT_LT;
        break;
    case '>':
        if (b1 == '>') {
            if (b2 == '=') { pos += 2u; t.len = 3u; t.kind = CT_SHREQ; }
            else { pos++; t.len = 2u; t.kind = CT_SHR; }
        } else if (b1 == '=') { pos++; t.len = 2u; t.kind = CT_GE; }
        else t.kind = CT_GT;
        break;
    default:
        t.kind = CT_UNKNOWN;
        break;
    }
    return t;
}

static __device__ __noinline__ bool gp_parse_int(const uint8_t *src, uint32_t start, uint16_t len, int64_t &out) {
    uint32_t end = start + (uint32_t)len;
    // Strip optional C++ integer suffixes (u, U, l, L, up to 3 chars: ULL/LLU/etc.)
    for (int s = 0; s < 3 && end > start; ++s) {
        uint8_t c = src[end - 1u];
        if (c == 'u' || c == 'U' || c == 'l' || c == 'L') {
            end--;
        } else {
            break;
        }
    }
    uint32_t p = start;
    if (p >= end) return false;

    uint64_t acc = 0ull;
    bool any_digit = false;
    if (p + 2u <= end && src[p] == '0' && (src[p + 1u] == 'x' || src[p + 1u] == 'X')) {
        p += 2u;
        while (p < end) {
            uint8_t c = src[p++];
            uint64_t d;
            if (c >= '0' && c <= '9') d = (uint64_t)(c - '0');
            else if (c >= 'a' && c <= 'f') d = (uint64_t)(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') d = (uint64_t)(c - 'A' + 10);
            else return false;
            acc = (acc << 4) | d;
            any_digit = true;
        }
    } else if (p + 2u <= end && src[p] == '0' && (src[p + 1u] == 'b' || src[p + 1u] == 'B')) {
        p += 2u;
        while (p < end) {
            uint8_t c = src[p++];
            if (c != '0' && c != '1') return false;
            acc = (acc << 1) | (uint64_t)(c - '0');
            any_digit = true;
        }
    } else {
        while (p < end) {
            uint8_t c = src[p++];
            if (c < '0' || c > '9') return false;
            acc = acc * 10ull + (uint64_t)(c - '0');
            any_digit = true;
        }
    }
    if (!any_digit) return false;
    out = (int64_t)acc;
    return true;
}

struct GpuCxxParseState {
    const uint8_t *src;
    uint32_t fn_start;
    uint32_t pos;
    uint32_t end;
    GpuCxxTok cur;
    GpuIrInst *insts;
    uint32_t inst_stride;
    uint32_t n_insts;
    uint16_t next_reg;
    uint8_t  next_label;
    uint8_t  n_vars;
    uint16_t var_off[16];
    uint8_t  var_len[16];
    uint8_t  var_reg[16];

    __device__ __forceinline__ void advance() {
        cur = gp_next_tok(src, pos, end);
    }

    __device__ __forceinline__ int alloc_reg() {
        if (next_reg >= 64u) return -1;
        return (int)(next_reg++);
    }

    __device__ __forceinline__ int alloc_label() {
        if (next_label >= 64u) return -1;
        return (int)(next_label++);
    }

    __device__ __forceinline__ bool emit(uint16_t op, uint16_t dst, uint16_t lhs, uint16_t rhs, int64_t imm) {
        if (n_insts >= inst_stride) return false;
        GpuIrInst in;
        in.op = op;
        in.dst = dst;
        in.lhs = lhs;
        in.rhs = rhs;
        in.imm = imm;
        insts[n_insts++] = in;
        return true;
    }

    __device__ __forceinline__ int get_var(uint32_t start, uint16_t len) const {
        for (int i = (int)n_vars - 1; i >= 0; --i) {
            if ((uint16_t)var_len[i] == len) {
                uint32_t vstart = fn_start + (uint32_t)var_off[i];
                bool eq = true;
                for (uint16_t j = 0u; j < len; ++j) {
                    if (src[vstart + j] != src[start + j]) { eq = false; break; }
                }
                if (eq) return (int)var_reg[i];
            }
        }
        return -1;
    }

    __device__ __forceinline__ bool decl_var(uint32_t start, uint16_t len, uint8_t reg) {
        if (len > 255u || n_vars >= 16u) return false;
        uint32_t rel = start - fn_start;
        if (rel > 65535u) return false;
        var_off[n_vars] = (uint16_t)rel;
        var_len[n_vars] = (uint8_t)len;
        var_reg[n_vars] = reg;
        n_vars++;
        return true;
    }
};

static __device__ __noinline__ bool gp_consume_type(GpuCxxParseState &st, bool allow_void) {
    while (st.cur.kind == CT_KW_QUAL) {
        st.advance();
    }
    if (allow_void && st.cur.kind == CT_KW_VOID) {
        st.advance();
        while (st.cur.kind == CT_KW_QUAL) st.advance();
        if (st.cur.kind == CT_STAR || st.cur.kind == CT_AMP) return false;
        return true;
    }
    if (st.cur.kind != CT_KW_TYPE) {
        return false;
    }
    st.advance();
    while (st.cur.kind == CT_KW_TYPE || st.cur.kind == CT_KW_QUAL) {
        st.advance();
    }
    if (st.cur.kind == CT_STAR || st.cur.kind == CT_AMP) {
        return false;
    }
    return true;
}

static __device__ __forceinline__ uint8_t gp_tok_to_binop(uint8_t k) {
    switch (k) {
    case CT_PIPE:    return 9u;  // BitOr
    case CT_CARET:   return 10u; // BitXor
    case CT_AMP:     return 8u;  // BitAnd
    case CT_EQEQ:    return 14u; // CmpEq
    case CT_NE:      return 15u; // CmpNe
    case CT_LT:      return 16u; // CmpLt
    case CT_LE:      return 17u; // CmpLe
    case CT_GT:      return 18u; // CmpGt
    case CT_GE:      return 19u; // CmpGe
    case CT_SHL:     return 11u; // Shl
    case CT_SHR:     return 12u; // Shr
    case CT_PLUS:    return 3u;  // Add
    case CT_MINUS:   return 4u;  // Sub
    case CT_STAR:    return 5u;  // Mul
    case CT_SLASH:   return 6u;  // Div
    case CT_PERCENT: return 7u;  // Rem
    default:         return 0u;
    }
}

static __device__ __forceinline__ uint8_t gp_binop_prec(uint8_t op) {
    if (op == 9u) return 1u;
    if (op == 10u) return 2u;
    if (op == 8u) return 3u;
    if (op == 14u || op == 15u) return 4u;
    if (op >= 16u && op <= 19u) return 5u;
    if (op == 11u || op == 12u) return 6u;
    if (op == 3u || op == 4u) return 7u;
    if (op >= 5u && op <= 7u) return 8u;
    return 0u;
}

static __device__ __forceinline__ uint16_t gp_tok_to_assign_op(uint8_t k) {
    switch (k) {
    case CT_EQ:        return 2u;  // Copy
    case CT_PLUSEQ:    return 3u;  // Add
    case CT_MINUSEQ:   return 4u;  // Sub
    case CT_STAREQ:    return 5u;  // Mul
    case CT_SLASHEQ:   return 6u;  // Div
    case CT_PERCENTEQ: return 7u;  // Rem
    case CT_AMPEQ:     return 8u;  // BitAnd
    case CT_PIPEEQ:    return 9u;  // BitOr
    case CT_CARETEQ:   return 10u; // BitXor
    case CT_SHLEQ:     return 11u; // Shl
    case CT_SHREQ:     return 12u; // Shr
    default:           return 0u;
    }
}

static __device__ int gp_apply_unary(GpuCxxParseState &st, uint8_t uop, uint8_t reg) {
    if (uop == 0xFFu) { // -x
        int dst = st.alloc_reg();
        if (dst < 0 || !st.emit(13u /*Neg*/, (uint16_t)dst, reg, 0u, 0LL)) return -1;
        return dst;
    } else if (uop == 0xFDu) { // ~x -> x ^ -1
        int c = st.alloc_reg();
        int dst = st.alloc_reg();
        if (c < 0 || dst < 0
            || !st.emit(1u /*ConstI64*/, (uint16_t)c, 0u, 0u, -1LL)
            || !st.emit(10u /*BitXor*/, (uint16_t)dst, reg, (uint16_t)c, 0LL)) return -1;
        return dst;
    } else if (uop == 0xFCu) { // !x -> x == 0
        int c = st.alloc_reg();
        int dst = st.alloc_reg();
        if (c < 0 || dst < 0
            || !st.emit(1u /*ConstI64*/, (uint16_t)c, 0u, 0u, 0LL)
            || !st.emit(14u /*CmpEq*/, (uint16_t)dst, reg, (uint16_t)c, 0LL)) return -1;
        return dst;
    }
    return -1;
}

static __device__ __noinline__ int gp_parse_expr(GpuCxxParseState &st) {
    uint8_t val_stk[16];
    uint8_t op_stk[16];
    uint8_t vtop = 0u;
    uint8_t otop = 0u;
    uint8_t paren_depth = 0u;
    bool want_operand = true;

    for (;;) {
        if (want_operand) {
            uint8_t k = st.cur.kind;
            if (k == CT_PLUS) {
                st.advance();
                continue;
            }
            if (k == CT_MINUS || k == CT_TILDE || k == CT_BANG) {
                if (otop >= 16u) return -1;
                op_stk[otop++] = (k == CT_MINUS) ? 0xFFu : ((k == CT_TILDE) ? 0xFDu : 0xFCu);
                st.advance();
                continue;
            }
            if (k == CT_LPAREN) {
                if (otop >= 16u) return -1;
                op_stk[otop++] = 0xFEu;
                paren_depth++;
                st.advance();
                continue;
            }
            int reg = -1;
            if (k == CT_INT) {
                int64_t val = 0LL;
                if (!gp_parse_int(st.src, st.cur.start, st.cur.len, val)) return -1;
                reg = st.alloc_reg();
                if (reg < 0 || !st.emit(1u /*ConstI64*/, (uint16_t)reg, 0u, 0u, val)) return -1;
                st.advance();
            } else if (k == CT_KW_TRUE || k == CT_KW_FALSE) {
                int64_t val = (k == CT_KW_TRUE) ? 1LL : 0LL;
                reg = st.alloc_reg();
                if (reg < 0 || !st.emit(1u /*ConstI64*/, (uint16_t)reg, 0u, 0u, val)) return -1;
                st.advance();
            } else if (k == CT_PLUSPLUS || k == CT_MINUSMINUS) {
                bool is_inc = (k == CT_PLUSPLUS);
                st.advance();
                if (st.cur.kind != CT_IDENT) return -1;
                int vreg = st.get_var(st.cur.start, st.cur.len);
                if (vreg < 0) return -1;
                st.advance();
                int one = st.alloc_reg();
                if (one < 0
                    || !st.emit(1u /*ConstI64*/, (uint16_t)one, 0u, 0u, 1LL)
                    || !st.emit(is_inc ? 3u : 4u, (uint16_t)vreg, (uint16_t)vreg, (uint16_t)one, 0LL)) {
                    return -1;
                }
                reg = vreg;
            } else if (k == CT_IDENT) {
                uint32_t s = st.cur.start;
                uint16_t l = st.cur.len;
                st.advance();
                if (st.cur.kind == CT_LPAREN) return -1; // function call -> CPU fallback
                int vreg = st.get_var(s, l);
                if (vreg < 0) return -1;
                if (st.cur.kind == CT_PLUSPLUS || st.cur.kind == CT_MINUSMINUS) {
                    bool is_inc = (st.cur.kind == CT_PLUSPLUS);
                    st.advance();
                    int old = st.alloc_reg();
                    int one = st.alloc_reg();
                    if (old < 0 || one < 0
                        || !st.emit(2u /*Copy*/, (uint16_t)old, (uint16_t)vreg, 0u, 0LL)
                        || !st.emit(1u /*ConstI64*/, (uint16_t)one, 0u, 0u, 1LL)
                        || !st.emit(is_inc ? 3u : 4u, (uint16_t)vreg, (uint16_t)vreg, (uint16_t)one, 0LL)) {
                        return -1;
                    }
                    reg = old;
                } else {
                    reg = vreg;
                }
            } else {
                return -1;
            }
            if (vtop >= 16u) return -1;
            val_stk[vtop++] = (uint8_t)reg;
            while (otop > 0u && op_stk[otop - 1u] >= 0xFCu && op_stk[otop - 1u] != 0xFEu) {
                uint8_t uop = op_stk[--otop];
                int dst = gp_apply_unary(st, uop, val_stk[vtop - 1u]);
                if (dst < 0) return -1;
                val_stk[vtop - 1u] = (uint8_t)dst;
            }
            want_operand = false;
        } else {
            if (st.cur.kind == CT_RPAREN && paren_depth > 0u) {
                st.advance();
                paren_depth--;
                while (otop > 0u && op_stk[otop - 1u] != 0xFEu) {
                    uint8_t op = op_stk[--otop];
                    if (vtop < 2u) return -1;
                    uint8_t rhs = val_stk[--vtop];
                    uint8_t lhs = val_stk[--vtop];
                    int dst = st.alloc_reg();
                    if (dst < 0 || !st.emit(op, (uint16_t)dst, lhs, rhs, 0LL)) return -1;
                    val_stk[vtop++] = (uint8_t)dst;
                }
                if (otop == 0u || op_stk[otop - 1u] != 0xFEu) return -1;
                otop--;
                while (otop > 0u && op_stk[otop - 1u] >= 0xFCu && op_stk[otop - 1u] != 0xFEu) {
                    uint8_t uop = op_stk[--otop];
                    int dst = gp_apply_unary(st, uop, val_stk[vtop - 1u]);
                    if (dst < 0) return -1;
                    val_stk[vtop - 1u] = (uint8_t)dst;
                }
                continue;
            }
            uint8_t bop = gp_tok_to_binop(st.cur.kind);
            if (bop != 0u) {
                uint8_t prec = gp_binop_prec(bop);
                while (otop > 0u && op_stk[otop - 1u] != 0xFEu && gp_binop_prec(op_stk[otop - 1u]) >= prec) {
                    uint8_t op = op_stk[--otop];
                    if (vtop < 2u) return -1;
                    uint8_t rhs = val_stk[--vtop];
                    uint8_t lhs = val_stk[--vtop];
                    int dst = st.alloc_reg();
                    if (dst < 0 || !st.emit(op, (uint16_t)dst, lhs, rhs, 0LL)) return -1;
                    val_stk[vtop++] = (uint8_t)dst;
                }
                if (otop >= 16u) return -1;
                op_stk[otop++] = bop;
                st.advance();
                want_operand = true;
            } else {
                break;
            }
        }
    }

    if (paren_depth != 0u) return -1;
    while (otop > 0u) {
        uint8_t op = op_stk[--otop];
        if (op >= 0xFCu || vtop < 2u) return -1;
        uint8_t rhs = val_stk[--vtop];
        uint8_t lhs = val_stk[--vtop];
        int dst = st.alloc_reg();
        if (dst < 0 || !st.emit(op, (uint16_t)dst, lhs, rhs, 0LL)) return -1;
        val_stk[vtop++] = (uint8_t)dst;
    }
    if (vtop != 1u) return -1;
    return (int)val_stk[0];
}

// Parses a local variable declaration (`[const] <type> x [= expr] [, y [= expr]];`).
static __device__ __noinline__ bool gp_parse_var_decl(GpuCxxParseState &st) {
    if (!gp_consume_type(st, false)) return false;
    for (;;) {
        if (st.cur.kind != CT_IDENT) return false;
        uint32_t vstart = st.cur.start;
        uint16_t vlen = st.cur.len;
        st.advance();
        int dst = st.alloc_reg();
        if (dst < 0) return false;
        if (st.cur.kind == CT_EQ) {
            st.advance();
            int val = gp_parse_expr(st);
            if (val < 0 || !st.emit(2u /*Copy*/, (uint16_t)dst, (uint16_t)val, 0u, 0LL)) return false;
        } else {
            if (!st.emit(1u /*ConstI64*/, (uint16_t)dst, 0u, 0u, 0LL)) return false;
        }
        if (!st.decl_var(vstart, vlen, (uint8_t)dst)) return false;
        if (st.cur.kind == CT_COMMA) {
            st.advance();
            continue;
        }
        break;
    }
    if (st.cur.kind != CT_SEMI) return false;
    st.advance();
    return true;
}

// Parses a single non-decl statement expression: assignment, compound assignment,
// standalone prefix/postfix ++/--, or general expression (does not consume `;`).
static __device__ __noinline__ bool gp_parse_simple_stmt(GpuCxxParseState &st) {
    uint8_t k = st.cur.kind;
    if (k == CT_PLUSPLUS || k == CT_MINUSMINUS) {
        uint32_t saved_pos = st.pos;
        GpuCxxTok saved_cur = st.cur;
        bool is_inc = (k == CT_PLUSPLUS);
        st.advance();
        if (st.cur.kind == CT_IDENT) {
            uint32_t vs = st.cur.start;
            uint16_t vl = st.cur.len;
            st.advance();
            if (st.cur.kind == CT_SEMI || st.cur.kind == CT_COMMA || st.cur.kind == CT_EOF) {
                int vreg = st.get_var(vs, vl);
                int one = st.alloc_reg();
                if (vreg < 0 || one < 0
                    || !st.emit(1u /*ConstI64*/, (uint16_t)one, 0u, 0u, 1LL)
                    || !st.emit(is_inc ? 3u : 4u, (uint16_t)vreg, (uint16_t)vreg, (uint16_t)one, 0LL)) {
                    return false;
                }
                return true;
            }
        }
        st.pos = saved_pos;
        st.cur = saved_cur;
    } else if (k == CT_IDENT) {
        uint32_t saved_pos = st.pos;
        GpuCxxTok saved_cur = st.cur;
        st.advance();
        uint8_t nk = st.cur.kind;
        if (nk == CT_PLUSPLUS || nk == CT_MINUSMINUS) {
            bool is_inc = (nk == CT_PLUSPLUS);
            st.advance();
            if (st.cur.kind == CT_SEMI || st.cur.kind == CT_COMMA || st.cur.kind == CT_EOF) {
                int vreg = st.get_var(saved_cur.start, saved_cur.len);
                int one = st.alloc_reg();
                if (vreg < 0 || one < 0
                    || !st.emit(1u /*ConstI64*/, (uint16_t)one, 0u, 0u, 1LL)
                    || !st.emit(is_inc ? 3u : 4u, (uint16_t)vreg, (uint16_t)vreg, (uint16_t)one, 0LL)) {
                    return false;
                }
                return true;
            }
        } else {
            uint16_t assign_op = gp_tok_to_assign_op(nk);
            if (assign_op != 0u) {
                st.advance();
                int dst = st.get_var(saved_cur.start, saved_cur.len);
                int rhs = gp_parse_expr(st);
                if (dst < 0 || rhs < 0) return false;
                return (assign_op == 2u)
                    ? st.emit(2u /*Copy*/, (uint16_t)dst, (uint16_t)rhs, 0u, 0LL)
                    : st.emit(assign_op, (uint16_t)dst, (uint16_t)dst, (uint16_t)rhs, 0LL);
            }
        }
        st.pos = saved_pos;
        st.cur = saved_cur;
    }
    return gp_parse_expr(st) >= 0;
}

// Compact 8-byte control-flow frame (zero recursion, supports nested if/else/while/for/{}).
// kind bits [3:0]: 0=fn body, 1=if-then, 2=if-else, 3=while, 4=for, 5=block
// kind bit  7    : has_outer_end (from else-if chain)
struct GpuCxxCfFrame {
    uint8_t  kind;
    uint8_t  lbl_a;
    uint8_t  lbl_b;
    uint8_t  saved_n_vars;
    uint16_t step_start;
    uint16_t step_end;
};

extern "C" {

__global__ __launch_bounds__(64, 8) void k_parse_cxx_gpu(
    const uint8_t *src,
    const uint32_t *fn_starts,
    const uint32_t *fn_ends,
    uint32_t num_funcs,
    uint32_t inst_stride,
    GpuIrFunc *funcs_out,
    GpuIrInst *insts_out,
    uint32_t *fail_flag
) {
    uint32_t fid = blockIdx.x * blockDim.x + threadIdx.x;
    if (fid >= num_funcs) return;

    GpuIrFunc zero_hdr = { 0u, 0u, 0u, 0u };
    funcs_out[fid] = zero_hdr;

    uint32_t fn_start = fn_starts[fid];
    uint32_t fn_end = fn_ends[fid];
    if (fn_end <= fn_start || (fn_end - fn_start) >= 65535u
        || (fid + 1u < num_funcs && fn_starts[fid + 1u] <= fn_end)) {
        atomicOr(fail_flag, 1u);
        return;
    }

    GpuCxxParseState st;
    st.src = src;
    st.fn_start = fn_start;
    st.pos = fn_start;
    st.end = fn_end + 1u;
    st.insts = insts_out + (uint64_t)fid * (uint64_t)inst_stride;
    st.inst_stride = inst_stride;
    st.n_insts = 0u;
    st.next_reg = 0u;
    st.next_label = 0u;
    st.n_vars = 0u;
    st.advance();

    // Optional leading `[extern "C"] [static|inline|constexpr|const]`
    while (st.cur.kind == CT_KW_EXTERN || st.cur.kind == CT_KW_QUAL) {
        if (st.cur.kind == CT_KW_EXTERN) {
            st.advance();
            if (st.cur.kind == CT_STR_C) st.advance();
        } else {
            st.advance();
        }
    }

    // Return type, function name, parameter list
    if (!gp_consume_type(st, true)) { atomicOr(fail_flag, 1u); return; }
    if (st.cur.kind != CT_IDENT) { atomicOr(fail_flag, 1u); return; }
    st.advance();
    if (st.cur.kind != CT_LPAREN) { atomicOr(fail_flag, 1u); return; }
    st.advance();

    uint32_t param_count = 0u;
    if (st.cur.kind == CT_KW_VOID) {
        st.advance();
        if (st.cur.kind != CT_RPAREN) { atomicOr(fail_flag, 1u); return; }
    } else {
        while (st.cur.kind != CT_RPAREN && st.cur.kind != CT_EOF) {
            if (param_count >= 4u) { atomicOr(fail_flag, 1u); return; }
            if (!gp_consume_type(st, false)) { atomicOr(fail_flag, 1u); return; }
            if (st.cur.kind != CT_IDENT) { atomicOr(fail_flag, 1u); return; }
            uint32_t pstart = st.cur.start;
            uint16_t plen = st.cur.len;
            st.advance();
            int reg = st.alloc_reg();
            if (reg < 0 || !st.decl_var(pstart, plen, (uint8_t)reg)
                || !st.emit(24u /*Param*/, (uint16_t)reg, 0u, 0u, (int64_t)param_count)) {
                atomicOr(fail_flag, 1u);
                return;
            }
            param_count++;
            if (st.cur.kind == CT_COMMA) st.advance();
            else break;
        }
    }
    if (st.cur.kind != CT_RPAREN) { atomicOr(fail_flag, 1u); return; }
    st.advance();
    if (st.cur.kind != CT_LBRACE) { atomicOr(fail_flag, 1u); return; }
    st.advance();

    GpuCxxCfFrame cf_stk[8];
    uint8_t cf_top = 0u;
    cf_stk[cf_top++] = { 0u, 0u, 0u, st.n_vars, 0u, 0u };

    while (cf_top > 0u) {
        uint8_t k = st.cur.kind;
        if (k == CT_SEMI) {
            st.advance();
            continue;
        }
        if (k == CT_LBRACE) {
            if (cf_top >= 8u) { atomicOr(fail_flag, 1u); return; }
            st.advance();
            cf_stk[cf_top++] = { 5u, 0u, 0u, st.n_vars, 0u, 0u };
            continue;
        }
        if (k == CT_RBRACE) {
            st.advance();
            GpuCxxCfFrame f = cf_stk[--cf_top];
            uint8_t fkind = f.kind & 0x0Fu;
            if (fkind == 0u) {
                break;
            } else if (fkind == 5u) { // plain block
                st.n_vars = f.saved_n_vars;
            } else if (fkind == 3u) { // while
                st.n_vars = f.saved_n_vars;
                if (!st.emit(21u /*Jmp*/, 0u, 0u, 0u, (int64_t)f.lbl_a)
                    || !st.emit(20u /*Label*/, 0u, 0u, 0u, (int64_t)f.lbl_b)) {
                    atomicOr(fail_flag, 1u);
                    return;
                }
            } else if (fkind == 4u) { // for: emit deferred step, then Jmp(head) + Label(exit)
                if (f.step_end > f.step_start) {
                    uint32_t saved_pos = st.pos;
                    uint32_t saved_end = st.end;
                    GpuCxxTok saved_cur = st.cur;
                    st.pos = fn_start + (uint32_t)f.step_start;
                    st.end = fn_start + (uint32_t)f.step_end;
                    st.advance();
                    while (st.cur.kind != CT_EOF) {
                        if (!gp_parse_simple_stmt(st)) { atomicOr(fail_flag, 1u); return; }
                        if (st.cur.kind == CT_COMMA) st.advance();
                        else break;
                    }
                    if (st.cur.kind != CT_EOF) { atomicOr(fail_flag, 1u); return; }
                    st.pos = saved_pos;
                    st.end = saved_end;
                    st.cur = saved_cur;
                }
                st.n_vars = f.saved_n_vars;
                if (!st.emit(21u /*Jmp*/, 0u, 0u, 0u, (int64_t)f.lbl_a)
                    || !st.emit(20u /*Label*/, 0u, 0u, 0u, (int64_t)f.lbl_b)) {
                    atomicOr(fail_flag, 1u);
                    return;
                }
            } else if (fkind == 2u) { // if-else
                st.n_vars = f.saved_n_vars;
                if (!st.emit(20u /*Label*/, 0u, 0u, 0u, (int64_t)f.lbl_b)) {
                    atomicOr(fail_flag, 1u);
                    return;
                }
            } else if (fkind == 1u) { // if-then
                st.n_vars = f.saved_n_vars;
                if (st.cur.kind == CT_KW_ELSE) {
                    st.advance();
                    if (!st.emit(21u /*Jmp*/, 0u, 0u, 0u, (int64_t)f.lbl_b)
                        || !st.emit(20u /*Label*/, 0u, 0u, 0u, (int64_t)f.lbl_a)) {
                        atomicOr(fail_flag, 1u);
                        return;
                    }
                    if (st.cur.kind == CT_KW_IF) {
                        st.advance();
                        if (st.cur.kind != CT_LPAREN) { atomicOr(fail_flag, 1u); return; }
                        st.advance();
                        int cond = gp_parse_expr(st);
                        int lbl_else2 = st.alloc_label();
                        if (cond < 0 || lbl_else2 < 0 || st.cur.kind != CT_RPAREN) {
                            atomicOr(fail_flag, 1u);
                            return;
                        }
                        st.advance();
                        if (!st.emit(22u /*BrIfZero*/, 0u, (uint16_t)cond, 0u, (int64_t)lbl_else2)
                            || st.cur.kind != CT_LBRACE || cf_top >= 8u) {
                            atomicOr(fail_flag, 1u);
                            return;
                        }
                        st.advance();
                        cf_stk[cf_top++] = { (uint8_t)(1u | 0x80u), (uint8_t)lbl_else2, f.lbl_b, st.n_vars, 0u, 0u };
                    } else if (st.cur.kind == CT_LBRACE && cf_top < 8u) {
                        st.advance();
                        cf_stk[cf_top++] = { 2u, 0u, f.lbl_b, st.n_vars, 0u, 0u };
                    } else {
                        atomicOr(fail_flag, 1u);
                        return;
                    }
                } else {
                    if (!st.emit(20u /*Label*/, 0u, 0u, 0u, (int64_t)f.lbl_a)) {
                        atomicOr(fail_flag, 1u);
                        return;
                    }
                    if ((f.kind & 0x80u) && !st.emit(20u /*Label*/, 0u, 0u, 0u, (int64_t)f.lbl_b)) {
                        atomicOr(fail_flag, 1u);
                        return;
                    }
                }
            }
            continue;
        }

        if (k == CT_KW_RETURN) {
            st.advance();
            if (st.cur.kind == CT_SEMI) {
                st.advance();
                int z = st.alloc_reg();
                if (z < 0 || !st.emit(1u /*ConstI64*/, (uint16_t)z, 0u, 0u, 0LL)
                    || !st.emit(23u /*Ret*/, 0u, (uint16_t)z, 0u, 0LL)) {
                    atomicOr(fail_flag, 1u);
                    return;
                }
            } else {
                int val = gp_parse_expr(st);
                if (val < 0 || st.cur.kind != CT_SEMI) { atomicOr(fail_flag, 1u); return; }
                st.advance();
                if (!st.emit(23u /*Ret*/, 0u, (uint16_t)val, 0u, 0LL)) {
                    atomicOr(fail_flag, 1u);
                    return;
                }
            }
            continue;
        }

        if (k == CT_KW_IF) {
            st.advance();
            if (st.cur.kind != CT_LPAREN) { atomicOr(fail_flag, 1u); return; }
            st.advance();
            int cond = gp_parse_expr(st);
            int lbl_else = st.alloc_label();
            int lbl_end = st.alloc_label();
            if (cond < 0 || lbl_else < 0 || lbl_end < 0 || st.cur.kind != CT_RPAREN) {
                atomicOr(fail_flag, 1u);
                return;
            }
            st.advance();
            if (!st.emit(22u /*BrIfZero*/, 0u, (uint16_t)cond, 0u, (int64_t)lbl_else)
                || st.cur.kind != CT_LBRACE || cf_top >= 8u) {
                atomicOr(fail_flag, 1u);
                return;
            }
            st.advance();
            cf_stk[cf_top++] = { 1u, (uint8_t)lbl_else, (uint8_t)lbl_end, st.n_vars, 0u, 0u };
            continue;
        }

        if (k == CT_KW_WHILE) {
            st.advance();
            int lbl_head = st.alloc_label();
            int lbl_exit = st.alloc_label();
            if (lbl_head < 0 || lbl_exit < 0
                || !st.emit(20u /*Label*/, 0u, 0u, 0u, (int64_t)lbl_head)
                || st.cur.kind != CT_LPAREN) {
                atomicOr(fail_flag, 1u);
                return;
            }
            st.advance();
            int cond = gp_parse_expr(st);
            if (cond < 0 || st.cur.kind != CT_RPAREN) { atomicOr(fail_flag, 1u); return; }
            st.advance();
            if (!st.emit(22u /*BrIfZero*/, 0u, (uint16_t)cond, 0u, (int64_t)lbl_exit)
                || st.cur.kind != CT_LBRACE || cf_top >= 8u) {
                atomicOr(fail_flag, 1u);
                return;
            }
            st.advance();
            cf_stk[cf_top++] = { 3u, (uint8_t)lbl_head, (uint8_t)lbl_exit, st.n_vars, 0u, 0u };
            continue;
        }

        if (k == CT_KW_FOR) {
            st.advance();
            if (st.cur.kind != CT_LPAREN || cf_top >= 8u) { atomicOr(fail_flag, 1u); return; }
            st.advance();
            uint8_t saved_n_vars = st.n_vars;

            // Init clause
            if (st.cur.kind == CT_SEMI) {
                st.advance();
            } else if (st.cur.kind == CT_KW_TYPE || st.cur.kind == CT_KW_QUAL) {
                if (!gp_parse_var_decl(st)) { atomicOr(fail_flag, 1u); return; }
            } else {
                if (!gp_parse_simple_stmt(st) || st.cur.kind != CT_SEMI) {
                    atomicOr(fail_flag, 1u);
                    return;
                }
                st.advance();
            }

            int lbl_head = st.alloc_label();
            int lbl_exit = st.alloc_label();
            if (lbl_head < 0 || lbl_exit < 0
                || !st.emit(20u /*Label*/, 0u, 0u, 0u, (int64_t)lbl_head)) {
                atomicOr(fail_flag, 1u);
                return;
            }

            // Cond clause
            if (st.cur.kind != CT_SEMI) {
                int cond = gp_parse_expr(st);
                if (cond < 0 || !st.emit(22u /*BrIfZero*/, 0u, (uint16_t)cond, 0u, (int64_t)lbl_exit)) {
                    atomicOr(fail_flag, 1u);
                    return;
                }
            }
            if (st.cur.kind != CT_SEMI) { atomicOr(fail_flag, 1u); return; }
            st.advance();

            // Record deferred step clause byte span [step_start, step_end) up to matching `)`
            uint16_t step_start_rel = 0u;
            uint16_t step_end_rel = 0u;
            if (st.cur.kind != CT_RPAREN) {
                uint32_t ss = st.cur.start;
                int pdepth = 0;
                while (st.cur.kind != CT_EOF) {
                    if (st.cur.kind == CT_LPAREN) {
                        pdepth++;
                    } else if (st.cur.kind == CT_RPAREN) {
                        if (pdepth == 0) break;
                        pdepth--;
                    }
                    st.advance();
                }
                if (st.cur.kind != CT_RPAREN) { atomicOr(fail_flag, 1u); return; }
                uint32_t se = st.cur.start;
                if (ss < fn_start || se < ss || (se - fn_start) > 65535u) {
                    atomicOr(fail_flag, 1u);
                    return;
                }
                step_start_rel = (uint16_t)(ss - fn_start);
                step_end_rel = (uint16_t)(se - fn_start);
            }
            st.advance(); // consume `)`
            if (st.cur.kind != CT_LBRACE) { atomicOr(fail_flag, 1u); return; }
            st.advance();
            cf_stk[cf_top++] = { 4u, (uint8_t)lbl_head, (uint8_t)lbl_exit, saved_n_vars, step_start_rel, step_end_rel };
            continue;
        }

        if (k == CT_KW_TYPE || k == CT_KW_QUAL) {
            if (!gp_parse_var_decl(st)) { atomicOr(fail_flag, 1u); return; }
            continue;
        }

        if (!gp_parse_simple_stmt(st) || st.cur.kind != CT_SEMI) {
            atomicOr(fail_flag, 1u);
            return;
        }
        st.advance();
    }

    if (st.cur.kind != CT_EOF) {
        atomicOr(fail_flag, 1u);
        return;
    }

    // Ensure function ends with a Ret (matches gpucxx-frontend)
    if (st.n_insts == 0u || st.insts[st.n_insts - 1u].op != 23u) {
        int z = st.alloc_reg();
        if (z < 0 || !st.emit(1u /*ConstI64*/, (uint16_t)z, 0u, 0u, 0LL)
            || !st.emit(23u /*Ret*/, 0u, (uint16_t)z, 0u, 0LL)) {
            atomicOr(fail_flag, 1u);
            return;
        }
    }

    GpuIrFunc hdr;
    hdr.inst_offset = fid * inst_stride;
    hdr.inst_count = st.n_insts;
    hdr.reg_count = (uint32_t)st.next_reg;
    hdr.param_count = param_count;
    funcs_out[fid] = hdr;
}

// ============================================================================
// Phase 2b: 0-Spill VRAM-Resident Per-Function IR Optimizer (1 thread / fn)
// Runs in-place on (funcs, insts) between k_parse_cxx_gpu and k_ir_to_x86_64_small.
// Intra-basic-block copy propagation, constant folding, algebraic identities,
// fixed-point DCE with 128-bit used_mask (up to 128 virtual regs), and in-place compaction.
// Resets state at Label/Jmp/BrIfZero/Ret/Call/Store barriers (loop-safe).
// ============================================================================
static __device__ __forceinline__ bool opt_bit_get(const uint64_t m[2], uint16_t r) {
    return (r < 128u) && (((m[r >> 6] >> (r & 63u)) & 1ull) != 0ull);
}

static __device__ __forceinline__ void opt_bit_set(uint64_t m[2], uint16_t r) {
    if (r < 128u) m[r >> 6] |= (1ull << (r & 63u));
}

static __device__ __forceinline__ void opt_bit_clear(uint64_t m[2], uint16_t r) {
    if (r < 128u) m[r >> 6] &= ~(1ull << (r & 63u));
}

static __device__ __forceinline__ void opt_invalidate_reg(
    uint16_t r,
    uint64_t has_const_mask[2],
    uint64_t has_copy_mask[2],
    uint8_t *copy_of
) {
    if (r < 128u) {
        opt_bit_clear(has_const_mask, r);
        opt_bit_clear(has_copy_mask, r);
    }
    for (uint32_t w = 0u; w < 2u; ++w) {
        uint64_t m = has_copy_mask[w];
        while (m != 0ull) {
            int bit = __ffsll((long long)m) - 1;
            m &= (m - 1ull);
            uint32_t j = (w << 6) | (uint32_t)bit;
            if ((uint16_t)copy_of[j] == r) {
                has_copy_mask[w] &= ~(1ull << bit);
            }
        }
    }
}

__global__ __launch_bounds__(64, 8) void k_optimize_ir_gpu(
    GpuIrFunc *funcs,
    GpuIrInst *insts,
    uint32_t num_funcs,
    uint32_t inst_stride
) {
    uint32_t fid = blockIdx.x * blockDim.x + threadIdx.x;
    if (fid >= num_funcs) return;

    GpuIrFunc fn = funcs[fid];
    uint32_t count = fn.inst_count;
    if (fn.reg_count > 128u || count == 0u || count > inst_stride) return;

    GpuIrInst *fi = insts + fn.inst_offset;

    uint64_t has_const_mask[2] = {0ull, 0ull};
    uint64_t has_copy_mask[2] = {0ull, 0ull};
    int32_t cval[128];
    uint8_t copy_of[128];

    // Pass 1: Intra-basic-block copy propagation, constant folding, algebraic identities
    for (uint32_t k = 0u; k < count; ++k) {
        GpuIrInst in = fi[k];
        uint16_t op = in.op;
        if (op == 0u) continue; // Nop

        if (op == 20u || op == 21u) { // Label, Jmp
            has_const_mask[0] = 0ull; has_const_mask[1] = 0ull;
            has_copy_mask[0] = 0ull;  has_copy_mask[1] = 0ull;
            continue;
        }

        // Copy-propagate read operands
        if (op == 2u || op == 13u || op == 22u || op == 23u || op == 25u
            || op == 29u || op == 31u || op == 37u || op == 38u || op == 43u || op == 47u) {
            if (opt_bit_get(has_copy_mask, in.lhs)) {
                in.lhs = (uint16_t)copy_of[in.lhs];
            }
        } else if ((op >= 3u && op <= 12u) || (op >= 14u && op <= 19u)
            || op == 27u || op == 30u || op == 32u
            || (op >= 33u && op <= 36u) || op == 39u || op == 44u) {
            if (opt_bit_get(has_copy_mask, in.lhs)) {
                in.lhs = (uint16_t)copy_of[in.lhs];
            }
            if (opt_bit_get(has_copy_mask, in.rhs)) {
                in.rhs = (uint16_t)copy_of[in.rhs];
            }
        } else if (op == 45u) { // AtomicCmpXchg
            if (opt_bit_get(has_copy_mask, in.lhs)) {
                in.lhs = (uint16_t)copy_of[in.lhs];
            }
            if (opt_bit_get(has_copy_mask, in.rhs)) {
                in.rhs = (uint16_t)copy_of[in.rhs];
            }
            uint16_t des = (uint16_t)(((uint64_t)in.imm >> 16) & 0xFFFFu);
            if (opt_bit_get(has_copy_mask, des)) {
                des = (uint16_t)copy_of[des];
                in.imm = (in.imm & ~(0xFFFFLL << 16)) | (((int64_t)des) << 16);
            }
        } else if (op == 28u) { // Store64
            if (opt_bit_get(has_copy_mask, in.lhs)) {
                in.lhs = (uint16_t)copy_of[in.lhs];
            }
            if (opt_bit_get(has_copy_mask, in.rhs)) {
                in.rhs = (uint16_t)copy_of[in.rhs];
            }
            if (opt_bit_get(has_copy_mask, in.dst)) {
                in.dst = (uint16_t)copy_of[in.dst];
            }
        }

        // Block barriers that read operands before resetting state
        if (op == 22u || op == 23u || op == 26u || op == 28u || op == 30u || op == 32u
            || op == 41u || op == 43u || op == 44u || op == 45u || op == 46u) {
            has_const_mask[0] = 0ull; has_const_mask[1] = 0ull;
            has_copy_mask[0] = 0ull;  has_copy_mask[1] = 0ull;
            fi[k] = in;
            continue;
        }
        if (op == 25u) { // Arg
            fi[k] = in;
            continue;
        }
        if (op == 24u || op == 27u || op == 29u || op == 31u || op == 40u || op == 42u) { // Param, Load*, StackAddr, GlobalAddr
            opt_invalidate_reg(in.dst, has_const_mask, has_copy_mask, copy_of);
            fi[k] = in;
            continue;
        }

        bool has_l = opt_bit_get(has_const_mask, in.lhs);
        bool has_r = opt_bit_get(has_const_mask, in.rhs);
        int64_t cl = has_l ? (int64_t)cval[in.lhs] : 0LL;
        int64_t cr = has_r ? (int64_t)cval[in.rhs] : 0LL;

        bool folded = false;
        int64_t fval = 0LL;
        bool simplified_copy = false;
        uint16_t copy_src = 0u;

        switch (op) {
        case 1u: // ConstI64
            folded = true;
            fval = in.imm;
            break;
        case 2u: // Copy
            if (in.dst == in.lhs) {
                in.op = 0u; in.dst = 0u; in.lhs = 0u; in.rhs = 0u; in.imm = 0LL;
                fi[k] = in;
                continue;
            }
            if (has_l) {
                folded = true;
                fval = cl;
            } else {
                simplified_copy = true;
                copy_src = in.lhs;
            }
            break;
        case 13u: // Neg
            if (has_l) {
                folded = true;
                fval = (int64_t)(0ull - (uint64_t)cl);
            }
            break;
        case 3u: // Add
            if (has_l && has_r) {
                folded = true;
                fval = (int64_t)((uint64_t)cl + (uint64_t)cr);
            } else if (has_r && cr == 0LL) {
                simplified_copy = true;
                copy_src = in.lhs;
            } else if (has_l && cl == 0LL) {
                simplified_copy = true;
                copy_src = in.rhs;
            }
            break;
        case 4u: // Sub
            if (has_l && has_r) {
                folded = true;
                fval = (int64_t)((uint64_t)cl - (uint64_t)cr);
            } else if (has_r && cr == 0LL) {
                simplified_copy = true;
                copy_src = in.lhs;
            } else if (in.lhs == in.rhs) {
                folded = true;
                fval = 0LL;
            }
            break;
        case 5u: // Mul
            if (has_l && has_r) {
                folded = true;
                fval = (int64_t)((uint64_t)cl * (uint64_t)cr);
            } else if ((has_r && cr == 0LL) || (has_l && cl == 0LL)) {
                folded = true;
                fval = 0LL;
            } else if (has_r && cr == 1LL) {
                simplified_copy = true;
                copy_src = in.lhs;
            } else if (has_l && cl == 1LL) {
                simplified_copy = true;
                copy_src = in.rhs;
            } else if (has_r && cr == -1LL) {
                in.op = 13u; in.rhs = 0u; in.imm = 0LL;
            } else if (has_l && cl == -1LL) {
                in.op = 13u; in.lhs = in.rhs; in.rhs = 0u; in.imm = 0LL;
            }
            break;
        case 6u: // Div
            if (has_l && has_r && cr != 0LL && !(cl == (-9223372036854775807LL - 1LL) && cr == -1LL)) {
                folded = true;
                fval = cl / cr;
            } else if (has_r && cr == 1LL) {
                simplified_copy = true;
                copy_src = in.lhs;
            }
            break;
        case 7u: // Rem
            if (has_l && has_r && cr != 0LL && !(cl == (-9223372036854775807LL - 1LL) && cr == -1LL)) {
                folded = true;
                fval = cl % cr;
            } else if (has_r && cr == 1LL) {
                folded = true;
                fval = 0LL;
            }
            break;
        case 8u: // BitAnd
            if (has_l && has_r) {
                folded = true;
                fval = cl & cr;
            } else if ((has_r && cr == 0LL) || (has_l && cl == 0LL)) {
                folded = true;
                fval = 0LL;
            } else if (has_r && cr == -1LL) {
                simplified_copy = true;
                copy_src = in.lhs;
            } else if (has_l && cl == -1LL) {
                simplified_copy = true;
                copy_src = in.rhs;
            } else if (in.lhs == in.rhs) {
                simplified_copy = true;
                copy_src = in.lhs;
            }
            break;
        case 9u: // BitOr
            if (has_l && has_r) {
                folded = true;
                fval = cl | cr;
            } else if (has_r && cr == 0LL) {
                simplified_copy = true;
                copy_src = in.lhs;
            } else if (has_l && cl == 0LL) {
                simplified_copy = true;
                copy_src = in.rhs;
            } else if ((has_r && cr == -1LL) || (has_l && cl == -1LL)) {
                folded = true;
                fval = -1LL;
            } else if (in.lhs == in.rhs) {
                simplified_copy = true;
                copy_src = in.lhs;
            }
            break;
        case 10u: // BitXor
            if (has_l && has_r) {
                folded = true;
                fval = cl ^ cr;
            } else if (has_r && cr == 0LL) {
                simplified_copy = true;
                copy_src = in.lhs;
            } else if (has_l && cl == 0LL) {
                simplified_copy = true;
                copy_src = in.rhs;
            } else if (in.lhs == in.rhs) {
                folded = true;
                fval = 0LL;
            }
            break;
        case 11u: // Shl
            if (has_l && has_r) {
                folded = true;
                fval = (int64_t)((uint64_t)cl << ((uint32_t)cr & 63u));
            } else if (has_r && (cr & 63LL) == 0LL) {
                simplified_copy = true;
                copy_src = in.lhs;
            } else if (has_l && cl == 0LL) {
                folded = true;
                fval = 0LL;
            }
            break;
        case 12u: // Shr (arithmetic)
            if (has_l && has_r) {
                uint32_t sh = (uint32_t)cr & 63u;
                folded = true;
                fval = (cl >= 0LL)
                    ? (int64_t)((uint64_t)cl >> sh)
                    : (int64_t)(~((~(uint64_t)cl) >> sh));
            } else if (has_r && (cr & 63LL) == 0LL) {
                simplified_copy = true;
                copy_src = in.lhs;
            } else if (has_l && cl == 0LL) {
                folded = true;
                fval = 0LL;
            }
            break;
        case 14u: case 15u: case 16u: case 17u: case 18u: case 19u: // CmpEq..CmpGe
            if (has_l && has_r) {
                bool cond = (op == 14u) ? (cl == cr)
                    : (op == 15u) ? (cl != cr)
                    : (op == 16u) ? (cl < cr)
                    : (op == 17u) ? (cl <= cr)
                    : (op == 18u) ? (cl > cr)
                    : (cl >= cr);
                folded = true;
                fval = cond ? 1LL : 0LL;
            }
            break;
        default:
            break;
        }

        if (folded) {
            opt_invalidate_reg(in.dst, has_const_mask, has_copy_mask, copy_of);
            if (in.dst < 128u && fval >= -2147483648LL && fval <= 2147483647LL) {
                opt_bit_set(has_const_mask, in.dst);
                cval[in.dst] = (int32_t)fval;
            }
            in.op = 1u; in.lhs = 0u; in.rhs = 0u; in.imm = fval;
            fi[k] = in;
        } else if (simplified_copy) {
            if (in.dst == copy_src) {
                in.op = 0u; in.dst = 0u; in.lhs = 0u; in.rhs = 0u; in.imm = 0LL;
                fi[k] = in;
            } else {
                opt_invalidate_reg(in.dst, has_const_mask, has_copy_mask, copy_of);
                if (in.dst < 128u && copy_src < 128u) {
                    opt_bit_set(has_copy_mask, in.dst);
                    copy_of[in.dst] = (uint8_t)copy_src;
                }
                in.op = 2u; in.lhs = copy_src; in.rhs = 0u; in.imm = 0LL;
                fi[k] = in;
            }
        } else {
            opt_invalidate_reg(in.dst, has_const_mask, has_copy_mask, copy_of);
            fi[k] = in;
        }
    }

    // Pass 2: fixed-point dead-instruction elimination with 128-bit used_mask
    // (bounded by `count` so arbitrarily deep dead def-use chains reach fixed point, matching CPU).
    for (uint32_t iter = 0u; iter < count; ++iter) {
        uint64_t used_mask[2] = {0ull, 0ull};
        for (uint32_t k = 0u; k < count; ++k) {
            GpuIrInst in = fi[k];
            uint16_t op = in.op;
            if (op == 0u || op == 1u || op == 20u || op == 21u || op == 24u || op == 26u
                || op == 40u || op == 41u || op == 42u || op == 46u) {
                continue;
            }
            if (op == 2u || op == 13u || op == 22u || op == 23u || op == 25u
                || op == 29u || op == 31u || op == 37u || op == 38u || op == 43u || op == 47u) {
                opt_bit_set(used_mask, in.lhs);
            } else if ((op >= 3u && op <= 12u) || (op >= 14u && op <= 19u)
                || op == 27u || op == 30u || op == 32u
                || (op >= 33u && op <= 36u) || op == 39u || op == 44u) {
                opt_bit_set(used_mask, in.lhs);
                opt_bit_set(used_mask, in.rhs);
            } else if (op == 45u) { // AtomicCmpXchg
                opt_bit_set(used_mask, in.lhs);
                opt_bit_set(used_mask, in.rhs);
                uint16_t des = (uint16_t)(((uint64_t)in.imm >> 16) & 0xFFFFu);
                opt_bit_set(used_mask, des);
            } else if (op == 28u) { // Store64
                opt_bit_set(used_mask, in.lhs);
                opt_bit_set(used_mask, in.rhs);
                opt_bit_set(used_mask, in.dst);
            }
        }

        bool changed = false;
        for (uint32_t k = 0u; k < count; ++k) {
            GpuIrInst in = fi[k];
            uint16_t op = in.op;
            bool is_pure = (op == 1u || op == 2u || op == 3u || op == 4u || op == 5u
                || (op >= 8u && op <= 19u)
                || (op >= 33u && op <= 39u)
                || op == 47u);
            if (is_pure && in.dst < 128u && !opt_bit_get(used_mask, in.dst)) {
                fi[k].op = 0u;
                changed = true;
            }
        }
        if (!changed) break;
    }

    // Pass 3: Compact non-Nop instructions in-place and update inst_count
    uint32_t write_idx = 0u;
    for (uint32_t k = 0u; k < count; ++k) {
        GpuIrInst in = fi[k];
        if (in.op != 0u) {
            if (write_idx != k) {
                fi[write_idx] = in;
            }
            write_idx++;
        }
    }
    funcs[fid].inst_count = write_idx;
}

// ============================================================================
// Phase 3b: 2-Pass GPU VRAM Code Compaction (0 spills)
// Packs fixed-stride machine code (d_code) into a tightly packed 16-byte-aligned
// destination buffer (dst_code, reusing dead d_insts VRAM) and updates
// metas[fid].code_offset in place, reducing PCIe D2H traffic by ~8x.
// ============================================================================
__global__ void k_compact_code_block_sums(
    const GpuCodegenMeta *metas,
    uint32_t num_funcs,
    uint32_t *block_sums
) {
    __shared__ uint32_t s_sum[256];

    uint32_t tid = threadIdx.x;
    uint32_t fid = blockIdx.x * 256u + tid;
    uint32_t aligned_len = (fid < num_funcs) ? ((metas[fid].code_len + 15u) & ~15u) : 0u;

    s_sum[tid] = aligned_len;
    __syncthreads();

    #pragma unroll
    for (uint32_t stride = 128u; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            s_sum[tid] += s_sum[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0u) {
        block_sums[blockIdx.x] = s_sum[0];
    }
}

__global__ void k_compact_code_scan_blocks(
    uint32_t *block_sums,
    uint32_t num_blocks,
    uint32_t *total_bytes_out
) {
    __shared__ uint32_t s_buf[2][256];

    uint32_t tid = threadIdx.x;
    uint32_t chunk = (num_blocks + 255u) / 256u;
    uint32_t start = tid * chunk;
    uint32_t end = start + chunk;
    if (end > num_blocks) end = num_blocks;

    uint32_t acc = 0u;
    for (uint32_t i = start; i < end; ++i) {
        acc += block_sums[i];
        block_sums[i] = acc;
    }
    block_inclusive_scan_u32_256(acc, s_buf, tid);
    if (tid > 0u && start < end) {
        uint32_t prefix = s_buf[0][tid - 1u];
        for (uint32_t i = start; i < end; ++i) {
            block_sums[i] += prefix;
        }
    }
    __syncthreads();

    if (tid == 0u && total_bytes_out != nullptr) {
        total_bytes_out[0] = (num_blocks > 0u) ? block_sums[num_blocks - 1u] : 0u;
    }
}

__global__ void k_compact_code_copy(
    const uint8_t *src_code,
    uint32_t src_stride,
    GpuCodegenMeta *metas,
    const uint32_t *block_sums,
    uint32_t num_funcs,
    uint8_t *dst_code
) {
    __shared__ uint32_t s_buf[2][256];

    uint32_t tid = threadIdx.x;
    uint32_t fid = blockIdx.x * 256u + tid;
    uint32_t len = (fid < num_funcs) ? metas[fid].code_len : 0u;
    uint32_t aligned_len = (len + 15u) & ~15u;

    uint32_t local_incl = block_inclusive_scan_u32_256(aligned_len, s_buf, tid);
    if (fid >= num_funcs) return;

    uint32_t local_excl = local_incl - aligned_len;
    uint32_t block_base = (blockIdx.x == 0u) ? 0u : block_sums[blockIdx.x - 1u];
    uint32_t new_off = block_base + local_excl;

    const uint8_t *src = src_code + (uint64_t)fid * (uint64_t)src_stride;
    uint8_t *dst = dst_code + (uint64_t)new_off;

    uint32_t words = len >> 2;
    const uint32_t *src32 = (const uint32_t *)src;
    uint32_t *dst32 = (uint32_t *)dst;
    for (uint32_t i = 0u; i < words; ++i) {
        dst32[i] = src32[i];
    }
    for (uint32_t i = words << 2; i < len; ++i) {
        dst[i] = src[i];
    }
    for (uint32_t i = len; i < aligned_len; ++i) {
        dst[i] = 0u;
    }

    metas[fid].code_offset = new_off;
}

// ============================================================================
// Phase 3c: Massively Parallel Per-Function ARM Cortex-M Thumb-2 Codegen
// (`ARMv7E-M` + FPv4-SP, 1 thread / fn, 0 B register spills).
// Matches `gpucxx_codegen::codegen_func_thumb2` byte-for-byte across IrOp 0..=47.
// ============================================================================
static __device__ __forceinline__ void t2_emit_hw(
    uint8_t *buf, uint32_t &pos, uint32_t cap, uint16_t hw, uint32_t &err
) {
    if (pos + 2u <= cap) {
        buf[pos + 0u] = (uint8_t)(hw & 0xFFu);
        buf[pos + 1u] = (uint8_t)(hw >> 8);
        pos += 2u;
    } else {
        err = 2u;
    }
}

static __device__ __forceinline__ void t2_emit_w(
    uint8_t *buf, uint32_t &pos, uint32_t cap, uint16_t hw1, uint16_t hw2, uint32_t &err
) {
    if (pos + 4u <= cap) {
        buf[pos + 0u] = (uint8_t)(hw1 & 0xFFu);
        buf[pos + 1u] = (uint8_t)(hw1 >> 8);
        buf[pos + 2u] = (uint8_t)(hw2 & 0xFFu);
        buf[pos + 3u] = (uint8_t)(hw2 >> 8);
        pos += 4u;
    } else {
        err = 2u;
    }
}

static __device__ __forceinline__ void t2_movw(
    uint8_t *buf, uint32_t &pos, uint32_t cap, uint8_t rd, uint16_t imm16, uint32_t &err
) {
    uint16_t imm4 = (imm16 >> 12) & 0xFu;
    uint16_t i    = (imm16 >> 11) & 1u;
    uint16_t imm3 = (imm16 >> 8) & 7u;
    uint16_t imm8 = imm16 & 0xFFu;
    uint16_t hw1  = (uint16_t)(0xF240u | (i << 10) | imm4);
    uint16_t hw2  = (uint16_t)((imm3 << 12) | (((uint16_t)rd & 0xFu) << 8) | imm8);
    t2_emit_w(buf, pos, cap, hw1, hw2, err);
}

static __device__ __forceinline__ void t2_movt(
    uint8_t *buf, uint32_t &pos, uint32_t cap, uint8_t rd, uint16_t imm16, uint32_t &err
) {
    uint16_t imm4 = (imm16 >> 12) & 0xFu;
    uint16_t i    = (imm16 >> 11) & 1u;
    uint16_t imm3 = (imm16 >> 8) & 7u;
    uint16_t imm8 = imm16 & 0xFFu;
    uint16_t hw1  = (uint16_t)(0xF2C0u | (i << 10) | imm4);
    uint16_t hw2  = (uint16_t)((imm3 << 12) | (((uint16_t)rd & 0xFu) << 8) | imm8);
    t2_emit_w(buf, pos, cap, hw1, hw2, err);
}

static __device__ __forceinline__ void t2_mov_rr(
    uint8_t *buf, uint32_t &pos, uint32_t cap, uint8_t rd, uint8_t rm, uint32_t &err
) {
    if (rd != rm) {
        uint16_t hw = (uint16_t)(
            0x4600u | ((((uint16_t)rd & 8u) << 4)) | (((uint16_t)rm & 0xFu) << 3) | ((uint16_t)rd & 7u)
        );
        t2_emit_hw(buf, pos, cap, hw, err);
    }
}

static __device__ __forceinline__ void t2_cmp_rr(
    uint8_t *buf, uint32_t &pos, uint32_t cap, uint8_t rn, uint8_t rm, uint32_t &err
) {
    if (rn < 8u && rm < 8u) {
        t2_emit_hw(buf, pos, cap, (uint16_t)(0x4280u | (((uint16_t)rm & 7u) << 3) | ((uint16_t)rn & 7u)), err);
    } else {
        uint16_t hw = (uint16_t)(
            0x4500u | ((((uint16_t)rn & 8u) << 4)) | (((uint16_t)rm & 0xFu) << 3) | ((uint16_t)rn & 7u)
        );
        t2_emit_hw(buf, pos, cap, hw, err);
    }
}

static __device__ __forceinline__ void t2_mov_imm32(
    uint8_t *buf, uint32_t &pos, uint32_t cap, uint8_t rd, uint32_t val, uint32_t &err
) {
    if (val <= 255u && rd < 8u) {
        t2_emit_hw(buf, pos, cap, (uint16_t)(0x2000u | (((uint16_t)rd & 7u) << 8) | (uint16_t)val), err);
        return;
    }
    uint16_t lo = (uint16_t)(val & 0xFFFFu);
    uint16_t hi = (uint16_t)((val >> 16) & 0xFFFFu);
    t2_movw(buf, pos, cap, rd, lo, err);
    if (hi != 0u) {
        t2_movt(buf, pos, cap, rd, hi, err);
    }
}

static __device__ __forceinline__ void t2_add_imm(
    uint8_t *buf, uint32_t &pos, uint32_t cap, uint8_t rd, uint8_t rn, uint32_t imm, uint32_t &err
) {
    if (rd == 13u && rn == 13u && imm <= 508u && (imm & 3u) == 0u) {
        if (imm > 0u) {
            t2_emit_hw(buf, pos, cap, (uint16_t)(0xB000u | (uint16_t)(imm >> 2)), err);
        }
        return;
    }
    if (imm <= 4095u) {
        uint16_t i    = (uint16_t)((imm >> 11) & 1u);
        uint16_t imm3 = (uint16_t)((imm >> 8) & 7u);
        uint16_t imm8 = (uint16_t)(imm & 0xFFu);
        t2_emit_w(
            buf, pos, cap,
            (uint16_t)(0xF200u | (i << 10) | ((uint16_t)rn & 0xFu)),
            (uint16_t)((imm3 << 12) | (((uint16_t)rd & 0xFu) << 8) | imm8),
            err
        );
    } else {
        t2_mov_imm32(buf, pos, cap, 12u, imm, err);
        t2_emit_w(
            buf, pos, cap,
            (uint16_t)(0xEB00u | ((uint16_t)rn & 0xFu)),
            (uint16_t)((((uint16_t)rd & 0xFu) << 8) | 12u),
            err
        );
    }
}

static __device__ __forceinline__ void t2_sub_imm(
    uint8_t *buf, uint32_t &pos, uint32_t cap, uint8_t rd, uint8_t rn, uint32_t imm, uint32_t &err
) {
    if (rd == 13u && rn == 13u && imm <= 508u && (imm & 3u) == 0u) {
        if (imm > 0u) {
            t2_emit_hw(buf, pos, cap, (uint16_t)(0xB080u | (uint16_t)(imm >> 2)), err);
        }
        return;
    }
    if (imm <= 4095u) {
        uint16_t i    = (uint16_t)((imm >> 11) & 1u);
        uint16_t imm3 = (uint16_t)((imm >> 8) & 7u);
        uint16_t imm8 = (uint16_t)(imm & 0xFFu);
        t2_emit_w(
            buf, pos, cap,
            (uint16_t)(0xF2A0u | (i << 10) | ((uint16_t)rn & 0xFu)),
            (uint16_t)((imm3 << 12) | (((uint16_t)rd & 0xFu) << 8) | imm8),
            err
        );
    } else {
        t2_mov_imm32(buf, pos, cap, 12u, imm, err);
        t2_emit_w(
            buf, pos, cap,
            (uint16_t)(0xEBA0u | ((uint16_t)rn & 0xFu)),
            (uint16_t)((((uint16_t)rd & 0xFu) << 8) | 12u),
            err
        );
    }
}

static __device__ __forceinline__ void t2_ldr_off(
    uint8_t *buf, uint32_t &pos, uint32_t cap, uint8_t rt, uint8_t rn, uint32_t off, uint32_t &err
) {
    if (rn == 13u && rt < 8u && off <= 1020u && (off & 3u) == 0u) {
        t2_emit_hw(buf, pos, cap, (uint16_t)(0x9800u | (((uint16_t)rt & 7u) << 8) | (uint16_t)(off >> 2)), err);
    } else if (off <= 4095u) {
        t2_emit_w(
            buf, pos, cap,
            (uint16_t)(0xF8D0u | ((uint16_t)rn & 0xFu)),
            (uint16_t)((((uint16_t)rt & 0xFu) << 12) | ((uint16_t)off & 0xFFFu)),
            err
        );
    } else {
        t2_mov_imm32(buf, pos, cap, 12u, off, err);
        t2_emit_w(buf, pos, cap, (uint16_t)(0xEB00u | ((uint16_t)rn & 0xFu)), (uint16_t)((12u << 8) | 12u), err);
        t2_emit_w(buf, pos, cap, 0xF8DCu, (uint16_t)(((uint16_t)rt & 0xFu) << 12), err);
    }
}

static __device__ __forceinline__ void t2_str_off(
    uint8_t *buf, uint32_t &pos, uint32_t cap, uint8_t rt, uint8_t rn, uint32_t off, uint32_t &err
) {
    if (rn == 13u && rt < 8u && off <= 1020u && (off & 3u) == 0u) {
        t2_emit_hw(buf, pos, cap, (uint16_t)(0x9000u | (((uint16_t)rt & 7u) << 8) | (uint16_t)(off >> 2)), err);
    } else if (off <= 4095u) {
        t2_emit_w(
            buf, pos, cap,
            (uint16_t)(0xF8C0u | ((uint16_t)rn & 0xFu)),
            (uint16_t)((((uint16_t)rt & 0xFu) << 12) | ((uint16_t)off & 0xFFFu)),
            err
        );
    } else {
        t2_mov_imm32(buf, pos, cap, 12u, off, err);
        t2_emit_w(buf, pos, cap, (uint16_t)(0xEB00u | ((uint16_t)rn & 0xFu)), (uint16_t)((12u << 8) | 12u), err);
        t2_emit_w(buf, pos, cap, 0xF8CCu, (uint16_t)(((uint16_t)rt & 0xFu) << 12), err);
    }
}

static __device__ __forceinline__ bool t2_b_w_in_range(int32_t offset) {
    return ((offset & 1) == 0) && (offset >= -16777216) && (offset <= 16777214);
}

static __device__ __forceinline__ bool t2_bcond_w_in_range(int32_t offset) {
    return ((offset & 1) == 0) && (offset >= -1048576) && (offset <= 1048574);
}

static __device__ __forceinline__ uint32_t t2_encode_b_w(int32_t offset) {
    uint32_t u     = (uint32_t)offset;
    uint32_t s     = (u >> 24) & 1u;
    uint32_t i1    = (u >> 23) & 1u;
    uint32_t i2    = (u >> 22) & 1u;
    uint32_t j1    = (!(i1 ^ s)) & 1u;
    uint32_t j2    = (!(i2 ^ s)) & 1u;
    uint32_t imm10 = (u >> 12) & 0x3FFu;
    uint32_t imm11 = (u >> 1) & 0x7FFu;
    uint32_t hw1   = 0xF000u | (s << 10) | imm10;
    uint32_t hw2   = 0x9000u | (j1 << 13) | (j2 << 11) | imm11;
    return hw1 | (hw2 << 16);
}

static __device__ __forceinline__ uint32_t t2_encode_bcond_w(uint8_t cond, int32_t offset) {
    uint32_t u     = (uint32_t)offset;
    uint32_t s     = (u >> 20) & 1u;
    uint32_t j2    = (u >> 19) & 1u;
    uint32_t j1    = (u >> 18) & 1u;
    uint32_t imm6  = (u >> 12) & 0x3Fu;
    uint32_t imm11 = (u >> 1) & 0x7FFu;
    uint32_t hw1   = 0xF000u | (s << 10) | (((uint32_t)cond & 0xFu) << 6) | imm6;
    uint32_t hw2   = 0x8000u | (j1 << 13) | (j2 << 11) | imm11;
    return hw1 | (hw2 << 16);
}

__global__ __launch_bounds__(64, 8) void k_ir_to_thumb2(
    const GpuIrFunc *funcs,
    const GpuIrInst *insts,
    uint32_t num_funcs,
    uint32_t /*abi*/,
    uint32_t stride_bytes,
    uint8_t *code_out,
    GpuCodegenMeta *meta_out,
    const uint32_t *fn_reloc_offsets,
    GpuCodeReloc *relocs_out
) {
    uint32_t fid = blockIdx.x * blockDim.x + threadIdx.x;
    if (fid >= num_funcs) return;

    GpuIrFunc fn = funcs[fid];
    uint32_t base_off = fid * stride_bytes;
    uint8_t *buf = code_out + (uint64_t)base_off;
    uint32_t pos = 0u;
    uint32_t err = 0u;
    uint32_t reloc_base = (fn_reloc_offsets != nullptr) ? fn_reloc_offsets[fid] : 0u;
    uint32_t n_relocs = 0u;

    uint16_t reg_uses[256];
    int8_t   vreg_phys[256];
    int16_t  vreg_spill[256];
    for (uint32_t r = 0u; r < 256u; ++r) {
        reg_uses[r] = 0u;
        vreg_phys[r] = -1;
        vreg_spill[r] = -1;
    }

    uint32_t max_call_args = 0u;
    uint32_t local_alloca_bytes = 0u;
    uint32_t max_reg = fn.reg_count;
    bool has_call = false;
    bool seen_non_param = false;
    bool need_param_save = false;

    auto bump_use = [&](uint16_t r) {
        if (r < 256u && reg_uses[r] < 65535u) {
            reg_uses[r] = (uint16_t)(reg_uses[r] + 1u);
        }
    };

    for (uint32_t k = 0u; k < fn.inst_count; ++k) {
        GpuIrInst in = insts[fn.inst_offset + k];
        if (in.op != 0u && in.op != 24u) seen_non_param = true;
        uint16_t op = in.op;
        if (op == 0u || op == 20u || op == 21u || op == 46u) {
            // none
        } else if (op == 1u || op == 42u) {
            bump_use(in.dst);
        } else if (op == 2u || op == 13u || op == 29u || op == 31u || op == 37u || op == 38u || op == 47u) {
            bump_use(in.dst);
            bump_use(in.lhs);
        } else if (op == 30u || op == 32u) {
            bump_use(in.lhs);
            bump_use(in.rhs);
        } else if ((op >= 3u && op <= 12u) || (op >= 14u && op <= 19u) || op == 27u || op == 28u
                   || (op >= 33u && op <= 36u) || op == 39u || op == 44u) {
            bump_use(in.dst);
            bump_use(in.lhs);
            bump_use(in.rhs);
        } else if (op == 22u || op == 23u) {
            bump_use(in.lhs);
        } else if (op == 24u) {
            if (seen_non_param && in.imm < 4LL) need_param_save = true;
            bump_use(in.dst);
        } else if (op == 25u) {
            has_call = true;
            if (in.imm >= 0LL) {
                uint32_t cnt = (uint32_t)(in.imm + 1LL);
                if (cnt > 16u) cnt = 16u;
                if (cnt > max_call_args) max_call_args = cnt;
            }
            bump_use(in.lhs);
        } else if (op == 26u || op == 41u) {
            has_call = true;
            bump_use(in.dst);
        } else if (op == 40u) {
            if (in.imm >= 0LL) {
                uint32_t sz = (in.lhs > 0u) ? (uint32_t)in.lhs : 1u;
                uint32_t end = (uint32_t)in.imm + sz;
                if (end > local_alloca_bytes) local_alloca_bytes = end;
            }
            if ((uint32_t)in.dst + 1u > max_reg) max_reg = (uint32_t)in.dst + 1u;
            bump_use(in.dst);
        } else if (op == 43u) {
            has_call = true;
            bump_use(in.dst);
            bump_use(in.lhs);
        } else if (op == 45u) {
            uint16_t desired = (uint16_t)(((uint64_t)in.imm >> 16) & 0xFFFFu);
            bump_use(desired);
            bump_use(in.dst);
            bump_use(in.lhs);
            bump_use(in.rhs);
        }
    }

    static const uint8_t t2_pool[7] = { 4u, 5u, 6u, 8u, 9u, 10u, 11u };
    uint16_t save_mask = 0u;
    for (uint32_t pi = 0u; pi < 7u; ++pi) {
        uint8_t phys = t2_pool[pi];
        uint32_t best_r = 256u;
        uint16_t best_u = 0u;
        for (uint32_t r = 0u; r < 256u; ++r) {
            if (vreg_phys[r] == -1 && reg_uses[r] > best_u) {
                best_u = reg_uses[r];
                best_r = r;
            }
        }
        if (best_r == 256u) break;
        vreg_phys[best_r] = (int8_t)phys;
        save_mask |= (uint16_t)(1u << phys);
    }

    uint32_t n_spills_tracked = 0u;
    for (uint32_t r = 0u; r < 256u; ++r) {
        if (vreg_phys[r] == -1 && reg_uses[r] > 0u) {
            vreg_spill[r] = (int16_t)n_spills_tracked;
            n_spills_tracked++;
        }
    }
    uint32_t extra_spills = (max_reg > 256u) ? (max_reg - 256u) : 0u;
    uint32_t n_spills = n_spills_tracked + extra_spills;

    bool need_push = (save_mask != 0u) || has_call;
    uint32_t pushed_bytes = need_push ? ((uint32_t)__popc((uint32_t)save_mask) + 1u) * 4u : 0u;

    uint32_t out_arg_bytes = (max_call_args > 4u) ? (max_call_args - 4u) * 4u : 0u;
    uint32_t param_save_base = out_arg_bytes;
    uint32_t param_save_bytes = (need_param_save && fn.param_count > 0u) ? 16u : 0u;
    uint32_t spill_base = param_save_base + param_save_bytes;
    uint32_t alloca_base = (spill_base + n_spills * 4u + 3u) & ~3u;
    uint32_t local_alloca_aligned = (local_alloca_bytes + 3u) & ~3u;
    uint32_t raw_frame = alloca_base + local_alloca_aligned;
    uint32_t frame = (raw_frame + 3u) & ~3u;
    if (has_call && (((pushed_bytes + frame) & 7u) != 0u)) frame += 4u;

    uint32_t label_pos[256];
    uint32_t fix_patch[512];
    uint16_t fix_lbl[512];
    uint8_t  fix_is_beq[512];
    uint32_t n_fix = 0u;

    // Compact Prologue
    if (need_push) {
        if ((save_mask & 0x0F00u) == 0u) {
            t2_emit_hw(buf, pos, stride_bytes, (uint16_t)(0xB500u | (save_mask & 0xFFu)), err);
        } else {
            t2_emit_w(buf, pos, stride_bytes, 0xE92Du, (uint16_t)(0x4000u | save_mask), err);
        }
    }
    if (frame > 0u) {
        t2_sub_imm(buf, pos, stride_bytes, 13u, 13u, frame, err);
    }
    if (need_param_save) {
        uint32_t save_regs = (fn.param_count < 4u) ? fn.param_count : 4u;
        for (uint32_t p = 0u; p < save_regs; ++p) {
            t2_str_off(buf, pos, stride_bytes, (uint8_t)p, 13u, param_save_base + p * 4u, err);
        }
    }

    auto phys_of = [&](uint16_t r) -> int8_t {
        return (r < 256u) ? vreg_phys[r] : (int8_t)-1;
    };
    auto spill_off = [&](uint16_t r) -> uint32_t {
        uint32_t slot = (r < 256u)
            ? ((vreg_spill[r] > 0) ? (uint32_t)vreg_spill[r] : 0u)
            : (n_spills_tracked + ((uint32_t)r - 256u));
        return spill_base + slot * 4u;
    };
    auto load_vreg = [&](uint8_t scratch, uint16_t r) -> uint8_t {
        int8_t p = phys_of(r);
        if (p >= 0) return (uint8_t)p;
        t2_ldr_off(buf, pos, stride_bytes, scratch, 13u, spill_off(r), err);
        return scratch;
    };
    auto load_vreg_into = [&](uint8_t dst_phys, uint16_t r) {
        int8_t p = phys_of(r);
        if (p >= 0) {
            t2_mov_rr(buf, pos, stride_bytes, dst_phys, (uint8_t)p, err);
        } else {
            t2_ldr_off(buf, pos, stride_bytes, dst_phys, 13u, spill_off(r), err);
        }
    };
    auto store_vreg = [&](uint16_t r, uint8_t src_phys) {
        int8_t p = phys_of(r);
        if (p >= 0) {
            t2_mov_rr(buf, pos, stride_bytes, (uint8_t)p, src_phys, err);
        } else {
            t2_str_off(buf, pos, stride_bytes, src_phys, 13u, spill_off(r), err);
        }
    };
    auto dst_reg = [&](uint16_t r, uint8_t fallback) -> uint8_t {
        int8_t p = phys_of(r);
        return (p >= 0) ? (uint8_t)p : fallback;
    };
    auto finish_dst = [&](uint16_t r, uint8_t reg_used) {
        if (phys_of(r) < 0) {
            t2_str_off(buf, pos, stride_bytes, reg_used, 13u, spill_off(r), err);
        }
    };

    for (uint32_t k = 0u; k < fn.inst_count && !err; ++k) {
        GpuIrInst in = insts[fn.inst_offset + k];

        switch (in.op) {
        case 0u: break; // Nop
        case 1u: { // ConstI64 (low 32 bits)
            uint8_t rd = dst_reg(in.dst, 0u);
            t2_mov_imm32(buf, pos, stride_bytes, rd, (uint32_t)in.imm, err);
            finish_dst(in.dst, rd);
            break;
        }
        case 2u: { // Copy
            int8_t pd = phys_of(in.dst);
            int8_t pl = phys_of(in.lhs);
            if (pd >= 0 && pl >= 0) {
                t2_mov_rr(buf, pos, stride_bytes, (uint8_t)pd, (uint8_t)pl, err);
            } else if (pd >= 0) {
                t2_ldr_off(buf, pos, stride_bytes, (uint8_t)pd, 13u, spill_off(in.lhs), err);
            } else if (pl >= 0) {
                t2_str_off(buf, pos, stride_bytes, (uint8_t)pl, 13u, spill_off(in.dst), err);
            } else {
                t2_ldr_off(buf, pos, stride_bytes, 0u, 13u, spill_off(in.lhs), err);
                t2_str_off(buf, pos, stride_bytes, 0u, 13u, spill_off(in.dst), err);
            }
            break;
        }
        case 3u: { // Add
            uint8_t rn = load_vreg(0u, in.lhs);
            uint8_t rm = load_vreg(1u, in.rhs);
            uint8_t rd = dst_reg(in.dst, 0u);
            if (rd < 8u && rn < 8u && rm < 8u) {
                t2_emit_hw(buf, pos, stride_bytes, (uint16_t)(0x1800u | ((uint16_t)rm << 6) | ((uint16_t)rn << 3) | (uint16_t)rd), err);
            } else {
                t2_emit_w(buf, pos, stride_bytes, (uint16_t)(0xEB00u | (uint16_t)rn), (uint16_t)(((uint16_t)rd << 8) | (uint16_t)rm), err);
            }
            finish_dst(in.dst, rd);
            break;
        }
        case 4u: { // Sub
            uint8_t rn = load_vreg(0u, in.lhs);
            uint8_t rm = load_vreg(1u, in.rhs);
            uint8_t rd = dst_reg(in.dst, 0u);
            if (rd < 8u && rn < 8u && rm < 8u) {
                t2_emit_hw(buf, pos, stride_bytes, (uint16_t)(0x1A00u | ((uint16_t)rm << 6) | ((uint16_t)rn << 3) | (uint16_t)rd), err);
            } else {
                t2_emit_w(buf, pos, stride_bytes, (uint16_t)(0xEBA0u | (uint16_t)rn), (uint16_t)(((uint16_t)rd << 8) | (uint16_t)rm), err);
            }
            finish_dst(in.dst, rd);
            break;
        }
        case 5u: { // Mul
            uint8_t rn = load_vreg(0u, in.lhs);
            uint8_t rm = load_vreg(1u, in.rhs);
            uint8_t rd = dst_reg(in.dst, 0u);
            t2_emit_w(buf, pos, stride_bytes, (uint16_t)(0xFB00u | (uint16_t)rn), (uint16_t)(0xF000u | ((uint16_t)rd << 8) | (uint16_t)rm), err);
            finish_dst(in.dst, rd);
            break;
        }
        case 6u: { // Div (sdiv)
            uint8_t rn = load_vreg(0u, in.lhs);
            uint8_t rm = load_vreg(1u, in.rhs);
            uint8_t rd = dst_reg(in.dst, 0u);
            t2_emit_w(buf, pos, stride_bytes, (uint16_t)(0xFB90u | (uint16_t)rn), (uint16_t)(0xF0F0u | ((uint16_t)rd << 8) | (uint16_t)rm), err);
            finish_dst(in.dst, rd);
            break;
        }
        case 7u: { // Rem (sdiv + mls)
            uint8_t rn = load_vreg(0u, in.lhs);
            uint8_t rm = load_vreg(1u, in.rhs);
            uint8_t rd = dst_reg(in.dst, 0u);
            t2_emit_w(buf, pos, stride_bytes, (uint16_t)(0xFB90u | (uint16_t)rn), (uint16_t)(0xF2F0u | (uint16_t)rm), err);
            t2_emit_w(buf, pos, stride_bytes, 0xFB02u, (uint16_t)(((uint16_t)rn << 12) | ((uint16_t)rd << 8) | 0x0010u | (uint16_t)rm), err);
            finish_dst(in.dst, rd);
            break;
        }
        case 8u: { // BitAnd
            uint8_t rn = load_vreg(0u, in.lhs);
            uint8_t rm = load_vreg(1u, in.rhs);
            uint8_t rd = dst_reg(in.dst, 0u);
            t2_emit_w(buf, pos, stride_bytes, (uint16_t)(0xEA00u | (uint16_t)rn), (uint16_t)(((uint16_t)rd << 8) | (uint16_t)rm), err);
            finish_dst(in.dst, rd);
            break;
        }
        case 9u: { // BitOr
            uint8_t rn = load_vreg(0u, in.lhs);
            uint8_t rm = load_vreg(1u, in.rhs);
            uint8_t rd = dst_reg(in.dst, 0u);
            t2_emit_w(buf, pos, stride_bytes, (uint16_t)(0xEA40u | (uint16_t)rn), (uint16_t)(((uint16_t)rd << 8) | (uint16_t)rm), err);
            finish_dst(in.dst, rd);
            break;
        }
        case 10u: { // BitXor
            uint8_t rn = load_vreg(0u, in.lhs);
            uint8_t rm = load_vreg(1u, in.rhs);
            uint8_t rd = dst_reg(in.dst, 0u);
            t2_emit_w(buf, pos, stride_bytes, (uint16_t)(0xEA80u | (uint16_t)rn), (uint16_t)(((uint16_t)rd << 8) | (uint16_t)rm), err);
            finish_dst(in.dst, rd);
            break;
        }
        case 11u: { // Shl
            uint8_t rn = load_vreg(0u, in.lhs);
            uint8_t rm = load_vreg(1u, in.rhs);
            uint8_t rd = dst_reg(in.dst, 0u);
            t2_emit_w(buf, pos, stride_bytes, (uint16_t)(0xFA00u | (uint16_t)rn), (uint16_t)(0xF000u | ((uint16_t)rd << 8) | (uint16_t)rm), err);
            finish_dst(in.dst, rd);
            break;
        }
        case 12u: { // Shr (asr)
            uint8_t rn = load_vreg(0u, in.lhs);
            uint8_t rm = load_vreg(1u, in.rhs);
            uint8_t rd = dst_reg(in.dst, 0u);
            t2_emit_w(buf, pos, stride_bytes, (uint16_t)(0xFA40u | (uint16_t)rn), (uint16_t)(0xF000u | ((uint16_t)rd << 8) | (uint16_t)rm), err);
            finish_dst(in.dst, rd);
            break;
        }
        case 13u: { // Neg
            uint8_t rn = load_vreg(0u, in.lhs);
            uint8_t rd = dst_reg(in.dst, 0u);
            if (rd < 8u && rn < 8u) {
                t2_emit_hw(buf, pos, stride_bytes, (uint16_t)(0x4240u | ((uint16_t)rn << 3) | (uint16_t)rd), err);
            } else {
                t2_emit_w(buf, pos, stride_bytes, (uint16_t)(0xF1C0u | (uint16_t)rn), (uint16_t)((uint16_t)rd << 8), err);
            }
            finish_dst(in.dst, rd);
            break;
        }
        case 14u: case 15u: case 16u: case 17u: case 18u: case 19u: {
            uint16_t it_hw = (in.op == 14u) ? 0xBF0Cu
                : (in.op == 15u) ? 0xBF14u
                : (in.op == 16u) ? 0xBFB4u
                : (in.op == 17u) ? 0xBFD4u
                : (in.op == 18u) ? 0xBFCCu
                : 0xBFACu;
            uint8_t rn = load_vreg(0u, in.lhs);
            uint8_t rm = load_vreg(1u, in.rhs);
            t2_cmp_rr(buf, pos, stride_bytes, rn, rm, err);
            t2_emit_hw(buf, pos, stride_bytes, it_hw, err);
            int8_t pd = phys_of(in.dst);
            if (pd >= 0 && pd < 8) {
                uint16_t rd = (uint16_t)pd;
                t2_emit_hw(buf, pos, stride_bytes, (uint16_t)(0x2001u | (rd << 8)), err);
                t2_emit_hw(buf, pos, stride_bytes, (uint16_t)(0x2000u | (rd << 8)), err);
            } else {
                t2_emit_hw(buf, pos, stride_bytes, 0x2001u, err);
                t2_emit_hw(buf, pos, stride_bytes, 0x2000u, err);
                store_vreg(in.dst, 0u);
            }
            break;
        }
        case 20u: // Label
            if (in.imm < 0LL || in.imm >= 256LL) { err = 3u; break; }
            label_pos[(uint32_t)in.imm] = pos;
            break;
        case 21u: // Jmp
            if (in.imm < 0LL || in.imm >= 256LL || n_fix >= 512u) { err = 4u; break; }
            fix_patch[n_fix] = pos;
            fix_lbl[n_fix] = (uint16_t)in.imm;
            fix_is_beq[n_fix] = 0u;
            n_fix++;
            t2_emit_w(buf, pos, stride_bytes, 0xF000u, 0x9000u, err);
            break;
        case 22u: { // BrIfZero
            if (in.imm < 0LL || in.imm >= 256LL || n_fix >= 512u) { err = 4u; break; }
            uint8_t rn = load_vreg(0u, in.lhs);
            if (rn < 8u) {
                t2_emit_hw(buf, pos, stride_bytes, (uint16_t)(0x2800u | ((uint16_t)rn << 8)), err);
            } else {
                t2_emit_w(buf, pos, stride_bytes, (uint16_t)(0xF1B0u | (uint16_t)rn), 0x0F00u, err);
            }
            fix_patch[n_fix] = pos;
            fix_lbl[n_fix] = (uint16_t)in.imm;
            fix_is_beq[n_fix] = 1u;
            n_fix++;
            t2_emit_w(buf, pos, stride_bytes, 0xF000u, 0x8000u, err);
            break;
        }
        case 23u: // Ret
            load_vreg_into(0u, in.lhs);
            if (frame > 0u) {
                t2_add_imm(buf, pos, stride_bytes, 13u, 13u, frame, err);
            }
            if (need_push) {
                if ((save_mask & 0x0F00u) == 0u) {
                    t2_emit_hw(buf, pos, stride_bytes, (uint16_t)(0xBD00u | (save_mask & 0xFFu)), err);
                } else {
                    t2_emit_w(buf, pos, stride_bytes, 0xE8BDu, (uint16_t)(0x8000u | save_mask), err);
                }
            } else {
                t2_emit_hw(buf, pos, stride_bytes, 0x4770u, err);
            }
            break;
        case 24u: { // Param
            if (in.imm < 0LL || in.imm >= 16LL) { err = 5u; break; }
            uint32_t p = (uint32_t)in.imm;
            if (p < 4u) {
                if (need_param_save && fn.param_count > 0u) {
                    uint8_t rd = dst_reg(in.dst, 0u);
                    t2_ldr_off(buf, pos, stride_bytes, rd, 13u, param_save_base + p * 4u, err);
                    finish_dst(in.dst, rd);
                } else {
                    store_vreg(in.dst, (uint8_t)p);
                }
            } else {
                uint32_t stack_off = frame + pushed_bytes + (p - 4u) * 4u;
                uint8_t rd = dst_reg(in.dst, 12u);
                t2_ldr_off(buf, pos, stride_bytes, rd, 13u, stack_off, err);
                finish_dst(in.dst, rd);
            }
            break;
        }
        case 25u: { // Arg
            if (in.imm < 0LL || in.imm >= 16LL) { err = 5u; break; }
            uint32_t a = (uint32_t)in.imm;
            if (a < 4u) {
                load_vreg_into((uint8_t)a, in.lhs);
            } else {
                uint8_t rn = load_vreg(12u, in.lhs);
                t2_str_off(buf, pos, stride_bytes, rn, 13u, (a - 4u) * 4u, err);
            }
            break;
        }
        case 26u: { // Call (intra-module bl 0 + R_ARM_THM_CALL reloc for --gc-sections)
            if (in.imm < 0LL || (uint64_t)in.imm >= (uint64_t)num_funcs) { err = 7u; break; }
            uint32_t patch = pos;
            t2_emit_w(buf, pos, stride_bytes, 0xF7FFu, 0xFFFEu, err);
            if (relocs_out != nullptr && fn_reloc_offsets != nullptr) {
                GpuCodeReloc gr = { base_off + patch, 0x80000000u | (uint32_t)in.imm, 1u };
                relocs_out[reloc_base + n_relocs] = gr;
            }
            n_relocs++;
            store_vreg(in.dst, 0u);
            break;
        }
        case 27u: { // Load64
            uint8_t rn = load_vreg(0u, in.lhs);
            uint8_t rm = load_vreg(1u, in.rhs);
            uint8_t rd = dst_reg(in.dst, 0u);
            t2_emit_w(buf, pos, stride_bytes, (uint16_t)(0xEB00u | (uint16_t)rn), (uint16_t)(0x00C0u | (uint16_t)rm), err);
            t2_emit_w(buf, pos, stride_bytes, 0xF8D0u, (uint16_t)((uint16_t)rd << 12), err);
            finish_dst(in.dst, rd);
            break;
        }
        case 28u: { // Store64
            uint8_t rn = load_vreg(0u, in.lhs);
            uint8_t rm = load_vreg(1u, in.rhs);
            uint8_t rv = load_vreg(2u, in.dst);
            t2_emit_w(buf, pos, stride_bytes, (uint16_t)(0xEB00u | (uint16_t)rn), (uint16_t)(0x00C0u | (uint16_t)rm), err);
            t2_emit_w(buf, pos, stride_bytes, 0xF8C0u, (uint16_t)((uint16_t)rv << 12), err);
            break;
        }
        case 29u: { // Load8
            uint8_t rn = load_vreg(0u, in.lhs);
            uint8_t rd = dst_reg(in.dst, 0u);
            t2_emit_w(buf, pos, stride_bytes, (uint16_t)(0xF890u | (uint16_t)rn), (uint16_t)((uint16_t)rd << 12), err);
            finish_dst(in.dst, rd);
            break;
        }
        case 30u: { // Store8
            uint8_t rn = load_vreg(0u, in.lhs);
            uint8_t rm = load_vreg(1u, in.rhs);
            t2_emit_w(buf, pos, stride_bytes, (uint16_t)(0xF880u | (uint16_t)rn), (uint16_t)((uint16_t)rm << 12), err);
            break;
        }
        case 31u: { // Load32
            uint8_t rn = load_vreg(0u, in.lhs);
            uint8_t rd = dst_reg(in.dst, 0u);
            t2_emit_w(buf, pos, stride_bytes, (uint16_t)(0xF8D0u | (uint16_t)rn), (uint16_t)((uint16_t)rd << 12), err);
            finish_dst(in.dst, rd);
            break;
        }
        case 32u: { // Store32
            uint8_t rn = load_vreg(0u, in.lhs);
            uint8_t rm = load_vreg(1u, in.rhs);
            t2_emit_w(buf, pos, stride_bytes, (uint16_t)(0xF8C0u | (uint16_t)rn), (uint16_t)((uint16_t)rm << 12), err);
            break;
        }
        case 33u: case 34u: case 35u: case 36u: { // VFPv4-SP FAdd/FSub/FMul/FDiv
            uint8_t rn = load_vreg(0u, in.lhs);
            uint8_t rm = load_vreg(1u, in.rhs);
            uint8_t rd = dst_reg(in.dst, 0u);
            t2_emit_w(buf, pos, stride_bytes, 0xEE00u, (uint16_t)(((uint16_t)rn << 12) | 0x0A10u), err);
            t2_emit_w(buf, pos, stride_bytes, 0xEE00u, (uint16_t)(((uint16_t)rm << 12) | 0x0A90u), err);
            uint16_t fhw1 = (in.op == 35u) ? 0xEE20u : ((in.op == 36u) ? 0xEE80u : 0xEE30u);
            uint16_t fhw2 = (in.op == 34u) ? 0x0A60u : 0x0A20u;
            t2_emit_w(buf, pos, stride_bytes, fhw1, fhw2, err);
            t2_emit_w(buf, pos, stride_bytes, 0xEE10u, (uint16_t)(((uint16_t)rd << 12) | 0x0A10u), err);
            finish_dst(in.dst, rd);
            break;
        }
        case 37u: { // I64ToF64
            uint8_t rn = load_vreg(0u, in.lhs);
            uint8_t rd = dst_reg(in.dst, 0u);
            t2_emit_w(buf, pos, stride_bytes, 0xEE00u, (uint16_t)(((uint16_t)rn << 12) | 0x0A10u), err);
            t2_emit_w(buf, pos, stride_bytes, 0xEEB8u, 0x0AC0u, err);
            t2_emit_w(buf, pos, stride_bytes, 0xEE10u, (uint16_t)(((uint16_t)rd << 12) | 0x0A10u), err);
            finish_dst(in.dst, rd);
            break;
        }
        case 38u: { // F64ToI64
            uint8_t rn = load_vreg(0u, in.lhs);
            uint8_t rd = dst_reg(in.dst, 0u);
            t2_emit_w(buf, pos, stride_bytes, 0xEE00u, (uint16_t)(((uint16_t)rn << 12) | 0x0A10u), err);
            t2_emit_w(buf, pos, stride_bytes, 0xEEBDu, 0x0AC0u, err);
            t2_emit_w(buf, pos, stride_bytes, 0xEE10u, (uint16_t)(((uint16_t)rd << 12) | 0x0A10u), err);
            finish_dst(in.dst, rd);
            break;
        }
        case 39u: { // FCmpLt64
            uint8_t rn = load_vreg(0u, in.lhs);
            uint8_t rm = load_vreg(1u, in.rhs);
            t2_emit_w(buf, pos, stride_bytes, 0xEE00u, (uint16_t)(((uint16_t)rn << 12) | 0x0A10u), err);
            t2_emit_w(buf, pos, stride_bytes, 0xEE00u, (uint16_t)(((uint16_t)rm << 12) | 0x0A90u), err);
            t2_emit_w(buf, pos, stride_bytes, 0xEEB4u, 0x0A60u, err);
            t2_emit_w(buf, pos, stride_bytes, 0xEEF1u, 0xFA10u, err);
            t2_emit_hw(buf, pos, stride_bytes, 0xBF4Cu, err);
            int8_t pd = phys_of(in.dst);
            if (pd >= 0 && pd < 8) {
                uint16_t rd = (uint16_t)pd;
                t2_emit_hw(buf, pos, stride_bytes, (uint16_t)(0x2001u | (rd << 8)), err);
                t2_emit_hw(buf, pos, stride_bytes, (uint16_t)(0x2000u | (rd << 8)), err);
            } else {
                t2_emit_hw(buf, pos, stride_bytes, 0x2001u, err);
                t2_emit_hw(buf, pos, stride_bytes, 0x2000u, err);
                store_vreg(in.dst, 0u);
            }
            break;
        }
        case 40u: { // StackAddr
            uint32_t off = alloca_base + ((in.imm > 0LL) ? (uint32_t)in.imm : 0u);
            uint8_t rd = dst_reg(in.dst, 0u);
            t2_add_imm(buf, pos, stride_bytes, rd, 13u, off, err);
            finish_dst(in.dst, rd);
            break;
        }
        case 41u: { // CallExtern
            uint32_t patch = pos;
            t2_emit_w(buf, pos, stride_bytes, 0xF7FFu, 0xFFFEu, err);
            if (relocs_out != nullptr && fn_reloc_offsets != nullptr) {
                GpuCodeReloc gr = { base_off + patch, (uint32_t)in.imm, 1u };
                relocs_out[reloc_base + n_relocs] = gr;
            }
            n_relocs++;
            store_vreg(in.dst, 0u);
            break;
        }
        case 42u: { // GlobalAddr
            if ((pos & 3u) != 0u) {
                t2_emit_hw(buf, pos, stride_bytes, 0xBF00u, err);
            }
            uint8_t rd = dst_reg(in.dst, 0u);
            t2_emit_w(buf, pos, stride_bytes, 0xF8DFu, (uint16_t)(((uint16_t)rd << 12) | 0x0004u), err);
            t2_emit_hw(buf, pos, stride_bytes, 0xE002u, err);
            t2_emit_hw(buf, pos, stride_bytes, 0xBF00u, err);
            uint32_t word_off = pos;
            t2_emit_w(buf, pos, stride_bytes, 0u, 0u, err);
            if (relocs_out != nullptr && fn_reloc_offsets != nullptr) {
                GpuCodeReloc gr = { base_off + word_off, (uint32_t)in.imm, 2u };
                relocs_out[reloc_base + n_relocs] = gr;
            }
            n_relocs++;
            finish_dst(in.dst, rd);
            break;
        }
        case 43u: { // CallIndirect
            uint8_t rn = load_vreg(12u, in.lhs);
            t2_emit_hw(buf, pos, stride_bytes, (uint16_t)(0x4780u | ((uint16_t)rn << 3)), err);
            store_vreg(in.dst, 0u);
            break;
        }
        case 44u: { // AtomicRmw (1-byte / 4-byte only on 32-bit ARMv7E-M; reject width == 8)
            uint8_t width = (uint8_t)(in.imm & 0xFFLL);
            uint8_t subop = (uint8_t)((in.imm >> 8) & 0xFFLL);
            if (!(width == 1u || width == 4u) || subop > 5u) { err = 10u; break; }
            load_vreg_into(1u, in.lhs);
            load_vreg_into(2u, in.rhs);
            t2_emit_w(buf, pos, stride_bytes, 0xF3BFu, 0x8F5Fu, err);
            uint32_t loop_pos = pos;
            if (width == 1u) t2_emit_w(buf, pos, stride_bytes, 0xE8D1u, 0x0F4Fu, err);
            else             t2_emit_w(buf, pos, stride_bytes, 0xE851u, 0x0F00u, err);
            if      (subop == 0u) t2_emit_w(buf, pos, stride_bytes, 0xEB00u, 0x0302u, err);
            else if (subop == 1u) t2_emit_w(buf, pos, stride_bytes, 0xEBA0u, 0x0302u, err);
            else if (subop == 2u) t2_emit_hw(buf, pos, stride_bytes, 0x4613u, err);
            else if (subop == 3u) t2_emit_w(buf, pos, stride_bytes, 0xEA00u, 0x0302u, err);
            else if (subop == 4u) t2_emit_w(buf, pos, stride_bytes, 0xEA40u, 0x0302u, err);
            else                  t2_emit_w(buf, pos, stride_bytes, 0xEA80u, 0x0302u, err);
            if (width == 1u) t2_emit_w(buf, pos, stride_bytes, 0xE8C1u, 0x3F4Cu, err);
            else             t2_emit_w(buf, pos, stride_bytes, 0xE841u, 0x3C00u, err);
            t2_emit_w(buf, pos, stride_bytes, 0xF1BCu, 0x0F00u, err);
            uint32_t br_pos = pos;
            int32_t br_rel = (int32_t)loop_pos - (int32_t)(br_pos + 4u);
            if (!t2_bcond_w_in_range(br_rel)) { err = 11u; break; }
            uint32_t enc = t2_encode_bcond_w(1u, br_rel);
            t2_emit_w(buf, pos, stride_bytes, (uint16_t)(enc & 0xFFFFu), (uint16_t)(enc >> 16), err);
            t2_emit_w(buf, pos, stride_bytes, 0xF3BFu, 0x8F5Fu, err);
            store_vreg(in.dst, 0u);
            break;
        }
        case 45u: { // AtomicCmpXchg (1-byte / 4-byte only on 32-bit ARMv7E-M; reject width == 8)
            uint8_t width = (uint8_t)(in.imm & 0xFFLL);
            bool want_flag = (((uint64_t)in.imm >> 8) & 1ull) != 0ull;
            uint16_t desired = (uint16_t)(((uint64_t)in.imm >> 16) & 0xFFFFu);
            if (!(width == 1u || width == 4u)) { err = 10u; break; }
            load_vreg_into(1u, in.lhs);
            load_vreg_into(2u, in.rhs);
            load_vreg_into(3u, desired);
            if (width == 1u) t2_emit_hw(buf, pos, stride_bytes, 0xB2D2u, err);
            t2_emit_w(buf, pos, stride_bytes, 0xF3BFu, 0x8F5Fu, err);
            uint32_t loop_pos = pos;
            if (width == 1u) t2_emit_w(buf, pos, stride_bytes, 0xE8D1u, 0x0F4Fu, err);
            else             t2_emit_w(buf, pos, stride_bytes, 0xE851u, 0x0F00u, err);
            t2_emit_hw(buf, pos, stride_bytes, 0x4290u, err);
            uint32_t fail_br_pos = pos;
            t2_emit_w(buf, pos, stride_bytes, 0xF000u, 0x8000u, err);
            if (width == 1u) t2_emit_w(buf, pos, stride_bytes, 0xE8C1u, 0x3F4Cu, err);
            else             t2_emit_w(buf, pos, stride_bytes, 0xE841u, 0x3C00u, err);
            t2_emit_w(buf, pos, stride_bytes, 0xF1BCu, 0x0F00u, err);
            uint32_t retry_br_pos = pos;
            int32_t retry_rel = (int32_t)loop_pos - (int32_t)(retry_br_pos + 4u);
            if (!t2_bcond_w_in_range(retry_rel)) { err = 11u; break; }
            uint32_t renc = t2_encode_bcond_w(1u, retry_rel);
            t2_emit_w(buf, pos, stride_bytes, (uint16_t)(renc & 0xFFFFu), (uint16_t)(renc >> 16), err);
            if (want_flag) {
                t2_emit_hw(buf, pos, stride_bytes, 0x2001u, err);
                t2_emit_hw(buf, pos, stride_bytes, 0xE000u, err);
            }
            uint32_t fail_pos = pos;
            int32_t fail_rel = (int32_t)fail_pos - (int32_t)(fail_br_pos + 4u);
            if (!t2_bcond_w_in_range(fail_rel)) { err = 11u; break; }
            uint32_t fenc = t2_encode_bcond_w(1u, fail_rel);
            if (fail_br_pos + 4u <= stride_bytes) {
                buf[fail_br_pos + 0u] = (uint8_t)(fenc & 0xFFu);
                buf[fail_br_pos + 1u] = (uint8_t)((fenc >> 8) & 0xFFu);
                buf[fail_br_pos + 2u] = (uint8_t)((fenc >> 16) & 0xFFu);
                buf[fail_br_pos + 3u] = (uint8_t)((fenc >> 24) & 0xFFu);
            }
            if (want_flag) {
                t2_emit_hw(buf, pos, stride_bytes, 0x2000u, err);
            }
            t2_emit_w(buf, pos, stride_bytes, 0xF3BFu, 0x8F5Fu, err);
            store_vreg(in.dst, 0u);
            break;
        }
        case 46u: // Fence
            t2_emit_w(buf, pos, stride_bytes, 0xF3BFu, 0x8F5Fu, err);
            break;
        case 47u: { // FSqrt64
            uint8_t rn = load_vreg(0u, in.lhs);
            uint8_t rd = dst_reg(in.dst, 0u);
            t2_emit_w(buf, pos, stride_bytes, 0xEE00u, (uint16_t)(((uint16_t)rn << 12) | 0x0A10u), err);
            t2_emit_w(buf, pos, stride_bytes, 0xEEB1u, 0x0AC0u, err);
            t2_emit_w(buf, pos, stride_bytes, 0xEE10u, (uint16_t)(((uint16_t)rd << 12) | 0x0A10u), err);
            finish_dst(in.dst, rd);
            break;
        }
        default:
            err = 6u;
            break;
        }
    }

    if (!err) {
        for (uint32_t f = 0u; f < n_fix; ++f) {
            uint32_t p = fix_patch[f];
            int32_t rel = (int32_t)label_pos[fix_lbl[f]] - (int32_t)(p + 4u);
            if (fix_is_beq[f]) {
                if (!t2_bcond_w_in_range(rel)) { err = 11u; break; }
            } else {
                if (!t2_b_w_in_range(rel)) { err = 11u; break; }
            }
            uint32_t enc = fix_is_beq[f] ? t2_encode_bcond_w(0u, rel) : t2_encode_b_w(rel);
            buf[p + 0u] = (uint8_t)(enc & 0xFFu);
            buf[p + 1u] = (uint8_t)((enc >> 8) & 0xFFu);
            buf[p + 2u] = (uint8_t)((enc >> 16) & 0xFFu);
            buf[p + 3u] = (uint8_t)((enc >> 24) & 0xFFu);
        }
        if (!err && (pos & 3u) != 0u) {
            t2_emit_hw(buf, pos, stride_bytes, 0xBF00u, err);
        }
    }

    meta_out[fid].code_offset = base_off;
    meta_out[fid].code_len = pos;
    meta_out[fid].status = err;
    meta_out[fid].reserved = 0u;
}

} // extern "C"
