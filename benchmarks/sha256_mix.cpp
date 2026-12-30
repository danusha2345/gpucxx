#include <cstdint>

// SHA-256-inspired 32-bit ARX / Ch / Maj / Sigma mixing kernel in portable int64_t
// (masked to 32-bit unsigned domain for UB-free equivalence across gpucxx, clang++, and g++).

extern "C" int64_t rotr32(int64_t x, int64_t r) {
    int64_t v = x & 4294967295;
    return ((v >> r) | ((v << (32 - r)) & 4294967295)) & 4294967295;
}

extern "C" int64_t sha256_sigma0(int64_t x) {
    return rotr32(x, 2) ^ rotr32(x, 13) ^ rotr32(x, 22);
}

extern "C" int64_t sha256_sigma1(int64_t x) {
    return rotr32(x, 6) ^ rotr32(x, 11) ^ rotr32(x, 25);
}

extern "C" int64_t sha256_ch(int64_t x, int64_t y, int64_t z) {
    int64_t mask = 4294967295;
    return ((x & y) ^ ((~x & mask) & z)) & mask;
}

extern "C" int64_t sha256_maj(int64_t x, int64_t y, int64_t z) {
    return ((x & y) ^ (x & z) ^ (y & z)) & 4294967295;
}

extern "C" int64_t bench_hash(int64_t rounds, int64_t seed) {
    int64_t mask = 4294967295;
    int64_t a = (1779033703 ^ seed) & mask;
    int64_t b = 3144134277;
    int64_t c = 1013904242;
    int64_t d = 2773480762;
    int64_t e = 1359893119;
    int64_t f = 2600822924;
    int64_t g = 528734635;
    int64_t h = 1541459225;
    int64_t k = 1116352408;

    for (int64_t i = 0; i < rounds; ++i) {
        int64_t s1 = sha256_sigma1(e);
        int64_t ch = sha256_ch(e, f, g);
        int64_t w = ((seed + i * 2654435761) ^ (a >> 3)) & mask;
        int64_t temp1 = (h + s1 + ch + k + w) & mask;
        int64_t s0 = sha256_sigma0(a);
        int64_t maj = sha256_maj(a, b, c);
        int64_t temp2 = (s0 + maj) & mask;

        h = g;
        g = f;
        f = e;
        e = (d + temp1) & mask;
        d = c;
        c = b;
        b = a;
        a = (temp1 + temp2) & mask;
        k = (k + 1899447441) & mask;
    }

    return ((a ^ c ^ e ^ g) << 16) ^ (b ^ d ^ f ^ h);
}
