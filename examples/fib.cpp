#include <cstdint>

#define ZERO_INIT 0
#define ONE_STEP 1

extern "C" int64_t fib(int64_t n) {
    if (n <= 1) {
        return n;
    }
    int64_t a = ZERO_INIT;
    int64_t b = ONE_STEP;
    for (int64_t i = 2; i <= n; ++i) {
        int64_t c = a + b;
        a = b;
        b = c;
    }
    return b;
}

extern "C" int64_t fib_rec(int64_t n) {
    if (n <= 1) {
        return n;
    }
    return fib_rec(n - 1) + fib_rec(n - 2);
}

extern "C" int64_t sum_squares(int64_t n) {
    int64_t acc = ZERO_INIT;
    for (int64_t i = ONE_STEP; i <= n; ++i) {
        acc += i * i;
    }
    return acc;
}
