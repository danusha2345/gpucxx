#include <cstdint>

namespace math {

struct Vec2 {
    int64_t x;
    int64_t y;

    int64_t dot(int64_t ax, int64_t ay) {
        return x * ax + y * ay;
    }

    int64_t manhattan() {
        int64_t ax = this->x;
        int64_t ay = this->y;
        if (ax < 0) {
            ax = -ax;
        }
        if (ay < 0) {
            ay = -ay;
        }
        return ax + ay;
    }
};

} // namespace math

extern "C" int64_t weighted_blend(int64_t mode, int64_t a, int64_t b) {
    double da = a;
    double db = b;
    double res = 0.0;
    switch (mode) {
        case 0:
            res = da + db;
            break;
        case 1:
            res = da * 1.5 + db * 0.5;
            break;
        case 2:
            res = (da * da + db * db) / 2.0;
            break;
        default:
            res = da - db;
            break;
    }
    int64_t out = res;
    return out;
}

extern "C" int64_t test_vec(int64_t a, int64_t b) {
    int64_t mode = (a + b) & 3;
    int64_t blended = weighted_blend(mode, a, b);
    double d_blend = blended;
    double d_sq = a * a + b * b;
    double scale = d_blend * 0.5 + d_sq;
    int64_t out = scale;
    return out;
}
