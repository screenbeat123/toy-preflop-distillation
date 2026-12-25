// 7-card hand evaluator and Monte Carlo class-vs-class preflop equity.
// Cards are 0..51: rank = card >> 2 (0 = deuce .. 12 = ace), suit = card & 3.
#include <stdint.h>
#include <string.h>

#ifdef _WIN32
#define EQUITY_API __declspec(dllexport)
#else
#define EQUITY_API
#endif

#if defined(_MSC_VER)
#include <intrin.h>
static inline int top_bit(uint32_t m) {
    unsigned long idx;
    return _BitScanReverse(&idx, m) ? (int)idx : -1;
}
static inline int popcount32(uint32_t m) { return (int)__popcnt(m); }
#elif defined(__GNUC__) || defined(__clang__)
static inline int top_bit(uint32_t m) { return m ? (31 - __builtin_clz(m)) : -1; }
static inline int popcount32(uint32_t m) { return __builtin_popcount(m); }
#else
static inline int top_bit(uint32_t m) {
    int r = -1;
    while (m) { m >>= 1; ++r; }
    return r;
}
static inline int popcount32(uint32_t m) {
    int c = 0;
    while (m) { m &= m - 1; ++c; }
    return c;
}
#endif

static inline int straight_top(uint32_t m) {
    for (int top = 12; top >= 4; --top)
        if (((m >> (top - 4)) & 0x1Fu) == 0x1Fu) return top;
    if ((m & 0x100Fu) == 0x100Fu) return 3;  // A-2-3-4-5
    return -1;
}

// Larger value = stronger hand: category << 20 | five 4-bit rank slots.
EQUITY_API uint32_t eval7(const int *c) {
    uint32_t suit_mask[4] = {0, 0, 0, 0}, all = 0;
    int count[13];
    memset(count, 0, sizeof count);
    for (int i = 0; i < 7; ++i) {
        int r = c[i] >> 2, s = c[i] & 3;
        suit_mask[s] |= 1u << r;
        all |= 1u << r;
        count[r]++;
    }
    for (int s = 0; s < 4; ++s) {
        uint32_t m = suit_mask[s];
        if (popcount32(m) >= 5) {
            int st = straight_top(m);
            if (st >= 0) return (8u << 20) | ((uint32_t)st << 16);
            uint32_t v = 5u << 20;
            for (int k = 0; k < 5; ++k) {
                int r = top_bit(m);
                v |= (uint32_t)r << (16 - 4 * k);
                m &= ~(1u << r);
            }
            return v;
        }
    }
    int quad = -1, trip1 = -1, trip2 = -1, pair1 = -1, pair2 = -1;
    for (int r = 12; r >= 0; --r) {
        if (count[r] == 4) quad = r;
        else if (count[r] == 3) { if (trip1 < 0) trip1 = r; else if (trip2 < 0) trip2 = r; }
        else if (count[r] == 2) { if (pair1 < 0) pair1 = r; else if (pair2 < 0) pair2 = r; }
    }
    if (quad >= 0) {
        uint32_t rest = all & ~(1u << quad);
        return (7u << 20) | ((uint32_t)quad << 16) | ((uint32_t)top_bit(rest) << 12);
    }
    if (trip1 >= 0 && (trip2 >= 0 || pair1 >= 0)) {
        int p = trip2 > pair1 ? trip2 : pair1;
        return (6u << 20) | ((uint32_t)trip1 << 16) | ((uint32_t)p << 12);
    }
    int st = straight_top(all);
    if (st >= 0) return (4u << 20) | ((uint32_t)st << 16);
    if (trip1 >= 0) {
        uint32_t rest = all & ~(1u << trip1);
        int k1 = top_bit(rest); rest &= ~(1u << k1);
        int k2 = top_bit(rest);
        return (3u << 20) | ((uint32_t)trip1 << 16) | ((uint32_t)k1 << 12) | ((uint32_t)k2 << 8);
    }
    if (pair2 >= 0) {
        uint32_t rest = all & ~(1u << pair1) & ~(1u << pair2);
        return (2u << 20) | ((uint32_t)pair1 << 16) | ((uint32_t)pair2 << 12) | ((uint32_t)top_bit(rest) << 8);
    }
    if (pair1 >= 0) {
        uint32_t rest = all & ~(1u << pair1), v = (1u << 20) | ((uint32_t)pair1 << 16);
        for (int k = 0; k < 3; ++k) {
            int r = top_bit(rest);
            v |= (uint32_t)r << (12 - 4 * k);
            rest &= ~(1u << r);
        }
        return v;
    }
    uint32_t v = 0, rest = all;
    for (int k = 0; k < 5; ++k) {
        int r = top_bit(rest);
        v |= (uint32_t)r << (16 - 4 * k);
        rest &= ~(1u << r);
    }
    return v;
}

EQUITY_API void eval7_batch(const int *cards, int n, uint32_t *out) {
    for (int i = 0; i < n; ++i) out[i] = eval7(cards + 7 * i);
}

typedef struct { uint64_t s0, s1; } rng_t;
static inline uint64_t next_u64(rng_t *r) {
    uint64_t a = r->s0, b = r->s1, res = a + b;
    b ^= a;
    r->s0 = ((a << 55) | (a >> 9)) ^ b ^ (b << 14);
    r->s1 = (b << 36) | (b >> 28);
    return res;
}
static inline int rand_below(rng_t *r, int n) { return (int)((next_u64(r) >> 33) % (uint64_t)n); }

// Class index: grid row/col over ranks A..2 (0 = ace). row < col suited, row > col offsuit.
static int combos_of(int cls, int out[16][2]) {
    int row = cls / 13, col = cls % 13, n = 0;
    if (row == col) {
        int hi = 12 - row;
        for (int s1 = 0; s1 < 4; ++s1) for (int s2 = s1 + 1; s2 < 4; ++s2) {
            out[n][0] = hi * 4 + s1; out[n][1] = hi * 4 + s2; ++n;
        }
    } else if (row < col) {
        int hi = 12 - row, lo = 12 - col;
        for (int s = 0; s < 4; ++s) { out[n][0] = hi * 4 + s; out[n][1] = lo * 4 + s; ++n; }
    } else {
        int hi = 12 - col, lo = 12 - row;
        for (int s1 = 0; s1 < 4; ++s1) for (int s2 = 0; s2 < 4; ++s2) if (s1 != s2) {
            out[n][0] = hi * 4 + s1; out[n][1] = lo * 4 + s2; ++n;
        }
    }
    return n;
}

// Exact equity of class a vs class b over all compatible combo pairs and all C(48,5) boards.
EQUITY_API double class_equity_exact(int a, int b) {
    int ca[16][2], cb[16][2];
    int na = combos_of(a, ca), nb = combos_of(b, cb);
    double score = 0.0;
    int64_t total = 0;
    for (int i = 0; i < na; ++i) for (int j = 0; j < nb; ++j) {
        int x0 = ca[i][0], x1 = ca[i][1], y0 = cb[j][0], y1 = cb[j][1];
        if (x0 == y0 || x0 == y1 || x1 == y0 || x1 == y1) continue;
        int deck[48], m = 0;
        for (int card = 0; card < 52; ++card)
            if (card != x0 && card != x1 && card != y0 && card != y1) deck[m++] = card;
        int h1[7] = {x0, x1}, h2[7] = {y0, y1};
        for (int p = 0; p < 44; ++p) for (int q = p + 1; q < 45; ++q) for (int r = q + 1; r < 46; ++r)
        for (int s = r + 1; s < 47; ++s) for (int t = s + 1; t < 48; ++t) {
            h1[2] = h2[2] = deck[p]; h1[3] = h2[3] = deck[q]; h1[4] = h2[4] = deck[r];
            h1[5] = h2[5] = deck[s]; h1[6] = h2[6] = deck[t];
            uint32_t v1 = eval7(h1), v2 = eval7(h2);
            score += v1 > v2 ? 1.0 : (v1 == v2 ? 0.5 : 0.0);
            ++total;
        }
    }
    return total > 0 ? score / (double)total : 0.5;
}

// equity[a*169+b] = equity of class a vs class b (ties split);
// pairs[a*169+b] = number of card-compatible combo pairs.
// Each compatible combo pair gets ceil(samples / n_pairs) random boards.
EQUITY_API void class_equity(int samples, uint64_t seed, double *equity, int *pairs) {
    if (samples <= 0) return;
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 1)
#endif
    for (int a = 0; a < 169; ++a) {
        rng_t rng = {seed ^ (0x9E3779B97F4A7C15ull * (uint64_t)(a + 1)), 0xD1B54A32D192ED03ull + (uint64_t)a};
        for (int k = 0; k < 20; ++k) next_u64(&rng);
        int ca[16][2], cb[16][2];
        int na = combos_of(a, ca);
        for (int b = a; b < 169; ++b) {
            int nb = combos_of(b, cb);
            int list[256][4], n = 0;
            for (int i = 0; i < na; ++i) for (int j = 0; j < nb; ++j) {
                int x0 = ca[i][0], x1 = ca[i][1], y0 = cb[j][0], y1 = cb[j][1];
                if (x0 == y0 || x0 == y1 || x1 == y0 || x1 == y1) continue;
                list[n][0] = x0; list[n][1] = x1; list[n][2] = y0; list[n][3] = y1; ++n;
            }
            pairs[a * 169 + b] = pairs[b * 169 + a] = n;
            if (a == b || n == 0) { equity[a * 169 + b] = 0.5; continue; }
            int per = (samples + n - 1) / n;
            double score = 0.0;
            int64_t total = 0;
            for (int p = 0; p < n; ++p) {
                int deck[48], m = 0;
                for (int card = 0; card < 52; ++card)
                    if (card != list[p][0] && card != list[p][1] && card != list[p][2] && card != list[p][3]) deck[m++] = card;
                for (int t = 0; t < per; ++t) {
                    int h1[7], h2[7];
                    for (int k = 0; k < 5; ++k) {
                        int idx = k + rand_below(&rng, 48 - k);
                        int tmp = deck[k]; deck[k] = deck[idx]; deck[idx] = tmp;
                        h1[2 + k] = h2[2 + k] = deck[k];
                    }
                    h1[0] = list[p][0]; h1[1] = list[p][1]; h2[0] = list[p][2]; h2[1] = list[p][3];
                    uint32_t v1 = eval7(h1), v2 = eval7(h2);
                    score += v1 > v2 ? 1.0 : (v1 == v2 ? 0.5 : 0.0);
                    ++total;
                }
            }
            equity[a * 169 + b] = score / (double)total;
            equity[b * 169 + a] = 1.0 - score / (double)total;
        }
    }
}
