/* The network of a commanded unit for teams of any size, and its PPO gradient.
 *
 * It reads the unit's own state and two lists of any length: the known enemies and the
 * allies. Every entry of a list goes through the same weights. The network keeps the mean
 * and the maximum of each list, so its size and its meaning do not depend on the team size.
 *
 *     entry  = tanh(features * W + b)                    E numbers per enemy or ally
 *     state  = tanh([own, mean and max of both lists] * W + b)            H numbers
 *     scores = state * W + b                             18 orders that need no enemy
 *     score of an enemy = entry . (state * W + b)
 *     value  = state . w + b
 *
 * individual/policy.py holds the same network in PyTorch. Tests compare both.
 * This file is compiled apart from the rules, with faster and less strict arithmetic.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define OWN 27
#define ENEMY 16
#define ALLY 11
#define FIXED 18       /* orders that need no enemy */
#define LONGEST 64     /* entries of a list */
#define HIDDEN 256
#define POOLS 4

/* Weights lie in one array, each matrix with one row per input, followed by its biases. */
typedef struct {
    int h, e, enemy, ally, state, order, query, value, size;
} Plan;

static inline Plan plan(int h) {
    Plan p = {.h = h, .e = h / 2};
    p.ally = p.enemy + (ENEMY + 1) * p.e;
    p.state = p.ally + (ALLY + 1) * p.e;
    p.order = p.state + (OWN + POOLS * p.e + 1) * h;
    p.query = p.order + (h + 1) * FIXED;
    p.value = p.query + (h + 1) * p.e;
    p.size = p.value + h + 1;
    return p;
}

int gmcs_network_size(int hidden) { return plan(hidden).size; }

/* ---- Products of matrices ---- */
#define LANES 16
#define STRIP 256
typedef float V __attribute__((vector_size(4 * LANES), aligned(4)));
#define INLINE static inline __attribute__((always_inline))

/* c[m][n] += a[m][k] * b[k][n] for a few rows and vectors of columns. Entry (i, p) of a lies
 * at a[i * down + p * across], which also covers transposed matrices. */
INLINE void kernel(int m, int vectors, int k, const float *a, long down, long across,
                   const float *b, long next_b, float *c, long next_c) {
    V sum[4][4];
    for (int i = 0; i < m; i++)
        for (int j = 0; j < vectors; j++) sum[i][j] = *(const V *)(c + i * next_c + j * LANES);
    for (int p = 0; p < k; p++)
        for (int i = 0; i < m; i++) {
            float x = a[i * down + p * across];
            for (int j = 0; j < vectors; j++) sum[i][j] += x * *(const V *)(b + p * next_b + j * LANES);
        }
    for (int i = 0; i < m; i++)
        for (int j = 0; j < vectors; j++) *(V *)(c + i * next_c + j * LANES) = sum[i][j];
}

static void multiply(int m, int n, int k, const float *a, long down, long across, const float *b,
                     long next_b, float *c, long next_c) {
    int j = 0;
    for (; j + 2 * LANES <= n; j += 2 * LANES) {
        int i = 0;
        for (; i + 4 <= m; i += 4)
            kernel(4, 2, k, a + i * down, down, across, b + j, next_b, c + i * next_c + j, next_c);
        for (; i < m; i++)
            kernel(1, 2, k, a + i * down, down, across, b + j, next_b, c + i * next_c + j, next_c);
    }
    for (; j + LANES <= n; j += LANES) {
        int i = 0;
        for (; i + 4 <= m; i += 4)
            kernel(4, 1, k, a + i * down, down, across, b + j, next_b, c + i * next_c + j, next_c);
        for (; i < m; i++)
            kernel(1, 1, k, a + i * down, down, across, b + j, next_b, c + i * next_c + j, next_c);
    }
    /* Copy the last columns into whole vectors. */
    for (int p = 0; j < n && p < k; p += STRIP) {
        int depth = k - p < STRIP ? k - p : STRIP, left = n - j;
        float wide[STRIP * LANES], out[4 * LANES];
        memset(wide, 0, sizeof(float) * depth * LANES);
        for (int q = 0; q < depth; q++)
            for (int o = 0; o < left; o++) wide[q * LANES + o] = b[(p + q) * next_b + j + o];
        for (int i = 0; i < m; i += 4) {
            const float *from = a + i * down + p * across;
            memset(out, 0, sizeof out);
            if (i + 4 <= m) kernel(4, 1, depth, from, down, across, wide, LANES, out, LANES);
            else for (int o = 0; i + o < m; o++)
                kernel(1, 1, depth, from + o * down, down, across, wide, LANES, out + o * LANES, LANES);
            for (int o = 0; o < 4 && i + o < m; o++)
                for (int q = 0; q < left; q++) c[(i + o) * next_c + j + q] += out[o * LANES + q];
        }
    }
}

/* out = x * W + b for some rows */
static void layer(int rows, const float *x, int n, const float *w, float *out, int m) {
    for (int i = 0; i < rows; i++) memcpy(out + (long)i * m, w + (long)n * m, sizeof(float) * m);
    multiply(rows, m, n, x, n, 1, w, m, out, m);
}

/* Add the gradient of the weights of a layer from that of its output. */
static void layer_back(int rows, const float *x, int n, const float *d, int m, float *g) {
    for (int i = 0; i < rows; i += 128)
        multiply(n, m, rows - i < 128 ? rows - i : 128, x + (long)i * n, 1, n, d + (long)i * m, m, g, m);
    for (int i = 0; i < rows; i++)
        for (int j = 0; j < m; j++) g[n * m + j] += d[i * m + j];
}

/* The hyperbolic tangent, as a ratio of polynomials exact to a few units of the last place. */
static void squash(float *restrict x, long n) {
    for (long i = 0; i < n; i++) {
        float y = x[i] > 7.9f ? 7.9f : x[i] < -7.9f ? -7.9f : x[i], z = y * y;
        float top = -2.76076847742355e-16f * z + 2.00018790482477e-13f;
        top = top * z - 8.60467152213735e-11f;
        top = top * z + 5.12229709037114e-08f;
        top = top * z + 1.48572235717979e-05f;
        top = top * z + 6.37261928875436e-04f;
        top = top * z + 4.89352455891786e-03f;
        float low = 1.19825839466702e-06f * z + 1.18534705686654e-04f;
        low = low * z + 2.26843463243900e-03f;
        low = low * z + 4.89352518554385e-03f;
        x[i] = y * top / low;
    }
}

/* ---- The network, for a block of choices at a time ---- */
#define BLOCK 64
#define ENTRIES 2048 /* start no new choice beyond this many entries: they then fit in the cache */

typedef struct {
    int rows, total[2], start[2][BLOCK + 1]; /* entries of each choice in both lists */
    float input[BLOCK * (OWN + POOLS * HIDDEN / 2)];
    int top[2][BLOCK * HIDDEN / 2];          /* the entry that holds each maximum */
    float state[BLOCK * HIDDEN], fixed[BLOCK * FIXED], query[BLOCK * HIDDEN / 2], value[BLOCK];
    float *entry[2], *engage;                /* encoded entries, and the score of each enemy */
} Pass;

INLINE void forward(const float *theta, Plan p, const float *own, const float *const *lists,
                    const uint8_t *const *counts, Pass *t) {
    int h = p.h, e = p.e, width = OWN + POOLS * e, rows = t->rows;
    for (int i = 0; i < rows; i++) memcpy(t->input + i * width, own + i * OWN, sizeof(float) * OWN);
    for (int k = 0; k < 2; k++) {
        layer(t->total[k], lists[k], k ? ALLY : ENEMY, theta + (k ? p.ally : p.enemy), t->entry[k], e);
        squash(t->entry[k], (long)t->total[k] * e);
        for (int i = 0; i < rows; i++) {
            float *restrict mean = t->input + i * width + OWN + 2 * k * e, *restrict most = mean + e;
            int *restrict top = t->top[k] + i * e, n = counts[k][i];
            for (int j = 0; j < e; j++) { mean[j] = 0; most[j] = n ? -2 : 0; top[j] = -1; }
            for (int q = t->start[k][i]; q < t->start[k][i + 1]; q++) {
                const float *restrict entry = t->entry[k] + (long)q * e;
                for (int j = 0; j < e; j++) {
                    mean[j] += entry[j];
                    top[j] = entry[j] > most[j] ? q : top[j];
                    most[j] = entry[j] > most[j] ? entry[j] : most[j];
                }
            }
            float share = n ? 1.0f / n : 0;
            for (int j = 0; j < e; j++) mean[j] *= share;
        }
    }
    layer(rows, t->input, width, theta + p.state, t->state, h);
    squash(t->state, (long)rows * h);
    layer(rows, t->state, h, theta + p.order, t->fixed, FIXED);
    layer(rows, t->state, h, theta + p.query, t->query, e);
    layer(rows, t->state, h, theta + p.value, t->value, 1);
    for (int i = 0; i < rows; i++)
        for (int q = t->start[0][i]; q < t->start[0][i + 1]; q++) {
            float sum = 0;
            for (int j = 0; j < e; j++) sum += t->entry[0][(long)q * e + j] * t->query[i * e + j];
            t->engage[q] = sum;
        }
}

/* Gather the scores of one choice and turn them into probabilities. Legal covers the fixed
 * orders. Every enemy can be engaged. Favor is added to the score of the first order. */
INLINE float normalize(const Pass *t, int row, const uint8_t *legal, float favor, float *score,
                       float *chance) {
    int n = FIXED + t->start[0][row + 1] - t->start[0][row];
    float top = -1e30f, total = 0;
    for (int a = 0; a < FIXED; a++)
        score[a] = legal[a] ? t->fixed[row * FIXED + a] + (a ? 0 : favor) : -1e30f;
    memcpy(score + FIXED, t->engage + t->start[0][row], sizeof(float) * (n - FIXED));
    for (int a = 0; a < n; a++) top = score[a] > top ? score[a] : top;
    for (int a = 0; a < n; a++) {
        float x = score[a] - top;
        chance[a] = expf(x > -80 ? x : -80) * (x > -80);
        total += chance[a];
    }
    for (int a = 0; a < n; a++) chance[a] /= total;
    return top + logf(total);
}

/* Fill the probability and score of each order. Return the value and the log total. */
void gmcs_evaluate(const float *theta, int hidden, const float *own, const float *enemies,
                   int enemy_count, const float *allies, int ally_count, const uint8_t *legal,
                   float favor, float *chance, float *score, float *value, float *log_total) {
    Pass t;
    float entry[2][LONGEST * HIDDEN / 2], engage[LONGEST];
    const float *lists[2] = {enemies, allies};
    uint8_t count[2] = {(uint8_t)enemy_count, (uint8_t)ally_count};
    const uint8_t *counts[2] = {&count[0], &count[1]};
    t.rows = 1;
    t.engage = engage;
    for (int k = 0; k < 2; k++) {
        t.entry[k] = entry[k];
        t.start[k][0] = 0;
        t.start[k][1] = t.total[k] = count[k];
    }
    if (hidden == 64) forward(theta, plan(64), own, lists, counts, &t);
    else forward(theta, plan(hidden), own, lists, counts, &t);
    *log_total = normalize(&t, 0, legal, favor, score, chance);
    *value = t.value[0];
}

typedef struct {
    int64_t rows;
    const float *own, *enemies, *allies;         /* list entries follow each other, row by row */
    const uint8_t *enemy_count, *ally_count, *legal, *action;
    const float *favor, *log_prob, *advantage, *target;
} Samples;

typedef struct { /* gradients of the loss with respect to the parts of a pass */
    float state[BLOCK * HIDDEN], input[BLOCK * (OWN + POOLS * HIDDEN / 2)];
    float fixed[BLOCK * FIXED], query[BLOCK * HIDDEN / 2], value[BLOCK];
    float *entry[2], *engage;
} Slope;

/* W transposed, to carry gradients from the output of a layer to its input. */
static void transpose(const float *w, int n, int m, float *out) {
    for (int i = 0; i < n; i++) for (int j = 0; j < m; j++) out[j * n + i] = w[i * m + j];
}

INLINE void gradient(const float *restrict theta, Plan p, const Samples *s, float clip, float scale,
                     float *restrict g, double *loss, Pass *t, Slope *d, float *flipped) {
    int h = p.h, e = p.e, width = OWN + POOLS * e;
    float *order_t = flipped, *query_t = order_t + FIXED * h, *state_t = query_t + e * h;
    transpose(theta + p.order, h, FIXED, order_t);
    transpose(theta + p.query, h, e, query_t);
    transpose(theta + p.state + OWN * h, POOLS * e, h, state_t);
    const float *lists[2] = {s->enemies, s->allies};
    for (int64_t first = 0; first < s->rows; first += t->rows) {
        const uint8_t *counts[2] = {s->enemy_count + first, s->ally_count + first};
        int rows = 0;
        t->start[0][0] = t->start[1][0] = 0;
        while (rows < BLOCK && first + rows < s->rows
               && t->start[0][rows] + t->start[1][rows] < ENTRIES) {
            for (int k = 0; k < 2; k++) t->start[k][rows + 1] = t->start[k][rows] + counts[k][rows];
            rows++;
        }
        t->rows = rows;
        for (int k = 0; k < 2; k++) t->total[k] = t->start[k][rows];
        const float *own = s->own + first * OWN;
        forward(theta, p, own, lists, counts, t);

        for (int i = 0; i < rows; i++) {
            int64_t row = first + i;
            float score[FIXED + LONGEST], chance[FIXED + LONGEST];
            int action = s->action[row], n = counts[0][i];
            float log_total = normalize(t, i, s->legal + row * FIXED, s->favor[row], score, chance);
            float ratio = expf(score[action] - log_total - s->log_prob[row]);
            float gain = s->advantage[row], held = ratio < 1 - clip ? 1 - clip
                                                   : ratio > 1 + clip ? 1 + clip : ratio;
            float error = t->value[i] - s->target[row];
            loss[0] -= ratio * gain < held * gain ? ratio * gain : held * gain;
            loss[1] += error * error;
            /* Beyond the clip, a choice stops pushing its own probability further. */
            float push = ratio == held || ratio * gain < held * gain ? -gain * ratio * scale : 0;
            for (int a = 0; a < FIXED; a++) d->fixed[i * FIXED + a] = -push * chance[a];
            float *restrict engage = d->engage + t->start[0][i];
            for (int a = 0; a < n; a++) engage[a] = -push * chance[FIXED + a];
            *(action < FIXED ? &d->fixed[i * FIXED + action] : &engage[action - FIXED]) += push;
            d->value[i] = error * scale; /* the loss takes half the squared error */
            for (int j = 0; j < h; j++) d->state[i * h + j] = d->value[i] * theta[p.value + j];
            float *restrict query = d->query + i * e;
            for (int j = 0; j < e; j++) query[j] = 0;
            for (int a = 0; a < n; a++) {
                const float *restrict entry = t->entry[0] + (long)(t->start[0][i] + a) * e;
                for (int j = 0; j < e; j++) query[j] += engage[a] * entry[j];
            }
        }
        layer_back(rows, t->state, h, d->fixed, FIXED, g + p.order);
        layer_back(rows, t->state, h, d->query, e, g + p.query);
        layer_back(rows, t->state, h, d->value, 1, g + p.value);
        multiply(rows, h, FIXED, d->fixed, FIXED, 1, order_t, h, d->state, h);
        multiply(rows, h, e, d->query, e, 1, query_t, h, d->state, h);
        for (int i = 0; i < rows * h; i++) d->state[i] *= 1 - t->state[i] * t->state[i];
        layer_back(rows, t->input, width, d->state, h, g + p.state);
        memset(d->input, 0, sizeof(float) * rows * POOLS * e);
        multiply(rows, POOLS * e, h, d->state, h, 1, state_t, POOLS * e, d->input, POOLS * e);
        for (int k = 0; k < 2; k++) {
            for (int i = 0; i < rows; i++) {
                const float *restrict mean = d->input + (i * POOLS + 2 * k) * e;
                const float *restrict most = mean + e, *restrict query = t->query + i * e;
                const int *restrict top = t->top[k] + i * e;
                float share = counts[k][i] ? 1.0f / counts[k][i] : 0;
                for (int q = t->start[k][i]; q < t->start[k][i + 1]; q++) {
                    float *restrict out = d->entry[k] + (long)q * e, engage = k ? 0 : d->engage[q];
                    const float *restrict entry = t->entry[k] + (long)q * e;
                    for (int j = 0; j < e; j++)
                        out[j] = (mean[j] * share + (top[j] == q ? most[j] : 0) + engage * query[j])
                                 * (1 - entry[j] * entry[j]);
                }
            }
            int inputs = k ? ALLY : ENEMY;
            layer_back(t->total[k], lists[k], inputs, d->entry[k], e, g + (k ? p.ally : p.enemy));
            lists[k] += (long)t->total[k] * inputs;
        }
    }
}

/* Add the PPO gradient of some samples, each weighted by scale, to g. Loss receives the sums
 * of the policy losses and of the squared value errors. Return -1 without enough memory. */
int gmcs_gradient(const float *theta, int hidden, const Samples *s, float clip, float scale,
                  float *g, double *loss) {
    Plan p = plan(hidden);
    long entries = ENTRIES + LONGEST, floats = 4 * entries * p.e + 2 * entries;
    float *memory = malloc(sizeof(float) * (floats + p.size));
    Pass *t = malloc(sizeof *t);
    Slope *d = malloc(sizeof *d);
    int failed = !memory || !t || !d;
    if (!failed) {
        for (int k = 0; k < 2; k++) {
            t->entry[k] = memory + k * entries * p.e;
            d->entry[k] = memory + (2 + k) * entries * p.e;
        }
        t->engage = memory + 4 * entries * p.e;
        d->engage = t->engage + entries;
        if (hidden == 64) gradient(theta, plan(64), s, clip, scale, g, loss, t, d, memory + floats);
        else gradient(theta, p, s, clip, scale, g, loss, t, d, memory + floats);
    }
    free(memory);
    free(t);
    free(d);
    return failed ? -1 : 0;
}

int gmcs_samples_size(void) { return (int)sizeof(Samples); }
