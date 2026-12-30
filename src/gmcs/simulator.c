/* The game: rules of revision 11, what each unit knows, scripted policies and networks.
 *
 * docs/game_specification.md describes the rules. tests/test_reference_games.py keeps their
 * exact results, including tie-breaking and the order of the random draws.
 * simulator.py compiles this file for small games, and again for large ones.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef LARGE
#define SIZE_MAX_ 128
#define UNITS 128
typedef unsigned __int128 Bits; /* one bit per column of a map, or per unit */
#else
#define SIZE_MAX_ 64
#define UNITS 64
typedef uint64_t Bits;
#endif
#define CELLS (SIZE_MAX_ * SIZE_MAX_)
#define TYPES 3
#define CHOICES 6
#define ORDERS 48 /* most entries of one choice */
#define GROUPS 4
#define HIDDEN 256
#define WIDTH 1024

enum { TANK, SHIP, DRONE };
enum { IDLE, MOVE, ATTACK, PIVOT };
enum { EXPLORE, ENGAGE, SEARCH, CUE };
enum { PURSUIT, TACTICAL, SQUAD, NETWORK, INDEPENDENT, CENTRALIZED };
enum { RULE, HOLD, TOWARD }; /* then one entry per enemy, move and turn */
enum { FOLLOW, WAIT, ADVANCE, REGROUP, APPROACH, RETREAT };

static const int DR[8] = {-1, -1, 0, 1, 1, 1, 0, -1}, DC[8] = {0, 1, 1, 1, 0, -1, -1, -1};
/* Directions are strings in Python, so queues and ranks order them alphabetically. */
static const int ALPHA[8] = {1, 2, 0, 5, 4, 6, 7, 3}, FROM_ALPHA[8] = {2, 0, 1, 7, 4, 3, 5, 6};

typedef struct {
    double health, damage, period, range, vision, fov, step, points;
} Spec; /* step is the duration of one straight move */

typedef struct { int count, cell[8], dir[8]; double length[8]; } Moves;

typedef struct {
    int size, max_steps, capacity;
    double dt;
    uint8_t cells[CELLS];
    Spec spec[TYPES];
    double dist[SIZE_MAX_][SIZE_MAX_];              /* math.dist by row and column gap */
    double bearing[2 * SIZE_MAX_][2 * SIZE_MAX_];   /* degrees(atan2(dc, -dr)) */
    double sine[8], cosine[8];
    int starts[2], staging[TYPES][2];
    /* Derived below. */
    Moves moves[TYPES][CELLS];
    int radius[TYPES], nearest[TYPES][CELLS];     /* closest cell each type can enter */
    Bits *sees[TYPES], *fires[TYPES];
    uint8_t row[CELLS], col[CELLS];
    /* First directions of the shortest paths to a goal on an empty map, by type, side of the
     * tie-breaking and goal. Each table is computed when a unit first needs it. */
    uint8_t **routes[TYPES][2];
} World;

typedef struct { const float *w1, *b1, *w2, *b2, *w3, *b3; } Net; /* w1 is input-major */

typedef struct {
    int type, team, cell, region, policy, base, hidden, ticks, capacity, lists;
    uint64_t state_hi, state_lo, inc_hi, inc_lo; /* PCG64 */
    Net net;
    const double *prior; /* by number of legal choices: other, first */
} Setup;
/* Capacity is the largest team the unit's network can list. With lists, the network is that
 * of network.c: it takes any team, and its weights all start at net.w1. */

typedef struct {
    double score;
    int ticks, first_contact, first_attack, first_hit, first_legal, episodes, attacked, hit;
    int kinds[4];
    int samples[UNITS], lived[UNITS];
} Result;

static inline int lowest(Bits row) {
    uint64_t low = (uint64_t)row;
    return low ? __builtin_ctzll(low) : 64 + __builtin_ctzll((uint64_t)((unsigned __int128)row >> 64));
}

typedef struct { __uint128_t state, inc; int buffered; uint32_t rest; } Rng;

static uint64_t next64(Rng *r) {
    const __uint128_t multiplier =
        ((__uint128_t)2549297995355413924ULL << 64) | 4865540595714422341ULL;
    r->state = r->state * multiplier + r->inc;
    uint64_t value = (uint64_t)(r->state >> 64) ^ (uint64_t)r->state;
    unsigned turn = (unsigned)(r->state >> 122);
    return (value >> turn) | (value << ((-turn) & 63));
}

static uint32_t next32(Rng *r) {
    if (r->buffered) { r->buffered = 0; return r->rest; }
    uint64_t value = next64(r);
    r->buffered = 1;
    r->rest = (uint32_t)(value >> 32);
    return (uint32_t)value;
}

static double uniform(Rng *r) { return (next64(r) >> 11) * (1.0 / 9007199254740992.0); }

static int below(Rng *r, int count) { /* Generator.integers(count) */
    if (count <= 1) return 0;
    uint32_t n = (uint32_t)count;
    uint64_t product = (uint64_t)next32(r) * n;
    uint32_t low = (uint32_t)product;
    if (low < n) {
        uint32_t threshold = (UINT32_MAX - (n - 1)) % n;
        while (low < threshold) { product = (uint64_t)next32(r) * n; low = (uint32_t)product; }
    }
    return (int)(product >> 32);
}

static int close_to(double a, double b, double tolerance) {
    if (a == b) return 1;
    if (isinf(a) || isinf(b)) return 0;
    double gap = fabs(b - a);
    return gap <= fabs(tolerance * b) || gap <= fabs(tolerance * a);
}

static double wrap(double x) { /* Python's x % 360 */
    double rest = fmod(x, 360.0);
    return rest < 0 ? rest + 360.0 : rest == 0 ? 0.0 : rest;
}

static double gap_of(const World *w, int a, int b) {
    return w->dist[abs(w->row[a] - w->row[b])][abs(w->col[a] - w->col[b])];
}

static int clear_line(const World *w, int origin, int target) {
    int s = w->size, row = origin / s, col = origin % s, r1 = target / s, c1 = target % s;
    int dr = r1 - row, dc = c1 - col, rs = dr > 0 ? 1 : -1, cs = dc > 0 ? 1 : -1;
    int height = abs(dr), width = abs(dc), rows = 0, cols = 0;
#define BLOCKED(r, c) (w->cells[(r) * s + (c)] == 2)
    while (row != r1 || col != c1) {
        int next_row = (2 * rows + 1) * width, next_col = (2 * cols + 1) * height;
        if (next_row == next_col && (BLOCKED(row + rs, col) || BLOCKED(row, col + cs))) return 0;
        if (next_row <= next_col) { row += rs; rows++; }
        if (next_col <= next_row) { col += cs; cols++; }
        if ((row != r1 || col != c1) && BLOCKED(row, col)) return 0;
    }
#undef BLOCKED
    return 1;
}

static Bits *pose(const World *w, Bits *const *table, int type, int cell, int heading) {
    return table[type] + ((size_t)cell * 8 + heading) * (2 * w->radius[type] + 1);
}

static int looks_at(const World *w, Bits *const *table, int type, int cell, int heading,
                    int target) {
    int row = w->row[target] - w->row[cell] + w->radius[type];
    if (row < 0 || row > 2 * w->radius[type]) return 0;
    return pose(w, table, type, cell, heading)[row] >> w->col[target] & 1;
}

static int walkable(const World *w, int type, int row, int col) {
    int s = w->size;
    if (row < 0 || col < 0 || row >= s || col >= s) return 0;
    return type == DRONE || w->cells[row * s + col] == (type == TANK ? 0 : 1);
}

int gmcs_world_size(void) { return (int)sizeof(World); }
int gmcs_setup_size(void) { return (int)sizeof(Setup); }
int gmcs_result_size(void) { return (int)sizeof(Result); }

void gmcs_free(World *w) {
    int n = w->size * w->size;
    for (int t = 0; t < TYPES; t++) {
        for (int side = 0; side < 2; side++) {
            for (int goal = 0; w->routes[t][side] && goal < n; goal++) free(w->routes[t][side][goal]);
            free(w->routes[t][side]);
            w->routes[t][side] = 0;
        }
        free(w->sees[t]);
        free(w->fires[t]);
        w->sees[t] = w->fires[t] = 0;
    }
}

int gmcs_prepare(World *w) {
    int s = w->size, n = s * s;
    double diagonal = sqrt(2.0);
    for (int cell = 0; cell < n; cell++) {
        w->row[cell] = (uint8_t)(cell / s);
        w->col[cell] = (uint8_t)(cell % s);
    }
    for (int t = 0; t < TYPES; t++) {
        const Spec *spec = &w->spec[t];
        int reach = (int)floor(spec->vision), radius = reach < s ? reach : s - 1;
        int rows = 2 * radius + 1;
        w->radius[t] = radius;
        w->sees[t] = calloc((size_t)n * 8 * rows, sizeof(Bits));
        w->fires[t] = calloc((size_t)n * 8 * rows, sizeof(Bits));
        for (int side = 0; side < 2; side++) w->routes[t][side] = calloc((size_t)n, sizeof(uint8_t *));
        if (!w->sees[t] || !w->fires[t] || !w->routes[t][0] || !w->routes[t][1]) return -1;
        for (int cell = 0; cell < n; cell++) {
            int row = cell / s, col = cell % s, close = walkable(w, t, row, col) ? cell : -1;
            for (int i = 0; i < n && close != cell; i++)
                if (walkable(w, t, w->row[i], w->col[i])
                    && (close < 0 || gap_of(w, i, cell) < gap_of(w, close, cell))) close = i;
            w->nearest[t][cell] = close;
            Moves *m = &w->moves[t][cell];
            m->count = 0;
            for (int d = 0; d < 8; d++) {
                int r = row + DR[d], c = col + DC[d], bend = DR[d] && DC[d];
                if (!walkable(w, t, r, c)) continue;
                if (bend && (!walkable(w, t, r, col) || !walkable(w, t, row, c))) continue;
                m->cell[m->count] = r * s + c;
                m->dir[m->count] = d;
                m->length[m->count++] = bend ? diagonal : 1.0;
            }
            for (int r = row - radius; r <= row + radius; r++)
                for (int c = col - radius; c <= col + radius; c++) {
                    if (r < 0 || c < 0 || r >= s || c >= s) continue;
                    double far = w->dist[abs(r - row)][abs(c - col)];
                    if (far > spec->vision) continue;
                    if (t != DRONE && !clear_line(w, cell, r * s + c)) continue;
                    double bearing = w->bearing[r - row + SIZE_MAX_][c - col + SIZE_MAX_];
                    for (int h = 0; h < 8; h++) {
                        double angle = fabs(wrap(bearing - h * 45 + 180) - 180);
                        double limit = spec->fov / 2;
                        if ((r != row || c != col) && spec->fov < 360 && angle > limit
                            && !close_to(angle, limit, 1e-12)) continue;
                        pose(w, w->sees, t, cell, h)[r - row + radius] |= (Bits)1 << c;
                        if (far <= spec->range)
                            pose(w, w->fires, t, cell, h)[r - row + radius] |= (Bits)1 << c;
                    }
                }
        }
    }
    return 0;
}

/* ---- Priority queue ordered by cost, then by key ---- */
typedef struct { double cost; int key; } Item;
typedef struct { int count; Item item[CELLS * 8 * 4]; } Queue; /* kept last in a match */

static inline int before(Item a, Item b) {
    return a.cost < b.cost || (a.cost == b.cost && a.key < b.key);
}

static inline void push(Queue *q, double cost, int key) {
    int i = q->count++;
    Item item = {cost, key};
    while (i) {
        int parent = (i - 1) / 2;
        if (!before(item, q->item[parent])) break;
        q->item[i] = q->item[parent];
        i = parent;
    }
    q->item[i] = item;
}

static inline Item pop(Queue *q) {
    Item top = q->item[0], last = q->item[--q->count];
    int i = 0;
    for (;;) {
        int child = 2 * i + 1;
        if (child >= q->count) break;
        if (child + 1 < q->count && before(q->item[child + 1], q->item[child])) child++;
        if (!before(q->item[child], last)) break;
        q->item[i] = q->item[child];
        i = child;
    }
    q->item[i] = last;
    return top;
}

/* ---- One match ---- */
typedef struct { int kind, arg; } Act;

typedef struct {
    int type, team, cell, heading, alive, region, cue;
    double health, attack_cooldown, move_cooldown;
} Unit;

typedef struct {
    int seen[CELLS];
    int target, intent, waypoint, search_cell, search_until, cue, from, from_tick, blocked, avoid;
    int maneuver, maneuver_end, saw_enemy, order; /* order is the last network choice */
} Mind;

typedef struct { int tick, cell, heading; double health; } Sighting;

typedef struct { double far; int id; const Sighting *seen; } Known; /* one unit in a list */

/* What one unit is authorized to use this tick. */
typedef struct {
    int id, allies, enemies, targets, ally[UNITS], enemy[UNITS], target[UNITS];
    int can_move;
    Bits busy[SIZE_MAX_];
    const Bits *sight;
} View;

typedef struct {
    const World *w;
    int count, tick;
    Unit unit[UNITS];
    Mind mind[UNITS];
    Rng rng[UNITS], world_rng;
    Sighting memory[UNITS][UNITS];
    int group[GROUPS][CELLS];
    double reach[CELLS], best[CELLS * 8];
    int touched[CELLS], touches;                  /* cells with a finite reach, or -1 */
    Bits near[SIZE_MAX_];                         /* cells within range of a pursued enemy */
    int stamp[CELLS * 8], opened[CELLS], led[CELLS], call;
    View view[UNITS];
    int played[UNITS];
    Known shared[2][UNITS];                       /* enemies known to a whole team this tick */
    int shared_count[2];                          /* or -1 before they are gathered */
    Item leader[CELLS];
    Queue queue;
} Game;

static inline int marked(const World *w, const Bits *rows, int cell) {
    return rows[w->row[cell]] >> w->col[cell] & 1;
}

static int in_sight(const World *w, const Unit *u, const View *v, int cell) {
    int row = w->row[cell] - w->row[u->cell] + w->radius[u->type];
    return row >= 0 && row <= 2 * w->radius[u->type] && (v->sight[row] >> w->col[cell] & 1);
}

static int ready(double cooldown, double dt) {
    return cooldown < dt && !close_to(cooldown, dt, 1e-12);
}

static void observe(Game *g, int id, View *v) {
    const World *w = g->w;
    const Unit *u = &g->unit[id];
    v->id = id;
    v->allies = v->enemies = v->targets = 0;
    memset(v->busy, 0, sizeof(Bits) * w->size);
    v->sight = pose(w, w->sees, u->type, u->cell, u->heading);
    int loaded = ready(u->attack_cooldown, w->dt);
    for (int i = 0; i < g->count; i++) {
        const Unit *o = &g->unit[i];
        if (i == id || !o->alive || !in_sight(w, u, v, o->cell)) continue;
        g->memory[id][i] = (Sighting){g->tick, o->cell, o->heading, o->health};
        v->busy[w->row[o->cell]] |= (Bits)1 << w->col[o->cell];
        if (o->team == u->team) v->ally[v->allies++] = i;
        else {
            v->enemy[v->enemies++] = i;
            if (loaded && looks_at(w, w->fires, u->type, u->cell, u->heading, o->cell))
                v->target[v->targets++] = i;
        }
    }
    v->can_move = ready(u->move_cooldown, w->dt);
}

/* The length of the shortest path between two cells if nothing stood in between. */
static inline double at_least(const World *w, int a, int b) {
    int rows = abs(w->row[a] - w->row[b]), cols = abs(w->col[a] - w->col[b]);
    return rows > cols ? rows + 0.41421356 * cols : cols + 0.41421356 * rows;
}

/* Shortest distances from the goals. Every step costs at least one, so cells whose distances
 * share a whole part cannot improve each other: each group is final when its turn comes.
 * With a stop cell, only the distances below its own are complete, and cells that cannot lie
 * on a path to it within the limit are left out. */
static void spread(Game *g, int type, const Bits *busy, const int *goals, int count,
                   int stop, double limit) {
    const World *w = g->w;
    double *reach = g->reach;
    int (*group)[CELLS] = g->group, sizes[GROUPS] = {0}, waiting = count;
    int *touched = g->touched, total = g->touches;
    if (total < 0) for (int i = 0; i < CELLS; i++) reach[i] = INFINITY;
    else for (int i = 0; i < total; i++) reach[touched[i]] = INFINITY;
    total = 0;
    for (int i = 0; i < count; i++) {
        reach[goals[i]] = 0;
        group[0][sizes[0]++] = touched[total++] = goals[i];
    }
    g->touches = total;
    for (int now = 0; waiting; now++) {
        int k = now % GROUPS, size = sizes[k];
        if (stop >= 0 && reach[stop] < now + 1) return;
        sizes[k] = 0;
        waiting -= size;
        for (int i = 0; i < size; i++) {
            int from = group[k][i];
            double base = reach[from];
            if (base < now) continue; /* It was reached earlier by a shorter path. */
            const Moves *m = &w->moves[type][from];
            for (int e = 0; e < m->count; e++) {
                double cost = base + m->length[e];
                int cell = m->cell[e];
                if (cost < reach[cell] && cost + (stop < 0 ? 0 : at_least(w, cell, stop)) <= limit
                    && !marked(w, busy, cell)) {
                    int next = (int)cost % GROUPS;
                    if (isinf(reach[cell])) touched[g->touches++] = cell;
                    /* A cell already waiting in this group only needs its new distance. */
                    if (isinf(reach[cell]) || (int)reach[cell] != (int)cost) {
                        group[next][sizes[next]++] = cell;
                        waiting++;
                    }
                    reach[cell] = cost;
                }
            }
        }
    }
}

/* The first direction of a shortest path from a cell, given the distances to the goal.
 * Side sets the order of the directions, which breaks ties. */
static int downhill(const Game *g, int type, int side, int cell) {
    const Moves *m = &g->w->moves[type][cell];
    double here = g->reach[cell], best_cost = INFINITY;
    int best = -1, start = 0;
    if (isinf(here)) return -1;
    /* Moves are stored by direction. Side 0 starts from the south. */
    while (!side && start < m->count && m->dir[start] < 4) start++;
    for (int k = 0; k < m->count; k++) {
        int i = start + k < m->count ? start + k : start + k - m->count;
        double left = g->reach[m->cell[i]], cost = m->length[i] + left;
        if (left < here && cost < best_cost && !close_to(cost, best_cost, 1e-9)) {
            best = m->dir[i];
            best_cost = cost;
        }
    }
    return best;
}

/* The table of first directions to a goal on an empty map, with 8 where there is none. */
static const uint8_t *route(Game *g, int type, int side, int goal) {
    const World *w = g->w;
    uint8_t **place = &w->routes[type][side][goal], *found = __atomic_load_n(place, __ATOMIC_ACQUIRE);
    if (found) return found;
    int n = w->size * w->size;
    const Bits empty[SIZE_MAX_] = {0};
    spread(g, type, empty, &goal, 1, -1, INFINITY);
    /* The other side needs the same distances. */
    for (int other = 0; other < 2; other++) {
        uint8_t *table = malloc((size_t)n), *none = 0;
        if (!table) return 0;
        for (int cell = 0; cell < n; cell++) {
            int d = downhill(g, type, other, cell);
            table[cell] = d < 0 ? 8 : (uint8_t)d;
        }
        /* Matches played at the same time share the world. The first table stays. */
        if (!__atomic_compare_exchange_n(&w->routes[type][other][goal], &none, table, 0,
                                         __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) free(table);
    }
    return __atomic_load_n(place, __ATOMIC_ACQUIRE);
}

static int shortest_move(Game *g, const View *v, int goal) {
    const World *w = g->w;
    const Unit *u = &g->unit[v->id];
    if (!v->can_move || !walkable(w, u->type, w->row[goal], w->col[goal])) return -1;
    int goals[8], count = 0;
    double limit = INFINITY;
    if (!marked(w, v->busy, goal)) {
        /* A path of the empty map that meets no unit in sight stays the shortest. */
        const uint8_t *table = route(g, u->type, u->region, goal);
        int cell = u->cell, blocked = 0;
        double length = 0;
        while (table && cell != goal && table[cell] < 8) {
            int d = table[cell];
            cell += DR[d] * w->size + DC[d];
            length += DR[d] && DC[d] ? sqrt(2.0) : 1.0;
            blocked |= marked(w, v->busy, cell);
        }
        if (table && cell != goal) return -1;
        if (table && !blocked) return cell == u->cell ? -1 : table[u->cell];
        if (table) limit = length + 3;
        goals[count++] = goal;
    } else {
        const Moves *m = &w->moves[u->type][goal];
        for (int i = 0; i < m->count; i++)
            if (!marked(w, v->busy, m->cell[i])) goals[count++] = m->cell[i];
    }
    /* Try short detours first. Beyond them, search the whole map. */
    if (!isinf(limit)) spread(g, u->type, v->busy, goals, count, u->cell, limit);
    if (isinf(limit) || isinf(g->reach[u->cell]))
        spread(g, u->type, v->busy, goals, count, u->cell, INFINITY);
    return downhill(g, u->type, u->region, u->cell);
}

static double exposure(const Game *g, const View *v, int cell) {
    double total = 0;
    for (int i = 0; i < v->enemies; i++) {
        const Unit *e = &g->unit[v->enemy[i]];
        if (looks_at(g->w, g->w->fires, e->type, e->cell, e->heading, cell))
            total += g->w->spec[e->type].damage;
    }
    return total;
}

static int can_hit(const Game *g, int type, int cell, int alpha, const int *enemies, int count) {
    if (!marked(g->w, g->near, cell)) return 0;
    for (int i = 0; i < count; i++)
        if (looks_at(g->w, g->w->fires, type, cell, FROM_ALPHA[alpha], g->unit[enemies[i]].cell))
            return 1;
    return 0;
}

/* Queue an arrival only if it can fire, or if it would be the first visit of its cell. */
static void offer(Game *g, int type, int cell, int alpha, int first, double cost,
                  const int *enemies, int count) {
    Item item = {cost, cell * 64 + alpha * 8 + first};
    int leads = g->led[cell] != g->call || before(item, g->leader[cell]);
    if (leads) { g->led[cell] = g->call; g->leader[cell] = item; }
    if (leads || can_hit(g, type, cell, alpha, enemies, count)) push(&g->queue, cost, item.key);
}

/* Rank firing cells by exposure and distance when ranked, otherwise take the first. */
static int pursue(Game *g, const View *v, const int *enemies, int count, int ranked) {
    const World *w = g->w;
    const Unit *u = &g->unit[v->id];
    if (!v->can_move) return -1;
    Queue *q = &g->queue;
    q->count = 0;
    int call = ++g->call, range = (int)w->spec[u->type].range, last = w->size - 1;
    memset(g->near, 0, sizeof(Bits) * w->size);
    for (int i = 0; i < count; i++) {
        int row = w->row[g->unit[enemies[i]].cell], col = w->col[g->unit[enemies[i]].cell];
        Bits columns = (((Bits)2 << (2 * range)) - 1);
        columns = col >= range ? columns << (col - range) : columns >> (range - col);
        for (int y = row > range ? row - range : 0; y <= row + range && y <= last; y++)
            g->near[y] |= columns;
    }
    const Moves *m = &w->moves[u->type][u->cell];
    for (int i = 0; i < m->count; i++) {
        if (marked(w, v->busy, m->cell[i])) continue;
        int a = ALPHA[m->dir[i]];
        g->best[m->cell[i] * 8 + a] = m->length[i];
        g->stamp[m->cell[i] * 8 + a] = call;
        offer(g, u->type, m->cell[i], a, a, m->length[i], enemies, count);
    }
    double first_cost = -1, top[3] = {0, 0, 0};
    int preferred = -1;
    while (q->count) {
        Item item = pop(q);
        int cell = item.key / 64, a = item.key / 8 % 8, first = item.key % 8;
        if (first_cost >= 0 && item.cost > first_cost + 2) break;
        if (item.cost > g->best[cell * 8 + a]) continue;
        if (can_hit(g, u->type, cell, a, enemies, count)) {
            if (!ranked) return FROM_ALPHA[first];
            if (first_cost < 0) first_cost = item.cost;
            double near = INFINITY;
            for (int i = 0; i < count; i++) {
                double far = gap_of(w, cell, g->unit[enemies[i]].cell);
                if (far < near) near = far;
            }
            double option[3] = {exposure(g, v, cell), -near, item.cost};
            int better = preferred < 0;
            for (int i = 0; i < 3 && !better; i++) {
                if (option[i] < top[i]) better = 1;
                else if (option[i] > top[i]) break;
                else if (i == 2) better = first < preferred;
            }
            if (better) { memcpy(top, option, sizeof top); preferred = first; }
        }
        /* Costs never decrease, so only the first visit of a cell can improve its neighbors. */
        if (g->opened[cell] == call) continue;
        g->opened[cell] = call;
        m = &w->moves[u->type][cell];
        for (int i = 0; i < m->count; i++) {
            if (marked(w, v->busy, m->cell[i])) continue;
            double cost = item.cost + m->length[i];
            if (first_cost >= 0 && cost > first_cost + 2) continue;
            int next = ALPHA[m->dir[i]];
            int state = m->cell[i] * 8 + next;
            if (g->stamp[state] == call && cost >= g->best[state]) continue;
            g->stamp[state] = call;
            g->best[state] = cost;
            offer(g, u->type, m->cell[i], next, first, cost, enemies, count);
        }
    }
    return preferred < 0 ? -1 : FROM_ALPHA[preferred];
}

static int relocate(Game *g, const View *v, double danger, int lethal) {
    const World *w = g->w;
    const Unit *u = &g->unit[v->id];
    if (!v->can_move) return -1;
    const Moves *m = &w->moves[u->type][u->cell];
    int best = -1;
    double top[4];
    for (int i = 0; i < m->count; i++) {
        if (marked(w, v->busy, m->cell[i])) continue;
        double risk = exposure(g, v, m->cell[i]);
        int keeps = 0;
        for (int k = 0; k < v->enemies && !keeps; k++)
            keeps = looks_at(w, w->fires, u->type, m->cell[i], m->dir[i],
                             g->unit[v->enemy[k]].cell);
        if (!(risk < danger && (lethal || keeps))) continue;
        double key[4] = {risk >= u->health, !keeps, risk, m->length[i]};
        int better = best < 0;
        for (int k = 0; k < 4 && !better; k++) {
            if (key[k] < top[k]) better = 1;
            else if (key[k] > top[k]) break;
        }
        if (better) { memcpy(top, key, sizeof top); best = m->dir[i]; }
    }
    return best;
}

static int pick_waypoint(Game *g, const View *v, int search_cell, Rng *rng) {
    const World *w = g->w;
    const Unit *u = &g->unit[v->id];
    const Mind *mind = &g->mind[v->id];
    int s = w->size, origin = u->cell;
    double vision = w->spec[u->type].vision;
    spread(g, u->type, v->busy, &origin, 1, -1, 2 * vision > 2 ? 2 * vision : 2);
    int radius = (int)(vision / 2) > 1 ? (int)(vision / 2) : 1;
    int center = w->starts[u->region], unseen = mind->seen[center] < 0, best = -1;
    double top[4] = {0, 0, 0, 0};
    /* Every step costs at least one, so the reachable cells lie in a square. */
    int span = (int)(2 * vision > 2 ? 2 * vision : 2), row = w->row[origin], col = w->col[origin];
    int last_row = row + span < s ? row + span : s - 1, last_col = col + span < s ? col + span : s - 1;
    for (int y = row > span ? row - span : 0; y <= last_row; y++)
    for (int cell = y * s + (col > span ? col - span : 0); cell <= y * s + last_col; cell++) {
        if (isinf(g->reach[cell]) || cell == origin || cell == mind->avoid) continue;
        if (search_cell >= 0 && gap_of(w, cell, search_cell) > vision) continue;
        static const int ROW[5] = {0, -1, 1, 0, 0}, COL[5] = {0, 0, 0, -1, 1};
        double fresh = 0;
        for (int i = 0; i < 5; i++) {
            int r = y + ROW[i] * radius, c = w->col[cell] + COL[i] * radius;
            if (r < 0 || c < 0 || r >= s || c >= s) continue;
            int seen = mind->seen[r * s + c];
            double age = (g->tick - seen) / 64.0;
            fresh += seen < 0 ? 1.0 : age < 0.5 ? age : 0.5;
        }
        double key[4];
        if (search_cell >= 0) {
            key[0] = -gap_of(w, cell, search_cell);
            key[1] = fresh;
            key[2] = -g->reach[cell];
        } else {
            int crowded = 0;
            for (int i = 0; i < v->allies; i++)
                crowded += gap_of(w, cell, g->unit[v->ally[i]].cell) < radius;
            double progress = unseen
                ? (gap_of(w, origin, center) - gap_of(w, cell, center)) / radius : 0;
            key[0] = fresh + progress - crowded;
            key[1] = -g->reach[cell];
            key[2] = 0;
        }
        key[3] = uniform(rng);
        int better = best < 0;
        for (int k = 0; k < 4 && !better; k++) {
            if (key[k] > top[k]) better = 1;
            else if (key[k] < top[k]) break;
        }
        if (better) { memcpy(top, key, sizeof top); best = cell; }
    }
    return best;
}

static Act navigate(Game *g, const View *v, int intent, int search_cell, Rng *rng) {
    Mind *mind = &g->mind[v->id];
    const Unit *u = &g->unit[v->id];
    if (intent != mind->intent || search_cell != mind->search_cell) {
        mind->intent = intent;
        mind->search_cell = search_cell;
        mind->waypoint = mind->avoid = -1;
        mind->blocked = 0;
    }
    if (mind->waypoint == u->cell) mind->waypoint = -1;
    if (!v->can_move || !g->w->moves[u->type][u->cell].count) return (Act){IDLE, 0};
    if (mind->blocked >= 2) {
        mind->avoid = mind->waypoint;
        mind->waypoint = -1;
        mind->blocked = 0;
    }
    if (mind->waypoint < 0) mind->waypoint = pick_waypoint(g, v, search_cell, rng);
    if (mind->waypoint < 0) return (Act){IDLE, 0};
    int d = shortest_move(g, v, mind->waypoint);
    if (d < 0) { mind->blocked++; return (Act){IDLE, 0}; }
    return (Act){MOVE, d};
}

static Act search(Game *g, const View *v, int remembered, Rng *rng) {
    const World *w = g->w;
    Mind *mind = &g->mind[v->id];
    const Unit *u = &g->unit[v->id];
    int s = w->size;
    if (remembered >= 0) {
        const Sighting *m = &g->memory[v->id][remembered];
        if (!in_sight(w, u, v, m->cell)) {
            mind->search_until = m->tick + 8;
            return navigate(g, v, SEARCH, m->cell, rng);
        }
    }
    if (u->cue >= 0) {
        int row = u->cell / s, col = u->cell % s, steps = (int)(w->spec[u->type].vision / 2);
        for (int i = 0; i < (steps > 1 ? steps : 1); i++) {
            int r = row + DR[u->cue], c = col + DC[u->cue];
            if (r >= 0 && c >= 0 && r < s && c < s) { row = r; col = c; }
        }
        int continuing = mind->intent == CUE && mind->search_until >= g->tick
                         && mind->cue == u->cue;
        mind->search_until = g->tick + 4;
        mind->cue = u->cue;
        if (!continuing) {
            mind->intent = CUE;
            mind->search_cell = row * s + col;
            mind->waypoint = -1;
            double angle = fabs(wrap((u->cue - u->heading) * 45 + 180) - 180);
            if (angle > w->spec[u->type].fov / 2 && u->type != DRONE) return (Act){PIVOT, u->cue};
        }
    }
    if (mind->intent == CUE && mind->search_until >= g->tick)
        return navigate(g, v, CUE, mind->search_cell, rng);
    return navigate(g, v, EXPLORE, -1, rng);
}

static Act tactical(Game *g, const View *v, Rng *rng) {
    const World *w = g->w;
    Mind *mind = &g->mind[v->id];
    const Unit *u = &g->unit[v->id];
    const Spec *spec = &w->spec[u->type];
    int best = -1;
    double top[3] = {0, 0, 0};
    for (int i = 0; i < v->targets; i++) {
        int id = v->target[i];
        const Unit *e = &g->unit[id];
        if (e->health > spec->damage) continue;
        double key[3] = {w->spec[e->type].points, id == mind->target, -gap_of(w, u->cell, e->cell)};
        int better = best < 0;
        for (int k = 0; k < 3 && !better; k++) {
            if (key[k] > top[k]) better = 1;
            else if (key[k] < top[k]) break;
        }
        if (better) { memcpy(top, key, sizeof top); best = id; }
    }
    if (best >= 0) { mind->target = best; return (Act){ATTACK, best}; }
    if (v->enemies) {
        if (mind->intent != ENGAGE) {
            mind->intent = ENGAGE;
            mind->waypoint = -1;
            mind->blocked = 0;
        }
        double danger = exposure(g, v, u->cell);
        if (danger >= u->health) {
            int d = relocate(g, v, danger, 1);
            if (d >= 0) return (Act){MOVE, d};
        }
        /* The current target first, then the nearest. */
        const int *choices = v->targets ? v->target : v->enemy;
        int count = v->targets ? v->targets : v->enemies, target = -1, in_range = 0;
        for (int i = 0; i < count; i++) if (choices[i] == mind->target) target = choices[i];
        int keeps = target >= 0;
        for (int i = 0; i < count && !keeps; i++)
            if (target < 0 || gap_of(w, u->cell, g->unit[choices[i]].cell)
                              < gap_of(w, u->cell, g->unit[target].cell)) target = choices[i];
        mind->target = target;
        if (v->targets) return (Act){ATTACK, target};
        for (int i = 0; i < v->enemies; i++)
            in_range |= gap_of(w, u->cell, g->unit[v->enemy[i]].cell) <= spec->range;
        int d;
        if (in_range) d = danger != 0 ? relocate(g, v, danger, 0) : -1;
        else {
            d = pursue(g, v, &target, 1, 1);
            if (d < 0 && v->enemies > 1) d = pursue(g, v, v->enemy, v->enemies, 1);
        }
        return d < 0 ? (Act){IDLE, 0} : (Act){MOVE, d};
    }
    int recent = -1;
    for (int i = 0; i < g->count; i++) {
        const Sighting *m = &g->memory[v->id][i];
        if (g->unit[i].team == u->team || m->tick < 0 || g->tick - m->tick > 8) continue;
        if (recent < 0) { recent = i; continue; }
        const Sighting *r = &g->memory[v->id][recent];
        int mine = i == mind->target, theirs = recent == mind->target;
        if (mine > theirs || (mine == theirs && m->tick > r->tick)) recent = i;
    }
    return search(g, v, recent, rng);
}

static int nearest_step(const Game *g, const View *v, const int *ids, int count, int away) {
    const World *w = g->w;
    const Unit *u = &g->unit[v->id];
    if (!count || !v->can_move) return -1;
    int target = -1;
    for (int i = 0; i < count; i++) {
        int cell = g->unit[ids[i]].cell;
        double a = gap_of(w, cell, u->cell), b = target < 0 ? INFINITY : gap_of(w, target, u->cell);
        if (a < b || (a == b && cell < target)) target = cell;
    }
    double sign = away ? -1 : 1, best = sign * gap_of(w, u->cell, target);
    const Moves *m = &w->moves[u->type][u->cell];
    int step = -1;
    for (int i = 0; i < m->count; i++) {
        double value = sign * gap_of(w, m->cell[i], target);
        if (value < best) { best = value; step = m->dir[i]; }
    }
    return step;
}

/* Remember when each cell was last in sight. The scripted policies explore from it. */
static void remember_sight(Game *g, const View *v) {
    const World *w = g->w;
    const Unit *u = &g->unit[v->id];
    Mind *mind = &g->mind[v->id];
    int radius = w->radius[u->type], top = u->cell / w->size - radius;
    for (int r = 0; r <= 2 * radius; r++)
        for (Bits row = v->sight[r]; row; row &= row - 1)
            mind->seen[(top + r) * w->size + lowest(row)] = g->tick;
}

static Act scripted(Game *g, const View *v, int base, Rng *rng) {
    const World *w = g->w;
    Mind *mind = &g->mind[v->id];
    const Unit *u = &g->unit[v->id];
    remember_sight(g, v);
    if (mind->from >= 0 && g->tick > mind->from_tick)
        mind->blocked = mind->from == u->cell ? mind->blocked + 1 : 0;
    mind->from = -1;
    Act act = tactical(g, v, rng);
    if (base == SQUAD && act.kind != ATTACK) {
        int d = -1;
        if (u->type == DRONE && u->attack_cooldown > 0) d = nearest_step(g, v, v->enemy, v->enemies, 1);
        else if (u->type == TANK) {
            int far = 1;
            for (int i = 0; i < v->enemies; i++)
                far &= gap_of(w, u->cell, g->unit[v->enemy[i]].cell) > w->spec[TANK].range;
            if (far) d = nearest_step(g, v, v->enemy, v->enemies, 0);
        }
        if (d >= 0) act = (Act){MOVE, d};
    }
    if (act.kind == MOVE) { mind->from = u->cell; mind->from_tick = g->tick; }
    return act;
}

static Act pursuit(Game *g, const View *v, Rng *rng) {
    const World *w = g->w;
    const Unit *u = &g->unit[v->id];
    if (v->targets) return (Act){ATTACK, v->target[below(rng, v->targets)]};
    if (u->cue >= 0 && u->type != DRONE) {
        double angle = fabs(wrap((u->cue - u->heading) * 45 + 180) - 180);
        if (angle > w->spec[u->type].fov / 2) return (Act){PIVOT, u->cue};
    }
    if (v->enemies) {
        for (int i = 0; i < v->enemies; i++)
            if (gap_of(w, u->cell, g->unit[v->enemy[i]].cell) <= w->spec[u->type].range)
                return (Act){IDLE, 0};
        int d = pursue(g, v, v->enemy, v->enemies, 0);
        return d < 0 ? (Act){IDLE, 0} : (Act){MOVE, d};
    }
    const Moves *m = &w->moves[u->type][u->cell];
    if (!v->can_move || !m->count) return (Act){IDLE, 0};
    return (Act){MOVE, m->dir[below(rng, m->count)]};
}

static void encode(const Game *g, const View *v, int capacity, float *x) {
    const World *w = g->w;
    const Unit *u = &g->unit[v->id];
    int s = w->size, row = u->cell / s, col = u->cell % s, k = 0, counts[TYPES] = {0}, slots = 0;
    double size = s;
    /* A network made for smaller teams keeps the enemies last seen nearest to the unit. */
    int near[UNITS], keep[UNITS] = {0}, known = 0;
    double far[UNITS];
    for (int i = 0; i < g->count; i++) {
        const Sighting *seen = &g->memory[v->id][i];
        if (g->unit[i].team == u->team || seen->tick < 0) continue;
        double gap = gap_of(w, seen->cell, u->cell);
        int at = known++;
        for (; at && far[at - 1] > gap; at--) { far[at] = far[at - 1]; near[at] = near[at - 1]; }
        far[at] = gap;
        near[at] = i;
    }
    for (int i = 0; i < known && i < capacity; i++) keep[near[i]] = 1;
#define PUT(value) x[k++] = (float)(value)
    for (int i = 0; i < g->count; i++) counts[g->unit[i].type] += g->unit[i].team != u->team;
    PUT(row / size); PUT(col / size); PUT(u->health / w->spec[u->type].health);
    PUT(w->sine[u->heading]); PUT(w->cosine[u->heading]);
    PUT(u->attack_cooldown); PUT(u->move_cooldown);
    for (int t = 0; t < TYPES; t++) PUT((double)counts[t] / w->capacity);
    const Moves *m = &w->moves[u->type][u->cell];
    for (int d = 0, i = 0; d < 8; d++) {
        int r = row + DR[d], c = col + DC[d], cell = r * s + c;
        int inside = r >= 0 && c >= 0 && r < s && c < s, terrain = inside ? w->cells[cell] : -1;
        int open = i < m->count && m->dir[i] == d;
        i += open;
        PUT(inside); PUT(terrain == 0); PUT(terrain == 1); PUT(terrain == 2);
        PUT(inside && in_sight(w, u, v, cell));
        PUT(inside && marked(w, v->busy, cell));
        PUT(open && v->can_move);
    }
    for (int i = 0, t = 0; i < g->count; i++) {
        const Sighting *seen = &g->memory[v->id][i];
        if (g->unit[i].team == u->team || seen->tick < 0) continue;
        double age = g->tick - seen->tick;
        int legal = t < v->targets && v->target[t] == i;
        t += legal;
        if (!keep[i]) continue;
        slots++;
        PUT(1); PUT(age == 0); PUT(age / (1 + age));
        PUT((seen->cell / s - row) / size); PUT((seen->cell % s - col) / size);
        PUT(seen->health / (1 + seen->health));
        for (int t2 = 0; t2 < TYPES; t2++) PUT(g->unit[i].type == t2);
        PUT(legal);
    }
    for (int i = 0; i < 10 * (capacity - slots); i++) PUT(0);
    PUT(u->cue < 0);
    for (int d = 0; d < 8; d++) PUT(u->cue == d);
    PUT(0); PUT(0); PUT(0);
#undef PUT
}

static int choose(const Setup *setup, int choices, const float *x, int width, const uint8_t *legal,
                  const float *prior, Rng *rng, float *log_prob, float *value) {
    const Net *net = &setup->net;
    float hidden[HIDDEN], logits[ORDERS], top = -INFINITY, total = 0;
    int h = setup->hidden, last = 0;
    memcpy(hidden, net->b1, sizeof(float) * h);
    for (int i = 0; i < width; i++) {
        float xi = x[i];
        if (xi == 0) continue;
        const float *row = net->w1 + (size_t)i * h;
        for (int j = 0; j < h; j++) hidden[j] += row[j] * xi;
    }
    for (int j = 0; j < h; j++) hidden[j] = tanhf(hidden[j]);
    for (int a = 0; a < choices; a++) {
        logits[a] = -INFINITY;
        if (!legal[a]) continue;
        float sum = net->b2[a];
        for (int j = 0; j < h; j++) sum += net->w2[a * h + j] * hidden[j];
        logits[a] = sum + prior[a];
        if (logits[a] > top) top = logits[a];
        last = a;
    }
    *value = net->b3[0];
    for (int j = 0; j < h; j++) *value += net->w3[j] * hidden[j];
    for (int a = 0; a < choices; a++) if (legal[a]) total += expf(logits[a] - top);
    double p[ORDERS], sum = 0, cumulative = 0;
    for (int a = 0; a < choices; a++) {
        logits[a] = legal[a] ? logits[a] - top - logf(total) : -INFINITY;
        p[a] = legal[a] ? (double)expf(logits[a]) : 0;
        sum += p[a];
    }
    for (int a = 0; a < choices; a++) { cumulative += p[a] / sum; p[a] = cumulative; }
    double draw = uniform(rng);
    for (int a = 0; a < choices; a++)
        if (p[a] / cumulative > draw) { last = a; break; }
    *log_prob = logits[last];
    return last;
}

typedef struct { float *x, *prior, *log_prob, *value; uint8_t *legal, *action; double *reward; } Out;

static void record(const Out *out, int slot, int width, int choices, const float *x,
                   const float *prior, const uint8_t *legal, int action, float log_prob, float value) {
    memcpy(out->x + (size_t)slot * width, x, sizeof(float) * width);
    memcpy(out->prior + (size_t)slot * choices, prior, sizeof(float) * choices);
    memcpy(out->legal + (size_t)slot * choices, legal, choices);
    out->action[slot] = (uint8_t)action;
    out->log_prob[slot] = log_prob;
    out->value[slot] = value;
}

static Act network(Game *g, const View *v, const Setup *setup, Rng *rng, const Out *out, int *sampled,
                   int slot) {
    const World *w = g->w;
    Mind *mind = &g->mind[v->id];
    const Unit *u = &g->unit[v->id];
    int enemy = v->enemies > 0, ally = v->allies > 0;
    uint8_t legal[CHOICES] = {1, 1, 1, (uint8_t)ally, (uint8_t)enemy, (uint8_t)enemy};
    *sampled = 0;
    if (g->tick >= mind->maneuver_end || enemy != mind->saw_enemy || !legal[mind->maneuver]) {
        int width = 10 + 56 + 10 * setup->capacity + 9 + 3, count = 3 + ally + 2 * enemy;
        float features[WIDTH], prior[CHOICES], log_prob, value;
        encode(g, v, setup->capacity, features);
        for (int a = 0; a < CHOICES; a++) prior[a] = legal[a] ? (float)setup->prior[2 * count + (a == 0)] : 0;
        mind->maneuver = choose(setup, CHOICES, features, width, legal, prior, rng, &log_prob, &value);
        mind->maneuver_end = g->tick + setup->ticks;
        mind->order = mind->maneuver;
        mind->saw_enemy = enemy;
        if (out) {
            record(out, slot, width, CHOICES, features, prior, legal, mind->maneuver, log_prob, value);
            *sampled = 1;
        }
    }
    Act act = scripted(g, v, setup->base, rng);
    if (mind->maneuver == FOLLOW || act.kind == ATTACK) return act;
    int d = -1;
    if (mind->maneuver == ADVANCE) d = shortest_move(g, v, w->staging[u->type][u->region]);
    else if (mind->maneuver == REGROUP) d = nearest_step(g, v, v->ally, v->allies, 0);
    else if (mind->maneuver != WAIT)
        d = nearest_step(g, v, v->enemy, v->enemies, mind->maneuver == RETREAT);
    mind->from = d < 0 ? -1 : u->cell;
    mind->from_tick = g->tick;
    return d < 0 ? (Act){IDLE, 0} : (Act){MOVE, d};
}

/* ---- Command networks ---- */
static int sort_known(Known *list, int count, Known item) {
    int i = count;
    while (i && (list[i - 1].far > item.far || (list[i - 1].far == item.far && list[i - 1].id > item.id))) {
        list[i] = list[i - 1];
        i--;
    }
    list[i] = item;
    return count + 1;
}

/* The latest sighting of each enemy by the commanded units. A sighting is dropped once a
 * commanded unit sees its cell without the enemy. */
static int gather(const Game *g, int id, int pooled, Known *list) {
    int count = 0, team = g->unit[id].team;
    int from = pooled ? 0 : id, to = pooled ? g->count : id + 1;
    for (int e = 0; e < g->count; e++) {
        if (g->unit[e].team == team) continue;
        const Sighting *last = 0;
        for (int i = from; i < to; i++)
            if (g->unit[i].team == team && g->memory[i][e].tick > (last ? last->tick : -1))
                last = &g->memory[i][e];
        if (!last) continue;
        int gone = 0;
        for (int i = from; i < to && !gone && last->tick != g->tick; i++)
            gone = g->played[i] && g->unit[i].team == team
                   && in_sight(g->w, &g->unit[i], &g->view[i], last->cell);
        if (!gone) list[count++] = (Known){0, e, last};
    }
    return count;
}

/* The same list for one unit, nearest first. A team under centralized control gathers it
 * once a tick. */
static int known_enemies(Game *g, int id, int pooled, Known *list) {
    int team = g->unit[id].team, count = 0;
    Known own[UNITS], *found = pooled ? g->shared[team] : own;
    int total = pooled && g->shared_count[team] >= 0 ? g->shared_count[team]
                                                     : gather(g, id, pooled, found);
    if (pooled) g->shared_count[team] = total;
    for (int i = 0; i < total; i++) {
        double far = gap_of(g->w, found[i].seen->cell, g->unit[id].cell);
        count = sort_known(list, count, (Known){far, found[i].id, found[i].seen});
    }
    return count;
}

static Act engage(Game *g, const View *v, const Known *enemy) {
    const World *w = g->w;
    const Unit *u = &g->unit[v->id];
    int cell = enemy->seen->cell, s = w->size, possible = 0;
    if (enemy->seen->tick == g->tick)
        for (int i = 0; i < v->targets; i++)
            if (v->target[i] == enemy->id) return (Act){ATTACK, enemy->id};
    for (int h = 0; h < 8; h++) possible |= looks_at(w, w->fires, u->type, u->cell, h, cell);
    if (possible) {
        if (u->type == DRONE || looks_at(w, w->fires, u->type, u->cell, u->heading, cell))
            return (Act){IDLE, 0};
        double bearing = w->bearing[cell / s - u->cell / s + SIZE_MAX_][cell % s - u->cell % s + SIZE_MAX_];
        return (Act){PIVOT, (int)floor((wrap(bearing) + 22.5) / 45) % 8};
    }
    int d = shortest_move(g, v, w->nearest[u->type][cell]);
    return d < 0 ? (Act){IDLE, 0} : (Act){MOVE, d};
}

static Act command(Game *g, const Setup *setup, int id, const Act *acts,
                   Rng *rng, const Out *out, int slot) {
    const World *w = g->w;
    const View *v = &g->view[id];
    const Unit *u = &g->unit[id];
    Mind *mind = &g->mind[id];
    int capacity = setup->capacity, pooled = setup->policy == CENTRALIZED, s = w->size, turn = u->region ? 0 : 4, sign = turn ? -1 : 1;
    int row = u->cell / s, col = u->cell % s, k = 0;
    double size = s, ordered[UNITS] = {0};
    Known enemies[UNITS], allies[UNITS];
    int enemy_count = known_enemies(g, id, pooled, enemies), ally_count = 0;
    for (int i = 0; i < g->count; i++) {
        const Unit *o = &g->unit[i];
        if (i == id || o->team != u->team || !g->played[i]) continue;
        if (!pooled && !marked(w, v->busy, o->cell)) continue;
        ally_count = sort_known(allies, ally_count, (Known){gap_of(w, o->cell, u->cell), i, 0});
        if (pooled && i < id && acts[i].kind == ATTACK) ordered[acts[i].arg] += w->spec[o->type].damage;
    }

    /* The lists run from nearest to farthest. A network for smaller teams reads their start. */
    if (enemy_count > capacity) enemy_count = capacity;
    if (ally_count > capacity - 1) ally_count = capacity - 1;
    int open[8] = {0}, choices = TOWARD + capacity + 16, count = 0;
    const Moves *m = &w->moves[u->type][u->cell];
    for (int i = 0; i < m->count; i++) open[m->dir[i]] = v->can_move;
    uint8_t legal[ORDERS] = {1, 1};
    for (int i = 0; i < capacity; i++) legal[TOWARD + i] = i < enemy_count;
    for (int d = 0; d < 8; d++) {
        int real = (d + turn) % 8;
        legal[TOWARD + capacity + d] = (uint8_t)open[real];
        legal[TOWARD + capacity + 8 + d] = u->type != DRONE && real != u->heading;
    }
    for (int a = 0; a < choices; a++) count += legal[a];

    float x[WIDTH], prior[ORDERS], log_prob, value;
#define PUT(value) x[k++] = (float)(value)
    PUT((turn ? s - 1 - row : row) / size); PUT((turn ? s - 1 - col : col) / size);
    PUT(u->health / w->spec[u->type].health);
    PUT(w->sine[(u->heading + turn) % 8]); PUT(w->cosine[(u->heading + turn) % 8]);
    PUT(u->attack_cooldown); PUT(u->move_cooldown); PUT(g->tick / 256.0);
    PUT((double)enemy_count / capacity); PUT((double)ally_count / capacity);
    PUT(u->cue < 0);
    for (int d = 0; d < 8; d++) PUT(u->cue >= 0 && (u->cue + turn) % 8 == d);
    for (int d = 0; d < 8; d++) PUT(open[(d + turn) % 8]);
    for (int i = 0; i < enemy_count; i++) {
        const Known *e = &enemies[i];
        const Sighting *seen = e->seen;
        int type = g->unit[e->id].type, current = seen->tick == g->tick, target = 0;
        double age = g->tick - seen->tick;
        if (current) for (int j = 0; j < v->targets; j++) target |= v->target[j] == e->id;
        PUT(1); PUT(current && in_sight(w, u, v, seen->cell)); PUT(current); PUT(age / (1 + age));
        PUT(sign * (seen->cell / s - row) / size); PUT(sign * (seen->cell % s - col) / size);
        PUT(e->far / size); PUT(seen->health / w->spec[type].health);
        PUT(w->sine[(seen->heading + turn) % 8]); PUT(w->cosine[(seen->heading + turn) % 8]);
        for (int t = 0; t < TYPES; t++) PUT(type == t);
        PUT(target);
        PUT(looks_at(w, w->fires, type, seen->cell, seen->heading, u->cell));
        PUT(ordered[e->id] / w->spec[type].health);
    }
    for (int i = 0; i < 16 * (capacity - enemy_count); i++) PUT(0);
    for (int i = 0; i < ally_count; i++) {
        const Unit *o = &g->unit[allies[i].id];
        int decided = pooled && allies[i].id < id, d = -1;
        Act act = decided ? acts[allies[i].id] : (Act){IDLE, 0};
        if (act.kind == MOVE) d = (act.arg + turn) % 8;
        PUT(1); PUT(sign * (o->cell / s - row) / size); PUT(sign * (o->cell % s - col) / size);
        PUT(allies[i].far / size); PUT(o->health / w->spec[o->type].health);
        for (int t = 0; t < TYPES; t++) PUT(o->type == t);
        PUT(act.kind == ATTACK); PUT(d < 0 ? 0 : DR[d]); PUT(d < 0 ? 0 : DC[d]);
    }
    for (int i = 0; i < 11 * (capacity - 1 - ally_count); i++) PUT(0);
#undef PUT
    for (int a = 0; a < choices; a++)
        prior[a] = legal[a] ? (float)setup->prior[2 * count + (a == RULE)] : 0;
    int order = choose(setup, choices, x, k, legal, prior, rng, &log_prob, &value);
    mind->order = order;
    if (out) record(out, slot, k, choices, x, prior, legal, order, log_prob, value);

    Act act = scripted(g, v, setup->base, rng);
    int direction = order - TOWARD - capacity;
    if (order == HOLD) act = (Act){IDLE, 0};
    else if (order != RULE && direction < 0) act = engage(g, v, &enemies[order - TOWARD]);
    else if (order != RULE)
        act = (Act){direction < 8 ? MOVE : PIVOT, (direction % 8 + turn) % 8};
    mind->from = act.kind == MOVE ? u->cell : -1;
    mind->from_tick = g->tick;
    return act;
}

/* ---- Networks for teams of any size: see network.c ---- */
#define OWN 27
#define ENEMY 16
#define ALLY 11
#define FIXED 18 /* follow the rule, hold, eight moves, eight turns, then one order per enemy */

void gmcs_evaluate(const float *theta, int hidden, const float *own, const float *enemies,
                   int enemy_count, const float *allies, int ally_count, const uint8_t *legal,
                   float favor, float *chance, float *score, float *value, float *log_total);

/* The choices of one unit type in one match, in the order they were made. */
typedef struct {
    int64_t rows, enemies, allies;
    float *own, *enemy, *ally, *favor, *log_prob, *value;
    uint8_t *enemy_count, *ally_count, *legal, *action;
    int32_t *tick;
} Record;

static Act listed(Game *g, const Setup *setup, int id, const Act *acts, Rng *rng, Record *out) {
    const World *w = g->w;
    const View *v = &g->view[id];
    const Unit *u = &g->unit[id];
    Mind *mind = &g->mind[id];
    int pooled = setup->policy == CENTRALIZED, turn = u->region ? 0 : 4, sign = turn ? -1 : 1;
    int s = w->size, row = w->row[u->cell], col = w->col[u->cell], k = 0, known = 0, allies = 0;
    float own[OWN], enemy[UNITS / 2 * ENEMY], ally[UNITS / 2 * ALLY], *x = own;
    double size = s, ordered[UNITS] = {0};
    Known sole[UNITS], *list = pooled ? g->shared[u->team] : sole;
    if (pooled && g->shared_count[u->team] >= 0) known = g->shared_count[u->team];
    else known = gather(g, id, pooled, list);
    if (pooled) g->shared_count[u->team] = known;

#define PUT(value) x[k++] = (float)(value)
    /* Gaps shrink with distance: near positions stay precise and far ones stay below one,
     * on a map of any size. */
#define GAPS(cell_)                                                                           \
    double far = gap_of(w, cell_, u->cell), near = 1 / (4 + far);                             \
    PUT(sign * (w->row[cell_] - row) * near); PUT(sign * (w->col[cell_] - col) * near);       \
    PUT(far * near)
    x = ally;
    for (int i = 0; i < g->count; i++) {
        const Unit *o = &g->unit[i];
        if (i == id || o->team != u->team || !g->played[i]) continue;
        if (!pooled && !marked(w, v->busy, o->cell)) continue;
        int d = -1;
        Act act = pooled && i < id ? acts[i] : (Act){IDLE, 0};
        if (act.kind == MOVE) d = (act.arg + turn) % 8;
        if (act.kind == ATTACK) ordered[act.arg] += w->spec[o->type].damage;
        PUT(1);
        GAPS(o->cell);
        PUT(o->health / w->spec[o->type].health);
        for (int t = 0; t < TYPES; t++) PUT(o->type == t);
        PUT(act.kind == ATTACK); PUT(d < 0 ? 0 : DR[d]); PUT(d < 0 ? 0 : DC[d]);
        allies++;
    }
    x = enemy;
    k = 0;
    for (int i = 0; i < known; i++) {
        const Sighting *seen = list[i].seen;
        int e = list[i].id, type = g->unit[e].type, current = seen->tick == g->tick, target = 0;
        double age = g->tick - seen->tick;
        if (current) for (int j = 0; j < v->targets; j++) target |= v->target[j] == e;
        PUT(1); PUT(current && in_sight(w, u, v, seen->cell)); PUT(current); PUT(age / (8 + age));
        GAPS(seen->cell);
        PUT(seen->health / w->spec[type].health);
        PUT(w->sine[(seen->heading + turn) % 8]); PUT(w->cosine[(seen->heading + turn) % 8]);
        for (int t = 0; t < TYPES; t++) PUT(type == t);
        PUT(target);
        PUT(looks_at(w, w->fires, type, seen->cell, seen->heading, u->cell));
        PUT(ordered[e] / w->spec[type].health);
    }
    x = own;
    k = 0;
    int open[8] = {0}, count = 2 + known;
    const Moves *m = &w->moves[u->type][u->cell];
    for (int i = 0; i < m->count; i++) open[(m->dir[i] + turn) % 8] = v->can_move;
    PUT((turn ? s - 1 - row : row) / size); PUT((turn ? s - 1 - col : col) / size);
    PUT(u->health / w->spec[u->type].health);
    PUT(w->sine[(u->heading + turn) % 8]); PUT(w->cosine[(u->heading + turn) % 8]);
    PUT(u->attack_cooldown); PUT(u->move_cooldown); PUT((double)g->tick / w->max_steps);
    PUT((double)known / w->capacity); PUT((double)allies / w->capacity);
    PUT(u->cue < 0);
    for (int d = 0; d < 8; d++) PUT(u->cue >= 0 && (u->cue + turn) % 8 == d);
    for (int d = 0; d < 8; d++) PUT(open[d]);
#undef GAPS
#undef PUT

    uint8_t legal[FIXED] = {1, 1};
    for (int d = 0; d < 8; d++) {
        count += legal[2 + d] = (uint8_t)open[d];
        count += legal[10 + d] = u->type != DRONE && (d + turn) % 8 != u->heading;
    }
    float chance[FIXED + UNITS], score[FIXED + UNITS], value, log_total;
    float favor = (float)(setup->prior[2 * count + 1] - setup->prior[2 * count]);
    gmcs_evaluate(setup->net.w1, setup->hidden, own, enemy, known, ally, allies, legal, favor,
                  chance, score, &value, &log_total);
    double draw = uniform(rng), sum = 0, cumulative = 0;
    int order = RULE;
    for (int a = 0; a < FIXED + known; a++) sum += chance[a];
    for (int a = 0; a < FIXED + known; a++) {
        if (!chance[a]) continue;
        order = a;
        if ((cumulative += chance[a]) > draw * sum) break;
    }
    mind->order = order;
    if (out) {
        int64_t n = out->rows++;
        memcpy(out->own + n * OWN, own, sizeof own);
        memcpy(out->enemy + out->enemies * ENEMY, enemy, sizeof(float) * known * ENEMY);
        memcpy(out->ally + out->allies * ALLY, ally, sizeof(float) * allies * ALLY);
        memcpy(out->legal + n * FIXED, legal, FIXED);
        out->enemies += out->enemy_count[n] = (uint8_t)known;
        out->allies += out->ally_count[n] = (uint8_t)allies;
        out->action[n] = (uint8_t)order;
        out->favor[n] = favor;
        out->log_prob[n] = score[order] - log_total;
        out->value[n] = value;
        out->tick[n] = g->tick;
    }

    /* The rule plans only when it is followed, but always remembers what the unit saw. */
    if (order == RULE) return scripted(g, v, setup->base, rng);
    remember_sight(g, v);
    Act act = {IDLE, 0};
    if (order >= FIXED) act = engage(g, v, &list[order - FIXED]);
    else if (order != HOLD) act = (Act){order < 10 ? MOVE : PIVOT, (order - 2 + turn) % 8};
    mind->from = act.kind == MOVE ? u->cell : -1;
    mind->from_tick = g->tick;
    return act;
}

static void move_all(Game *g, const Act *acts) {
    const World *w = g->w;
    int n = g->count, goal[UNITS], occupant[CELLS], wins[UNITS] = {0}, visited[UNITS] = {0};
    memset(occupant, -1, sizeof(int) * w->size * w->size);
    for (int i = 0; i < n; i++) {
        goal[i] = -1;
        if (!g->unit[i].alive) continue;
        occupant[g->unit[i].cell] = i;
        if (acts[i].kind == MOVE)
            goal[i] = g->unit[i].cell + DR[acts[i].arg] * w->size + DC[acts[i].arg];
    }
    for (int start = 0; start < n; start++) { /* Closed cycles all move together. */
        int path[UNITS], length = 0, current = start, at = -1;
        while (current >= 0 && goal[current] >= 0 && !visited[current]) {
            at = -1;
            for (int k = 0; k < length; k++) if (path[k] == current) at = k;
            if (at >= 0) break;
            path[length++] = current;
            current = occupant[goal[current]];
        }
        if (at >= 0) for (int k = at; k < length; k++) wins[path[k]] = 1;
        for (int k = 0; k < length; k++) visited[path[k]] = 1;
    }
    uint8_t wanted[CELLS] = {0};
    for (int i = 0; i < n; i++) if (goal[i] >= 0 && occupant[goal[i]] < 0) wanted[goal[i]] = 1;
    for (int cell = 0; cell < w->size * w->size; cell++) {
        for (int vacancy = wanted[cell] ? cell : -1; vacancy >= 0;) {
            int rivals[UNITS], count = 0;
            for (int i = 0; i < n; i++) if (goal[i] == vacancy) rivals[count++] = i;
            if (!count) break;
            int winner = rivals[count == 1 ? 0 : below(&g->world_rng, count)];
            wins[winner] = 1;
            vacancy = g->unit[winner].cell;
        }
    }
    for (int i = 0; i < n; i++) {
        Unit *u = &g->unit[i];
        double delay = 0;
        if (wins[i]) {
            int d = acts[i].arg;
            delay = (DR[d] && DC[d] ? sqrt(2.0) : 1.0) * w->spec[u->type].step;
            u->cell = goal[i];
            u->heading = d;
        }
        double left = delay + (u->move_cooldown - w->dt);
        u->move_cooldown = left > 0 ? left : 0;
    }
}

static void fire_all(Game *g, const Act *acts, int *hits) {
    const World *w = g->w;
    int n = g->count, sector[UNITS];
    double damage[UNITS] = {0}, strongest[UNITS] = {0};
    for (int i = 0; i < n; i++) {
        hits[i] = 0;
        sector[i] = -1;
    }
    for (int i = 0; i < n; i++) {
        const Unit *a = &g->unit[i];
        if (!a->alive || acts[i].kind != ATTACK) continue;
        const Unit *t = &g->unit[acts[i].arg];
        if (!looks_at(w, w->fires, a->type, a->cell, a->heading, t->cell)) continue;
        double hit = w->spec[a->type].damage;
        int s = w->size, dr = a->cell / s - t->cell / s, dc = a->cell % s - t->cell % s, from = 8;
        if (dr || dc) from = (int)floor(
            (wrap(w->bearing[dr + SIZE_MAX_][dc + SIZE_MAX_]) + 22.5) / 45) % 8;
        hits[i] = 1;
        damage[acts[i].arg] += hit;
        int *held = &sector[acts[i].arg];
        double *most = &strongest[acts[i].arg];
        if (hit > 0 && (*held < 0 || hit > *most || (hit == *most && from < *held))) {
            *held = from;
            *most = hit;
        }
    }
    for (int i = 0; i < n; i++) {
        Unit *u = &g->unit[i];
        u->health = u->health - damage[i] > 0 ? u->health - damage[i] : 0;
        if (u->health == 0) u->alive = 0;
        double left = (hits[i] ? w->spec[u->type].period : 0) + (u->attack_cooldown - w->dt);
        u->attack_cooldown = left > 0 ? left : 0;
        u->cue = u->alive && sector[i] >= 0 && sector[i] < 8 ? sector[i] : -1;
    }
}

static double score_of(const Game *g, double total, int side, int *active) {
    double value[2] = {0, 0};
    active[0] = active[1] = 0;
    for (int i = 0; i < g->count; i++)
        if (g->unit[i].alive) {
            value[g->unit[i].team] += g->w->spec[g->unit[i].type].points;
            active[g->unit[i].team]++;
        }
    double score = total ? (value[0] - value[1]) / total : 0;
    return side ? -score : score;
}

/* ---- One match, tick by tick. Training plays whole matches with gmcs_play. ---- */
/* The memory of the last closed match serves the next one. */
static Game *spare;

void gmcs_close(Game *g) { free(__atomic_exchange_n(&spare, g, __ATOMIC_ACQ_REL)); }

Game *gmcs_open(const World *w, const Setup *setup, int count, const uint64_t *world_rng) {
    Game *g = __atomic_exchange_n(&spare, 0, __ATOMIC_ACQ_REL);
    if (g && g->call > 1 << 30) { free(g); g = 0; }
    if (!g) {
        if (!(g = calloc(1, sizeof *g))) return 0;
        g->touches = -1;
    }
    /* Path scratch needs no reset: its entries carry the number of the call that wrote them. */
    g->w = w;
    g->count = count;
    g->tick = 0;
#define SEED(r, a) r = (Rng){(__uint128_t)(a)[0] << 64 | (a)[1], (__uint128_t)(a)[2] << 64 | (a)[3], 0, 0}
    SEED(g->world_rng, world_rng);
    for (int i = 0; i < count; i++) {
        const Setup *s = &setup[i];
        SEED(g->rng[i], &s->state_hi);
        g->unit[i] = (Unit){s->type, s->team, s->cell, s->team ? 4 : 0, 1, s->region, -1,
                            w->spec[s->type].health, 0, 0};
        Mind *m = &g->mind[i];
        memset(m->seen, -1, sizeof(int) * w->size * w->size);
        m->from_tick = m->blocked = m->maneuver = m->saw_enemy = 0;
        m->target = m->waypoint = m->search_cell = m->search_until = m->cue = m->from = m->avoid = -1;
        m->intent = EXPLORE;
        m->maneuver_end = m->order = -1;
        for (int k = 0; k < count; k++) g->memory[i][k] = (Sighting){-1, 0, 0, 0};
    }
#undef SEED
    return g;
}

Unit *gmcs_units(Game *g) { return g->unit; }

/* The last order or maneuver chosen by a unit's network, or -1. */
int gmcs_order(const Game *g, int id) { return g->mind[id].order; }

/* Choose the action of every unit from the state at the start of the tick. With an output,
 * samples of unit i on the given side go to slots i * max_steps onward. Networks with lists
 * write theirs to the record of their type. */
void gmcs_decide(Game *g, const Setup *setup, int side, const Out *out, const int *samples,
                 Record *records, Act *acts, int *sampled) {
    g->shared_count[0] = g->shared_count[1] = -1;
    for (int i = 0; i < g->count; i++) {
        acts[i] = (Act){IDLE, 0};
        sampled[i] = 0;
        g->played[i] = g->unit[i].alive;
        if (g->played[i]) observe(g, i, &g->view[i]);
    }
    for (int i = 0; i < g->count; i++) {
        if (!g->played[i]) continue;
        const Setup *s = &setup[i];
        const View *v = &g->view[i];
        const Out *own = s->team == side ? out : 0;
        int slot = own ? i * g->w->max_steps + samples[i] : 0;
        if (s->policy == PURSUIT) acts[i] = pursuit(g, v, &g->rng[i]);
        else if (s->policy == NETWORK)
            acts[i] = network(g, v, s, &g->rng[i], own, &sampled[i], slot);
        else if (s->lists)
            acts[i] = listed(g, s, i, acts, &g->rng[i],
                             records && s->team == side ? &records[s->type] : 0);
        else if (s->policy >= INDEPENDENT) {
            acts[i] = command(g, s, i, acts, &g->rng[i], own, slot);
            sampled[i] = own != 0;
        } else acts[i] = scripted(g, v, s->policy, &g->rng[i]);
    }
}

/* Resolve moves together, then pivots, then shots. */
void gmcs_step(Game *g, const Act *acts, int *hits) {
    move_all(g, acts);
    for (int i = 0; i < g->count; i++) if (acts[i].kind == PIVOT) g->unit[i].heading = acts[i].arg;
    fire_all(g, acts, hits);
    g->tick++;
}

/* What one unit knows and may do now. */
typedef struct {
    int open[8], pivots, targets, target[UNITS], contacts, contact[UNITS];
    int tick[UNITS], cell[UNITS]; /* last sighting of each unit, or tick -1 */
    uint8_t sees[CELLS];
} Look;

void gmcs_look(Game *g, int id, Look *look) {
    const World *w = g->w;
    const Unit *u = &g->unit[id];
    memset(look, 0, sizeof *look);
    if (u->alive) {
        View v;
        observe(g, id, &v);
        const Moves *m = &w->moves[u->type][u->cell];
        for (int i = 0; i < m->count; i++) look->open[m->dir[i]] = v.can_move;
        look->pivots = u->type != DRONE;
        look->targets = v.targets;
        memcpy(look->target, v.target, sizeof(int) * v.targets);
        for (int i = 0; i < g->count; i++)
            if (i != id && g->memory[id][i].tick == g->tick) look->contact[look->contacts++] = i;
        for (int cell = 0; cell < w->size * w->size; cell++)
            look->sees[cell] = (uint8_t)in_sight(w, u, &v, cell);
    }
    for (int i = 0; i < g->count; i++) {
        look->tick[i] = g->memory[id][i].tick;
        look->cell[i] = g->memory[id][i].cell;
    }
}

int gmcs_record_size(void) { return (int)sizeof(Record); }
int gmcs_look_size(void) { return (int)sizeof(Look); }
int gmcs_unit_size(void) { return (int)sizeof(Unit); }

int gmcs_play(const World *w, const Setup *setup, int count, const uint64_t *world_rng, int side,
              const Out *out, Record *records, double *rewards, Result *result) {
    Game *g = gmcs_open(w, setup, count, world_rng);
    if (!g) return -1;
    memset(result, 0, sizeof *result);
    result->first_contact = result->first_attack = result->first_hit = result->first_legal = -1;
    double total = 0;
    for (int i = 0; i < count; i++) total += w->spec[setup[i].type].points;
    int active[2], hits[UNITS];
    Bits met[UNITS] = {0}, attacked[UNITS] = {0}, hit[UNITS] = {0};
    double score = score_of(g, total, side, active);
    while (active[0] && active[1] && g->tick < w->max_steps) {
        Act acts[UNITS];
        int sampled[UNITS];
        gmcs_decide(g, setup, side, out, result->samples, records, acts, sampled);
        for (int i = 0; i < count; i++) {
            if (setup[i].team != side || !g->played[i]) continue;
            result->kinds[acts[i].kind]++;
            if (g->view[i].targets && result->first_legal < 0) result->first_legal = g->tick;
        }
        gmcs_step(g, acts, hits);
        for (int i = 0; i < count; i++) {
            if (setup[i].team != side) continue;
            Bits now = 0;
            if (g->played[i]) {
                if (acts[i].kind == ATTACK && result->first_attack < 0) result->first_attack = g->tick;
                for (int k = 0; k < g->view[i].enemies; k++) {
                    int id = g->view[i].enemy[k];
                    Bits bit = (Bits)1 << id;
                    now |= bit;
                    if (result->first_contact < 0) result->first_contact = g->tick - 1;
                    result->episodes += !(met[i] & bit);
                    if (acts[i].kind != ATTACK || acts[i].arg != id) continue;
                    result->attacked += !(attacked[i] & bit);
                    attacked[i] |= bit;
                    if (!hits[i]) continue;
                    if (result->first_hit < 0) result->first_hit = g->tick;
                    result->hit += !(hit[i] & bit);
                    hit[i] |= bit;
                }
            }
            met[i] = now;
            attacked[i] &= now;
            hit[i] &= now;
        }
        double next = score_of(g, total, side, active), delta = next - score;
        score = next;
        rewards[g->tick - 1] = delta;
        for (int i = 0; out && i < count; i++) {
            if (setup[i].team != side || !g->played[i]) continue;
            result->lived[i]++;
            double *reward = out->reward + (size_t)i * w->max_steps + result->samples[i];
            if (sampled[i]) { *reward = delta; result->samples[i]++; }
            else reward[-1] += delta;
        }
    }
    result->score = score;
    result->ticks = g->tick;
    gmcs_close(g);
    return 0;
}
