// A stand-in for libinkling.so (tests/test_card_worker.py): the calls a card's process makes, on a "model" whose next
// token depends on everything read so far. A file named by FAKE_CARD_FAULT, "<card> lost|hang|die", breaks that card at
// its next check, step or prompt.
#define _GNU_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#define V 64
#define MAXT 200000
#define POOL 8192
static char err[256] = "";
static const unsigned char *experts;
static int lost;
typedef struct { int n; int32_t t[MAXT]; } Seq;
static Seq live, *snap[4096];
static int pending;
static int fail(const char *m) { snprintf(err, sizeof err, "%s", m); return -1; }
static int fault(void) {
    if (lost) for (;;) sleep(1);  // what the driver does with a card it lost
    const char *f = getenv("FAKE_CARD_FAULT"), *me = getenv("ZE_AFFINITY_MASK");
    char card[16], what[16];
    FILE *h = f ? fopen(f, "r") : 0;
    if (!h) return 0;
    int k = fscanf(h, "%15s %15s", card, what);
    fclose(h);
    if (k != 2 || strcmp(card, me)) return 0;
    unlink(f);
    if (!strcmp(what, "die")) abort();
    lost = 1;
    if (!strcmp(what, "hang")) for (;;) sleep(1);
    return fail("level_zero backend failed with error: 20 (UR_RESULT_ERROR_DEVICE_LOST)");
}
static int next(int n) {
    uint32_t h = experts[7];
    for (int i = 0; i < n; ++i) h = h * 31 + (uint32_t) live.t[i];
    return 10 + (int) (h % 50);
}
static void logits(int n, float *o) { for (int i = 0; i < V; ++i) o[i] = 0; o[next(n)] = 10; }
static int put(const int32_t *t, int n, int pos) {
    if (pos != live.n) return fail("prefill must continue at the end of the sequence");
    memcpy(live.t + pos, t, 4 * (size_t) n);
    live.n += n;
    return 0;
}
const char *ink_error(void) { return err; }
long long ink_pool_bytes(const char *p) { return strcmp(p, "model") ? fail("no such model") : POOL; }
void *ink_open_card(const char *p, int ctx, int chunk, int kv, void *mem, long long bytes, int filled) {
    const char *no = getenv("FAKE_CARD_NO_OPEN");
    if (no && !access(no, F_OK)) { fail("out of device memory"); return 0; }
    if (bytes != POOL) { fail("pool size"); return 0; }
    if (!filled) memset(mem, 42, POOL);
    else if (((unsigned char *) mem)[POOL - 1] != 42) { fail("the experts are not there"); return 0; }
    experts = mem;
    return &live;
}
void ink_close(void *h) {}
int ink_free_mb(void *h) { return 1000; }
int ink_n_vocab(void *h) { return V; }
int ink_chunk(void *h) { return 512; }
int ink_max_check(void *h) { return 8; }
long long ink_stash_bytes_per_token(void *h) { return 4; }
int ink_kv_layout(void *h, long long *o) { const long long v[8] = {1, 1, 4, 4, 4, 64, 8, MAXT}; memcpy(o, v, sizeof v); return 0; }
int ink_prefill(void *h, const int32_t *t, int n, int pos, float *o) { if (fault()) return -1; if (put(t, n, pos)) return -1; logits(live.n, o); return 0; }
int ink_step(void *h, int32_t t, int pos, float *o) { return ink_prefill(h, &t, 1, pos, o); }
int ink_step_argmax(void *h, int32_t t, int pos) { if (fault() || put(&t, 1, pos)) return -1; return next(live.n); }
int ink_step_sample(void *h, int32_t t, int pos, float temp, uint64_t seed) { return ink_step_argmax(h, t, pos); }
int ink_verify(void *h, const int32_t *t, int n, int pos, float *o) {
    if (fault() || put(t, n, pos)) return -1;
    for (int i = 0; i < n; ++i) logits(pos + i + 1, o + i * V);
    pending = n;
    return 0;
}
int ink_verify_argmax(void *h, const int32_t *t, int n, int pos, int32_t *o) {
    if (fault() || put(t, n, pos)) return -1;
    for (int i = 0; i < n; ++i) o[i] = next(pos + i + 1);
    pending = n;
    return 0;
}
int ink_verify_sample(void *h, const int32_t *t, int n, int pos, float temp, uint64_t seed, int32_t *nxt) {
    if (fault() || put(t, n, pos)) return -1;
    int a = 0;
    while (a < n - 1 && next(pos + a + 1) == t[a + 1]) ++a;
    *nxt = next(pos + a + 1);
    pending = n;
    return a;
}
int ink_commit(void *h, int keep) { live.n -= pending - keep; pending = 0; return 0; }
int ink_mtp_draft(void *h, int32_t t, int pos, int k, int32_t *o) {  // right every other position
    live.t[pos] = t;
    for (int i = 0; i < k; ++i) { o[i] = next(pos + 1 + i) ^ (pos & 1); live.t[pos + 1 + i] = o[i]; }
    return k;
}
int ink_save(void *h, int id, int pos) {
    if (pos != live.n) return fail("snapshots are taken at the end of the sequence");
    if (!snap[id]) snap[id] = malloc(sizeof(Seq));
    snap[id]->n = live.n;
    memcpy(snap[id]->t, live.t, 4 * (size_t) live.n);
    return 0;
}
int ink_restore(void *h, int id) { if (!snap[id]) return -1; live.n = snap[id]->n; memcpy(live.t, snap[id]->t, 4 * (size_t) live.n); return live.n; }
int ink_stash(void *h, int a, int b) { if (!snap[a]) return fail("no snapshot"); if (!snap[b]) snap[b] = malloc(sizeof(Seq)); *snap[b] = *snap[a]; return 0; }
int ink_drop(void *h, int id) { free(snap[id]); snap[id] = 0; return 0; }
int ink_rows_read(void *h, int p0, int p1, int b0, int b1, void *d) { memcpy(d, live.t + p0, 4 * (size_t) (p1 - p0)); memset((int32_t *) d + (p1 - p0), 7, 4 * (size_t) (b1 - b0)); return 0; }
int ink_rows_write(void *h, int p0, int p1, int b0, int b1, const void *s) { memcpy(live.t + p0, s, 4 * (size_t) (p1 - p0)); return 0; }
int ink_state_save(void *h, int id, void *d) { if (!snap[id]) return fail("no snapshot"); memset(d, 0, 64); memcpy(d, &snap[id]->n, 4); return 0; }
int ink_state_load(void *h, int id, const int32_t *t, int n, const void *s) {
    int m;
    memcpy(&m, s, 4);
    if (m != n || memcmp(live.t, t, 4 * (size_t) n)) return fail("the state or the rows are another conversation's");
    if (!snap[id]) snap[id] = malloc(sizeof(Seq));
    snap[id]->n = n;
    memcpy(snap[id]->t, t, 4 * (size_t) n);
    return 0;
}
