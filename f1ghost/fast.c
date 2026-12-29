/* The pose fit of onboard.py / onboard_track.Clip.score in C. Same formulas, same order; see tests/test_fast.py. */
#include <math.h>
#include <string.h>
#include <stdint.h>
#include <stdlib.h>
#define W 1818
#define H 800
#define CX 912.0
#define CY 517.5
#define NS 70
#define PAD 16

typedef struct {
    int n, nc, sides;            /* edge rows (1 m apart), centre-line points, number of lines */
    double L, turn;
    const double *xy, *seg, *seglen, *arc, *head;     /* centre line */
    const double *edge[3], *zs[3];                    /* line 0 left, 1 right, 2 pit entry: inner, outer, z */
    const uint8_t *valid[3];
    double hidden;               /* charge for not seeing line 2 where it should be (other cars hide lines 0 and 1: 0.1) */
} Map;
typedef struct { double f, k1, h, pitch, roll; } Cam;
typedef struct { double c[3], f[3], l[3], u[3]; } Axes;
typedef struct { int side; double s, nx, ny, off, sig, step, white, share; } Obs;
static const double CODE[3] = {1, -1, 2};

static double wrap(double s, double L) { s = fmod(s, L); return s < 0 ? s + L : s; }
static double at(const Map *m, int k, double s, int col) {
    s = wrap(s, m->L);
    int i = (int)s; if (i > m->n - 1) i = m->n - 1;
    int j = (i + 1) % m->n;
    double a = col == 2 ? m->zs[k][i] : m->edge[k][3 * i + col], b = col == 2 ? m->zs[k][j] : m->edge[k][3 * j + col];
    return a + (s - i) * (b - a);
}
static int okrow(const Map *m, int k, double s) { int i = (int)wrap(s, m->L); if (i > m->n - 1) i = m->n - 1; return m->valid[k][i]; }
static int seg_of(const Map *m, double s) {
    int i = (int)(s / m->L * m->nc); if (i > m->nc - 1) i = m->nc - 1;
    while (i > 0 && m->arc[i] > s) i--;
    while (i < m->nc - 1 && m->arc[i + 1] <= s) i++;
    return i;
}
static void point(const Map *m, double s, double d, double *p) {
    s = wrap(s, m->L); int i = seg_of(m, s);
    double tx = m->seg[2 * i] / m->seglen[i], ty = m->seg[2 * i + 1] / m->seglen[i], a = s - m->arc[i];
    p[0] = m->xy[2 * i] + tx * a - ty * d; p[1] = m->xy[2 * i + 1] + ty * a + tx * d;
}
static double ground(const Map *m, double s, double d) {
    double dl = at(m, 0, s, 0), dr = at(m, 1, s, 0), zl = at(m, 0, s, 2), zr = at(m, 1, s, 2);
    return zr + (zl - zr) * (d - dr) / (dl - dr);
}
static void unit(double *v) { double n = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); for (int i = 0; i < 3; i++) v[i] /= n; }
static double heading(const Map *m, double s) {
    s = wrap(s, m->L); int i = seg_of(m, s);
    if (i >= m->nc - 1) return m->head[m->nc - 1];            /* np.interp holds the last value */
    return m->head[i] + (s - m->arc[i]) / (m->arc[i + 1] - m->arc[i]) * (m->head[i + 1] - m->head[i]);
}
void axes_of(const Map *m, const Cam *cam, const double *x, Axes *A) {
    double s = x[0], d = x[1], o[3]; point(m, s, d, o); o[2] = ground(m, s, d);
    double ha = heading(m, s), dl = at(m, 0, s, 0), dr = at(m, 1, s, 0);
    double slope = (ground(m, s + 4, d) - ground(m, s - 2, d)) / 6, camber = (at(m, 0, s, 2) - at(m, 1, s, 2)) / (dl - dr);
    double fw[3] = {cos(ha), sin(ha), slope}, lf[3] = {-sin(ha), cos(ha), camber}, up[3];
    unit(fw);
    double q = lf[0] * fw[0] + lf[1] * fw[1] + lf[2] * fw[2];
    for (int i = 0; i < 3; i++) lf[i] -= fw[i] * q;
    unit(lf);
    up[0] = fw[1] * lf[2] - fw[2] * lf[1]; up[1] = fw[2] * lf[0] - fw[0] * lf[2]; up[2] = fw[0] * lf[1] - fw[1] * lf[0];
    double c = cos(x[2]), si = sin(x[2]), p = cam->pitch + x[3], r = cam->roll + x[4];
    double cp = cos(p), sp = sin(p), cr = cos(r), sr = sin(r);
    for (int i = 0; i < 3; i++) {
        double f1 = c * fw[i] + si * lf[i], l1 = -si * fw[i] + c * lf[i], u2 = sp * f1 + cp * up[i];
        A->f[i] = cp * f1 - sp * up[i]; A->l[i] = cr * l1 + sr * u2; A->u[i] = -sr * l1 + cr * u2; A->c[i] = o[i] + cam->h * up[i];
    }
}
static int proj(const Cam *cam, const Axes *A, const double *p, double *xy, double *z) {
    double v[3] = {p[0] - A->c[0], p[1] - A->c[1], p[2] - A->c[2]};
    *z = v[0] * A->f[0] + v[1] * A->f[1] + v[2] * A->f[2];
    if (!(*z > 0.3)) { xy[0] = xy[1] = NAN; return 0; }
    double a = -(v[0] * A->l[0] + v[1] * A->l[1] + v[2] * A->l[2]) / *z, b = -(v[0] * A->u[0] + v[1] * A->u[1] + v[2] * A->u[2]) / *z;
    double k = 1 + cam->k1 * (a * a + b * b);
    xy[0] = CX + cam->f * k * a; xy[1] = CY + cam->f * k * b;
    return 1;
}
static void edge_point(const Map *m, int k, double s, int col, double *p) { point(m, s, at(m, k, s, col), p); p[2] = at(m, k, s, 2); }
static void sample_s(double s, double *ss) {
    double a = log(2.6), b = log(72.0);
    for (int i = 0; i < NS; i++) ss[i] = s + exp(a + (b - a) * i / (NS - 1)) - 2;
}
static double gap(double (*p)[2], int i) {          /* length of np.gradient along the points; NaN -> 0 */
    int a = i > 0 ? i - 1 : 0, b = i < NS - 1 ? i + 1 : NS - 1;
    double g = hypot(p[b][0] - p[a][0], p[b][1] - p[a][1]) / (b - a);
    g = isnan(g) ? 0 : g / 10;
    return g < .05 ? .05 : g > 1 ? 1 : g;
}
static int observe(const uint8_t *img, const uint8_t *mask, const Cam *cam, const Map *m, const double *x, int search, int sides,
                   double min_white, Obs *out) {
    Axes A; axes_of(m, cam, x, &A);
    double ss[NS]; sample_s(x[0], ss);
    int n = 0;
    for (int k = 0; k < m->sides; k++) {
        if (!(sides >> k & 1)) continue;
        double in[NS][2], z[NS];
        for (int i = 0; i < NS; i++) { double p[3]; edge_point(m, k, ss[i], 0, p); proj(cam, &A, p, in[i], &z[i]); }
        for (int i = 0; i < NS; i++) {
            double p[3], o[2], q[2], zz;
            if (!okrow(m, k, ss[i]) || !(z[i] > .5) || !(in[i][0] > 14 && in[i][0] < W - 12 && in[i][1] > 60 && in[i][1] < H - 5)) continue;
            edge_point(m, k, ss[i], 1, p); if (!proj(cam, &A, p, o, &zz)) continue;
            edge_point(m, k, ss[i] + .3, 0, p); if (!proj(cam, &A, p, q, &zz)) continue;
            double tx = q[0] - in[i][0], ty = q[1] - in[i][1], ln = hypot(tx, ty), nx = -ty / ln, ny = tx / ln;
            double w = (o[0] - in[i][0]) * nx + (o[1] - in[i][1]) * ny;
            if (w < 0) { nx = -nx; ny = -ny; w = -w; }
            if (!(w > 1.6)) continue;
            int wi = (int)nearbyint(w * .55); wi = wi < 2 ? 2 : wi > 14 ? 14 : wi;
            int len = 2 * (search + PAD) + 1; double cs[400]; int cb[400]; cs[0] = 0; cb[0] = 0;
            for (int j = 0; j < len; j++) {
                int o_ = j - search - PAD, xi = (int)nearbyint(in[i][0] + o_ * nx), yi = (int)nearbyint(in[i][1] + o_ * ny);
                int bad = xi < 0 || xi >= W || yi < 0 || yi >= H;
                xi = xi < 0 ? 0 : xi >= W ? W - 1 : xi; yi = yi < 0 ? 0 : yi >= H ? H - 1 : yi;
                cs[j + 1] = cs[j] + img[yi * W + xi]; cb[j + 1] = cb[j] + (bad || mask[yi * W + xi]);
            }
            int nj = len - 2 * PAD; double st[400], wh[400], top = -1e9;
            for (int j = 0; j < nj; j++) {
                int c = j + PAD; double white = (cs[c + wi] - cs[c]) / wi, dark = (cs[c] - cs[c - wi]) / wi;
                st[j] = white > min_white ? white - dark : -1; if (cb[c + wi] - cb[c - wi] > 0) st[j] = -1;
                wh[j] = white; if (st[j] > top) top = st[j];
            }
            double need = .33 * top > 22 ? .33 * top : 22;
            for (int j = 1; j < nj - 1; j++)
                if (st[j] >= st[j - 1] && st[j] > st[j + 1] && st[j] >= need) {
                    Obs *b = &out[n++]; b->side = k; b->s = ss[i]; b->nx = nx; b->ny = ny; b->off = j - search - .5;
                    b->sig = hypot(1.5, .08 * w / .245); b->step = st[j]; b->white = wh[j]; b->share = gap(in, i); break;
                }
        }
    }
    return n;
}
static int chol_solve(double A[5][5], double *g, double inv[5][5]) {   /* solves A y = g in place, and the inverse */
    double L[5][5] = {{0}};
    for (int i = 0; i < 5; i++) for (int j = 0; j <= i; j++) {
        double s = A[i][j]; for (int k = 0; k < j; k++) s -= L[i][k] * L[j][k];
        if (i == j) { if (s <= 0) return 0; L[i][i] = sqrt(s); } else L[i][j] = s / L[j][j];
    }
    for (int c = 0; c < 6; c++) {
        double y[5];
        for (int i = 0; i < 5; i++) { double s = c < 5 ? (i == c) : g[i]; for (int k = 0; k < i; k++) s -= L[i][k] * y[k]; y[i] = s / L[i][i]; }
        for (int i = 4; i >= 0; i--) { double s = y[i]; for (int k = i + 1; k < 5; k++) s -= L[k][i] * y[k]; y[i] = s / L[i][i]; }
        if (c < 5) for (int i = 0; i < 5; i++) inv[i][c] = y[i]; else for (int i = 0; i < 5; i++) g[i] = y[i];
    }
    return 1;
}
/* x: start in, answer out. prior mean = mu. info: paint-only information matrix. */
static int solve(const Cam *cam, const Map *m, double *x, const double *mu, const double *ps, const Obs *b, int n, double *w,
                 double cov[5][5], double info[5][5], double *left_over) {
    static const double eps[5] = {.05, .01, 1e-4, 1e-4, 1e-4};
    double (*pts)[3] = malloc(n * sizeof *pts), *target = malloc(n * sizeof(double)); Axes A; double z, q[2];
    axes_of(m, cam, x, &A);
    for (int i = 0; i < n; i++) { edge_point(m, b[i].side, b[i].s, 0, pts[i]); proj(cam, &A, pts[i], q, &z); target[i] = q[0] * b[i].nx + q[1] * b[i].ny + b[i].off; }
    int good = 1;
    for (int it = 0; it < 4 && good; it++) {
        Axes E[6]; axes_of(m, cam, x, &E[0]);
        for (int k = 0; k < 5; k++) { double y[5]; memcpy(y, x, sizeof y); y[k] += eps[k]; axes_of(m, cam, y, &E[k + 1]); }
        double M[5][5] = {{0}}, g[5] = {0};
        for (int i = 0; i < n; i++) {
            double J[5], p0, r; int fail = !proj(cam, &E[0], pts[i], q, &z);
            p0 = q[0] * b[i].nx + q[1] * b[i].ny; r = (target[i] - p0) / b[i].sig;
            for (int k = 0; k < 5; k++) { fail |= !proj(cam, &E[k + 1], pts[i], q, &z); J[k] = (q[0] * b[i].nx + q[1] * b[i].ny - p0) / eps[k] / b[i].sig; }
            if (fail || isnan(r)) { w[i] = 0; continue; }
            double e = 1 + r * r / 6.25; w[i] = b[i].share / (e * e);
            for (int a = 0; a < 5; a++) { g[a] += w[i] * J[a] * r; for (int c = 0; c < 5; c++) M[a][c] += w[i] * J[a] * J[c]; }
        }
        memcpy(info, M, sizeof M);
        for (int a = 0; a < 5; a++) { M[a][a] += 1 / (ps[a] * ps[a]); g[a] += (mu[a] - x[a]) / (ps[a] * ps[a]); }
        good = chol_solve(M, g, cov);
        if (good) for (int a = 0; a < 5; a++) x[a] += g[a];
    }
    double all = 0, sum = 0;
    axes_of(m, cam, x, &A);
    for (int i = 0; i < n; i++) {                     /* what the fit does not explain, capped at 3 sigma per point */
        double r = proj(cam, &A, pts[i], q, &z) ? (target[i] - q[0] * b[i].nx - q[1] * b[i].ny) / b[i].sig : 3;
        r = r * r < 9 ? r * r : 9; sum += r * b[i].share; all += b[i].share; w[i] /= b[i].share;
    }
    *left_over = all > 0 ? sum / all : 9;
    free(pts); free(target);
    return good && !isnan(x[1]);
}
static void score(const uint8_t *img, const uint8_t *mask, const Cam *cam, const Map *m, const double *x, double min_white, double *sc, double *explained) {
    Obs b[3 * NS]; int n = observe(img, mask, cam, m, x, 9, 7, min_white, b);
    *sc = -9; *explained = 0; if (!n) return;
    Axes A; axes_of(m, cam, x, &A); double ss[NS], sum[3] = {0}, z, q[2]; sample_s(x[0], ss);
    double total = 0, missing = 0;
    for (int i = 0; i < n; i++) {
        double e = b[i].off / b[i].sig / 1.5, c = b[i].step / 60; c = c < .3 ? .3 : c > 1 ? 1 : c;
        double fit = b[i].share / ((1 + e * e) * (1 + e * e)) * c;
        if (b[i].side < 2) {
            int lit = 0; double lim = b[i].white - .4 * b[i].step; lim = lim > 195 ? lim : 195;   /* sunlit asphalt can be brighter than 195 */
            double base = at(m, b[i].side, b[i].s, 0); static const double in[3] = {.3, .45, .6};
            for (int j = 0; j < 3; j++) {
                double d = base - CODE[b[i].side] * in[j], p[3]; point(m, b[i].s, d, p); p[2] = ground(m, b[i].s, d);
                if (!proj(cam, &A, p, q, &z)) continue;
                double u = q[0] + b[i].nx * b[i].off, v = q[1] + b[i].ny * b[i].off;
                if (u > 0 && u < W - 1 && v > 0 && v < H - 1 && !mask[(int)v * W + (int)u] && img[(int)v * W + (int)u] > lim) lit++;
            }
            if (lit >= 2) fit = -.5 * b[i].share;
        }
        total += fit; sum[b[i].side] += fit;
    }
    for (int k = 0; k < m->sides; k++) {
        double in[NS][2], zz[NS], seen = 0;
        for (int i = 0; i < NS; i++) { double p[3]; edge_point(m, k, ss[i], 0, p); proj(cam, &A, p, in[i], &zz[i]); }
        for (int i = 0; i < NS; i++)
            if (zz[i] > .3 && okrow(m, k, ss[i]) && zz[i] < 45 && in[i][0] > 14 && in[i][0] < W - 12 && in[i][1] > 60 && in[i][1] < H - 5
                && !mask[(int)in[i][1] * W + (int)in[i][0]]) seen += gap(in, i);
        if (seen > sum[k]) missing += (k == 2 ? m->hidden : .1) * (seen - sum[k]);
    }
    *sc = total - missing; *explained = total;
}
/* out row (OUT values): ok, x[5], var-diag -> sd[5], score, explained, n left/right/pit, paint-only information (15, upper triangle), mean squared residual,
   and the pull of the prior: paint-only gradient at x (5) */
#define OUT 37
void fit_many(const uint8_t *img, const uint8_t *mask, const Cam *cam, const Map *m, int ns, const double *starts, const double *mus, const double *ps,
              int nq, const int *searches, int sides, double min_white, int want_score, double *out) {
    Obs b[3 * NS]; double w[3 * NS];
    for (int s = 0; s < ns; s++) {
        double x[5], cov[5][5], info[5][5], *o = out + OUT * s; memcpy(x, starts + 5 * s, sizeof x); memset(o, 0, OUT * sizeof(double));
        int n = 0, good = 1;
        for (int q = 0; q < nq && good; q++) {
            n = observe(img, mask, cam, m, x, searches[q], sides, min_white, b);
            good = n >= 6 && solve(cam, m, x, mus + 5 * s, ps, b, n, w, cov, info, &o[31]);
        }
        memcpy(o + 1, x, sizeof x);
        if (!good) continue;
        o[0] = 1;
        for (int i = 0; i < 5; i++) o[6 + i] = sqrt(cov[i][i]);
        for (int i = 0; i < n; i++) if (w[i] > .3) o[13 + b[i].side] += b[i].share;
        int k = 16; for (int i = 0; i < 5; i++) for (int j = i; j < 5; j++) o[k++] = info[i][j];
        for (int i = 0; i < 5; i++) o[32 + i] = (x[i] - mus[5 * s + i]) / (ps[i] * ps[i]);
        if (want_score) score(img, mask, cam, m, x, min_white, &o[11], &o[12]);
    }
}
void min_rgb(const uint8_t *rgb, uint8_t *out, long n) {
    for (long i = 0; i < n; i++) { uint8_t a = rgb[3 * i], b = rgb[3 * i + 1], c = rgb[3 * i + 2]; a = a < b ? a : b; out[i] = a < c ? a : c; }
}

/* Best sequence of candidate poses. Nodes are sorted by picture; pic = picture number, x = N x 5 (s minus feed, d, yaw, pitch, roll).
   Links up to `window` seconds follow the motion of a car; any longer hole costs `brk` and carries no motion. */
void best_chain(int N, const int *pic, const double *t, const double *v, const double *x, const double *sc, const double *sds, double yaw0, double window,
                double brk, const double *lk, int *back, double *total) {
    int a = 0, first = 0, bestold = -1;              /* a: first node inside the window; bestold: best node of all earlier pictures */
    for (int k = 0; k < N; k++) {
        if (k && pic[k] != pic[k - 1]) {
            for (int j = first; j < k; j++) if (bestold < 0 || total[j] > total[bestold]) bestold = j;
            first = k;
        }
        while (a < k && t[a] < t[k] - window) a++;
        double best = 0; int from = -1; const double *p = x + 5 * k;
        if (bestold >= 0 && total[bestold] - brk > best) { best = total[bestold] - brk; from = bestold; }
        for (int j = a; j < first; j++) {
            const double *q = x + 5 * j; double dt = t[k] - t[j], vm = (v[k] + v[j]) / 2, e, sum;
            e = (p[1] - q[1] - vm * sin((p[2] + q[2]) / 2 - yaw0) * dt) / hypot(lk[0], lk[1] * dt + .02 * fabs(vm) * dt); sum = e * e;
            double dy = p[2] - q[2]; dy -= 2 * M_PI * nearbyint(dy / (2 * M_PI));
            e = dy / (.03 + .35 * dt + lk[2] * dt); sum += e * e;
            e = (p[0] - q[0]) / hypot(lk[5] + lk[6] * dt, .7 * hypot(sds[k], sds[j])); sum += .5 * e * e;
            double g = dt < 1 ? sqrt(dt) : 1;
            e = (p[3] - q[3]) / (lk[3] + lk[4] * g); sum += e * e;
            e = (p[4] - q[4]) / (lk[3] + lk[4] * g); sum += e * e;
            if (sum > 60) sum = 60;
            double c = total[j] - 3 * sum - (pic[k] - pic[j] - 1);
            if (c > best) { best = c; from = j; }
        }
        total[k] = best + sc[k]; back[k] = from;
    }
}

/* Edge points with their derivatives, for correcting the map. Row: side, s, offset px, sigma px, share, step,
   d(px)/d(line sideways m), d(px)/d(line height m), d(px)/d(pose) x 5, distance ahead m. */
#define ROW 14
int observe_rows(const uint8_t *img, const uint8_t *mask, const Cam *cam, const Map *m, const double *x, int search, double min_white, double *out) {
    static const double eps[5] = {.05, .01, 1e-4, 1e-4, 1e-4};
    Obs b[3 * NS]; int n = observe(img, mask, cam, m, x, search, 7, min_white, b), k = 0;
    Axes E[6]; axes_of(m, cam, x, &E[0]);
    for (int j = 0; j < 5; j++) { double y[5]; memcpy(y, x, sizeof y); y[j] += eps[j]; axes_of(m, cam, y, &E[j + 1]); }
    for (int i = 0; i < n; i++) {
        double p[3], q[2], r[2], z, zz, *o = out + ROW * k; edge_point(m, b[i].side, b[i].s, 0, p);
        if (!proj(cam, &E[0], p, q, &z)) continue;
        double p0 = q[0] * b[i].nx + q[1] * b[i].ny, d = at(m, b[i].side, b[i].s, 0), g[3];
        o[0] = CODE[b[i].side]; o[1] = b[i].s; o[2] = b[i].off; o[3] = b[i].sig; o[4] = b[i].share; o[5] = b[i].step;
        point(m, b[i].s, d + .01, g); g[2] = p[2]; if (!proj(cam, &E[0], g, r, &zz)) continue;
        o[6] = (r[0] * b[i].nx + r[1] * b[i].ny - p0) / .01;
        memcpy(g, p, sizeof g); g[2] += .01; if (!proj(cam, &E[0], g, r, &zz)) continue;
        o[7] = (r[0] * b[i].nx + r[1] * b[i].ny - p0) / .01;
        int bad = 0;
        for (int j = 0; j < 5; j++) { bad |= !proj(cam, &E[j + 1], p, r, &zz); o[8 + j] = (r[0] * b[i].nx + r[1] * b[i].ny - p0) / eps[j]; }
        o[13] = z; if (!bad) k++;
    }
    return k;
}

/* Car ahead by its two rear tyres (see sightings.py). img is rows r0..r0+nr of the picture. out: forward distance to the rear axle, metres left
   of the camera, score, outer edges x (2), row where the tyres meet the road as seen, and as expected. Returns 1 if found. */
static double mean_row(const double *cs, double a, double b) {
    int i = a < 0 ? 0 : a > W ? W : (int)a, j = b < 0 ? 0 : b > W ? W : (int)b; return (cs[j] - cs[i]) / (j > i ? j - i : 1);
}
int find_car(const uint8_t *img, const uint8_t *mask, int r0, int nr, const Cam *cam, double width, double near, double far, double *out) {
    double *cs = malloc(sizeof(double) * (W + 1) * nr), *cm = malloc(sizeof(double) * (W + 1) * nr); int found = 0; out[2] = 0;
    for (int r = 0; r < nr; r++) { double *a = cs + r * (W + 1), *b = cm + r * (W + 1); a[0] = b[0] = 0;
        for (int i = 0; i < W; i++) { a[i + 1] = a[i] + img[r * W + i]; b[i + 1] = b[i] + mask[r * W + i]; } }
    double cp = cos(cam->pitch), sp = sin(cam->pitch), tr = tan(cam->roll); static const double ups[3] = {.15, .3, .45};
    for (double Z = near; Z < far; Z *= 1.012) {
        double y[5], up5[5] = {ups[0], ups[1], ups[2], -.22, .4}, depth = Z * cp + (cam->h - .3) * sp, px = cam->f / depth, w = width * px;
        for (int k = 0; k < 5; k++) { double u = cam->h - up5[k]; y[k] = CY + cam->f * (u * cp - Z * sp) / (Z * cp + u * sp) - r0; }
        double in = .33 * px > 3 ? .33 * px : 3, gx = .12 * px > 2 ? .12 * px : 2, dx = .015 * px > .5 ? .015 * px : .5;
        for (double x = 20; x + w < W - 20; x += dx) {
            double total = 0, worst = 1e9, dark = 0; int ok = 1;
            for (int k = 0; k < 3 && ok; k++) {
                int a = (int)nearbyint(y[k] + (x - CX) * tr), b = (int)nearbyint(y[k] + (x + w - CX) * tr);
                if (a < 0 || b < 0 || a >= nr || b >= nr) { ok = 0; break; }
                double *A = cs + a * (W + 1), *B = cs + b * (W + 1), li = mean_row(A, x + 1, x + in), ri = mean_row(B, x + w - in, x + w - 1);
                if (li > 58 || ri > 58) { ok = 0; break; }
                double c1 = mean_row(A, x - gx - 1, x - 1) - li, c2 = mean_row(B, x + w + 1, x + w + gx + 1) - ri, c = c1 < c2 ? c1 : c2;
                if (c < 14 || mean_row(cm + a * (W + 1), x - gx, x + in) > 0 || mean_row(cm + b * (W + 1), x + w - in, x + w + gx) > 0) { ok = 0; break; }
                total += c; if (c < worst) worst = c; if (li > dark) dark = li; if (ri > dark) dark = ri;
            }
            if (!ok || total / 3 + worst <= out[2]) continue;
            int q = (int)nearbyint(y[3] + (x + w / 2 - CX) * tr), b = (int)nearbyint(y[4] + (x + w / 2 - CX) * tr);
            if (q < 0 || q >= nr || b < 0 || b >= nr || mean_row(cs + q * (W + 1), x + .1 * w, x + .9 * w) < dark + 18 || mean_row(cs + b * (W + 1), x + .25 * w, x + .75 * w) > 80) continue;
            out[0] = Z; out[1] = -(x + w / 2 - CX) / cam->f * depth; out[2] = total / 3 + worst; out[3] = x; out[4] = x + w; out[6] = y[0] + r0; found = 1;
        }
    }
    if (found) {                       /* going down inside each tyre: first row where dark turns to road */
        double px = (out[4] - out[3]) / width, best = 1e9; int s0 = (int)(out[6] - r0);
        for (int t = 0; t < 2; t++) {
            double a = t ? out[4] - .30 * px : out[3] + .05 * px, b = a + .25 * px, in = 0; int r, n = 0;
            for (r = s0 - 3; r <= s0; r++) if (r >= 0 && r < nr) { in += mean_row(cs + r * (W + 1), a, b); n++; }
            in /= n ? n : 1;
            for (r = s0; r < nr && r < s0 + .5 * px; r++) { double road = mean_row(cs + (r + 4 < nr ? r + 4 : nr - 1) * (W + 1), a, b), v = mean_row(cs + r * (W + 1), a, b); if (v > (in + road) / 2 && road > in + 25) break; }
            double at = r + r0 - ((a + b) / 2 - CX) * tr; if (r < nr && r < s0 + .5 * px && at < best) best = at;
        }
        out[5] = best;
    }
    free(cs); free(cm); return found;
}
