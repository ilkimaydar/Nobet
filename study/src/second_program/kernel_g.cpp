// kernel_g.cpp: part 7.6 of PLAN_G_method.md in plain C++, the same steps as own_list in twin_g.py, only faster.
// g++ -O3 -march=native -fopenmp-simd -shared -fPIC -o kernel_g.so kernel_g.cpp
#include <cmath>
#include <cstring>
#include <vector>
using std::vector;

struct Units {                       // n pages, each with its facts (d rows of width lines), number of lines, line of the cause
    int n, width, d; const double* z; const int* len; vector<int> cause;
    const double* fact(int k, int i) const { return z + (size_t(k) * d + i) * width; }
};
static vector<double> turned(int n, int width, int d, const double* z) {      // page, line, fact -> page, fact, line
    vector<double> out(size_t(n) * width * d);
    for (int k = 0; k < n; k++) for (int l = 0; l < width; l++) for (int i = 0; i < d; i++) out[(size_t(k) * d + i) * width + l] = z[(size_t(k) * width + l) * d + i];
    return out;
}

static inline double dot(const double* x, const double* y, int n) {
    double t = 0;
#pragma omp simd reduction(+ : t)
    for (int k = 0; k < n; k++) t += x[k] * y[k];
    return t;
}

static bool cholesky(double* a, int d) {                       // lower triangle in place
    for (int j = 0; j < d; j++) {
        double s = a[j * d + j] - dot(a + j * d, a + j * d, j);
        if (!(s > 0)) return false;
        double r = std::sqrt(s); a[j * d + j] = r;
        for (int i = j + 1; i < d; i++) {
            a[i * d + j] = (a[i * d + j] - dot(a + i * d, a + j * d, j)) / r;
        }
    }
    return true;
}
static void solve(const double* l, double* x, int d) {
    for (int i = 0; i < d; i++) x[i] = (x[i] - dot(l + i * d, x, i)) / l[i * d + i];
    for (int i = d - 1; i >= 0; i--) {                         // column by column, so that memory is read in order
        double t = x[i] /= l[i * d + i]; const double* r = l + i * d;
#pragma omp simd
        for (int k = 0; k < i; k++) x[k] -= t * r[k];
    }
}

struct Work {
    int d; vector<double> g, a, p, s;                           // gradient and second derivatives of every unit's term
    void size(const Units& u) { d = u.d; g.assign(size_t(u.n) * d, 0); a.assign(size_t(u.n) * d * d, 0); p.resize(u.width); s.resize(u.width); }
};

static void share(const Units& u, int k, const double* w, double* p, double* loss) {
    int m = u.len[k], d = u.d; double top = -INFINITY;
    for (int l = 0; l < m; l++) p[l] = 0;
    for (int i = 0; i < d; i++) {
        const double* z = u.fact(k, i); double t = w[i];
#pragma omp simd
        for (int l = 0; l < m; l++) p[l] += t * z[l];
    }
    for (int l = 0; l < m; l++) if (p[l] > top) top = p[l];
    double at = p[u.cause[k]], sum = 0;
    for (int l = 0; l < m; l++) { p[l] = std::exp(p[l] - top); sum += p[l]; }
    for (int l = 0; l < m; l++) p[l] /= sum;
    if (loss) *loss = top + std::log(sum) - at;
}

static double terms(const Units& u, const double* w, const double* w0, Work& q) {      // returns F(w)
    int d = u.d; double f = 0;
    for (int i = 0; i < d; i++) f += 1.5 * (w[i] - w0[i]) * (w[i] - w0[i]);
    for (int k = 0; k < u.n; k++) {
        double loss, *a = &q.a[size_t(k) * d * d], *g = &q.g[size_t(k) * d];
        share(u, k, w, q.p.data(), &loss); f += loss;
        int m = u.len[k];
        for (int i = 0; i < d; i++) {
            const double* z = u.fact(k, i); double* s = q.s.data(); double sum = 0;
#pragma omp simd reduction(+ : sum)
            for (int l = 0; l < m; l++) { s[l] = q.p[l] * z[l]; sum += s[l]; }
            g[i] = sum;
            for (int j = 0; j <= i; j++) a[i * d + j] = dot(s, u.fact(k, j), m) - g[i] * g[j];
        }
        for (int i = 0; i < d; i++) g[i] -= u.fact(k, i)[u.cause[k]];
    }
    return f;
}

static int minimum(const Units& u, const double* w0, vector<double>& w, Work& q) {      // Newton's method; w: start and result
    int d = u.d; vector<double> h(d * d), x(d), v(d); double f = terms(u, w.data(), w0, q);
    for (int round = 1; round <= 100; round++) {
        std::fill(h.begin(), h.end(), 0.0); for (int i = 0; i < d; i++) x[i] = -3.0 * (w[i] - w0[i]);
        for (int k = 0; k < u.n; k++) { const double *a = &q.a[size_t(k) * d * d], *g = &q.g[size_t(k) * d]; for (int i = 0; i < d * d; i++) h[i] += a[i]; for (int i = 0; i < d; i++) x[i] -= g[i]; }
        for (int i = 0; i < d; i++) h[i * d + i] += 3.0;
        if (!cholesky(h.data(), d)) return -1;
        solve(h.data(), x.data(), d);
        double size = 1.0, top = 0, f1; for (int i = 0; i < d; i++) top = std::fmax(top, std::fabs(x[i]));
        while (true) {
            for (int i = 0; i < d; i++) v[i] = w[i] + size * x[i];
            f1 = terms(u, v.data(), w0, q);
            if (f1 <= f + 1e-10 * (1 + std::fabs(f)) || size < 1e-8) break;
            size /= 2;
        }
        w = v; f = f1;
        if (size == 1.0 && top < 1e-6) return round;
    }
    return -1;
}

static bool without_own(const Units& u, const vector<double>& w, const Work& q, vector<double>& t, double* all) {     // T_k, and all shares if wanted
    int d = u.d; vector<double> h(d * d, 0.0), b(d * d), x(d), v(d), p(u.width);
    for (int k = 0; k < u.n; k++) for (int i = 0; i < d * d; i++) h[i] += q.a[size_t(k) * d * d + i];
    for (int i = 0; i < d; i++) h[i * d + i] += 3.0;
    for (int k = 0; k < u.n; k++) {
        const double* a = &q.a[size_t(k) * d * d];
        for (int i = 0; i < d * d; i++) b[i] = h[i] - a[i];
        for (int i = 0; i < d; i++) x[i] = q.g[size_t(k) * d + i];
        if (!cholesky(b.data(), d)) return false;
        solve(b.data(), x.data(), d);
        for (int i = 0; i < d; i++) v[i] = w[i] + x[i];
        share(u, k, v.data(), p.data(), nullptr); t[k] = p[u.cause[k]];
        if (all) for (int l = 0; l < u.width; l++) all[size_t(k) * u.width + l] = l < u.len[k] ? p[l] : -INFINITY;
    }
    return true;
}

// units 0 .. n - 1 are closed, unit n is the new page; c[s] for every line s of the new page. Returns the largest number of Newton rounds, -1 if one failed.
extern "C" int conformal(int n1, int width, int d, const double* z, const int* len, const int* cause, const double* w0, double* c) {
    vector<double> zt = turned(n1, width, d, z);
    Units u{n1, width, d, zt.data(), len, vector<int>(cause, cause + n1)}, closed{n1 - 1, width, d, zt.data(), len, vector<int>(cause, cause + n1 - 1)};
    Work q; q.size(u); vector<double> start(w0, w0 + d), t(n1);
    int most = 0; if (closed.n > 0) { most = minimum(closed, w0, start, q); if (most < 0) return -1; }
    for (int s = 0; s < len[n1 - 1]; s++) {
        u.cause[n1 - 1] = s; vector<double> w = start; int r = minimum(u, w0, w, q);
        if (r < 0 || !without_own(u, w, q, t, nullptr)) return -1;
        if (r > most) most = r;
        int below = 0; for (int k = 0; k < n1; k++) below += t[k] <= t[n1 - 1] + 1e-9;
        c[s] = double(below) / n1;
    }
    return most;
}
// one fit on n units; values: the shares of all lines of every unit under the weights without this unit; w: the weights
extern "C" int closed_view(int n, int width, int d, const double* z, const int* len, const int* cause, const double* w0, double* values, double* w) {
    vector<double> zt = turned(n, width, d, z);
    Units u{n, width, d, zt.data(), len, vector<int>(cause, cause + n)}; Work q; q.size(u); vector<double> v(w0, w0 + d), t(n);
    int r = minimum(u, w0, v, q); if (r < 0 || !without_own(u, v, q, t, values)) return -1;
    for (int i = 0; i < d; i++) w[i] = v[i];
    return r;
}
