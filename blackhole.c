#include <SDL.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#ifdef __APPLE__
#include <pthread/qos.h>
#endif

#define PI_F 3.14159265358979f
#define MAX_THREADS 16

#define RS 1.0f
#define DISK_IN 3.0f      /* ISCO = 3 rs for a Schwarzschild hole */
#define DISK_OUT 7.0f
#define MAX_STEPS 350

typedef struct { float x, y, z; } vec3;

static inline vec3 vec(float x, float y, float z) { vec3 v = {x, y, z}; return v; }
static inline vec3 vadd(vec3 a, vec3 b) { return vec(a.x + b.x, a.y + b.y, a.z + b.z); }
static inline vec3 vsub(vec3 a, vec3 b) { return vec(a.x - b.x, a.y - b.y, a.z - b.z); }
static inline vec3 vmul(vec3 a, float s) { return vec(a.x * s, a.y * s, a.z * s); }
static inline float vdot(vec3 a, vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline vec3 vcross(vec3 a, vec3 b)
{
    return vec(a.y * b.z - a.z * b.y,
               a.z * b.x - a.x * b.z,
               a.x * b.y - a.y * b.x);
}
static inline float vlen(vec3 a) { return sqrtf(vdot(a, a)); }
static inline vec3 vnorm(vec3 a)
{
    float l = vlen(a);
    return l > 1e-8f ? vmul(a, 1.0f / l) : vec(0.0f, 0.0f, 0.0f);
}

static inline float clampf(float x, float a, float b)
{
    return x < a ? a : (x > b ? b : x);
}

static inline float smoothstepf(float a, float b, float x)
{
    float t = clampf((x - a) / (b - a), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}


static inline uint32_t hash_u32(uint32_t x)
{
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

static inline uint32_t hash2i(int x, int y, uint32_t seed)
{
    return hash_u32((uint32_t)x * 0x9E3779B1u ^
                    (uint32_t)y * 0x85EBCA77u ^
                    seed * 0x27D4EB2Fu);
}

static inline uint32_t hash3i(int x, int y, int z, uint32_t seed)
{
    return hash_u32((uint32_t)x * 0x9E3779B1u ^
                    (uint32_t)y * 0x85EBCA77u ^
                    (uint32_t)z * 0xC2B2AE3Du ^
                    seed * 0x27D4EB2Fu);
}

static inline float hash_to_float(uint32_t h)
{
    return (float)(h & 0x00ffffffu) * (1.0f / 16777216.0f);
}

static inline float lerpf(float a, float b, float t)
{
    return a + (b - a) * t;
}

static float vnoise3(float x, float y, float z, uint32_t seed)
{
    float fx0 = floorf(x), fy0 = floorf(y), fz0 = floorf(z);
    int ix = (int)fx0, iy = (int)fy0, iz = (int)fz0;
    float fx = x - fx0, fy = y - fy0, fz = z - fz0;
    fx = fx * fx * (3.0f - 2.0f * fx);
    fy = fy * fy * (3.0f - 2.0f * fy);
    fz = fz * fz * (3.0f - 2.0f * fz);

    float v000 = hash_to_float(hash3i(ix,     iy,     iz,     seed));
    float v100 = hash_to_float(hash3i(ix + 1, iy,     iz,     seed));
    float v010 = hash_to_float(hash3i(ix,     iy + 1, iz,     seed));
    float v110 = hash_to_float(hash3i(ix + 1, iy + 1, iz,     seed));
    float v001 = hash_to_float(hash3i(ix,     iy,     iz + 1, seed));
    float v101 = hash_to_float(hash3i(ix + 1, iy,     iz + 1, seed));
    float v011 = hash_to_float(hash3i(ix,     iy + 1, iz + 1, seed));
    float v111 = hash_to_float(hash3i(ix + 1, iy + 1, iz + 1, seed));

    float x00 = lerpf(v000, v100, fx);
    float x10 = lerpf(v010, v110, fx);
    float x01 = lerpf(v001, v101, fx);
    float x11 = lerpf(v011, v111, fx);

    return lerpf(lerpf(x00, x10, fy), lerpf(x01, x11, fy), fz);
}

static float fbm3(float x, float y, float z, int octaves, uint32_t seed)
{
    float sum = 0.0f, amp = 0.5f, norm = 0.0f;
    for (int i = 0; i < octaves; i++) {
        sum += amp * vnoise3(x, y, z, seed + (uint32_t)i * 131u);
        norm += amp;
        x *= 2.03f; y *= 2.01f; z *= 1.97f;
        amp *= 0.5f;
    }
    return sum / norm;
}

/* ------------------------------------------------------------------ */
/* Blackbody colour (Tanner Helland approximation)                     */
/* ------------------------------------------------------------------ */

static vec3 blackbody_rgb(float kelvin)
{
    float t = fmaxf(kelvin, 800.0f) * 0.01f;
    float r, g, b;

    if (t <= 66.0f) {
        r = 1.0f;
        g = (99.4708025861f * logf(t) - 161.1195681661f) / 255.0f;
    } else {
        r = 329.698727446f * powf(t - 60.0f, -0.1332047592f) / 255.0f;
        g = 288.1221695283f * powf(t - 60.0f, -0.0755148492f) / 255.0f;
    }

    if (t >= 66.0f) {
        b = 1.0f;
    } else if (t <= 19.0f) {
        b = 0.0f;
    } else {
        b = (138.5177312231f * logf(t - 10.0f) - 305.0447927307f) / 255.0f;
    }

    return vec(clampf(r, 0.0f, 1.0f),
               clampf(g, 0.0f, 1.0f),
               clampf(b, 0.0f, 1.0f));
}

/* ------------------------------------------------------------------ */
/* Sky: stars + faint nebula                                           */
/* ------------------------------------------------------------------ */

static vec3 star_layer(vec3 d, float scale, float probability,
                       float radius, uint32_t seed)
{
    vec3 p = vmul(d, scale);
    int cx = (int)floorf(p.x);
    int cy = (int)floorf(p.y);
    int cz = (int)floorf(p.z);

    uint32_t h = hash3i(cx, cy, cz, seed);
    if (hash_to_float(h) > probability)
        return vec(0.0f, 0.0f, 0.0f);

    uint32_t h2 = hash_u32(h ^ 0x9e3779b9u);
    vec3 star_pos = vec(cx + hash_to_float(h2),
                        cy + hash_to_float(hash_u32(h2 ^ 0x68bc21ebu)),
                        cz + hash_to_float(hash_u32(h2 ^ 0x02e5be93u)));
    vec3 sd = vnorm(star_pos);

    float cosang = clampf(vdot(d, sd), -1.0f, 1.0f);
    float ang = sqrtf(fmaxf(0.0f, 2.0f * (1.0f - cosang)));

    float u = hash_to_float(hash_u32(h2 ^ 0x1b56c4e9u));
    float rad = radius * (0.55f + 2.2f * u * u);
    float f = clampf(1.0f - ang / rad, 0.0f, 1.0f);
    float core = f * f * (3.0f - 2.0f * f);

    float brightness = 0.14f + 3.6f * powf(u, 5.0f);
    float temp = 2600.0f + 9500.0f * hash_to_float(hash_u32(h2 ^ 0x7a1f3d05u));

    return vmul(blackbody_rgb(temp), core * brightness);
}

static vec3 sky_color(vec3 d, float time)
{
    (void)time;

    /* faint deep-space background */
    vec3 col = vec(0.0004f, 0.0005f, 0.0012f);

    /* subtle nebula clouds */
    float n1 = fbm3(d.x * 2.1f + 3.1f, d.y * 2.1f + 7.7f, d.z * 2.1f + 1.3f,
                    3, 71u);
    float n2 = fbm3(d.x * 4.7f - 2.0f, d.y * 4.7f + 1.0f, d.z * 4.7f + 5.0f,
                    2, 72u);
    float clouds = smoothstepf(0.52f, 0.86f, n1);
    float fine = n2 * n2;
    col = vadd(col, vmul(vec(0.010f, 0.017f, 0.038f), clouds * 0.9f));
    col = vadd(col, vmul(vec(0.030f, 0.010f, 0.022f), clouds * fine * 0.7f));

    /* a faint galactic band */
    vec3 band_n = vnorm(vec(0.25f, 0.82f, -0.51f));
    float band = expf(-powf(vdot(d, band_n) / 0.33f, 2.0f));
    col = vadd(col, vmul(vec(0.005f, 0.008f, 0.018f), band * (0.45f + 0.55f * n1)));

    /* three layers of stars */
    col = vadd(col, star_layer(d, 42.0f, 0.042f, 0.0012f, 1u));
    col = vadd(col, star_layer(d, 78.0f, 0.026f, 0.0010f, 2u));
    col = vadd(col, star_layer(d, 150.0f, 0.014f, 0.0008f, 3u));

    return col;
}


static vec3 disk_emission(vec3 p, vec3 ray_vel, float time)
{
    float r = sqrtf(p.x * p.x + p.z * p.z);
    if (r < DISK_IN || r > DISK_OUT)
        return vec(0.0f, 0.0f, 0.0f);

    float edge = smoothstepf(DISK_IN, DISK_IN + 0.45f, r) *
                 (1.0f - smoothstepf(DISK_OUT * 0.80f, DISK_OUT, r));
    if (edge < 0.001f)
        return vec(0.0f, 0.0f, 0.0f);

    float phi = atan2f(p.z, p.x);
    float omega = 0.70710678f / (r * sqrtf(r)); /* sqrt(M/r^3), M = 1/2 */
    float a = phi + omega * time * 2.0f;
    float lr = logf(r);
    float ca = cosf(a), sa = sinf(a);

    float spiral = a + lr * 2.6f;
    float cs = cosf(spiral), ss = sinf(spiral);
    float n1 = fbm3(cs * 3.2f + 5.0f, ss * 3.2f + 1.0f,
                    lr * 10.0f + time * 0.02f, 3, 11u);
    float n2 = fbm3(ca * 9.0f + 2.0f, sa * 9.0f + 8.0f,
                    lr * 22.0f, 2, 29u);
    float n = clampf(0.55f * n1 + 0.45f * n2, 0.0f, 1.0f);
    float ridge = 1.0f - fabsf(2.0f * n - 1.0f);
    float mod = 0.22f + 1.8f * ridge * ridge;

    float x = DISK_IN / r;
    float temp = 6500.0f * powf(x, 0.75f) * (0.82f + 0.34f * n);
    float bright = powf(x, 4.0f) * mod * 2.2f;
    float rim = expf(-(r - DISK_IN) * (r - DISK_IN) * 2.2f);
    bright *= 1.0f + 1.2f * rim;

    /* Relativistic Doppler beaming + gravitational redshift. */
    vec3 vdir = vnorm(vec(p.z, 0.0f, -p.x)); /* orbital direction */
    float beta = sqrtf(0.5f / r) / sqrtf(1.0f - 1.0f / r);
    beta = fminf(beta, 0.80f);

    vec3 photon_dir = vmul(ray_vel, -1.0f); /* actual light travel direction */
    photon_dir = vnorm(photon_dir);

    float gamma = 1.0f / sqrtf(1.0f - beta * beta);
    float doppler = 1.0f / (gamma * (1.0f - beta * vdot(vdir, photon_dir)));
    float grav = sqrtf(fmaxf(0.0f, 1.0f - RS / r));
    float shift = clampf(grav * doppler, 0.2f, 4.0f);

    vec3 col = blackbody_rgb(temp * shift);
    float boost = powf(shift, 1.8f); /* relativistic beaming */

    return vmul(col, bright * boost * edge);
}

/* ------------------------------------------------------------------ */
/* Geodesic ray tracing                                                */
/* ------------------------------------------------------------------ */

/*
 * For a Schwarzschild black hole, the spatial path of a photon obeys
 *
 *     d^2 x / dλ^2 = -(3/2) h^2 x / r^5,      h = |x × dx/dλ| = const,
 *
 * which is exactly the Binet equation for null geodesics.  We integrate
 * it backwards from the camera with velocity Verlet and look for
 * crossings of the equatorial disk plane.
 */
static vec3 trace_ray(vec3 pos, vec3 dir, float time, float escape_r)
{
    vec3 x = pos;
    vec3 v = dir;
    vec3 hvec = vcross(x, v);
    float h2 = vdot(hvec, hvec);

    vec3 accum = vec(0.0f, 0.0f, 0.0f);
    float transmittance = 1.0f;

    float h = sqrtf(h2);
    float r2 = vdot(x, x);
    float invr = 1.0f / sqrtf(r2);
    float invr5 = invr * invr * invr * invr * invr;
    vec3 acc = vmul(x, -1.5f * h2 * invr5);

    for (int step = 0; step < MAX_STEPS; step++) {
        r2 = vdot(x, x);
        float r = sqrtf(r2);

        if (r < RS * 1.001f)
            return accum; /* crossed the horizon */

        if (r > escape_r && vdot(x, v) > 0.0f) {
            vec3 bg = sky_color(vnorm(v), time);
            return vadd(accum, vmul(bg, transmittance));
        }

        /* Limit both angular and radial step size for accuracy.
         * Smaller angular steps close to the hole, larger far away. */
        float dphi = 0.065f + 0.075f * smoothstepf(1.6f, 6.0f, r);
        float dt = dphi * r2 / (h + 0.02f * r);
        if (dt > 0.15f * r) {
            float vlen = sqrtf(vdot(v, v)) + 1e-5f;
            dt = fminf(dt, 0.16f * r / vlen);
        }
        if (dt > 2.5f)
            dt = 2.5f;

        /* Leapfrog: one force evaluation per step. */
        v = vadd(v, vmul(acc, 0.5f * dt));
        vec3 xn = vadd(x, vmul(v, dt));

        float rn2 = vdot(xn, xn);
        float rn = sqrtf(rn2);
        if (rn < 1e-3f)
            return accum;

        float invrn = 1.0f / rn;
        float invrn5 = invrn * invrn * invrn * invrn * invrn;
        vec3 accn = vmul(xn, -1.5f * h2 * invrn5);

        /* Disk plane crossing (equatorial plane y = 0). */
        if ((x.y < 0.0f) != (xn.y < 0.0f)) {
            float k = x.y / (x.y - xn.y);
            vec3 hit = vadd(x, vmul(vsub(xn, x), k));
            float hr = sqrtf(hit.x * hit.x + hit.z * hit.z);
            if (hr >= DISK_IN && hr <= DISK_OUT) {
                vec3 e = disk_emission(hit, v, time);
                accum = vadd(accum, vmul(e, transmittance));
                transmittance *= 0.16f;
                if (transmittance < 0.02f)
                    return accum;
            }
        }

        v = vadd(v, vmul(accn, 0.5f * dt));
        x = xn;
        acc = accn;
    }

    return accum; /* trapped near the photon sphere */
}

/* ------------------------------------------------------------------ */
/* Camera                                                              */
/* ------------------------------------------------------------------ */

typedef struct {
    float dist;
    float az;
    float el;
    float fov; /* vertical, degrees */
} Camera;

static void camera_basis(const Camera *c, vec3 *pos, vec3 *fwd,
                         vec3 *right, vec3 *up)
{
    float ce = cosf(c->el), se = sinf(c->el);
    *pos = vec(c->dist * ce * cosf(c->az),
               c->dist * se,
               c->dist * ce * sinf(c->az));
    *fwd = vnorm(vmul(*pos, -1.0f));
    vec3 world_up = vec(0.0f, 1.0f, 0.0f);
    *right = vnorm(vcross(*fwd, world_up));
    *up = vcross(*right, *fwd);
}

/* ------------------------------------------------------------------ */
/* Canvas / renderer                                                   */
/* ------------------------------------------------------------------ */

typedef struct {
    int W, H;
    float *hdr;       /* W*H*3 */
    uint32_t *pixels; /* W*H ARGB */
    int bw, bh;
    float *bloom_a;   /* bw*bh*3 */
    float *bloom_b;   /* bw*bh*3 */
} Canvas;

static int canvas_init(Canvas *c, int W, int H)
{
    memset(c, 0, sizeof(*c));
    c->W = W;
    c->H = H;
    c->bw = (W + 3) / 4;
    c->bh = (H + 3) / 4;

    c->hdr = (float *)calloc((size_t)W * H * 3, sizeof(float));
    c->pixels = (uint32_t *)malloc((size_t)W * H * sizeof(uint32_t));
    c->bloom_a = (float *)calloc((size_t)c->bw * c->bh * 3, sizeof(float));
    c->bloom_b = (float *)calloc((size_t)c->bw * c->bh * 3, sizeof(float));

    if (!c->hdr || !c->pixels || !c->bloom_a || !c->bloom_b) {
        free(c->hdr); free(c->pixels); free(c->bloom_a); free(c->bloom_b);
        memset(c, 0, sizeof(*c));
        return 0;
    }
    return 1;
}

static void canvas_free(Canvas *c)
{
    free(c->hdr);
    free(c->pixels);
    free(c->bloom_a);
    free(c->bloom_b);
    memset(c, 0, sizeof(*c));
}

static int g_threads = 4;

typedef struct {
    Canvas *canvas;
    Camera cam;
    float time;
    float escape_r;
    int y0, y1;
} RenderJob;

static void *render_thread(void *arg)
{
#ifdef __APPLE__
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
    RenderJob *job = (RenderJob *)arg;
    Canvas *c = job->canvas;
    vec3 pos, fwd, right, up;
    camera_basis(&job->cam, &pos, &fwd, &right, &up);

    float aspect = (float)c->W / (float)c->H;
    float tan_half = tanf(job->cam.fov * 0.5f * PI_F / 180.0f);
    float time = job->time;

    for (int y = job->y0; y < job->y1; y++) {
        float sy = (1.0f - ((float)y + 0.5f) / (float)c->H * 2.0f) * tan_half;
        float *row = c->hdr + (size_t)y * c->W * 3;

        for (int x = 0; x < c->W; x++) {
            float sx = (((float)x + 0.5f) / (float)c->W * 2.0f - 1.0f) *
                       aspect * tan_half;
            vec3 dir = vnorm(vadd(fwd, vadd(vmul(right, sx), vmul(up, sy))));
            vec3 col = trace_ray(pos, dir, time, job->escape_r);

            row[x * 3 + 0] = col.x;
            row[x * 3 + 1] = col.y;
            row[x * 3 + 2] = col.z;
        }
    }
    return NULL;
}

static void render_hdr(Canvas *c, const Camera *cam, float time)
{
    float escape_r = fmaxf(DISK_OUT + 3.0f, cam->dist + 2.0f);
    pthread_t threads[MAX_THREADS];
    RenderJob jobs[MAX_THREADS];
    int n = g_threads;
    if (n > MAX_THREADS) n = MAX_THREADS;

    for (int i = 0; i < n; i++) {
        jobs[i].canvas = c;
        jobs[i].cam = *cam;
        jobs[i].time = time;
        jobs[i].escape_r = escape_r;
        jobs[i].y0 = c->H * i / n;
        jobs[i].y1 = c->H * (i + 1) / n;
        if (pthread_create(&threads[i], NULL, render_thread, &jobs[i]) != 0) {
            /* Fall back to rendering this slice on the main thread. */
            render_thread(&jobs[i]);
            threads[i] = 0;
        }
    }
    for (int i = 0; i < n; i++) {
        if (threads[i])
            pthread_join(threads[i], NULL);
    }
}

/* ------------------------------------------------------------------ */
/* Post-processing: bloom + ACES tone mapping                          */
/* ------------------------------------------------------------------ */

static void box_blur(float *buf, float *tmp, int w, int h, int radius)
{
    int span = radius * 2 + 1;

    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            float r = 0.0f, g = 0.0f, b = 0.0f;
            for (int k = -radius; k <= radius; k++) {
                int xx = x + k;
                if (xx < 0) xx = 0;
                if (xx >= w) xx = w - 1;
                size_t i = ((size_t)y * w + xx) * 3;
                r += buf[i]; g += buf[i + 1]; b += buf[i + 2];
            }
            size_t o = ((size_t)y * w + x) * 3;
            tmp[o] = r / span; tmp[o + 1] = g / span; tmp[o + 2] = b / span;
        }
    }

    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            float r = 0.0f, g = 0.0f, b = 0.0f;
            for (int k = -radius; k <= radius; k++) {
                int yy = y + k;
                if (yy < 0) yy = 0;
                if (yy >= h) yy = h - 1;
                size_t i = ((size_t)yy * w + x) * 3;
                r += tmp[i]; g += tmp[i + 1]; b += tmp[i + 2];
            }
            size_t o = ((size_t)y * w + x) * 3;
            buf[o] = r / span; buf[o + 1] = g / span; buf[o + 2] = b / span;
        }
    }
}

static void bloom_sample(const float *buf, int w, int h, float x, float y,
                         float out[3])
{
    x -= 0.5f;
    y -= 0.5f;
    int x0 = (int)floorf(x), y0 = (int)floorf(y);
    float fx = x - x0, fy = y - y0;
    int x1 = x0 + 1, y1 = y0 + 1;

    if (x0 < 0) x0 = 0; if (x0 >= w) x0 = w - 1;
    if (x1 < 0) x1 = 0; if (x1 >= w) x1 = w - 1;
    if (y0 < 0) y0 = 0; if (y0 >= h) y0 = h - 1;
    if (y1 < 0) y1 = 0; if (y1 >= h) y1 = h - 1;

    for (int ch = 0; ch < 3; ch++) {
        float a = buf[((size_t)y0 * w + x0) * 3 + ch];
        float b = buf[((size_t)y0 * w + x1) * 3 + ch];
        float c = buf[((size_t)y1 * w + x0) * 3 + ch];
        float d = buf[((size_t)y1 * w + x1) * 3 + ch];
        out[ch] = lerpf(lerpf(a, b, fx), lerpf(c, d, fx), fy);
    }
}

static inline float aces_tonemap(float x)
{
    x = fmaxf(x, 0.0f);
    float y = (x * (2.51f * x + 0.03f)) / (x * (2.43f * x + 0.59f) + 0.14f);
    return clampf(y, 0.0f, 1.0f);
}

static void postprocess(Canvas *c, float exposure, float bloom_strength)
{
    int W = c->W, H = c->H;
    int bw = c->bw, bh = c->bh;

    /* Bright-pass downsample. */
    for (int by = 0; by < bh; by++) {
        for (int bx = 0; bx < bw; bx++) {
            float r = 0.0f, g = 0.0f, b = 0.0f;
            int count = 0;
            for (int dy = 0; dy < 4; dy++) {
                int y = by * 4 + dy;
                if (y >= H) break;
                for (int dx = 0; dx < 4; dx++) {
                    int x = bx * 4 + dx;
                    if (x >= W) break;
                    size_t i = ((size_t)y * W + x) * 3;
                    r += c->hdr[i]; g += c->hdr[i + 1]; b += c->hdr[i + 2];
                    count++;
                }
            }
            float inv = 1.0f / (float)(count > 0 ? count : 1);
            r *= inv; g *= inv; b *= inv;

            float luma = 0.2126f * r + 0.7152f * g + 0.0722f * b;
            float w = smoothstepf(0.9f, 2.2f, luma);
            size_t o = ((size_t)by * bw + bx) * 3;
            c->bloom_a[o] = r * w;
            c->bloom_a[o + 1] = g * w;
            c->bloom_a[o + 2] = b * w;
        }
    }

    box_blur(c->bloom_a, c->bloom_b, bw, bh, 3);
    box_blur(c->bloom_a, c->bloom_b, bw, bh, 5);

    for (int y = 0; y < H; y++) {
        for (int x = 0; x < W; x++) {
            size_t i = ((size_t)y * W + x) * 3;
            float bl[3];
            bloom_sample(c->bloom_a, bw, bh,
                         ((float)x + 0.5f) * (float)bw / (float)W,
                         ((float)y + 0.5f) * (float)bh / (float)H,
                         bl);

            float rgb[3];
            for (int ch = 0; ch < 3; ch++) {
                float v = c->hdr[i + ch] + bl[ch] * bloom_strength;
                v = aces_tonemap(v * exposure);
                v = powf(v, 1.0f / 2.2f);
                rgb[ch] = v;
            }

            float luma = 0.2126f * rgb[0] + 0.7152f * rgb[1] + 0.0722f * rgb[2];
            for (int ch = 0; ch < 3; ch++) {
                rgb[ch] = clampf(luma + (rgb[ch] - luma) * 1.30f, 0.0f, 1.0f);
            }

            uint32_t dith = hash2i(x, y, 999u);
            float d = (hash_to_float(dith) - 0.5f) * (1.0f / 255.0f);

            int ri = (int)(clampf(rgb[0] + d, 0.0f, 1.0f) * 255.0f + 0.5f);
            int gi = (int)(clampf(rgb[1] + d, 0.0f, 1.0f) * 255.0f + 0.5f);
            int bi = (int)(clampf(rgb[2] + d, 0.0f, 1.0f) * 255.0f + 0.5f);

            c->pixels[(size_t)y * W + x] =
                0xff000000u | ((uint32_t)ri << 16) |
                ((uint32_t)gi << 8) | (uint32_t)bi;
        }
    }
}

static int write_ppm(const char *path, const Canvas *c)
{
    FILE *f = fopen(path, "wb");
    if (!f) {
        fprintf(stderr, "Cannot open %s\n", path);
        return 0;
    }
    fprintf(f, "P6\n%d %d\n255\n", c->W, c->H);
    for (int y = 0; y < c->H; y++) {
        for (int x = 0; x < c->W; x++) {
            uint32_t p = c->pixels[(size_t)y * c->W + x];
            unsigned char px[3] = {
                (unsigned char)((p >> 16) & 0xff),
                (unsigned char)((p >> 8) & 0xff),
                (unsigned char)(p & 0xff)
            };
            fwrite(px, 1, 3, f);
        }
    }
    fclose(f);
    return 1;
}

/* ------------------------------------------------------------------ */
/* Main                                                                */
/* ------------------------------------------------------------------ */

static const int QUALITY[][2] = {
    { 480, 270 },
    { 640, 360 },
    { 800, 450 },
    { 960, 540 },
    { 1280, 720 },
};

static void reset_camera(Camera *cam)
{
    cam->dist = 18.0f;
    cam->az = 0.85f;
    cam->el = 0.12f;
    cam->fov = 46.0f;
}

static void print_usage(const char *argv0)
{
    printf("Usage: %s [options]\n\n", argv0);
    printf("  --frame FILE     render one frame to a PPM file (headless)\n");
    printf("  --bench N        benchmark N frames (headless)\n");
    printf("  --width N        internal render width\n");
    printf("  --height N       internal render height\n");
    printf("  --dist F         camera distance in rs (default 18)\n");
    printf("  --az F           camera azimuth, radians\n");
    printf("  --el F           camera elevation, radians\n");
    printf("  --fov F          vertical field of view, degrees\n");
    printf("  --time F         simulation time, seconds\n");
    printf("  --exposure F     exposure (default 0.75)\n");
    printf("  --bloom F        bloom strength (default 0.35)\n");
    printf("  --threads N      worker threads (default: all cores)\n");
    printf("\nInteractive controls: drag to orbit, wheel to zoom, 1-5 quality,\n");
    printf("space pause, A auto-orbit, R reset, F fullscreen, S screenshot,\n");
    printf("[ ] exposure, Esc quit.\n");
}

int main(int argc, char **argv)
{
    int W = 640, H = 360;
    Camera cam;
    reset_camera(&cam);
    float sim_time = 0.0f;
    float exposure = 0.75f;
    float bloom = 0.35f;
    const char *frame_path = NULL;
    int bench_frames = 0;
    int thread_override = 0;

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        int has_next = (i + 1 < argc);
        if (!strcmp(a, "--help") || !strcmp(a, "-h")) {
            print_usage(argv[0]);
            return 0;
        } else if (!strcmp(a, "--frame") && has_next) {
            frame_path = argv[++i];
        } else if (!strcmp(a, "--bench") && has_next) {
            bench_frames = atoi(argv[++i]);
        } else if (!strcmp(a, "--width") && has_next) {
            W = atoi(argv[++i]);
        } else if (!strcmp(a, "--height") && has_next) {
            H = atoi(argv[++i]);
        } else if (!strcmp(a, "--dist") && has_next) {
            cam.dist = (float)atof(argv[++i]);
        } else if (!strcmp(a, "--az") && has_next) {
            cam.az = (float)atof(argv[++i]);
        } else if (!strcmp(a, "--el") && has_next) {
            cam.el = (float)atof(argv[++i]);
        } else if (!strcmp(a, "--fov") && has_next) {
            cam.fov = (float)atof(argv[++i]);
        } else if (!strcmp(a, "--time") && has_next) {
            sim_time = (float)atof(argv[++i]);
        } else if (!strcmp(a, "--exposure") && has_next) {
            exposure = (float)atof(argv[++i]);
        } else if (!strcmp(a, "--bloom") && has_next) {
            bloom = (float)atof(argv[++i]);
        } else if (!strcmp(a, "--threads") && has_next) {
            thread_override = atoi(argv[++i]);
        } else {
            fprintf(stderr, "Unknown option: %s\n", a);
            print_usage(argv[0]);
            return 1;
        }
    }

    W = (int)clampf((float)W, 160.0f, 1920.0f);
    H = (int)clampf((float)H, 90.0f, 1080.0f);
    cam.dist = clampf(cam.dist, 8.0f, 40.0f);
    cam.el = clampf(cam.el, -1.45f, 1.45f);
    cam.fov = clampf(cam.fov, 20.0f, 100.0f);

    g_threads = (int)sysconf(_SC_NPROCESSORS_ONLN);
    if (thread_override > 0)
        g_threads = thread_override;
    if (g_threads < 1) g_threads = 1;
    if (g_threads > MAX_THREADS) g_threads = MAX_THREADS;

    Canvas canvas;
    if (!canvas_init(&canvas, W, H)) {
        fprintf(stderr, "Out of memory\n");
        return 1;
    }

    if (frame_path || bench_frames > 0) {
        if (bench_frames > 0) {
            struct timespec t0, t1;
            clock_gettime(CLOCK_MONOTONIC, &t0);
            for (int i = 0; i < bench_frames; i++) {
                render_hdr(&canvas, &cam, sim_time);
                postprocess(&canvas, exposure, bloom);
                sim_time += 1.0f / 60.0f;
            }
            clock_gettime(CLOCK_MONOTONIC, &t1);
            double sec = (double)(t1.tv_sec - t0.tv_sec) +
                         (double)(t1.tv_nsec - t0.tv_nsec) * 1e-9;
            printf("%d frames in %.3f s: %.1f fps  (%dx%d, %d threads)\n",
                   bench_frames, sec, bench_frames / sec, W, H, g_threads);
        } else {
            render_hdr(&canvas, &cam, sim_time);
            postprocess(&canvas, exposure, bloom);
            if (!write_ppm(frame_path, &canvas))
                return 1;
            printf("Wrote %s (%dx%d)\n", frame_path, W, H);
        }
        canvas_free(&canvas);
        return 0;
    }

    if (SDL_Init(SDL_INIT_VIDEO) != 0) {
        fprintf(stderr, "SDL_Init failed: %s\n", SDL_GetError());
        canvas_free(&canvas);
        return 1;
    }

    SDL_Window *win = SDL_CreateWindow(
        "Black hole — Schwarzschild ray tracer",
        SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED,
        1280, 720,
        SDL_WINDOW_RESIZABLE | SDL_WINDOW_ALLOW_HIGHDPI);
    if (!win) {
        fprintf(stderr, "SDL_CreateWindow failed: %s\n", SDL_GetError());
        SDL_Quit();
        canvas_free(&canvas);
        return 1;
    }

    SDL_Renderer *ren = SDL_CreateRenderer(
        win, -1, SDL_RENDERER_ACCELERATED | SDL_RENDERER_PRESENTVSYNC);
    if (!ren)
        ren = SDL_CreateRenderer(win, -1, SDL_RENDERER_SOFTWARE);
    if (!ren) {
        fprintf(stderr, "SDL_CreateRenderer failed: %s\n", SDL_GetError());
        SDL_DestroyWindow(win);
        SDL_Quit();
        canvas_free(&canvas);
        return 1;
    }

    printf("Black hole simulation\n"
           "  drag: orbit   wheel: zoom   1-5: quality   space: pause\n"
           "  A: auto-orbit  R: reset  F: fullscreen  S: screenshot  Esc: quit\n");

    SDL_Texture *tex = SDL_CreateTexture(ren, SDL_PIXELFORMAT_ARGB8888,
                                         SDL_TEXTUREACCESS_STREAMING,
                                         canvas.W, canvas.H);
    if (!tex) {
        fprintf(stderr, "SDL_CreateTexture failed: %s\n", SDL_GetError());
        SDL_DestroyRenderer(ren);
        SDL_DestroyWindow(win);
        SDL_Quit();
        canvas_free(&canvas);
        return 1;
    }
    SDL_SetTextureScaleMode(tex, SDL_ScaleModeLinear);

    int running = 1;
    int dragging = 0;
    int paused = 0;
    int auto_orbit = 1;
    int fullscreen = 0;
    int mouse_x = 0, mouse_y = 0;
    float fps_timer = 0.0f;
    int fps_frames = 0;
    float fps = 0.0f;
    float auto_orbit_speed = 0.022f;

    Uint64 prev_counter = SDL_GetPerformanceCounter();
    float perf_freq = (float)SDL_GetPerformanceFrequency();

    while (running) {
        SDL_Event e;
        while (SDL_PollEvent(&e)) {
            if (e.type == SDL_QUIT) {
                running = 0;
            } else if (e.type == SDL_KEYDOWN) {
                switch (e.key.keysym.sym) {
                case SDLK_ESCAPE:
                case SDLK_q:
                    running = 0;
                    break;
                case SDLK_SPACE:
                    paused = !paused;
                    break;
                case SDLK_r:
                    reset_camera(&cam);
                    exposure = 0.75f;
                    break;
                case SDLK_a:
                    auto_orbit = !auto_orbit;
                    break;
                case SDLK_f:
                    fullscreen = !fullscreen;
                    SDL_SetWindowFullscreen(
                        win, fullscreen ? SDL_WINDOW_FULLSCREEN_DESKTOP : 0);
                    break;
                case SDLK_s: {
                    char name[64];
                    snprintf(name, sizeof(name), "blackhole_%ld.bmp",
                             (long)time(NULL));
                    SDL_Surface *surf = SDL_CreateRGBSurfaceWithFormatFrom(
                        canvas.pixels, canvas.W, canvas.H, 32,
                        canvas.W * (int)sizeof(uint32_t),
                        SDL_PIXELFORMAT_ARGB8888);
                    if (surf) {
                        if (SDL_SaveBMP(surf, name) == 0)
                            printf("Saved %s\n", name);
                        SDL_FreeSurface(surf);
                    }
                    break;
                }
                case SDLK_1: case SDLK_2: case SDLK_3:
                case SDLK_4: case SDLK_5: {
                    int q = e.key.keysym.sym - SDLK_1;
                    if (q < (int)(sizeof(QUALITY) / sizeof(QUALITY[0]))) {
                        int nw = QUALITY[q][0], nh = QUALITY[q][1];
                        if (nw != canvas.W || nh != canvas.H) {
                            Canvas nc;
                            if (canvas_init(&nc, nw, nh)) {
                                SDL_Texture *nt = SDL_CreateTexture(
                                    ren, SDL_PIXELFORMAT_ARGB8888,
                                    SDL_TEXTUREACCESS_STREAMING, nw, nh);
                                if (nt) {
                                    SDL_SetTextureScaleMode(nt,
                                                            SDL_ScaleModeLinear);
                                    SDL_DestroyTexture(tex);
                                    canvas_free(&canvas);
                                    canvas = nc;
                                    tex = nt;
                                } else {
                                    canvas_free(&nc);
                                }
                            }
                        }
                    }
                    break;
                }
                case SDLK_LEFTBRACKET:
                    exposure = fmaxf(0.15f, exposure * 0.9f);
                    break;
                case SDLK_RIGHTBRACKET:
                    exposure = fminf(6.0f, exposure * 1.1f);
                    break;
                default:
                    break;
                }
            } else if (e.type == SDL_MOUSEBUTTONDOWN &&
                       e.button.button == SDL_BUTTON_LEFT) {
                dragging = 1;
                mouse_x = e.button.x;
                mouse_y = e.button.y;
            } else if (e.type == SDL_MOUSEBUTTONUP &&
                       e.button.button == SDL_BUTTON_LEFT) {
                dragging = 0;
            } else if (e.type == SDL_MOUSEMOTION && dragging) {
                int dx = e.motion.x - mouse_x;
                int dy = e.motion.y - mouse_y;
                mouse_x = e.motion.x;
                mouse_y = e.motion.y;
                cam.az -= (float)dx * 0.005f;
                cam.el = clampf(cam.el + (float)dy * 0.005f, -1.45f, 1.45f);
            } else if (e.type == SDL_MOUSEWHEEL) {
                cam.dist = clampf(cam.dist * powf(1.12f, -(float)e.wheel.y),
                                  8.0f, 40.0f);
            }
        }

        Uint64 now = SDL_GetPerformanceCounter();
        float dt = (float)(now - prev_counter) / perf_freq;
        prev_counter = now;
        if (dt > 0.1f) dt = 0.1f;

        if (!paused)
            sim_time += dt;
        if (auto_orbit && !dragging)
            cam.az += dt * auto_orbit_speed;

        render_hdr(&canvas, &cam, sim_time);
        postprocess(&canvas, exposure, bloom);

        SDL_UpdateTexture(tex, NULL, canvas.pixels,
                          canvas.W * (int)sizeof(uint32_t));
        SDL_RenderClear(ren);
        SDL_RenderCopy(ren, tex, NULL, NULL);
        SDL_RenderPresent(ren);

        fps_frames++;
        fps_timer += dt;
        if (fps_timer >= 0.5f) {
            fps = (float)fps_frames / fps_timer;
            fps_timer = 0.0f;
            fps_frames = 0;
            char title[160];
            snprintf(title, sizeof(title),
                     "Black hole  |  %.0f fps  |  %dx%d%s  |  drag: orbit, wheel: zoom",
                     fps, canvas.W, canvas.H, paused ? "  [paused]" : "");
            SDL_SetWindowTitle(win, title);
        }
    }

    SDL_DestroyTexture(tex);
    SDL_DestroyRenderer(ren);
    SDL_DestroyWindow(win);
    SDL_Quit();
    canvas_free(&canvas);
    return 0;
}
