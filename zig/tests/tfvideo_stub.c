// Owned ABI fixture for the Linux loader layout test; no FFmpeg, model or device.
#include <stddef.h>
#include <stdint.h>
#include <string.h>

typedef struct {
    int64_t frames;
    int rate_num, rate_den, width, height, counted;
} Info;
typedef int (*FrameFn)(void *, int, int, const uint8_t *, int, int, int);

const char *tf_video_version(void) { return "9.0.2"; }

int tf_video_open(const uint8_t *bytes, size_t len, void **handle, Info *info) {
    static int container;
    *handle = NULL;
    if (len != 4 || memcmp(bytes, "stub", 4)) return -1;
    *handle = &container;
    *info = (Info){1, 1, 1, 1, 1, 0};
    return 0;
}

#ifndef TFVIDEO_STUB_NO_BOUNDED
// Check the Zig bridge passes the three C ints in ABI order.
int tf_video_open_bounded(const uint8_t *bytes, size_t len, const uint32_t *limits, void **handle, Info *info) {
    if (limits[0] != 1920 || limits[1] != 2073600 || limits[2] != 1024) return -8;
    return tf_video_open(bytes, len, handle, info);
}

const double *tf_video_timestamps(const void *handle) {
    static const double times[] = {0.0};
    return handle ? times : NULL;
}
#endif

#ifndef TFVIDEO_STUB_NO_FRAMES
int tf_video_frames(void *handle, const int *indices, int n, FrameFn take, void *ctx) {
    static const uint8_t rgb[] = {1, 2, 3};
    (void)handle;
    for (int k = 0; k < n; ++k) {
        if (indices[k] != 0) return -6;
        if (take(ctx, k, indices[k], rgb, 1, 1, 3)) return -7;
    }
    return n;
}
#endif

#ifndef TFVIDEO_STUB_NO_ENCODER
// The encoder ABI without an encoder: an open refuses with -2 (no permitted encoder in this stub).
typedef struct {
    int width, height, fps_num, fps_den, container, quality;
} EncOptions;

typedef struct {
    int width, height, fps_num, fps_den, container, quality;
    int sample_rate, channels, audio_bitrate;
} EncAvOptions;

int tf_video_enc_open(void **out, const EncOptions *opts) {
    (void)opts;
    if (out) *out = NULL;
    return -2;
}

int tf_video_enc_open_av(void **out, const EncAvOptions *opts) {
    (void)opts;
    if (out) *out = NULL;
    return -2;
}

int tf_video_enc_frame(void *handle, const uint8_t *rgb, size_t len) {
    (void)handle;
    (void)rgb;
    (void)len;
    return -4;
}

int tf_video_enc_audio_f32(void *handle, const float *interleaved, size_t num_frames) {
    (void)handle;
    (void)interleaved;
    (void)num_frames;
    return -4;
}

int tf_video_enc_finish(void *handle, uint8_t **buf, size_t *len) {
    (void)handle;
    if (buf) *buf = NULL;
    if (len) *len = 0;
    return -4;
}

void tf_video_enc_free_buf(uint8_t *buf) { (void)buf; }

void tf_video_enc_close(void *handle) { (void)handle; }
#endif

void tf_video_close(void *handle) { (void)handle; }
