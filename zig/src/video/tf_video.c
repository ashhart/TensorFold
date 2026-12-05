// libtfvideo: a video's stream facts and RGB frames as transformers' read_video_pyav reads them, over FFmpeg 9.0.2.
// Combines 12-thread CPU frame/slice decoding (lowest latency on short <=1080p clips) with cached-context NVIDIA
// Blackwell hardware NVDEC (*_cuvid via dynamic ffnvcodec + AV_PIX_FMT_CUDA zero-copy skip for unwanted frames)
// for 4K/long clips or TF_THOR_NVDEC=1, with clean fallback to CPU decoding everywhere.
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/cpu.h>
#include <libavutil/ffversion.h>
#include <libavutil/hwcontext.h>
#include <libswscale/swscale.h>
#include <pthread.h>
#include <stdint.h>
#include "mem_seek.h"
#include <stdlib.h>
#include <string.h>

typedef struct {
    int64_t frames;           // the stream's nb_frames, or (counted = 1) its packets when the container doesn't say
    int rate_num, rate_den;   // the stream's average frame rate (0/1 when unknown)
    int width, height;
    int counted;
} tf_video_info;

// One decoded frame: `rgb` holds height rows of width * 3 bytes, `stride` bytes apart; nonzero stops the decode.
typedef int (*tf_frame_fn)(void* ctx, int k, int index, const uint8_t* rgb, int width, int height, int stride);

enum {
    TF_OK = 0,
    TF_INVALID = -1,      // not a container FFmpeg reads here
    TF_NO_STREAM = -2,    // no video stream
    TF_NO_DECODER = -3,   // a codec this build doesn't decode
    TF_MEMORY = -4,
    TF_DECODE = -5,       // the stream failed to decode
    TF_SHORT = -6,        // the stream ended before a wanted index
    TF_STOPPED = -7,      // the callback stopped it
};

// Frame threads for multi-core CPU decoding (Neoverse-V3AE 14-core / x86).
#define TF_FRAME_THREADS 12

typedef struct { const uint8_t* data; size_t len, pos; } mem_t;

typedef struct tf_video {
    mem_t mem;
    AVFormatContext* fmt;
    AVIOContext* io;
    int stream;
    int64_t frames;
} tf_video;

static pthread_mutex_t g_hw_mu = PTHREAD_MUTEX_INITIALIZER;
static AVBufferRef* g_hw_ctx = NULL;
static int g_hw_tried = 0;

static AVBufferRef* get_cuda_hw_ctx(void) {
    pthread_mutex_lock(&g_hw_mu);
    if (!g_hw_tried) {
        g_hw_tried = 1;
        if (av_hwdevice_ctx_create(&g_hw_ctx, AV_HWDEVICE_TYPE_CUDA, NULL, NULL, 0) < 0) {
            g_hw_ctx = NULL;
        }
    }
    AVBufferRef* ref = g_hw_ctx ? av_buffer_ref(g_hw_ctx) : NULL;
    pthread_mutex_unlock(&g_hw_mu);
    return ref;
}

static enum AVPixelFormat get_cuda_fmt(AVCodecContext* ctx, const enum AVPixelFormat* fmts) {
    (void)ctx;
    for (const enum AVPixelFormat* p = fmts; *p != AV_PIX_FMT_NONE; ++p)
        if (*p == AV_PIX_FMT_CUDA) return *p;
    return fmts[0];
}

static int mem_read(void* o, uint8_t* buf, int n) {
    mem_t* m = (mem_t*)o;
    if (m->pos >= m->len) return AVERROR_EOF;
    size_t k = m->len - m->pos < (size_t)n ? m->len - m->pos : (size_t)n;
    memcpy(buf, m->data + m->pos, k);
    m->pos += k;
    return (int)k;
}

static int64_t mem_seek(void* o, int64_t off, int whence) {
    mem_t* m = (mem_t*)o;
    if (whence == AVSEEK_SIZE) return (int64_t)m->len;
    whence &= ~AVSEEK_FORCE;
    int64_t base = whence == SEEK_CUR ? (int64_t)m->pos : whence == SEEK_END ? (int64_t)m->len : 0;
    int64_t at = tf_mem_seek_at(m->len, off, base);
    if (at < 0) return -1;
    m->pos = (size_t)at;
    return at;
}

// PyAV's _set_frame_colorspace(frame, colorspace, UNSPECIFIED): an SWS_CS_* value names the frame's colour space.
static void set_colorspace(AVFrame* f, int cs) {
    if (cs == SWS_CS_ITU709) f->colorspace = AVCOL_SPC_BT709;
    else if (cs == SWS_CS_FCC) f->colorspace = AVCOL_SPC_FCC;
    else if (cs == SWS_CS_ITU601) f->colorspace = AVCOL_SPC_SMPTE170M;
    else if (cs == SWS_CS_SMPTE240M) f->colorspace = AVCOL_SPC_SMPTE240M;
    else if (cs == SWS_CS_BT2020) f->colorspace = AVCOL_SPC_BT2020_NCL;
}

const char* tf_video_version(void) { return FFMPEG_VERSION; }

void tf_video_close(tf_video* v) {
    if (!v) return;
    if (v->fmt) avformat_close_input(&v->fmt);
    if (v->io) { av_freep(&v->io->buffer); avio_context_free(&v->io); }
    free(v);
}

// The container in `data` (which must outlive the handle) and its first video stream's facts.
int tf_video_open(const uint8_t* data, size_t len, tf_video** out, tf_video_info* info) {
    *out = NULL;
    memset(info, 0, sizeof(*info));
    av_log_set_level(AV_LOG_QUIET);
    tf_video* v = calloc(1, sizeof(tf_video));
    if (!v) return TF_MEMORY;
    v->mem = (mem_t){data, len, 0};
    unsigned char* buf = av_malloc(1 << 16);
    if (!buf) { free(v); return TF_MEMORY; }
    v->io = avio_alloc_context(buf, 1 << 16, 0, &v->mem, mem_read, NULL, mem_seek);
    if (!v->io) { av_free(buf); free(v); return TF_MEMORY; }
    v->fmt = avformat_alloc_context();
    if (!v->fmt) { tf_video_close(v); return TF_MEMORY; }
    v->fmt->pb = v->io;
    if (avformat_open_input(&v->fmt, NULL, NULL, NULL) < 0) { v->fmt = NULL; tf_video_close(v); return TF_INVALID; }
    if (avformat_find_stream_info(v->fmt, NULL) < 0) { tf_video_close(v); return TF_INVALID; }
    v->stream = -1;   // PyAV's streams.video[0]: the first video stream
    for (unsigned i = 0; i < v->fmt->nb_streams; ++i)
        if (v->fmt->streams[i]->codecpar->codec_type == AVMEDIA_TYPE_VIDEO) { v->stream = (int)i; break; }
    if (v->stream < 0) { tf_video_close(v); return TF_NO_STREAM; }
    AVStream* st = v->fmt->streams[v->stream];
    info->frames = st->nb_frames;
    info->rate_num = st->avg_frame_rate.num;
    info->rate_den = st->avg_frame_rate.den;
    info->width = st->codecpar->width;
    info->height = st->codecpar->height;
    if (!avcodec_find_decoder(st->codecpar->codec_id)) { tf_video_close(v); return TF_NO_DECODER; }
    if (info->frames <= 0) {   // Matroska and WebM keep no count: the stream's packets, one a shown frame, then back
        AVPacket* pkt = av_packet_alloc();
        if (!pkt) { tf_video_close(v); return TF_MEMORY; }
        int64_t n = 0;
        while (av_read_frame(v->fmt, pkt) >= 0) {
            if (pkt->stream_index == v->stream) ++n;
            av_packet_unref(pkt);
        }
        av_packet_free(&pkt);
        info->frames = n;
        info->counted = 1;
    }
    v->frames = info->frames;
    *out = v;
    return TF_OK;
}

// PyAV's _reformat of `frame` into `rgb`, then to `fn` as indices[k] (frame `at`): 0, or the TF_* code that ends it.
static int put(struct SwsContext* sws, AVFrame* rgb, AVFrame* frame, tf_frame_fn fn, void* ctx, int k, int at) {
    av_frame_unref(rgb);
    av_frame_copy_props(rgb, frame);
    set_colorspace(frame, (int)frame->colorspace);
    rgb->colorspace = frame->colorspace;
    rgb->color_range = frame->color_range;
    set_colorspace(rgb, (int)frame->colorspace);
    const enum AVColorTransferCharacteristic trc = frame->color_trc;
    const enum AVColorPrimaries pri = frame->color_primaries;
    frame->color_trc = rgb->color_trc = AVCOL_TRC_UNSPECIFIED;
    frame->color_primaries = rgb->color_primaries = AVCOL_PRI_UNSPECIFIED;
    rgb->format = AV_PIX_FMT_RGB24;
    rgb->width = frame->width;
    rgb->height = frame->height;
    if (av_frame_get_buffer(rgb, 0) < 0) return TF_MEMORY;
    int e = sws_scale_frame(sws, rgb, frame);
    frame->color_trc = trc;
    frame->color_primaries = pri;
    if (e < 0) return TF_DECODE;
    return fn(ctx, k, at, rgb->data[0], rgb->width, rgb->height, rgb->linesize[0]) != 0 ? TF_STOPPED : 0;
}

static const char* cuvid_name(enum AVCodecID id) {
    switch (id) {
        case AV_CODEC_ID_H264: return "h264_cuvid";
        case AV_CODEC_ID_HEVC: return "hevc_cuvid";
        case AV_CODEC_ID_VP8:  return "vp8_cuvid";
        case AV_CODEC_ID_VP9:  return "vp9_cuvid";
        default: return NULL;
    }
}

// Cached-context Blackwell / CUDA hardware NVDEC path with AV_PIX_FMT_CUDA zero-copy skip on unwanted frames.
static int decode_nvdec(tf_video* v, const int* indices, int n, int* next, tf_frame_fn fn, void* ctx) {
    AVStream* st = v->fmt->streams[v->stream];
    const char* name = cuvid_name(st->codecpar->codec_id);
    if (!name) return TF_DECODE;
    const AVCodec* codec = avcodec_find_decoder_by_name(name);
    if (!codec) return TF_DECODE;
    AVBufferRef* hw_ctx = get_cuda_hw_ctx();
    if (!hw_ctx) return TF_DECODE;

    int rc = TF_DECODE;
    AVCodecContext* dec = avcodec_alloc_context3(codec);
    AVPacket* pkt = av_packet_alloc();
    AVFrame* frame = av_frame_alloc();
    AVFrame* sw = av_frame_alloc();
    AVFrame* rgb = av_frame_alloc();
    struct SwsContext* sws = sws_alloc_context();
    if (!dec || !pkt || !frame || !sw || !rgb || !sws) { rc = TF_MEMORY; goto done; }
    if (avcodec_parameters_to_context(dec, st->codecpar) < 0) goto done;
    dec->pkt_timebase = st->time_base;
    dec->hw_device_ctx = av_buffer_ref(hw_ctx);
    dec->get_format = get_cuda_fmt;
    if (avcodec_open2(dec, codec, NULL) < 0) goto done;
    if (av_seek_frame(v->fmt, v->stream, 0, AVSEEK_FLAG_BACKWARD) < 0)
        avformat_seek_file(v->fmt, -1, INT64_MIN, 0, 0, 0);
    sws->threads = 0;
    sws->flags = SWS_BILINEAR;

    int at = 0, flushing = 0, has_pkt = 0;
    while (*next < n) {
        if (!flushing) {
            if (!has_pkt) {
                int e = av_read_frame(v->fmt, pkt);
                if (e < 0) {
                    flushing = 1;
                    avcodec_send_packet(dec, NULL);
                } else if (pkt->stream_index == v->stream) {
                    has_pkt = 1;
                } else {
                    av_packet_unref(pkt);
                    continue;
                }
            }
            if (has_pkt) {
                int se = avcodec_send_packet(dec, pkt);
                if (se == 0) {
                    av_packet_unref(pkt);
                    has_pkt = 0;
                } else if (se != AVERROR(EAGAIN)) {
                    av_packet_unref(pkt);
                    has_pkt = 0;
                    goto done;
                }
            }
        }
        for (;;) {
            int e = avcodec_receive_frame(dec, frame);
            if (e == AVERROR(EAGAIN)) break;
            if (e == AVERROR_EOF) { rc = (*next == n) ? *next : TF_SHORT; goto done; }
            if (e < 0) goto done;
            if (at == indices[*next]) {
                AVFrame* src = frame;
                if (frame->format == AV_PIX_FMT_CUDA) {
                    av_frame_unref(sw);
                    if (av_hwframe_transfer_data(sw, frame, 0) < 0) goto done;
                    av_frame_copy_props(sw, frame);
                    src = sw;
                }
                int r = put(sws, rgb, src, fn, ctx, *next, at);
                if (r) { rc = r; goto done; }
                ++*next;
            }
            ++at;
            av_frame_unref(frame);
            if (*next == n) break;
        }
    }
    if (has_pkt) av_packet_unref(pkt);
    rc = *next;
done:
    sws_freeContext(sws);
    av_frame_free(&rgb);
    av_frame_free(&sw);
    av_frame_free(&frame);
    av_packet_free(&pkt);
    avcodec_free_context(&dec);
    av_buffer_unref(&hw_ctx);
    return rc;
}

// Multi-threaded CPU frame+slice decode (H.264, HEVC, VP8, VP9, MPEG-4) with clean fallback to slice-only decode.
static int decode_cpu(tf_video* v, int threads, const int* indices, int n, int* next, tf_frame_fn fn, void* ctx) {
    int rc = TF_DECODE;
    AVStream* st = v->fmt->streams[v->stream];
    const AVCodec* codec = avcodec_find_decoder(st->codecpar->codec_id);
    AVCodecContext* dec = avcodec_alloc_context3(codec);
    AVPacket* pkt = av_packet_alloc();
    AVFrame* frame = av_frame_alloc();
    AVFrame* rgb = av_frame_alloc();
    struct SwsContext* sws = sws_alloc_context();
    if (!dec || !pkt || !frame || !rgb || !sws) { rc = TF_MEMORY; goto done; }
    if (avcodec_parameters_to_context(dec, st->codecpar) < 0) goto done;
    dec->pkt_timebase = st->time_base;
    dec->thread_count = threads;
    dec->thread_type = threads ? (FF_THREAD_FRAME | FF_THREAD_SLICE) : FF_THREAD_SLICE;
    if (avcodec_open2(dec, codec, NULL) < 0) goto done;
    if (av_seek_frame(v->fmt, v->stream, 0, AVSEEK_FLAG_BACKWARD) < 0)
        avformat_seek_file(v->fmt, -1, INT64_MIN, 0, 0, 0);
    sws->threads = 0;
    sws->flags = SWS_BILINEAR;

    int at = 0, flushing = 0, has_pkt = 0;
    while (*next < n) {
        if (!flushing) {
            if (!has_pkt) {
                int e = av_read_frame(v->fmt, pkt);
                if (e < 0) {
                    flushing = 1;
                    avcodec_send_packet(dec, NULL);
                } else if (pkt->stream_index == v->stream) {
                    has_pkt = 1;
                } else {
                    av_packet_unref(pkt);
                    continue;
                }
            }
            if (has_pkt) {
                int se = avcodec_send_packet(dec, pkt);
                if (se == 0) {
                    av_packet_unref(pkt);
                    has_pkt = 0;
                } else if (se != AVERROR(EAGAIN)) {
                    av_packet_unref(pkt);
                    has_pkt = 0;
                }
            }
        }
        for (;;) {
            int e = avcodec_receive_frame(dec, frame);
            if (e == AVERROR(EAGAIN)) break;
            if (e == AVERROR_EOF) { rc = (*next == n) ? *next : TF_SHORT; goto done; }
            if (e < 0) goto done;
            if (at == indices[*next]) {
                int r = put(sws, rgb, frame, fn, ctx, *next, at);
                if (r) { rc = r; goto done; }
                ++*next;
            }
            ++at;
            av_frame_unref(frame);
            if (*next == n) break;
        }
    }
    if (has_pkt) av_packet_unref(pkt);
    rc = *next;
done:
    sws_freeContext(sws);
    av_frame_free(&rgb);
    av_frame_free(&frame);
    av_packet_free(&pkt);
    avcodec_free_context(&dec);
    return rc;
}

// The frames at `indices` (ascending, distinct), decoded from the start, each to `fn` as RGB; returns frames delivered.
int tf_video_frames(tf_video* v, const int* indices, int n, tf_frame_fn fn, void* ctx) {
    if (n <= 0) return 0;
    const AVCodecParameters* par = v->fmt->streams[v->stream]->codecpar;
    const char* env = getenv("TF_THOR_NVDEC");
    int force_nvdec = (env && env[0] == '1' && env[1] == '\0');
    int disable_nvdec = (env && env[0] == '0' && env[1] == '\0');
    // Auto policy: NVDEC wins on 4K or long clips (>=600 frames); 12-core NEON frame-threads beat NVDEC's ~38ms
    // session open latency on short <=1080p clips (78ms vs 165ms H.264, 187ms vs 242ms HEVC).
    int prefer_nvdec = force_nvdec || (!disable_nvdec && (par->width >= 2560 || par->height >= 1440 || v->frames >= 600));
    int next = 0, cpus = av_cpu_count(), rc = TF_DECODE;
    if (prefer_nvdec) {
        rc = decode_nvdec(v, indices, n, &next, fn, ctx);
    }
    if (rc < 0 && rc != TF_SHORT && rc != TF_STOPPED && rc != TF_MEMORY && cpus > 1) {
        int want = cpus < TF_FRAME_THREADS ? cpus : TF_FRAME_THREADS;
        rc = decode_cpu(v, want, indices, n, &next, fn, ctx);
    }
    if (rc < 0 && rc != TF_SHORT && rc != TF_STOPPED && rc != TF_MEMORY) {
        rc = decode_cpu(v, 0, indices, n, &next, fn, ctx);
    }
    return rc;
}
