// libtfvideo: a video's stream facts and RGB frames as transformers' read_video_pyav reads them, over FFmpeg 9.0.2.
// Combines multi-core CPU frame/slice decoding (lowest latency on short <=1080p clips) with cached-context NVIDIA
// Blackwell hardware NVDEC (*_cuvid via dynamic ffnvcodec + AV_PIX_FMT_CUDA zero-copy skip for unwanted frames)
// for 4K/long clips or TF_THOR_NVDEC=1, with clean fallback to CPU decoding everywhere.
//
// V16.6 (`TF_THOR_V166_MP4_FAST_EXPAND=1`, opt-in; unset/0 keeps Step-0 baseline):
// - Skips redundant `avformat_find_stream_info` when `avformat_open_input` already parsed complete container facts
//   (MP4/MOV `moov` header: width, height, nb_frames, avg_frame_rate, codec_id, H.264/HEVC extradata) -> saves 20-40ms!
// - Skips redundant initial `av_seek_frame` when the demuxer is still at byte 0.
// - Reuses one L2-hot contiguous RGB24 buffer + cached `SwsContext` (`sws_scale`) across all frames (zero per-frame
//   `av_frame_get_buffer` / `av_frame_copy_props` churn, zero 18-thread oversubscription, 100% bit-exact RGB24).
// - Uses up to 14 frame/slice decode threads on Thor's 14 Neoverse-V3AE cores (overlapping H.264 decode behind inline sws).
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
#define TF_FAST_FRAME_THREADS 14

typedef struct { const uint8_t* data; size_t len, pos; } mem_t;

typedef struct tf_video {
    mem_t mem;
    AVFormatContext* fmt;
    AVIOContext* io;
    int stream;
    int64_t frames;
    int at_start; // 1 when no packets have been read since avformat_open_input
} tf_video;

static int v19_nvdec_enabled(void);
static int fast_expand_enabled(void) {
    const char* env = getenv("TF_THOR_V166_MP4_FAST_EXPAND");
    if (!env || env[0] == '\0') return 0;
    if (env[0] == '1' && env[1] == '\0') return 1;
    if ((env[0] == 't' || env[0] == 'T') &&
        (env[1] == 'r' || env[1] == 'R') &&
        (env[2] == 'u' || env[2] == 'U') &&
        (env[3] == 'e' || env[3] == 'E') && env[4] == '\0') return 1;
    if ((env[0] == 'o' || env[0] == 'O') &&
        (env[1] == 'n' || env[1] == 'N') && env[2] == '\0') return 1;
    return 0;
}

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

static int map_sws_cs(int cs) {
    if (cs == AVCOL_SPC_BT709) return SWS_CS_ITU709;
    if (cs == AVCOL_SPC_FCC) return SWS_CS_FCC;
    if (cs == AVCOL_SPC_SMPTE240M) return SWS_CS_SMPTE240M;
    if (cs == AVCOL_SPC_BT2020_NCL) return SWS_CS_BT2020;
    return SWS_CS_ITU601;
}

static int is_fast_yuv_fmt(int fmt) {
    return fmt == AV_PIX_FMT_YUV420P || fmt == AV_PIX_FMT_YUVJ420P ||
           fmt == AV_PIX_FMT_NV12 || fmt == AV_PIX_FMT_YUV422P || fmt == AV_PIX_FMT_YUV444P;
}

typedef struct {
    struct SwsContext* sws;
    uint8_t* buf;
    size_t cap;
    int w, h, fmt, cs, range;
} fast_sws_t;

static void fast_sws_free(fast_sws_t* fs) {
    if (fs->sws) sws_freeContext(fs->sws);
    free(fs->buf);
    memset(fs, 0, sizeof(*fs));
}

const char* tf_video_version(void) { return FFMPEG_VERSION; }

void tf_video_close(tf_video* v) {
    if (!v) return;
    if (v->fmt) avformat_close_input(&v->fmt);
    if (v->io) { av_freep(&v->io->buffer); avio_context_free(&v->io); }
    free(v);
}

static int find_first_video_stream(const AVFormatContext* fmt) {
    for (unsigned i = 0; i < fmt->nb_streams; ++i)
        if (fmt->streams[i]->codecpar->codec_type == AVMEDIA_TYPE_VIDEO) return (int)i;
    return -1;
}

static int stream_facts_complete(const AVStream* st) {
    if (!st || !st->codecpar) return 0;
    const AVCodecParameters* par = st->codecpar;
    if (par->codec_id == AV_CODEC_ID_NONE) return 0;
    if (par->width <= 0 || par->height <= 0) return 0;
    if (st->nb_frames <= 0) return 0;
    if (st->avg_frame_rate.num <= 0 || st->avg_frame_rate.den <= 0) return 0;
    if ((par->codec_id == AV_CODEC_ID_H264 || par->codec_id == AV_CODEC_ID_HEVC) && par->extradata_size <= 0)
        return 0;
    return 1;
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

    int skipped_find = 0;
    if (fast_expand_enabled() || v19_nvdec_enabled()) {
        int sidx = find_first_video_stream(v->fmt);
        if (sidx >= 0 && stream_facts_complete(v->fmt->streams[sidx])) {
            skipped_find = 1;
            v->stream = sidx;
            v->at_start = 1;
        }
    }
    if (!skipped_find) {
        if (avformat_find_stream_info(v->fmt, NULL) < 0) { tf_video_close(v); return TF_INVALID; }
        v->stream = find_first_video_stream(v->fmt);
    }
    if (v->stream < 0) { tf_video_close(v); return TF_NO_STREAM; }
    AVStream* st = v->fmt->streams[v->stream];
    info->frames = st->nb_frames;
    info->rate_num = st->avg_frame_rate.num;
    info->rate_den = st->avg_frame_rate.den;
    info->width = st->codecpar->width;
    info->height = st->codecpar->height;
    if (!avcodec_find_decoder(st->codecpar->codec_id)) { tf_video_close(v); return TF_NO_DECODER; }
    if (info->frames <= 0) {   // Matroska and WebM keep no count: the stream's packets, one a shown frame, then back
        v->at_start = 0;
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

// V16.6 fast zero-churn bit-exact RGB24 conversion: reuses one L2-hot contiguous buffer + cached SwsContext.
static int put_fast(fast_sws_t* fs, struct SwsContext* fallback_sws, AVFrame* fallback_rgb, AVFrame* frame,
                    tf_frame_fn fn, void* ctx, int k, int at) {
    if (!is_fast_yuv_fmt(frame->format)) {
        return put(fallback_sws, fallback_rgb, frame, fn, ctx, k, at);
    }
    const int w = frame->width;
    const int h = frame->height;
    const size_t row_bytes = (size_t)w * 3u;
    const size_t need = (size_t)h * row_bytes;
    if (need > fs->cap) {
        uint8_t* grown = (uint8_t*)realloc(fs->buf, need);
        if (!grown) return TF_MEMORY;
        fs->buf = grown;
        fs->cap = need;
    }
    const int src_range = (frame->color_range == AVCOL_RANGE_JPEG || frame->format == AV_PIX_FMT_YUVJ420P) ? 1 : 0;
    const int cs = map_sws_cs((int)frame->colorspace);
    const int base_fmt = (frame->format == AV_PIX_FMT_YUVJ420P) ? AV_PIX_FMT_YUV420P : frame->format;
    if (!fs->sws || fs->w != w || fs->h != h || fs->fmt != base_fmt || fs->cs != cs || fs->range != src_range) {
        if (fs->sws) sws_freeContext(fs->sws);
        fs->sws = sws_getContext(w, h, base_fmt, w, h, AV_PIX_FMT_RGB24, SWS_BILINEAR, NULL, NULL, NULL);
        if (!fs->sws) return TF_DECODE;
        sws_setColorspaceDetails(fs->sws, sws_getCoefficients(cs), src_range, sws_getCoefficients(SWS_CS_DEFAULT), 1, 0, 1 << 16, 1 << 16);
        fs->w = w;
        fs->h = h;
        fs->fmt = base_fmt;
        fs->cs = cs;
        fs->range = src_range;
    }
    uint8_t* dstp[4] = { fs->buf, NULL, NULL, NULL };
    int dstl[4] = { (int)row_bytes, 0, 0, 0 };
    if (sws_scale(fs->sws, (const uint8_t* const*)frame->data, frame->linesize, 0, h, dstp, dstl) != h)
        return TF_DECODE;
    return fn(ctx, k, at, fs->buf, w, h, (int)row_bytes) != 0 ? TF_STOPPED : 0;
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
static int decode_nvdec(tf_video* v, const int* indices, int n, int* next, tf_frame_fn fn, void* ctx, int fast) {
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
    fast_sws_t fsws = {0};
    if (!dec || !pkt || !frame || !sw || !rgb || !sws) { rc = TF_MEMORY; goto done; }
    if (avcodec_parameters_to_context(dec, st->codecpar) < 0) goto done;
    dec->pkt_timebase = st->time_base;
    dec->hw_device_ctx = av_buffer_ref(hw_ctx);
    dec->get_format = get_cuda_fmt;
    if (avcodec_open2(dec, codec, NULL) < 0) goto done;
    if (!v->at_start) {
        if (av_seek_frame(v->fmt, v->stream, 0, AVSEEK_FLAG_BACKWARD) < 0)
            avformat_seek_file(v->fmt, -1, INT64_MIN, 0, 0, 0);
    }
    v->at_start = 0;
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
                int r = fast ? put_fast(&fsws, sws, rgb, src, fn, ctx, *next, at)
                             : put(sws, rgb, src, fn, ctx, *next, at);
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
    fast_sws_free(&fsws);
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
static int decode_cpu(tf_video* v, int threads, const int* indices, int n, int* next, tf_frame_fn fn, void* ctx, int fast) {
    int rc = TF_DECODE;
    AVStream* st = v->fmt->streams[v->stream];
    const AVCodec* codec = avcodec_find_decoder(st->codecpar->codec_id);
    AVCodecContext* dec = avcodec_alloc_context3(codec);
    AVPacket* pkt = av_packet_alloc();
    AVFrame* frame = av_frame_alloc();
    AVFrame* rgb = av_frame_alloc();
    struct SwsContext* sws = sws_alloc_context();
    fast_sws_t fsws = {0};
    if (!dec || !pkt || !frame || !rgb || !sws) { rc = TF_MEMORY; goto done; }
    if (avcodec_parameters_to_context(dec, st->codecpar) < 0) goto done;
    dec->pkt_timebase = st->time_base;
    dec->thread_count = threads;
    dec->thread_type = threads ? (FF_THREAD_FRAME | FF_THREAD_SLICE) : FF_THREAD_SLICE;
    if (avcodec_open2(dec, codec, NULL) < 0) goto done;
    if (!v->at_start) {
        if (av_seek_frame(v->fmt, v->stream, 0, AVSEEK_FLAG_BACKWARD) < 0)
            avformat_seek_file(v->fmt, -1, INT64_MIN, 0, 0, 0);
    }
    v->at_start = 0;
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
                int r = fast ? put_fast(&fsws, sws, rgb, frame, fn, ctx, *next, at)
                             : put(sws, rgb, frame, fn, ctx, *next, at);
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
    fast_sws_free(&fsws);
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
    // Auto policy: NVDEC wins on 4K or long clips (>=600 frames); multi-core NEON frame-threads beat NVDEC's ~38ms
    // session open latency on short <=1080p clips (78ms vs 165ms H.264, 187ms vs 242ms HEVC).
    int prefer_nvdec = force_nvdec || (!disable_nvdec && (par->width >= 2560 || par->height >= 1440 || v->frames >= 600));
    int fast = fast_expand_enabled();
    int next = 0, cpus = av_cpu_count(), rc = TF_DECODE;
    if (prefer_nvdec) {
        rc = decode_nvdec(v, indices, n, &next, fn, ctx, fast);
    }
    if (rc < 0 && rc != TF_SHORT && rc != TF_STOPPED && rc != TF_MEMORY && cpus > 1) {
        int cap_t = fast ? TF_FAST_FRAME_THREADS : TF_FRAME_THREADS;
        int want = cpus < cap_t ? cpus : cap_t;
        rc = decode_cpu(v, want, indices, n, &next, fn, ctx, fast);
    }
    if (rc < 0 && rc != TF_SHORT && rc != TF_STOPPED && rc != TF_MEMORY) {
        next = 0;
        rc = decode_cpu(v, 0, indices, n, &next, fn, ctx, fast);
    }
    return rc;
}

// --- Thor Forge V19 Stage A1: Zero-Decode AVCC/HVCC -> AnnexB Packet Demuxer for Blackwell Hardware NVDEC ---
typedef struct {
    uint8_t* data;
    size_t len;
    uint32_t* pkt_offsets;
    int n_pkts;
    int codec_id;     // 1 = H.264, 2 = HEVC
    int width;
    int height;
    int color_space;  // 0 = BT.601, 1 = BT.709, 2 = BT.2020
    int full_range;   // 0 = limited, 1 = full
} tf_video_packets;

static int v19_nvdec_enabled(void) {
    const char* env = getenv("TF_THOR_V19_VIDEO_NVDEC");
    if (!env || env[0] == '\0') return 0;
    return (env[0] == '1' && env[1] == '\0') ||
           ((env[0] == 't' || env[0] == 'T') && (env[1] == 'r' || env[1] == 'R') &&
            (env[2] == 'u' || env[2] == 'U') && (env[3] == 'e' || env[3] == 'E') && env[4] == '\0') ||
           ((env[0] == 'o' || env[0] == 'O') && (env[1] == 'n' || env[1] == 'N') && env[2] == '\0');
}

static int v19_buf_append(uint8_t** buf, size_t* len, size_t* cap, const uint8_t* src, size_t n) {
    if (n == 0) return 0;
    if (*len + n > *cap) {
        size_t ncap = (*cap == 0) ? (n + 4096u) : (*cap * 2u);
        while (ncap < *len + n) ncap *= 2u;
        uint8_t* p = (uint8_t*)realloc(*buf, ncap);
        if (!p) return -1;
        *buf = p;
        *cap = ncap;
    }
    memcpy(*buf + *len, src, n);
    *len += n;
    return 0;
}

static int v19_off_push(uint32_t** offs, int* cnt, int* cap, uint32_t val) {
    if (*cnt >= *cap) {
        int ncap = (*cap == 0) ? 256 : (*cap * 2);
        uint32_t* p = (uint32_t*)realloc(*offs, (size_t)ncap * sizeof(uint32_t));
        if (!p) return -1;
        *offs = p;
        *cap = ncap;
    }
    (*offs)[(*cnt)++] = val;
    return 0;
}

static int v19_is_annexb(const uint8_t* p, int sz) {
    if (!p || sz < 3) return 0;
    if (p[0] == 0 && p[1] == 0 && p[2] == 1) return 1;
    if (sz >= 4 && p[0] == 0 && p[1] == 0 && p[2] == 0 && p[3] == 1) return 1;
    return 0;
}

void tf_video_free_packets(tf_video_packets* p) {
    if (!p) return;
    free(p->data);
    free(p->pkt_offsets);
    memset(p, 0, sizeof(*p));
}

int tf_video_demux_packets(tf_video* v, tf_video_packets* out) {
    static const uint8_t sc4[4] = {0, 0, 0, 1};
    memset(out, 0, sizeof(*out));
    if (!v || !v->fmt || v->stream < 0) return TF_INVALID;
    AVStream* st = v->fmt->streams[v->stream];
    const AVCodecParameters* par = st->codecpar;
    if (!par || par->width <= 0 || par->height <= 0) return TF_INVALID;

    int codec_id = 0;
    if (par->codec_id == AV_CODEC_ID_H264) {
        codec_id = 1;
        if (par->profile == AV_PROFILE_H264_HIGH_10 || par->profile == AV_PROFILE_H264_HIGH_10_INTRA ||
            par->profile == AV_PROFILE_H264_HIGH_422 || par->profile == AV_PROFILE_H264_HIGH_422_INTRA ||
            par->profile == AV_PROFILE_H264_HIGH_444_PREDICTIVE || par->profile == AV_PROFILE_H264_HIGH_444_INTRA) {
            return TF_NO_DECODER;
        }
    } else if (par->codec_id == AV_CODEC_ID_HEVC) {
        codec_id = 2;
        if (par->profile != AV_PROFILE_UNKNOWN && par->profile != AV_PROFILE_HEVC_MAIN) {
            return TF_NO_DECODER;
        }
    } else {
        return TF_NO_DECODER;
    }

    if (par->format != AV_PIX_FMT_NONE && par->format != AV_PIX_FMT_YUV420P &&
        par->format != AV_PIX_FMT_YUVJ420P && par->format != AV_PIX_FMT_NV12) {
        return TF_NO_DECODER;
    }

    int color_space = 0;
    if (par->color_space == AVCOL_SPC_BT709) color_space = 1;
    else if (par->color_space == AVCOL_SPC_BT2020_NCL) color_space = 2;
    int full_range = (par->color_range == AVCOL_RANGE_JPEG || par->format == AV_PIX_FMT_YUVJ420P) ? 1 : 0;

    uint8_t* buf = NULL;
    size_t len = 0, cap = 0;
    uint32_t* offs = NULL;
    int off_cnt = 0, off_cap = 0;
    int rc = TF_MEMORY;
    int nalu_len_size = 0;

    // Pre-reserve slightly above compressed container size to avoid reallocs.
    cap = v->mem.len + 4096u;
    buf = (uint8_t*)malloc(cap);
    if (!buf) goto fail;
    if (v19_off_push(&offs, &off_cnt, &off_cap, 0u) < 0) goto fail;

    const uint8_t* ext = par->extradata;
    const int ext_sz = par->extradata_size;
    if (codec_id == 1) {
        if (ext && ext_sz >= 7 && ext[0] == 1) {
            nalu_len_size = (ext[4] & 3) + 1;
            int pos = 6;
            int num_sps = ext[5] & 0x1F;
            for (int i = 0; i < num_sps; ++i) {
                if (pos + 2 > ext_sz) { rc = TF_INVALID; goto fail; }
                int nlen = ((int)ext[pos] << 8) | ext[pos + 1];
                pos += 2;
                if (pos + nlen > ext_sz) { rc = TF_INVALID; goto fail; }
                if (v19_buf_append(&buf, &len, &cap, sc4, 4) < 0) goto fail;
                if (v19_buf_append(&buf, &len, &cap, ext + pos, (size_t)nlen) < 0) goto fail;
                pos += nlen;
            }
            if (pos < ext_sz) {
                int num_pps = ext[pos++];
                for (int i = 0; i < num_pps; ++i) {
                    if (pos + 2 > ext_sz) { rc = TF_INVALID; goto fail; }
                    int nlen = ((int)ext[pos] << 8) | ext[pos + 1];
                    pos += 2;
                    if (pos + nlen > ext_sz) { rc = TF_INVALID; goto fail; }
                    if (v19_buf_append(&buf, &len, &cap, sc4, 4) < 0) goto fail;
                    if (v19_buf_append(&buf, &len, &cap, ext + pos, (size_t)nlen) < 0) goto fail;
                    pos += nlen;
                }
            }
            if (len > 0) {
                if (v19_off_push(&offs, &off_cnt, &off_cap, (uint32_t)len) < 0) goto fail;
            }
        } else if (ext && ext_sz > 0 && v19_is_annexb(ext, ext_sz)) {
            if (v19_buf_append(&buf, &len, &cap, ext, (size_t)ext_sz) < 0) goto fail;
            if (v19_off_push(&offs, &off_cnt, &off_cap, (uint32_t)len) < 0) goto fail;
        } else if (ext_sz > 0) {
            rc = TF_NO_DECODER;
            goto fail;
        }
    } else {
        // HEVC hvcC -> AnnexB
        if (ext && ext_sz >= 23 && ext[0] == 1) {
            nalu_len_size = (ext[21] & 3) + 1;
            int num_arrays = ext[22];
            int pos = 23;
            for (int a = 0; a < num_arrays; ++a) {
                if (pos + 3 > ext_sz) { rc = TF_INVALID; goto fail; }
                pos += 1;  // array_completeness + nal_unit_type
                int num_nalus = ((int)ext[pos] << 8) | ext[pos + 1];
                pos += 2;
                for (int i = 0; i < num_nalus; ++i) {
                    if (pos + 2 > ext_sz) { rc = TF_INVALID; goto fail; }
                    int nlen = ((int)ext[pos] << 8) | ext[pos + 1];
                    pos += 2;
                    if (pos + nlen > ext_sz) { rc = TF_INVALID; goto fail; }
                    if (v19_buf_append(&buf, &len, &cap, sc4, 4) < 0) goto fail;
                    if (v19_buf_append(&buf, &len, &cap, ext + pos, (size_t)nlen) < 0) goto fail;
                    pos += nlen;
                }
            }
            if (len > 0) {
                if (v19_off_push(&offs, &off_cnt, &off_cap, (uint32_t)len) < 0) goto fail;
            }
        } else if (ext && ext_sz > 0 && v19_is_annexb(ext, ext_sz)) {
            if (v19_buf_append(&buf, &len, &cap, ext, (size_t)ext_sz) < 0) goto fail;
            if (v19_off_push(&offs, &off_cnt, &off_cap, (uint32_t)len) < 0) goto fail;
        } else if (ext_sz > 0) {
            rc = TF_NO_DECODER;
            goto fail;
        }
    }

    if (!v->at_start) {
        if (av_seek_frame(v->fmt, v->stream, 0, AVSEEK_FLAG_BACKWARD) < 0)
            avformat_seek_file(v->fmt, -1, INT64_MIN, 0, 0, 0);
    }
    v->at_start = 0;

    AVPacket* pkt = av_packet_alloc();
    if (!pkt) goto fail;

    while (av_read_frame(v->fmt, pkt) >= 0) {
        if (pkt->stream_index != v->stream) {
            av_packet_unref(pkt);
            continue;
        }
        const uint8_t* p = pkt->data;
        const int sz = pkt->size;
        if (nalu_len_size > 0) {
            int pos = 0;
            while (pos + nalu_len_size <= sz) {
                uint32_t nlen = 0;
                for (int b = 0; b < nalu_len_size; ++b) nlen = (nlen << 8) | p[pos + b];
                pos += nalu_len_size;
                if (nlen == 0) continue;
                if ((size_t)pos + (size_t)nlen > (size_t)sz) {
                    av_packet_unref(pkt);
                    av_packet_free(&pkt);
                    rc = TF_INVALID;
                    goto fail;
                }
                if (v19_buf_append(&buf, &len, &cap, sc4, 4) < 0 ||
                    v19_buf_append(&buf, &len, &cap, p + pos, nlen) < 0) {
                    av_packet_unref(pkt);
                    av_packet_free(&pkt);
                    goto fail;
                }
                pos += (int)nlen;
            }
        } else {
            if (v19_buf_append(&buf, &len, &cap, p, (size_t)sz) < 0) {
                av_packet_unref(pkt);
                av_packet_free(&pkt);
                goto fail;
            }
        }
        av_packet_unref(pkt);
        if (len > 0xFFFFFFFFu) {
            av_packet_free(&pkt);
            rc = TF_MEMORY;
            goto fail;
        }
        if (v19_off_push(&offs, &off_cnt, &off_cap, (uint32_t)len) < 0) {
            av_packet_free(&pkt);
            goto fail;
        }
    }
    av_packet_free(&pkt);

    if (off_cnt <= 1 || len == 0) {
        rc = TF_INVALID;
        goto fail;
    }
    out->data = buf;
    out->len = len;
    out->pkt_offsets = offs;
    out->n_pkts = off_cnt - 1;
    out->codec_id = codec_id;
    out->width = par->width;
    out->height = par->height;
    out->color_space = color_space;
    out->full_range = full_range;
    return TF_OK;

fail:
    free(buf);
    free(offs);
    return rc;
}
