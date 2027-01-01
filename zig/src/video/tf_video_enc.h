// Shared internal encoder state and helpers for tf_video.c and tf_video_av.c.
#ifndef TF_VIDEO_ENC_H
#define TF_VIDEO_ENC_H

#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/channel_layout.h>
#include <libavutil/error.h>
#include <libavutil/mem.h>
#include <libavutil/opt.h>
#include <libswscale/swscale.h>
#include <stddef.h>
#include <stdint.h>

#if defined(__GNUC__) || defined(__clang__)
#define TFV_HIDDEN __attribute__((visibility("hidden")))
#else
#define TFV_HIDDEN
#endif

enum {
    TF_ENC_OK = 0,
    TF_ENC_INVALID = -1,
    TF_ENC_NO_ENCODER = -2,
    TF_ENC_MEMORY = -3,
    TF_ENC_STATE = -4,
    TF_ENC_SIZE = -5,
    TF_ENC_ENCODE = -6,
    TF_ENC_LICENSE = -7,
};

// tf_video_enc_open: even sides in [2, 32768], positive fps, container 0 (mp4) or 1 (webm), quality 0 or 1..100.
typedef struct {
    int width, height, fps_num, fps_den, container, quality;
} tf_video_enc_options;

// tf_video_enc_open_av: mp4 video options plus PCM float audio settings for built-in AAC encoding.
typedef struct {
    int width, height, fps_num, fps_den, container, quality;
    int sample_rate, channels, audio_bitrate;
} tf_video_enc_av_options;

typedef struct {
    uint8_t* data;
    size_t len, cap, pos;
} enc_mem;

typedef struct {
    enc_mem mem;
    AVFormatContext* fmt;
    AVIOContext* io;
    AVCodecContext* codec;
    AVStream* stream;
    struct SwsContext* sws;
    AVFrame* frame;
    AVPacket* pkt;
    int width, height, frames, done;
    AVCodecContext* a_codec;
    AVStream* a_stream;
    AVFrame* a_frame;
    float* a_buf;
    int a_buf_len, a_frame_size, a_channels;
    int64_t a_pts;
} tf_video_encoder;

void tf_video_enc_close(tf_video_encoder* e);

TFV_HIDDEN int tfv_enc_open_video_base(tf_video_encoder** out, const tf_video_enc_options* opts);

TFV_HIDDEN int tfv_enc_flush_audio(tf_video_encoder* e);

#endif
