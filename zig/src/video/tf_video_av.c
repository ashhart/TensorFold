// Audio-video MP4 muxing over FFmpeg's built-in LGPL AAC encoder (FLTP planar float input, no swresample).
#include "tf_video_enc.h"
#include <stdlib.h>
#include <string.h>

static int drain_audio(tf_video_encoder* e) {
    for (;;) {
        const int r = avcodec_receive_packet(e->a_codec, e->pkt);
        if (r == AVERROR(EAGAIN) || r == AVERROR_EOF) return TF_ENC_OK;
        if (r < 0) return TF_ENC_ENCODE;
        av_packet_rescale_ts(e->pkt, e->a_codec->time_base, e->a_stream->time_base);
        e->pkt->stream_index = e->a_stream->index;
        const int w = av_interleaved_write_frame(e->fmt, e->pkt);
        av_packet_unref(e->pkt);
        if (w < 0) return TF_ENC_ENCODE;
    }
}

static int submit_audio(tf_video_encoder* e, int count) {
    if (av_frame_make_writable(e->a_frame) < 0) return TF_ENC_MEMORY;
    e->a_frame->nb_samples = count;
    const int ch_count = e->a_channels;
    for (int ch = 0; ch < ch_count; ++ch) {
        float* dst = (float*)e->a_frame->data[ch];
        for (int i = 0; i < count; ++i) {
            dst[i] = e->a_buf[(size_t)i * (size_t)ch_count + (size_t)ch];
        }
    }
    e->a_frame->pts = e->a_pts;
    e->a_pts += count;
    if (avcodec_send_frame(e->a_codec, e->a_frame) < 0) return TF_ENC_ENCODE;
    return drain_audio(e);
}

// Flushes any buffered tail audio frames and drains the AAC encoder before writing the container trailer.
TFV_HIDDEN int tfv_enc_flush_audio(tf_video_encoder* e) {
    if (!e || !e->a_codec) return TF_ENC_OK;
    if (e->a_buf_len > 0) {
        const int small_last = (e->a_codec->codec->capabilities & AV_CODEC_CAP_SMALL_LAST_FRAME) != 0;
        int send_count = e->a_buf_len;
        if (!small_last && e->a_buf_len < e->a_frame_size) {
            const size_t pad = (size_t)(e->a_frame_size - e->a_buf_len) * (size_t)e->a_channels;
            memset(e->a_buf + (size_t)e->a_buf_len * (size_t)e->a_channels, 0, pad * sizeof(float));
            send_count = e->a_frame_size;
        }
        e->a_buf_len = 0;
        const int sr = submit_audio(e, send_count);
        if (sr != TF_ENC_OK) return sr;
    }
    if (avcodec_send_frame(e->a_codec, NULL) < 0) return TF_ENC_ENCODE;
    return drain_audio(e);
}

// Opens an MP4 encoder carrying both permissive video and built-in LGPL AAC audio streams.
int tf_video_enc_open_av(tf_video_encoder** out, const tf_video_enc_av_options* opts) {
    if (!out) return TF_ENC_INVALID;
    *out = NULL;
    if (!opts) return TF_ENC_INVALID;
    if (opts->container != 0) return TF_ENC_INVALID;
    if (opts->sample_rate < 8000 || opts->sample_rate > 96000) return TF_ENC_INVALID;
    if (opts->channels < 1 || opts->channels > 2) return TF_ENC_INVALID;
    if (opts->audio_bitrate < 0 || opts->audio_bitrate > 512000) return TF_ENC_INVALID;

    const tf_video_enc_options vopts = {
        .width = opts->width,
        .height = opts->height,
        .fps_num = opts->fps_num,
        .fps_den = opts->fps_den,
        .container = opts->container,
        .quality = opts->quality,
    };
    tf_video_encoder* e = NULL;
    const int base_rc = tfv_enc_open_video_base(&e, &vopts);
    if (base_rc != TF_ENC_OK) return base_rc;

    const AVCodec* a_codec = avcodec_find_encoder_by_name("aac");
    if (!a_codec) {
        tf_video_enc_close(e);
        return TF_ENC_NO_ENCODER;
    }

    e->a_stream = avformat_new_stream(e->fmt, NULL);
    e->a_codec = avcodec_alloc_context3(a_codec);
    e->a_frame = av_frame_alloc();
    if (!e->a_stream || !e->a_codec || !e->a_frame) {
        tf_video_enc_close(e);
        return TF_ENC_MEMORY;
    }

    e->a_codec->sample_fmt = AV_SAMPLE_FMT_FLTP;
    e->a_codec->sample_rate = opts->sample_rate;
    av_channel_layout_default(&e->a_codec->ch_layout, opts->channels);
    e->a_codec->bit_rate = opts->audio_bitrate > 0 ? opts->audio_bitrate : (opts->channels == 1 ? 128000 : 192000);
    e->a_codec->time_base = (AVRational){1, opts->sample_rate};
    if (e->fmt->oformat->flags & AVFMT_GLOBALHEADER) e->a_codec->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;

    if (avcodec_open2(e->a_codec, a_codec, NULL) < 0 ||
        avcodec_parameters_from_context(e->a_stream->codecpar, e->a_codec) < 0) {
        tf_video_enc_close(e);
        return TF_ENC_ENCODE;
    }

    e->a_stream->time_base = (AVRational){1, opts->sample_rate};
    e->a_frame_size = e->a_codec->frame_size > 0 ? e->a_codec->frame_size : 1024;
    e->a_channels = opts->channels;
    e->a_frame->format = AV_SAMPLE_FMT_FLTP;
    e->a_frame->sample_rate = opts->sample_rate;
    if (av_channel_layout_copy(&e->a_frame->ch_layout, &e->a_codec->ch_layout) < 0) {
        tf_video_enc_close(e);
        return TF_ENC_MEMORY;
    }
    e->a_frame->nb_samples = e->a_frame_size;
    if (av_frame_get_buffer(e->a_frame, 0) < 0) {
        tf_video_enc_close(e);
        return TF_ENC_MEMORY;
    }

    const size_t buf_elems = (size_t)e->a_frame_size * (size_t)e->a_channels;
    e->a_buf = (float*)calloc(buf_elems, sizeof(float));
    if (!e->a_buf) {
        tf_video_enc_close(e);
        return TF_ENC_MEMORY;
    }

    if (avformat_write_header(e->fmt, NULL) < 0) {
        tf_video_enc_close(e);
        return TF_ENC_ENCODE;
    }

    *out = e;
    return TF_ENC_OK;
}

// Appends interleaved float32 audio frames (num_frames * channels floats), encoding full AAC frames as they fill.
int tf_video_enc_audio_f32(tf_video_encoder* e, const float* interleaved, size_t num_frames) {
    if (!e) return TF_ENC_INVALID;
    if (e->done || !e->a_codec) return TF_ENC_STATE;
    if (num_frames == 0) return TF_ENC_OK;
    if (!interleaved) return TF_ENC_INVALID;
    const size_t ch = (size_t)e->a_channels;
    if (num_frames > SIZE_MAX / ch) return TF_ENC_SIZE;

    size_t offset = 0;
    while (offset < num_frames) {
        const size_t space = (size_t)(e->a_frame_size - e->a_buf_len);
        const size_t rem = num_frames - offset;
        const size_t take = rem < space ? rem : space;
        memcpy(e->a_buf + (size_t)e->a_buf_len * ch, interleaved + offset * ch, take * ch * sizeof(float));
        e->a_buf_len += (int)take;
        offset += take;
        if (e->a_buf_len == e->a_frame_size) {
            e->a_buf_len = 0;
            const int r = submit_audio(e, e->a_frame_size);
            if (r != TF_ENC_OK) return r;
        }
    }
    return TF_ENC_OK;
}
