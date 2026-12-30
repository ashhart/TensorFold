// The bounded decoder discovers a packet timeline and verifies it against the decoded frames.
static int nonidentity_display_matrix(const uint8_t* data, size_t size) {
    // FFmpeg's native-endian 3x3 matrix has 16.16 and 2.30 diagonal entries.
    static const int32_t identity[9] = {1 << 16, 0, 0, 0, 1 << 16, 0, 0, 0, 1 << 30};
    return !data || size != sizeof(identity) || memcmp(data, identity, sizeof(identity)) != 0;
}

static int deny_io(AVFormatContext* fmt, AVIOContext** io, const char* url, int flags, AVDictionary** opts) {
    (void)fmt; (void)io; (void)url; (void)flags; (void)opts;
    return AVERROR(EACCES);
}

static int read_packet(tf_video* v, AVPacket* pkt) {
    // The EOF probe must fit within the same read budget.
    if (!v->packets_left || v->mem.exhausted) return AVERROR(EFBIG);
    int rc = av_read_frame(v->fmt, pkt);
    if (rc >= 0) --v->packets_left;
    return v->mem.exhausted ? AVERROR(EFBIG) : rc;
}

static int by_pts(const void* a, const void* b) {
    const int64_t x = *(const int64_t*)a, y = *(const int64_t*)b;
    return (x > y) - (x < y);
}

// Inspect packet PTS, not average frame rate or DTS; decode verifies this order against the actual frames.
static int discover_timeline(tf_video* v, const AVStream* st) {
    if (st->time_base.num <= 0 || st->time_base.den <= 0) return TF_TIMING;
    for (unsigned i = 0; i < v->fmt->nb_streams; ++i)
        if (i != (unsigned)v->stream) v->fmt->streams[i]->discard = AVDISCARD_ALL;
    v->pts = calloc(v->limits.packets, sizeof(*v->pts));
    if (!v->pts) return TF_MEMORY;
    AVPacket* pkt = av_packet_alloc();
    if (!pkt) return TF_MEMORY;
    int rc = TF_OK, e;
    while ((e = read_packet(v, pkt)) >= 0) {
        if (pkt->stream_index == v->stream && !(pkt->flags & AV_PKT_FLAG_DISCARD)) {
            if (pkt->flags & AV_PKT_FLAG_CORRUPT) { rc = TF_INVALID; break; }
            if (pkt->pts == AV_NOPTS_VALUE) { rc = TF_TIMING; break; }
            v->pts[v->timeline_len++] = pkt->pts;
        }
        av_packet_unref(pkt);
    }
    av_packet_free(&pkt);
    if (rc != TF_OK) return rc;
    if (e == AVERROR(EFBIG)) return TF_LIMIT;
    if (e != AVERROR_EOF) return TF_INVALID;
    if (!v->timeline_len) return TF_TIMING;
    qsort(v->pts, v->timeline_len, sizeof(*v->pts), by_pts);
    v->times = calloc(v->timeline_len, sizeof(*v->times));
    if (!v->times) return TF_MEMORY;
    const double seconds_per_tick = av_q2d(st->time_base);
    for (uint32_t i = 1; i < v->timeline_len; ++i) {
        if (v->pts[i] == v->pts[i-1]) return TF_TIMING;
        const uint64_t ticks = (uint64_t)v->pts[i] - (uint64_t)v->pts[0];
        v->times[i] = (double)ticks * seconds_per_tick;
        if (v->times[i] <= v->times[i-1]) return TF_TIMING;
    }
    return TF_OK;
}

// Borrowed normalized seconds, one per packet in presentation order; null for legacy opens.
const double* tf_video_timestamps(const tf_video* v) { return v->times; }

static int decode_bounded(tf_video* v, const int* indices, int n, tf_frame_fn fn, void* ctx) {
    int rc = TF_DECODE, next = 0;
    uint32_t at = 0;
    const AVStream* st = v->fmt->streams[v->stream];
    const AVCodecParameters* par = st->codecpar;
    const AVCodec* codec = avcodec_find_decoder(par->codec_id);
    AVCodecContext* dec = avcodec_alloc_context3(codec);
    AVPacket* pkt = av_packet_alloc();
    AVFrame* frame = av_frame_alloc();
    AVFrame* rgb = av_frame_alloc();
    struct SwsContext* sws = sws_alloc_context();
    if (!dec || !pkt || !frame || !rgb || !sws) { rc = TF_MEMORY; goto done; }
    if (avcodec_parameters_to_context(dec, par) < 0) goto done;
    dec->pkt_timebase = st->time_base;
    dec->thread_count = TF_FRAME_THREADS;
    dec->thread_type = FF_THREAD_SLICE;
    dec->max_pixels = (int64_t)v->limits.pixels * 2; // allow coded dimensions padded by the codec
    dec->err_recognition |= AV_EF_EXPLODE;
    if (avcodec_open2(dec, codec, NULL) < 0) goto done;
    const int64_t start = v->pts[0];
    if (av_seek_frame(v->fmt, v->stream, start, AVSEEK_FLAG_BACKWARD) < 0 &&
        avformat_seek_file(v->fmt, v->stream, INT64_MIN, start, start, 0) < 0) goto done;
    v->packets_left = v->limits.packets;
    sws->threads = 1;
    sws->flags = SWS_BILINEAR;
    for (;;) {
        const int e = read_packet(v, pkt);
        const int flushing = e == AVERROR_EOF;
        if (e == AVERROR(EFBIG)) { rc = TF_LIMIT; goto done; }
        if (e < 0 && !flushing) goto done;
        if (!flushing && pkt->stream_index != v->stream) { av_packet_unref(pkt); continue; }
        if (!flushing && (pkt->flags & AV_PKT_FLAG_CORRUPT)) goto done;
        const int sent = avcodec_send_packet(dec, flushing ? NULL : pkt);
        av_packet_unref(pkt);
        if (sent < 0) goto done;
        for (;;) {
            const int received = avcodec_receive_frame(dec, frame);
            // After the flush packet the decoder must drain to EOF, not ask for more input.
            if (received == AVERROR(EAGAIN) && !flushing) break;
            if (received == AVERROR_EOF && flushing) {
                rc = at != v->timeline_len ? TF_TIMING : next != n ? TF_SHORT : next;
                goto done;
            }
            if (received < 0) goto done;
            const AVFrameSideData* matrix = av_frame_get_side_data(frame, AV_FRAME_DATA_DISPLAYMATRIX);
            if (matrix && nonidentity_display_matrix(matrix->data, matrix->size)) { rc = TF_INVALID; goto done; }
            if (frame->decode_error_flags || (frame->flags & AV_FRAME_FLAG_CORRUPT) ||
                frame->width != par->width || frame->height != par->height) goto done;
            if (at >= v->timeline_len || frame->pts != v->pts[at]) { rc = TF_TIMING; goto done; }
            if (next < n && (int64_t)at == indices[next]) {
                int r = put(sws, rgb, frame, fn, ctx, next, (int)at);
                if (r) { rc = r; goto done; }
                ++next;
            }
            ++at;
            av_frame_unref(frame);
        }
    }
done:
    sws_freeContext(sws);
    av_frame_free(&rgb);
    av_frame_free(&frame);
    av_packet_free(&pkt);
    avcodec_free_context(&dec);
    return v->mem.exhausted ? TF_LIMIT : rc;
}
