//! Native Blackwell Hardware NVDEC Pool (`libnvcuvid.so.1` via `dlopen`) for Thor Forge V19.
//! Zero-copy GPU `NV12` surface output (`cuvidMapVideoFrame64` -> `CUdeviceptr`) feeding fused CUDA
//! `tf_qv_nv12_resize_patchify_bf16` / `tf_qv_nv12_resize_h_u8` on `stream_media`, with persistent
//! per-codec `CUvideodecoder` reuse via `cuvidReconfigureDecoder` (<0.5 ms) and safe event-gated unmap ring.
const std = @import("std");
const cuda = @import("cuda");

pub const clip_magic = "TFNVDEC1".*;

pub const CodecId = enum(u32) {
    unknown = 0,
    h264 = 1,
    hevc = 2,
};

/// Wire header prefixed to AnnexB clip blobs passed via FrameSink (`stride == 0`). Exact 64 bytes.
pub const ClipHeader = extern struct {
    magic: [8]u8 = clip_magic,
    codec_id: u32 = 0,
    color_space: u32 = 0, // 0 = BT.601, 1 = BT.709, 2 = BT.2020
    full_range: u32 = 0, // 0 = limited, 1 = full
    n_pkts: u32 = 0,
    annexb_len: u64 = 0,
    mp4_ptr: u64 = 0,
    mp4_len: u64 = 0,
    fallback_fn: u64 = 0,
    reserved: [8]u8 = @splat(0),

    comptime {
        std.debug.assert(@sizeOf(ClipHeader) == 64);
    }
};

/// Per-pair metadata stored in `RawImage.rgb.frame0` when `stride == 0`. Exact 96 bytes.
pub const PairHeader = extern struct {
    magic: [8]u8 = clip_magic,
    pair_idx: u32 = 0,
    total_pairs: u32 = 0,
    frame0_idx: u32 = 0,
    frame1_idx: u32 = 0,
    stream_hash_lo: u64 = 0,
    stream_hash_hi: u64 = 0,
    clip_ptr: u64 = 0,
    clip_len: u64 = 0,
    distinct_ptr: u64 = 0,
    indices_ptr: u64 = 0,
    distinct_len: u32 = 0,
    indices_len: u32 = 0,
    gh: u32 = 0,
    gw: u32 = 0,
    reserved: u64 = 0,

    comptime {
        std.debug.assert(@sizeOf(PairHeader) == 96);
    }
};

pub fn isNvdecMagic(bytes: []const u8) bool {
    return bytes.len >= 8 and std.mem.eql(u8, bytes[0..8], &clip_magic);
}

pub fn readClipHeader(blob: []const u8) ?ClipHeader {
    if (blob.len < @sizeOf(ClipHeader) or !isNvdecMagic(blob)) return null;
    var hdr: ClipHeader = undefined;
    @memcpy(std.mem.asBytes(&hdr), blob[0..@sizeOf(ClipHeader)]);
    const offs_bytes: usize = (@as(usize, hdr.n_pkts) + 1) * @sizeOf(u32);
    const total_need = @sizeOf(ClipHeader) + offs_bytes + @as(usize, @intCast(hdr.annexb_len));
    if (blob.len < total_need) return null;
    return hdr;
}

pub fn readPairHeader(frame0: []const u8) ?PairHeader {
    if (frame0.len < @sizeOf(PairHeader) or !isNvdecMagic(frame0)) return null;
    var hdr: PairHeader = undefined;
    @memcpy(std.mem.asBytes(&hdr), frame0[0..@sizeOf(PairHeader)]);
    return hdr;
}

// ---------------------------------------------------------------------------
// Exact NVIDIA Video Codec SDK (`dynlink_cuviddec.h` / `dynlink_nvcuvid.h`) C ABI (LP64 aarch64/x86_64)
// ---------------------------------------------------------------------------

pub const CUvideodecoder = *anyopaque;
pub const CUvideoparser = *anyopaque;
pub const CUvideoctxlock = *anyopaque;
pub const CUresult = c_int;
pub const CUDA_SUCCESS: CUresult = 0;

pub const cudaVideoCodec_H264: u32 = 4;
pub const cudaVideoCodec_HEVC: u32 = 8;
pub const cudaVideoChromaFormat_420: u32 = 1;
pub const cudaVideoSurfaceFormat_NV12: u32 = 0;
pub const cudaVideoDeinterlaceMode_Weave: u32 = 0;
pub const cudaVideoCreate_PreferCUVID: c_ulong = 0x04;

pub const CUVID_PKT_ENDOFSTREAM: c_ulong = 0x01;
pub const CUVID_PKT_ENDOFPICTURE: c_ulong = 0x08;

pub const Rect16 = extern struct {
    left: i16 = 0,
    top: i16 = 0,
    right: i16 = 0,
    bottom: i16 = 0,
};

pub const Rect32 = extern struct {
    left: c_int = 0,
    top: c_int = 0,
    right: c_int = 0,
    bottom: c_int = 0,
};

pub const CUVIDDECODECAPS = extern struct {
    eCodecType: u32 = 0,
    eChromaFormat: u32 = 0,
    nBitDepthMinus8: u32 = 0,
    reserved1: [3]u32 = @splat(0),
    bIsSupported: u8 = 0,
    nNumNVDECs: u8 = 0,
    nOutputFormatMask: u16 = 0,
    nMaxWidth: u32 = 0,
    nMaxHeight: u32 = 0,
    nMaxMBCount: u32 = 0,
    nMinWidth: u16 = 0,
    nMinHeight: u16 = 0,
    bIsHistogramSupported: u8 = 0,
    nCounterBitDepth: u8 = 0,
    nMaxHistogramBins: u16 = 0,
    bIsDecodeStatsSupported: u8 = 0,
    reserved4: [3]u8 = @splat(0),
    reserved3: [9]u32 = @splat(0),
};

pub const CUVIDDECODECREATEINFO = extern struct {
    ulWidth: c_ulong = 0,
    ulHeight: c_ulong = 0,
    ulNumDecodeSurfaces: c_ulong = 0,
    CodecType: u32 = 0,
    ChromaFormat: u32 = 0,
    ulCreationFlags: c_ulong = 0,
    bitDepthMinus8: c_ulong = 0,
    ulIntraDecodeOnly: c_ulong = 0,
    ulMaxWidth: c_ulong = 0,
    ulMaxHeight: c_ulong = 0,
    Reserved1: c_ulong = 0,
    display_area: Rect16 = .{},
    OutputFormat: u32 = 0,
    DeinterlaceMode: u32 = 0,
    ulTargetWidth: c_ulong = 0,
    ulTargetHeight: c_ulong = 0,
    ulNumOutputSurfaces: c_ulong = 0,
    vidLock: ?CUvideoctxlock = null,
    target_rect: Rect16 = .{},
    enableHistogram: c_ulong = 0,
    enableDecodeFeatures: c_ulong = 0,
    Reserved2: [3]c_ulong = @splat(0),
};

pub const CUVIDRECONFIGUREDECODERINFO = extern struct {
    ulWidth: u32 = 0,
    ulHeight: u32 = 0,
    ulTargetWidth: u32 = 0,
    ulTargetHeight: u32 = 0,
    ulNumDecodeSurfaces: u32 = 0,
    reserved1: [12]u32 = @splat(0),
    display_area: Rect16 = .{},
    target_rect: Rect16 = .{},
    reserved2: [11]u32 = @splat(0),
};

pub const CUVIDPROCPARAMS = extern struct {
    progressive_frame: c_int = 1,
    second_field: c_int = 0,
    top_field_first: c_int = 0,
    unpaired_field: c_int = 0,
    reserved_flags: u32 = 0,
    reserved_zero: u32 = 0,
    raw_input_dptr: u64 = 0,
    raw_input_pitch: u32 = 0,
    raw_input_format: u32 = 0,
    raw_output_dptr: u64 = 0,
    raw_output_pitch: u32 = 0,
    Reserved1: u32 = 0,
    output_stream: cuda.abi.Stream = null,
    Reserved: [46]u32 = @splat(0),
    histogram_dptr: ?*u64 = null,
    pCuvidProcExt: ?*anyopaque = null,
};

pub const CUVIDEOFORMAT = extern struct {
    codec: u32 = 0,
    frame_rate: extern struct { numerator: u32 = 0, denominator: u32 = 0 } = .{},
    progressive_sequence: u8 = 0,
    bit_depth_luma_minus8: u8 = 0,
    bit_depth_chroma_minus8: u8 = 0,
    min_num_decode_surfaces: u8 = 0,
    coded_width: u32 = 0,
    coded_height: u32 = 0,
    display_area: Rect32 = .{},
    chroma_format: u32 = 0,
    bitrate: u32 = 0,
    display_aspect_ratio: extern struct { x: c_int = 0, y: c_int = 0 } = .{},
    video_signal_description: extern struct {
        flags: u8 = 0, // bits 0..2: video_format, bit 3: video_full_range_flag
        color_primaries: u8 = 0,
        transfer_characteristics: u8 = 0,
        matrix_coefficients: u8 = 0,
    } = .{},
    seqhdr_data_length: u32 = 0,
};

pub const CUVIDSOURCEDATAPACKET = extern struct {
    flags: c_ulong = 0,
    payload_size: c_ulong = 0,
    payload: ?[*]const u8 = null,
    timestamp: i64 = 0,
};

pub const CUVIDPARSERDISPINFO = extern struct {
    picture_index: c_int = 0,
    progressive_frame: c_int = 1,
    top_field_first: c_int = 0,
    repeat_first_field: c_int = 0,
    timestamp: i64 = 0,
};

pub const PFNVIDSEQUENCECALLBACK = *const fn (?*anyopaque, *CUVIDEOFORMAT) callconv(.c) c_int;
pub const PFNVIDDECODECALLBACK = *const fn (?*anyopaque, *anyopaque) callconv(.c) c_int;
pub const PFNVIDDISPLAYCALLBACK = *const fn (?*anyopaque, *CUVIDPARSERDISPINFO) callconv(.c) c_int;

pub const CUVIDPARSERPARAMS = extern struct {
    CodecType: u32 = 0,
    ulMaxNumDecodeSurfaces: u32 = 0,
    ulClockRate: u32 = 0,
    ulErrorThreshold: u32 = 0,
    ulMaxDisplayDelay: u32 = 0,
    bitflags: u32 = 0,
    uReserved1: [4]u32 = @splat(0),
    pUserData: ?*anyopaque = null,
    pfnSequenceCallback: ?PFNVIDSEQUENCECALLBACK = null,
    pfnDecodePicture: ?PFNVIDDECODECALLBACK = null,
    pfnDisplayPicture: ?PFNVIDDISPLAYCALLBACK = null,
    pfnGetOperatingPoint: ?*const anyopaque = null,
    pfnGetSEIMsg: ?*const anyopaque = null,
    pvReserved2: [5]?*anyopaque = @splat(null),
    pExtVideoInfo: ?*anyopaque = null,
};

pub const Api = struct {
    cuvidGetDecoderCaps: *const fn (*CUVIDDECODECAPS) callconv(.c) CUresult,
    cuvidCreateDecoder: *const fn (*?CUvideodecoder, *CUVIDDECODECREATEINFO) callconv(.c) CUresult,
    cuvidReconfigureDecoder: *const fn (CUvideodecoder, *CUVIDRECONFIGUREDECODERINFO) callconv(.c) CUresult,
    cuvidDestroyDecoder: *const fn (CUvideodecoder) callconv(.c) CUresult,
    cuvidDecodePicture: *const fn (CUvideodecoder, *anyopaque) callconv(.c) CUresult,
    cuvidMapVideoFrame64: *const fn (CUvideodecoder, c_int, *u64, *u32, *CUVIDPROCPARAMS) callconv(.c) CUresult,
    cuvidUnmapVideoFrame64: *const fn (CUvideodecoder, u64) callconv(.c) CUresult,
    cuvidCreateVideoParser: *const fn (*?CUvideoparser, *CUVIDPARSERPARAMS) callconv(.c) CUresult,
    cuvidParseVideoData: *const fn (CUvideoparser, *CUVIDSOURCEDATAPACKET) callconv(.c) CUresult,
    cuvidDestroyVideoParser: *const fn (CUvideoparser) callconv(.c) CUresult,
};

extern "c" fn dlopen(filename: ?[*:0]const u8, flags: c_int) ?*anyopaque;
extern "c" fn dlsym(handle: ?*anyopaque, symbol: [*:0]const u8) ?*anyopaque;
extern "c" fn dlclose(handle: ?*anyopaque) c_int;
const RTLD_LAZY: c_int = 1;
const RTLD_LOCAL: c_int = 0;

pub const MappedNv12 = struct {
    y_ptr: u64 = 0,
    uv_ptr: u64 = 0,
    pitch: u32 = 0,
    width: u32 = 0,
    height: u32 = 0,
    color_space: u32 = 0,
    full_range: u32 = 0,
};

pub const PairReq = struct {
    frame0_idx: u32,
    frame1_idx: u32,
    pair_slot: usize,
};

pub const PairCallback = *const fn (ctx: *anyopaque, pair_slot: usize, f0: MappedNv12, f1: MappedNv12) anyerror!void;

const max_pending_unmap = 6;

const PendingUnmap = struct {
    dptr: u64 = 0,
    ev: cuda.abi.Event = null,
};

const DecoderSlot = struct {
    codec: u32 = 0,
    dec: ?CUvideodecoder = null,
    max_w: u32 = 0,
    max_h: u32 = 0,
    cur_w: u32 = 0,
    cur_h: u32 = 0,
    disp_w: u32 = 0,
    disp_h: u32 = 0,
    target_w: u32 = 0,
    target_h: u32 = 0,
    num_decode_surfaces: u32 = 0,
    supported: bool = false,
};

pub const NvDec = struct {
    lib: ?*anyopaque = null,
    api: Api,
    driver: *const cuda.Driver,
    slots: [2]DecoderSlot = .{
        .{ .codec = cudaVideoCodec_H264 },
        .{ .codec = cudaVideoCodec_HEVC },
    },
    events: [max_pending_unmap]cuda.abi.Event = @splat(null),
    events_init: bool = false,

    pub fn open(driver: *const cuda.Driver) ?NvDec {
        const paths = [_][*:0]const u8{
            "libnvcuvid.so.1",
            "/usr/lib/aarch64-linux-gnu/nvidia/libnvcuvid.so.1",
            "/usr/lib/aarch64-linux-gnu/libnvcuvid.so.1",
            "libnvcuvid.so",
        };
        var lib: ?*anyopaque = null;
        for (paths) |p| {
            if (dlopen(p, RTLD_LAZY | RTLD_LOCAL)) |h| {
                lib = h;
                break;
            }
        }
        const h = lib orelse return null;
        var api: Api = undefined;
        inline for (@typeInfo(Api).@"struct".field_names) |fname| {
            const sym = dlsym(h, fname.ptr) orelse {
                _ = dlclose(h);
                return null;
            };
            @field(api, fname) = @ptrCast(@alignCast(sym));
        }

        var self: NvDec = .{ .lib = h, .api = api, .driver = driver };
        var any_ok = false;
        for (&self.slots) |*sl| {
            var caps: CUVIDDECODECAPS = .{
                .eCodecType = sl.codec,
                .eChromaFormat = cudaVideoChromaFormat_420,
                .nBitDepthMinus8 = 0,
            };
            if (api.cuvidGetDecoderCaps(&caps) == CUDA_SUCCESS and caps.bIsSupported != 0 and (caps.nOutputFormatMask & 1) != 0) {
                sl.supported = true;
                any_ok = true;
            }
        }
        if (!any_ok) {
            _ = dlclose(h);
            return null;
        }
        return self;
    }

    pub fn deinit(self: *NvDec) void {
        if (self.events_init) {
            for (&self.events) |*ev| {
                if (ev.*) |e| {
                    _ = self.driver.api.cuEventDestroy_v2(e);
                    ev.* = null;
                }
            }
            self.events_init = false;
        }
        for (&self.slots) |*sl| {
            if (sl.dec) |d| {
                _ = self.api.cuvidDestroyDecoder(d);
                sl.dec = null;
            }
        }
        if (self.lib) |h| {
            _ = dlclose(h);
            self.lib = null;
        }
    }

    fn ensureEvents(self: *NvDec) !void {
        if (self.events_init) return;
        for (&self.events, 0..) |*ev, i| {
            var h: cuda.abi.Event = null;
            self.driver.check(
                self.driver.api.cuEventCreate(&h, cuda.abi.event_disable_timing),
                "cuEventCreate(nvdec)",
            ) catch |e| {
                for (self.events[0..i]) |*prev| {
                    if (prev.*) |pe| {
                        _ = self.driver.api.cuEventDestroy_v2(pe);
                        prev.* = null;
                    }
                }
                return e;
            };
            ev.* = h;
        }
        self.events_init = true;
    }

    fn slotFor(self: *NvDec, codec_id: u32) ?*DecoderSlot {
        const idx: usize = switch (codec_id) {
            1 => 0,
            2 => 1,
            else => return null,
        };
        if (!self.slots[idx].supported) return null;
        return &self.slots[idx];
    }

    const DecodeSession = struct {
        self: *NvDec,
        slot: *DecoderSlot,
        stream: cuda.Stream,
        pairs: []const PairReq,
        cur_pair: usize = 0,
        display_idx: u32 = 0,
        color_space: u32,
        full_range: u32,
        expected_w: u32,
        expected_h: u32,
        has_f0: bool = false,
        f0: MappedNv12 = .{},
        ring: [max_pending_unmap]PendingUnmap = @splat(.{}),
        ring_head: usize = 0,
        ring_tail: usize = 0,
        ring_count: usize = 0,
        cb_ctx: *anyopaque,
        cb: PairCallback,
        failed: ?anyerror = null,

        fn queueUnmap(sess: *DecodeSession, dptr: u64) !void {
            if (dptr == 0) return;
            // Keep at most 4 surfaces in flight (ulNumOutputSurfaces == 8 -> 2+ always free for next pair!).
            if (sess.ring_count >= 4) {
                try sess.reclaimOne();
            }
            const idx = sess.ring_head;
            const ev = sess.self.events[idx];
            try sess.self.driver.check(
                sess.self.driver.api.cuEventRecord(ev, sess.stream.handle),
                "cuEventRecord(nvdec_unmap)",
            );
            sess.ring[idx] = .{ .dptr = dptr, .ev = ev };
            sess.ring_head = (sess.ring_head + 1) % max_pending_unmap;
            sess.ring_count += 1;
        }

        fn reclaimOne(sess: *DecodeSession) !void {
            if (sess.ring_count == 0) return;
            const entry = sess.ring[sess.ring_tail];
            sess.ring[sess.ring_tail] = .{};
            sess.ring_tail = (sess.ring_tail + 1) % max_pending_unmap;
            sess.ring_count -= 1;
            if (entry.ev != null) {
                try sess.self.driver.check(
                    sess.self.driver.api.cuEventSynchronize(entry.ev),
                    "cuEventSynchronize(nvdec_unmap)",
                );
            }
            if (entry.dptr != 0) {
                if (sess.slot.dec) |dec| {
                    _ = sess.self.api.cuvidUnmapVideoFrame64(dec, entry.dptr);
                }
            }
        }

        fn drainAll(sess: *DecodeSession) void {
            if (sess.has_f0 and sess.f0.y_ptr != 0) {
                _ = sess.stream.synchronize() catch {};
                if (sess.slot.dec) |dec| {
                    _ = sess.self.api.cuvidUnmapVideoFrame64(dec, sess.f0.y_ptr);
                }
                sess.has_f0 = false;
                sess.f0 = .{};
            }
            while (sess.ring_count > 0) {
                const entry = sess.ring[sess.ring_tail];
                sess.ring[sess.ring_tail] = .{};
                sess.ring_tail = (sess.ring_tail + 1) % max_pending_unmap;
                sess.ring_count -= 1;
                if (entry.ev != null) {
                    _ = sess.self.driver.api.cuEventSynchronize(entry.ev);
                }
                if (entry.dptr != 0) {
                    if (sess.slot.dec) |dec| {
                        _ = sess.self.api.cuvidUnmapVideoFrame64(dec, entry.dptr);
                    }
                }
            }
        }
    };

    fn onSequence(user_data: ?*anyopaque, fmt: *CUVIDEOFORMAT) callconv(.c) c_int {
        const sess: *DecodeSession = @ptrCast(@alignCast(user_data.?));
        if (sess.failed != null) return 0;
        if (fmt.bit_depth_luma_minus8 != 0 or fmt.bit_depth_chroma_minus8 != 0 or fmt.chroma_format != cudaVideoChromaFormat_420) {
            sess.failed = error.NvdecUnsupportedFormat;
            return 0;
        }
        const raw_dw = fmt.display_area.right - fmt.display_area.left;
        const raw_dh = fmt.display_area.bottom - fmt.display_area.top;
        const disp_w: u32 = if (raw_dw > 0) @intCast(raw_dw) else fmt.coded_width;
        const disp_h: u32 = if (raw_dh > 0) @intCast(raw_dh) else fmt.coded_height;
        if (disp_w == 0 or disp_h == 0) {
            sess.failed = error.NvdecBadDims;
            return 0;
        }
        const disp_left: i16 = if (raw_dw > 0) @intCast(fmt.display_area.left) else 0;
        const disp_top: i16 = if (raw_dh > 0) @intCast(fmt.display_area.top) else 0;
        const disp_right: i16 = if (raw_dw > 0) @intCast(fmt.display_area.right) else @intCast(disp_w);
        const disp_bottom: i16 = if (raw_dh > 0) @intCast(fmt.display_area.bottom) else @intCast(disp_h);
        const disp_rect: Rect16 = .{ .left = disp_left, .top = disp_top, .right = disp_right, .bottom = disp_bottom };
        const target_w: u32 = (disp_w + 1) & ~@as(u32, 1);
        const target_h: u32 = (disp_h + 1) & ~@as(u32, 1);

        // Adopt SPS VUI color metadata when explicitly signaled.
        const mc = fmt.video_signal_description.matrix_coefficients;
        if (mc == 1) {
            sess.color_space = 1; // BT.709
        } else if (mc == 9) {
            sess.color_space = 2; // BT.2020
        } else if (mc == 5 or mc == 6) {
            sess.color_space = 0; // BT.601
        }
        if (((fmt.video_signal_description.flags >> 3) & 1) != 0) {
            sess.full_range = 1;
        }

        const sl = sess.slot;
        const need_surfaces: u32 = @min(@max(@as(u32, fmt.min_num_decode_surfaces) + 4, 16), 24);

        if (sl.dec != null and fmt.coded_width <= sl.max_w and fmt.coded_height <= sl.max_h) {
            if (sl.cur_w != fmt.coded_width or sl.cur_h != fmt.coded_height or
                sl.target_w != target_w or sl.target_h != target_h or
                sl.disp_w != disp_w or sl.disp_h != disp_h or
                need_surfaces > sl.num_decode_surfaces)
            {
                const use_surf = @max(sl.num_decode_surfaces, need_surfaces);
                var rc_info: CUVIDRECONFIGUREDECODERINFO = .{
                    .ulWidth = fmt.coded_width,
                    .ulHeight = fmt.coded_height,
                    .ulTargetWidth = target_w,
                    .ulTargetHeight = target_h,
                    .ulNumDecodeSurfaces = use_surf,
                    .display_area = disp_rect,
                    .target_rect = .{ .left = 0, .top = 0, .right = @intCast(target_w), .bottom = @intCast(target_h) },
                };
                if (sess.self.api.cuvidReconfigureDecoder(sl.dec.?, &rc_info) != CUDA_SUCCESS) {
                    // Destroy and recreate if reconfigure rejected (e.g. DPB surface expansion).
                    _ = sess.self.api.cuvidDestroyDecoder(sl.dec.?);
                    sl.dec = null;
                } else {
                    sl.cur_w = fmt.coded_width;
                    sl.cur_h = fmt.coded_height;
                    sl.disp_w = disp_w;
                    sl.disp_h = disp_h;
                    sl.target_w = target_w;
                    sl.target_h = target_h;
                    sl.num_decode_surfaces = use_surf;
                }
            }
        } else if (sl.dec != null) {
            _ = sess.self.api.cuvidDestroyDecoder(sl.dec.?);
            sl.dec = null;
        }

        if (sl.dec == null) {
            const max_w = @max(@as(u32, 3840), fmt.coded_width);
            const max_h = @max(@as(u32, 2160), fmt.coded_height);
            const alloc_surf = @max(need_surfaces, 20);
            var ci: CUVIDDECODECREATEINFO = .{
                .ulWidth = fmt.coded_width,
                .ulHeight = fmt.coded_height,
                .ulNumDecodeSurfaces = alloc_surf,
                .CodecType = sl.codec,
                .ChromaFormat = cudaVideoChromaFormat_420,
                .ulCreationFlags = cudaVideoCreate_PreferCUVID,
                .bitDepthMinus8 = 0,
                .ulIntraDecodeOnly = 0,
                .ulMaxWidth = max_w,
                .ulMaxHeight = max_h,
                .display_area = disp_rect,
                .OutputFormat = cudaVideoSurfaceFormat_NV12,
                .DeinterlaceMode = cudaVideoDeinterlaceMode_Weave,
                .ulTargetWidth = target_w,
                .ulTargetHeight = target_h,
                .ulNumOutputSurfaces = 8,
                .vidLock = null,
                .target_rect = .{ .left = 0, .top = 0, .right = @intCast(target_w), .bottom = @intCast(target_h) },
            };
            var dec: ?CUvideodecoder = null;
            if (sess.self.api.cuvidCreateDecoder(&dec, &ci) != CUDA_SUCCESS or dec == null) {
                sess.failed = error.NvdecCreateFailed;
                return 0;
            }
            sl.dec = dec;
            sl.max_w = max_w;
            sl.max_h = max_h;
            sl.cur_w = fmt.coded_width;
            sl.cur_h = fmt.coded_height;
            sl.disp_w = disp_w;
            sl.disp_h = disp_h;
            sl.target_w = target_w;
            sl.target_h = target_h;
            sl.num_decode_surfaces = alloc_surf;
        }
        return @intCast(sl.num_decode_surfaces);
    }

    fn onDecode(user_data: ?*anyopaque, pic_params: *anyopaque) callconv(.c) c_int {
        const sess: *DecodeSession = @ptrCast(@alignCast(user_data.?));
        if (sess.failed != null) return 0;
        const dec = sess.slot.dec orelse {
            sess.failed = error.NvdecNoDecoder;
            return 0;
        };
        if (sess.self.api.cuvidDecodePicture(dec, pic_params) != CUDA_SUCCESS) {
            sess.failed = error.NvdecDecodeFailed;
            return 0;
        }
        return 1;
    }

    fn onDisplay(user_data: ?*anyopaque, disp: *CUVIDPARSERDISPINFO) callconv(.c) c_int {
        const sess: *DecodeSession = @ptrCast(@alignCast(user_data.?));
        if (sess.failed != null) return 0;
        const idx = sess.display_idx;
        sess.display_idx += 1;
        if (sess.cur_pair >= sess.pairs.len) return 1;

        // Check if current pair needs `idx` as frame0 or frame1.
        const need_now = blk: {
            const pr = sess.pairs[sess.cur_pair];
            if (!sess.has_f0) break :blk (pr.frame0_idx == idx);
            break :blk (pr.frame1_idx == idx);
        };
        if (!need_now) return 1;

        const dec = sess.slot.dec orelse {
            sess.failed = error.NvdecNoDecoder;
            return 0;
        };
        // Ensure at least 2 output surfaces are free before mapping.
        if (sess.ring_count >= 5) {
            sess.reclaimOne() catch |e| {
                sess.failed = e;
                return 0;
            };
        }
        var vpp: CUVIDPROCPARAMS = .{
            .progressive_frame = disp.progressive_frame,
            .second_field = 0,
            .top_field_first = disp.top_field_first,
            .unpaired_field = @intFromBool(disp.repeat_first_field < 0),
            .output_stream = sess.stream.handle,
        };
        var dptr: u64 = 0;
        var pitch: u32 = 0;
        if (sess.self.api.cuvidMapVideoFrame64(dec, disp.picture_index, &dptr, &pitch, &vpp) != CUDA_SUCCESS or dptr == 0) {
            sess.failed = error.NvdecMapFailed;
            return 0;
        }

        const sl = sess.slot;
        const mapped: MappedNv12 = .{
            .y_ptr = dptr,
            .uv_ptr = dptr + @as(u64, sl.target_h) * pitch,
            .pitch = pitch,
            .width = @min(sess.expected_w, sl.disp_w),
            .height = @min(sess.expected_h, sl.disp_h),
            .color_space = sess.color_space,
            .full_range = sess.full_range,
        };

        // Advance through all consecutive pairs referencing `idx` (handles duplicate frames cleanly!).
        var keep_mapped_as_f0 = false;
        while (sess.cur_pair < sess.pairs.len) {
            const pr = sess.pairs[sess.cur_pair];
            if (!sess.has_f0) {
                if (pr.frame0_idx != idx) break;
                if (pr.frame1_idx == idx) {
                    // Same frame repeated for both slots of this pair.
                    sess.cb(sess.cb_ctx, pr.pair_slot, mapped, mapped) catch |e| {
                        _ = sess.self.api.cuvidUnmapVideoFrame64(dec, dptr);
                        sess.failed = e;
                        return 0;
                    };
                    sess.cur_pair += 1;
                } else {
                    sess.f0 = mapped;
                    sess.has_f0 = true;
                    keep_mapped_as_f0 = true;
                    break;
                }
            } else {
                if (pr.frame1_idx != idx) break;
                const prev_f0 = sess.f0;
                sess.has_f0 = false;
                sess.f0 = .{};
                sess.cb(sess.cb_ctx, pr.pair_slot, prev_f0, mapped) catch |e| {
                    _ = sess.self.api.cuvidUnmapVideoFrame64(dec, prev_f0.y_ptr);
                    if (dptr != prev_f0.y_ptr) _ = sess.self.api.cuvidUnmapVideoFrame64(dec, dptr);
                    sess.failed = e;
                    return 0;
                };
                sess.cur_pair += 1;
                // Queue old f0 for event-gated unmap on stream_media.
                sess.queueUnmap(prev_f0.y_ptr) catch |e| {
                    _ = sess.self.api.cuvidUnmapVideoFrame64(dec, dptr);
                    sess.failed = e;
                    return 0;
                };
            }
        }

        if (!keep_mapped_as_f0) {
            sess.queueUnmap(dptr) catch |e| {
                _ = sess.self.api.cuvidUnmapVideoFrame64(dec, dptr);
                sess.failed = e;
                return 0;
            };
        }
        return 1;
    }

    /// Decode wanted frame pairs from a `TFNVDEC1` AnnexB clip blob on Blackwell NVDEC hardware,
    /// invoking `cb` on `stream` with zero-copy GPU NV12 pointers as each pair completes!
    pub fn decodeClip(
        self: *NvDec,
        blob: []const u8,
        expected_w: u32,
        expected_h: u32,
        pairs: []const PairReq,
        stream: cuda.Stream,
        cb_ctx: *anyopaque,
        cb: PairCallback,
    ) !void {
        if (pairs.len == 0) return;
        const hdr = readClipHeader(blob) orelse return error.NvdecBadClip;
        const sl = self.slotFor(hdr.codec_id) orelse return error.NvdecUnsupportedCodec;
        try self.ensureEvents();

        const offs_start = @sizeOf(ClipHeader);
        const offs_count = @as(usize, hdr.n_pkts) + 1;
        const offs_bytes = offs_count * @sizeOf(u32);
        const annexb = blob[offs_start + offs_bytes ..][0..@intCast(hdr.annexb_len)];

        var sess: DecodeSession = .{
            .self = self,
            .slot = sl,
            .stream = stream,
            .pairs = pairs,
            .color_space = hdr.color_space,
            .full_range = hdr.full_range,
            .expected_w = expected_w,
            .expected_h = expected_h,
            .cb_ctx = cb_ctx,
            .cb = cb,
        };
        defer sess.drainAll();

        var pparams: CUVIDPARSERPARAMS = .{
            .CodecType = sl.codec,
            .ulMaxNumDecodeSurfaces = @max(sl.num_decode_surfaces, 20),
            .ulClockRate = 0,
            .ulErrorThreshold = 100,
            .ulMaxDisplayDelay = if (blk_d: {
                const raw = std.c.getenv("TF_THOR_V191_VIDEO_POOL_FAST") orelse break :blk_d false;
                const sp = std.mem.span(raw);
                break :blk_d std.mem.eql(u8, sp, "1") or std.ascii.eqlIgnoreCase(sp, "true");
            }) 0 else 2,
            .pUserData = &sess,
            .pfnSequenceCallback = onSequence,
            .pfnDecodePicture = onDecode,
            .pfnDisplayPicture = onDisplay,
        };
        var parser: ?CUvideoparser = null;
        if (self.api.cuvidCreateVideoParser(&parser, &pparams) != CUDA_SUCCESS or parser == null) {
            return error.NvdecParserCreateFailed;
        }
        defer _ = self.api.cuvidDestroyVideoParser(parser.?);

        // Feed packets incrementally so onDisplay fires Chunk 0 early for Stage A2 ViT overlap!
        var pi: usize = 0;
        while (pi < hdr.n_pkts and sess.cur_pair < pairs.len) : (pi += 1) {
            var o0: u32 = 0;
            var o1: u32 = 0;
            @memcpy(std.mem.asBytes(&o0), blob[offs_start + pi * 4 ..][0..4]);
            @memcpy(std.mem.asBytes(&o1), blob[offs_start + (pi + 1) * 4 ..][0..4]);
            if (o1 < o0 or o1 > annexb.len) return error.NvdecBadOffsets;
            if (o1 == o0) continue;
            var pkt: CUVIDSOURCEDATAPACKET = .{
                .flags = if (pi == 0) 0 else CUVID_PKT_ENDOFPICTURE,
                .payload_size = @intCast(o1 - o0),
                .payload = annexb[o0..o1].ptr,
                .timestamp = @intCast(pi),
            };
            const rc = self.api.cuvidParseVideoData(parser.?, &pkt);
            if (sess.failed) |e| return e;
            if (rc != CUDA_SUCCESS) return error.NvdecParseFailed;
        }

        // Flush DPB if any trailing frames remain buffered.
        if (sess.cur_pair < pairs.len) {
            var eos: CUVIDSOURCEDATAPACKET = .{
                .flags = CUVID_PKT_ENDOFSTREAM,
                .payload_size = 0,
                .payload = null,
                .timestamp = 0,
            };
            const rc = self.api.cuvidParseVideoData(parser.?, &eos);
            if (sess.failed) |e| return e;
            if (rc != CUDA_SUCCESS) return error.NvdecFlushFailed;
        }

        if (sess.cur_pair != pairs.len) return error.NvdecShortDecode;
    }
};

// ---------------------------------------------------------------------------
// ABI & Header Unit Tests (Host-runnable, 0 GPU required)
// ---------------------------------------------------------------------------

test "V19 NVDEC wire headers and C ABI struct layouts match NVIDIA Video Codec SDK" {
    try std.testing.expectEqual(@as(usize, 64), @sizeOf(ClipHeader));
    try std.testing.expectEqual(@as(usize, 96), @sizeOf(PairHeader));
    try std.testing.expectEqual(@as(usize, 0), @offsetOf(CUVIDRECONFIGUREDECODERINFO, "ulWidth"));
    try std.testing.expectEqual(@as(usize, 68), @offsetOf(CUVIDRECONFIGUREDECODERINFO, "display_area"));
    try std.testing.expectEqual(@as(usize, 76), @offsetOf(CUVIDRECONFIGUREDECODERINFO, "target_rect"));
    try std.testing.expectEqual(@as(usize, 128), @sizeOf(CUVIDRECONFIGUREDECODERINFO));
    try std.testing.expectEqual(@as(usize, 56), @offsetOf(CUVIDPROCPARAMS, "output_stream"));

    // Round-trip ClipHeader & PairHeader validation
    var blob: [64 + 8 + 4]u8 = @splat(0);
    const ch: ClipHeader = .{ .codec_id = 1, .color_space = 1, .full_range = 0, .n_pkts = 1, .annexb_len = 4 };
    @memcpy(blob[0..64], std.mem.asBytes(&ch));
    const parsed = readClipHeader(&blob).?;
    try std.testing.expectEqual(@as(u32, 1), parsed.codec_id);
    try std.testing.expectEqual(@as(u32, 1), parsed.color_space);
    try std.testing.expectEqual(@as(u64, 4), parsed.annexb_len);

    const ph: PairHeader = .{ .pair_idx = 3, .total_pairs = 16, .frame0_idx = 10, .frame1_idx = 11, .gh = 22, .gw = 40 };
    const parsed_p = readPairHeader(std.mem.asBytes(&ph)).?;
    try std.testing.expectEqual(@as(u32, 3), parsed_p.pair_idx);
    try std.testing.expectEqual(@as(u32, 11), parsed_p.frame1_idx);
    try std.testing.expectEqual(@as(u32, 40), parsed_p.gw);
}
