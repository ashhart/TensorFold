//! Part 3 of 9 of inkling2.zig: CacheStreamWriter to Inkling2Weights.
const gpu = @import("gpu.zig");
const os = @import("os.zig");
const gguf = @import("gguf.zig");
const pack_cache = @import("pack_cache.zig");
const Buffer = gpu.Buffer;
const BufferRef = gpu.BufferRef;
const CONV_TAPS = @import("inkling2_01.zig").CONV_TAPS;
const DEFAULT_EOS_ID = @import("inkling2_01.zig").DEFAULT_EOS_ID;
const DEFAULT_UNPADDED_VOCAB = @import("inkling2_01.zig").DEFAULT_UNPADDED_VOCAB;
const DEFAULT_VOCAB = @import("inkling2_01.zig").DEFAULT_VOCAB;
const DYN_CONV_DIM = @import("inkling2_01.zig").DYN_CONV_DIM;
const D_REL = @import("inkling2_01.zig").D_REL;
const GATE_RANK = @import("inkling2_01.zig").GATE_RANK;
const HIDDEN_SIZE = @import("inkling2_01.zig").HIDDEN_SIZE;
const KV_DIM = @import("inkling2_01.zig").KV_DIM;
const KV_SPLIT_BYTE_OFF = @import("inkling2_01.zig").KV_SPLIT_BYTE_OFF;
const KV_SPLIT_BYTE_OFF_QK3 = @import("inkling2_01.zig").KV_SPLIT_BYTE_OFF_QK3;
const LOOP_CORE_LAYERS = @import("inkling2_01.zig").LOOP_CORE_LAYERS;
const LOOP_START = @import("inkling2_01.zig").LOOP_START;
const NUM_EXPERTS = @import("inkling2_01.zig").NUM_EXPERTS;
const NUM_LAYERS = @import("inkling2_01.zig").NUM_LAYERS;
const PackSpec = @import("inkling2_02.zig").PackSpec;
const Q_DIM = @import("inkling2_01.zig").Q_DIM;
const REL_DIM = @import("inkling2_01.zig").REL_DIM;
const REL_EXTENT = @import("inkling2_01.zig").REL_EXTENT;
const align256 = @import("inkling2_02.zig").align256;
const atomicRenamePath = @import("inkling2_02.zig").atomicRenamePath;
const buildPackSpecs = @import("inkling2_02.zig").buildPackSpecs;
const cacheFilePathFor = @import("inkling2_02.zig").cacheFilePathFor;
const computeFingerprintFor = @import("inkling2_02.zig").computeFingerprintFor;
const currentPid = @import("inkling2_02.zig").currentPid;
const isGlobalLayer = @import("inkling2_01.zig").isGlobalLayer;
const is_windows = @import("inkling2_01.zig").is_windows;
const packSpecFromGguf = @import("inkling2_04.zig").packSpecFromGguf;
const posix = @import("inkling2_02.zig").posix;
const removeFilePath = @import("inkling2_02.zig").removeFilePath;
const std = @import("inkling2_01.zig").std;
const validateMetadata = @import("inkling2_04.zig").validateMetadata;
const win = @import("inkling2_02.zig").win;

// Low-RAM streaming .vktf writer compatible with pack_cache.PackCache.tryLoadPath.
pub const CacheStreamWriter = struct {
    a: std.mem.Allocator,
    dst_path: []u8,
    tmp_path: []u8,
    win_h: if (is_windows) ?win.HANDLE else void = if (is_windows) null else {},
    fd: if (is_windows) void else c_int = if (is_windows) {} else -1,
    open_flag: bool = false,

    pub fn begin(a: std.mem.Allocator, dst_path: []const u8, fingerprint: u64, specs: []const PackSpec) !CacheStreamWriter {
        if (std.fs.path.dirname(dst_path)) |parent| {
            os.ensureDir(a, parent);
        }
        const dst_owned = try a.dupe(u8, dst_path);
        errdefer a.free(dst_owned);
        const tmp_owned = try std.fmt.allocPrint(a, "{s}.tmp.{d}", .{ dst_path, currentPid() });
        errdefer a.free(tmp_owned);

        const raw_hdr_len = @sizeOf(pack_cache.FileHeader) + specs.len * @sizeOf(pack_cache.TensorEntry);
        const data_offset = pack_cache.align4K(raw_hdr_len);
        const hdr_buf = try a.alloc(u8, data_offset);
        defer a.free(hdr_buf);
        @memset(hdr_buf, 0);

        const entries_ptr: [*]pack_cache.TensorEntry = @ptrCast(@alignCast(hdr_buf.ptr + @sizeOf(pack_cache.FileHeader)));
        var cur_off: usize = 0;
        for (specs, 0..) |*sp, i| {
            const nm = sp.name();
            var e = pack_cache.TensorEntry{
                .data_off = @intCast(cur_off),
                .byte_len = @intCast(sp.byte_len),
                .n = sp.n,
                .k = sp.k,
                .format = sp.format,
            };
            @memcpy(e.name[0..nm.len], nm);
            entries_ptr[i] = e;
            cur_off += pack_cache.align4K(sp.byte_len);
        }

        const hdr: *pack_cache.FileHeader = @ptrCast(@alignCast(hdr_buf.ptr));
        hdr.* = .{
            .fingerprint = fingerprint,
            .num_entries = @intCast(specs.len),
            .data_offset = @intCast(data_offset),
            .data_bytes = @intCast(cur_off),
            .total_file_bytes = @intCast(data_offset + cur_off),
        };

        var w = CacheStreamWriter{
            .a = a,
            .dst_path = dst_owned,
            .tmp_path = tmp_owned,
        };
        try w.openTmp();
        errdefer {
            w.closeHandle();
            removeFilePath(a, tmp_owned);
        }
        try w.writeAll(hdr_buf);
        return w;
    }

    pub fn beginRaw(a: std.mem.Allocator, dst_path: []const u8) !CacheStreamWriter {
        if (std.fs.path.dirname(dst_path)) |parent| os.ensureDir(a, parent);
        const dst_owned = try a.dupe(u8, dst_path);
        errdefer a.free(dst_owned);
        const tmp_owned = try std.fmt.allocPrint(a, "{s}.tmp.{d}", .{ dst_path, currentPid() });
        errdefer a.free(tmp_owned);
        var writer: CacheStreamWriter = .{ .a = a, .dst_path = dst_owned, .tmp_path = tmp_owned };
        try writer.openTmpWithMode(0o600);
        return writer;
    }

    pub fn openTmp(self: *CacheStreamWriter) !void {
        try self.openTmpWithMode(0o644);
    }

    pub fn openTmpWithMode(self: *CacheStreamWriter, mode: c_uint) !void {
        const zpath = try self.a.dupeSentinel(u8, self.tmp_path, 0);
        defer self.a.free(zpath);
        if (comptime is_windows) {
            const h = win.CreateFileA(zpath.ptr, win.GENERIC_WRITE, 0, null, win.CREATE_ALWAYS, win.FILE_ATTRIBUTE_NORMAL, null);
            if (@intFromPtr(h) == win.INVALID_HANDLE_VALUE) return error.CacheWriteFailed;
            self.win_h = h;
        } else {
            const fd = posix.open(zpath.ptr, posix.O_WRONLY | posix.O_CREAT | posix.O_TRUNC, mode);
            if (fd < 0) return error.CacheWriteFailed;
            self.fd = fd;
        }
        self.open_flag = true;
    }

    pub fn writeAll(self: *CacheStreamWriter, bytes: []const u8) !void {
        var off: usize = 0;
        while (off < bytes.len) {
            if (comptime is_windows) {
                const chunk: u32 = @intCast(@min(bytes.len - off, 64 * 1024 * 1024));
                var written: u32 = 0;
                if (win.WriteFile(self.win_h.?, bytes.ptr + off, chunk, &written, null) == 0 or written == 0) {
                    return error.CacheWriteFailed;
                }
                off += written;
            } else {
                const chunk = @min(bytes.len - off, 64 * 1024 * 1024);
                const n = posix.write(self.fd, bytes.ptr + off, chunk);
                if (n <= 0) return error.CacheWriteFailed;
                off += @intCast(n);
            }
        }
    }

    pub fn writeTensor(self: *CacheStreamWriter, bytes: []const u8) !void {
        if (bytes.len > 0) try self.writeAll(bytes);
        const pad_len = pack_cache.align4K(bytes.len) - bytes.len;
        if (pad_len > 0) {
            const zeros: [pack_cache.page_size]u8 = @splat(0);
            try self.writeAll(zeros[0..pad_len]);
        }
    }

    pub fn closeHandle(self: *CacheStreamWriter) void {
        if (!self.open_flag) return;
        self.open_flag = false;
        if (comptime is_windows) {
            if (self.win_h) |h| {
                _ = win.CloseHandle(h);
                self.win_h = null;
            }
        } else {
            if (self.fd >= 0) {
                _ = posix.close(self.fd);
                self.fd = -1;
            }
        }
    }

    pub fn finish(self: *CacheStreamWriter) !void {
        self.closeHandle();
        defer {
            self.a.free(self.tmp_path);
            self.a.free(self.dst_path);
        }
        try atomicRenamePath(self.a, self.tmp_path, self.dst_path);
    }

    pub fn abort(self: *CacheStreamWriter) void {
        self.closeHandle();
        removeFilePath(self.a, self.tmp_path);
        self.a.free(self.tmp_path);
        self.a.free(self.dst_path);
    }
};

pub const ControllerWeights = struct {
    down: BufferRef = .{},
    forget: BufferRef = .{},
    gain: BufferRef = .{},
};

pub const LayerWeights = struct {
    qgrs: BufferRef = .{},
    kv: BufferRef = .{},
    wk: BufferRef = .{},
    wv: BufferRef = .{},
    o: BufferRef = .{},
    gu_exps: BufferRef = .{},
    down_exps: BufferRef = .{},

    attn_res_query: BufferRef = .{},
    ffn_res_query: BufferRef = .{},
    q_inp_norm: BufferRef = .{},
    k_inp_norm: BufferRef = .{},
    v_inp_norm: BufferRef = .{},
    ffn_norm: BufferRef = .{},

    attn_k_conv: BufferRef = .{},
    attn_v_conv: BufferRef = .{},
    attn_post_conv: BufferRef = .{},
    ffn_post_conv: BufferRef = .{},
    k_conv_proj: BufferRef = .{},
    v_conv_proj: BufferRef = .{},

    attn_q_clip: BufferRef = .{},
    attn_rel_clip: BufferRef = .{},
    attn_rel_bias: BufferRef = .{},
    router_w: BufferRef = .{},
    router_bias: BufferRef = .{},
};

pub const Inkling2Weights = struct {
    a: std.mem.Allocator,
    ctx: *gpu.Context,
    p_cache: ?pack_cache.PackCache = null,
    bufs: std.ArrayList(Buffer) = .empty,
    weight_bytes: usize = 0,
    model_fingerprint: u64 = 0,
    cache_hit: bool = false,
    vocab_size: u32 = DEFAULT_VOCAB,
    unpadded_vocab: u32 = DEFAULT_UNPADDED_VOCAB,
    eos_id: u32 = DEFAULT_EOS_ID,

    token_embd: BufferRef = .{},
    token_embd_norm: BufferRef = .{},
    output_res_query: BufferRef = .{},
    output_norm: BufferRef = .{},
    output: BufferRef = .{},
    all_loop_msg_queries: BufferRef = .{},
    loop_ctrls: [LOOP_CORE_LAYERS][4]ControllerWeights = undefined,
    layers: [NUM_LAYERS]LayerWeights = undefined,

    pub fn deinit(self: *Inkling2Weights) void {
        if (self.p_cache) |*pc| {
            pc.deinit();
            self.p_cache = null;
        }
        for (self.bufs.items) |b| self.ctx.freeBuffer(b);
        self.bufs.deinit(self.a);
    }

    pub fn allocWeightBuf(self: *Inkling2Weights, len: usize) !Buffer {
        const b = try self.ctx.allocDeviceBuffer(len);
        errdefer self.ctx.freeBuffer(b);
        try self.bufs.append(self.a, b);
        self.weight_bytes += b.len;
        return b;
    }

    pub fn assignPackedRef(self: *Inkling2Weights, sp: PackSpec, ref: BufferRef) void {
        switch (sp.kind) {
            .token_embd => self.token_embd = ref,
            .output => self.output = ref,
            .layer_qgrs => self.layers[sp.layer].qgrs = ref,
            .layer_kv => {
                const kv_off = if (sp.format == gguf.FORMAT_QK3_128) KV_SPLIT_BYTE_OFF_QK3 else KV_SPLIT_BYTE_OFF;
                self.layers[sp.layer].kv = ref;
                self.layers[sp.layer].wk = ref;
                self.layers[sp.layer].wv = ref.at(kv_off);
            },
            .layer_o => self.layers[sp.layer].o = ref,
            .layer_gu_exps => self.layers[sp.layer].gu_exps = ref,
            .layer_down_exps => self.layers[sp.layer].down_exps = ref,
        }
    }

    pub fn tryBindPackCache(self: *Inkling2Weights, pc: *const pack_cache.PackCache, specs: []const PackSpec) bool {
        for (specs) |sp| {
            const ct = pc.get(sp.name()) orelse return false;
            if (ct.n != sp.n or ct.k != sp.k or ct.byte_len != sp.byte_len or ct.format != sp.format) {
                return false;
            }
        }
        for (specs) |sp| {
            const ct = pc.get(sp.name()).?;
            self.assignPackedRef(sp, ct.ref);
        }
        return true;
    }

    pub fn load(a: std.mem.Allocator, ctx: *gpu.Context, gguf_path: []const u8, use_tfq3: bool) !Inkling2Weights {
        var gf = try gguf.GgufFile.open(a, gguf_path);
        defer gf.close();

        try validateMetadata(&gf);

        const vocab_size = gf.getU32("inkling2_loop.vocab_size") orelse DEFAULT_VOCAB;
        const unpadded_vocab = gf.getU32("inkling2_loop.vocab_size_unpadded") orelse @min(vocab_size, DEFAULT_UNPADDED_VOCAB);
        if (vocab_size == 0 or unpadded_vocab == 0 or unpadded_vocab > vocab_size) return error.InvalidConfig;
        const eos_id = gf.getU32("tokenizer.ggml.eos_token_id") orelse DEFAULT_EOS_ID;

        var w = Inkling2Weights{
            .a = a,
            .ctx = ctx,
            .vocab_size = vocab_size,
            .unpadded_vocab = unpadded_vocab,
            .eos_id = eos_id,
        };
        for (&w.layers) |*lw| lw.* = .{};
        for (&w.loop_ctrls) |*lc| {
            for (lc) |*c| c.* = .{};
        }
        errdefer w.deinit();

        const specs = buildPackSpecs(vocab_size, use_tfq3);
        const fp = computeFingerprintFor(gguf_path, gf.fileSize(), vocab_size, unpadded_vocab, use_tfq3);
        w.model_fingerprint = fp;
        const cache_disabled = pack_cache.isDisabled();
        var cache_path_opt: ?[]u8 = null;
        defer if (cache_path_opt) |p| a.free(p);
        if (!cache_disabled) {
            cache_path_opt = cacheFilePathFor(a, fp, use_tfq3) catch null;
        }

        if (cache_path_opt) |cpath| {
            if (pack_cache.PackCache.tryLoadPath(a, ctx, cpath, fp, false)) |loaded| {
                var pc = loaded;
                if (w.tryBindPackCache(&pc, &specs)) {
                    w.weight_bytes += pc.total_bytes;
                    w.p_cache = pc;
                    w.cache_hit = true;
                } else {
                    pc.deinit();
                }
            }
        }

        if (!w.cache_hit) {
            try w.packAndUploadQuantized(&gf, &specs, fp, cache_path_opt);
        }

        try w.loadSmallTensors(&gf);
        return w;
    }

    pub fn packAndUploadQuantized(
        self: *Inkling2Weights,
        gf: *gguf.GgufFile,
        specs: []const PackSpec,
        fp: u64,
        cache_path_opt: ?[]const u8,
    ) !void {
        var max_entry_bytes: usize = 0;
        for (specs) |sp| {
            max_entry_bytes = @max(max_entry_bytes, sp.byte_len);
        }

        const pack_buf = try self.a.alloc(u8, max_entry_bytes);
        defer self.a.free(pack_buf);

        var writer_opt: ?CacheStreamWriter = null;
        if (cache_path_opt) |cpath| {
            writer_opt = CacheStreamWriter.begin(self.a, cpath, fp, specs) catch null;
        }
        errdefer if (writer_opt) |*cw| cw.abort();

        const max_alloc: usize = if (self.ctx.caps.max_alloc_bytes > 0)
            @intCast(@min(self.ctx.caps.max_alloc_bytes, @as(u64, 1024 * 1024 * 1024)))
        else
            1024 * 1024 * 1024;
        const max_slab = @max(align256(max_entry_bytes), max_alloc & ~@as(usize, 4095));

        var idx: usize = 0;
        while (idx < specs.len) {
            var slab_bytes: usize = 0;
            var end_idx = idx;
            while (end_idx < specs.len) : (end_idx += 1) {
                const need = align256(specs[end_idx].byte_len);
                if (end_idx > idx and slab_bytes + need > max_slab) break;
                slab_bytes += need;
            }

            const slab = try self.allocWeightBuf(slab_bytes);

            var rel_off: usize = 0;
            for (specs[idx..end_idx]) |sp| {
                const dst = pack_buf[0..sp.byte_len];
                try packSpecFromGguf(self.a, gf, sp, dst);
                try self.ctx.upload(slab, rel_off, dst);
                self.assignPackedRef(sp, slab.view(rel_off));
                rel_off += align256(sp.byte_len);

                if (writer_opt) |*cw| {
                    cw.writeTensor(dst) catch {
                        cw.abort();
                        writer_opt = null;
                    };
                }
            }
            idx = end_idx;
        }

        if (writer_opt) |*cw| {
            cw.finish() catch {};
            writer_opt = null;
        }
    }

    pub fn loadSmallTensors(self: *Inkling2Weights, gf: *gguf.GgufFile) !void {
        const SmallItem = struct {
            off: usize,
            bytes: usize,
        };

        var total_bytes: usize = 0;
        const reserve = struct {
            pub fn f(cur: *usize, n_bytes: usize) SmallItem {
                const off = cur.*;
                cur.* += align256(n_bytes);
                return .{ .off = off, .bytes = n_bytes };
            }
        }.f;

        const h_f32: usize = @as(usize, HIDDEN_SIZE) * 4;
        const emb_norm_it = reserve(&total_bytes, h_f32);
        const out_rq_it = reserve(&total_bytes, h_f32);
        const out_norm_it = reserve(&total_bytes, h_f32);
        const all_msg_it = reserve(&total_bytes, LOOP_CORE_LAYERS * 4 * h_f32);

        const CtrlItems = struct { down: SmallItem, forget: SmallItem, gain: SmallItem };
        var ctrl_items: [LOOP_CORE_LAYERS][4]CtrlItems = undefined;
        for (0..LOOP_CORE_LAYERS) |ci| {
            for (0..4) |ri| {
                ctrl_items[ci][ri] = .{
                    .down = reserve(&total_bytes, @as(usize, GATE_RANK) * (2 * @as(usize, HIDDEN_SIZE)) * 2),
                    .forget = reserve(&total_bytes, @as(usize, HIDDEN_SIZE) * @as(usize, GATE_RANK) * 2),
                    .gain = reserve(&total_bytes, @as(usize, HIDDEN_SIZE) * @as(usize, GATE_RANK) * 2),
                };
            }
        }

        const LayerItems = struct {
            attn_rq: SmallItem = .{ .off = 0, .bytes = 0 },
            ffn_rq: SmallItem = .{ .off = 0, .bytes = 0 },
            qkv_norms: SmallItem = .{ .off = 0, .bytes = 0 },
            ffn_norm: SmallItem = .{ .off = 0, .bytes = 0 },
            k_conv: SmallItem = .{ .off = 0, .bytes = 0 },
            v_conv: SmallItem = .{ .off = 0, .bytes = 0 },
            attn_post_conv: SmallItem = .{ .off = 0, .bytes = 0 },
            ffn_post_conv: SmallItem = .{ .off = 0, .bytes = 0 },
            k_conv_proj: SmallItem = .{ .off = 0, .bytes = 0 },
            v_conv_proj: SmallItem = .{ .off = 0, .bytes = 0 },
            q_clip: SmallItem = .{ .off = 0, .bytes = 0 },
            rel_clip: SmallItem = .{ .off = 0, .bytes = 0 },
            rel_bias: SmallItem = .{ .off = 0, .bytes = 0 },
            router_w: SmallItem = .{ .off = 0, .bytes = 0 },
            router_b: SmallItem = .{ .off = 0, .bytes = 0 },
        };
        var l_items: [NUM_LAYERS]LayerItems = undefined;
        for (0..NUM_LAYERS) |li| {
            const glob = isGlobalLayer(li);
            var it = LayerItems{};
            if (li >= 1) {
                it.attn_rq = reserve(&total_bytes, if (glob) 3 * h_f32 else h_f32);
            }
            it.ffn_rq = reserve(&total_bytes, h_f32);
            it.qkv_norms = reserve(&total_bytes, if (glob) 3 * h_f32 else h_f32);
            it.ffn_norm = reserve(&total_bytes, h_f32);
            it.k_conv = reserve(&total_bytes, @as(usize, KV_DIM) * CONV_TAPS * 4);
            it.v_conv = reserve(&total_bytes, @as(usize, KV_DIM) * CONV_TAPS * 4);
            it.attn_post_conv = reserve(&total_bytes, @as(usize, HIDDEN_SIZE) * CONV_TAPS * 4);
            it.ffn_post_conv = reserve(&total_bytes, @as(usize, HIDDEN_SIZE) * CONV_TAPS * 4);
            if (glob) {
                it.k_conv_proj = reserve(&total_bytes, @as(usize, DYN_CONV_DIM) * @as(usize, HIDDEN_SIZE) * 2);
                it.v_conv_proj = reserve(&total_bytes, @as(usize, DYN_CONV_DIM) * @as(usize, HIDDEN_SIZE) * 2);
            }
            it.q_clip = reserve(&total_bytes, @as(usize, Q_DIM) * 4);
            it.rel_clip = reserve(&total_bytes, @as(usize, REL_DIM) * 4);
            it.rel_bias = reserve(&total_bytes, @as(usize, REL_EXTENT) * @as(usize, D_REL) * 2);
            it.router_w = reserve(&total_bytes, @as(usize, NUM_EXPERTS) * @as(usize, HIDDEN_SIZE) * 2);
            it.router_b = reserve(&total_bytes, @as(usize, NUM_EXPERTS) * 4);
            l_items[li] = it;
        }

        const small_buf = try self.allocWeightBuf(total_bytes);

        const uploadF32 = struct {
            pub fn f(a: std.mem.Allocator, ctx: *gpu.Context, g: *gguf.GgufFile, dst: Buffer, it: SmallItem, name: []const u8) !BufferRef {
                const ti = g.getTensor(name) orelse return error.MissingTensor;
                const vals = try g.readTensorAsF32(a, ti);
                defer a.free(vals);
                if (vals.len * 4 != it.bytes) return error.InvalidTensorShape;
                try ctx.upload(dst, it.off, std.mem.sliceAsBytes(vals));
                return dst.view(it.off);
            }
        }.f;

        const uploadF16 = struct {
            pub fn f(a: std.mem.Allocator, ctx: *gpu.Context, g: *gguf.GgufFile, dst: Buffer, it: SmallItem, name: []const u8) !BufferRef {
                const ti = g.getTensor(name) orelse return error.MissingTensor;
                const vals = try g.readTensorAsF16(a, ti);
                defer a.free(vals);
                if (vals.len * 2 != it.bytes) return error.InvalidTensorShape;
                try ctx.upload(dst, it.off, std.mem.sliceAsBytes(vals));
                return dst.view(it.off);
            }
        }.f;

        self.token_embd_norm = try uploadF32(self.a, self.ctx, gf, small_buf, emb_norm_it, "token_embd_norm.weight");
        self.output_res_query = try uploadF32(self.a, self.ctx, gf, small_buf, out_rq_it, "output_res_query.weight");
        self.output_norm = try uploadF32(self.a, self.ctx, gf, small_buf, out_norm_it, "output_norm.weight");

        var nbuf: [128]u8 = undefined;
        const msg_slab = try self.a.alloc(f32, LOOP_CORE_LAYERS * 4 * @as(usize, HIDDEN_SIZE));
        defer self.a.free(msg_slab);
        const role_names = [4][]const u8{ "q", "k", "v", "ffn" };
        for (0..LOOP_CORE_LAYERS) |ci| {
            const li = LOOP_START + ci;
            const mq_name = std.fmt.bufPrint(&nbuf, "blk.{d}.loop_msg_query.weight", .{li}) catch unreachable;
            const mq_ti = gf.getTensor(mq_name) orelse return error.MissingTensor;
            const mq_vals = try gf.readTensorAsF32(self.a, mq_ti);
            defer self.a.free(mq_vals);
            const expected_mq: usize = 4 * @as(usize, HIDDEN_SIZE);
            if (mq_vals.len != expected_mq) return error.InvalidTensorShape;
            @memcpy(msg_slab[ci * expected_mq ..][0..expected_mq], mq_vals);

            for (0..4) |ri| {
                const rn = role_names[ri];
                self.loop_ctrls[ci][ri] = .{
                    .down = try uploadF16(self.a, self.ctx, gf, small_buf, ctrl_items[ci][ri].down, std.fmt.bufPrint(&nbuf, "blk.{d}.loop_{s}_ctrl_down.weight", .{ li, rn }) catch unreachable),
                    .forget = try uploadF16(self.a, self.ctx, gf, small_buf, ctrl_items[ci][ri].forget, std.fmt.bufPrint(&nbuf, "blk.{d}.loop_{s}_ctrl_forget.weight", .{ li, rn }) catch unreachable),
                    .gain = try uploadF16(self.a, self.ctx, gf, small_buf, ctrl_items[ci][ri].gain, std.fmt.bufPrint(&nbuf, "blk.{d}.loop_{s}_ctrl_gain.weight", .{ li, rn }) catch unreachable),
                };
            }
        }
        try self.ctx.upload(small_buf, all_msg_it.off, std.mem.sliceAsBytes(msg_slab));
        self.all_loop_msg_queries = small_buf.view(all_msg_it.off);

        for (0..NUM_LAYERS) |li| {
            const glob = isGlobalLayer(li);
            const it = l_items[li];
            const lw = &self.layers[li];

            if (li >= 1) {
                const nm = std.fmt.bufPrint(&nbuf, "blk.{d}.attn_res_query.weight", .{li}) catch unreachable;
                lw.attn_res_query = try uploadF32(self.a, self.ctx, gf, small_buf, it.attn_rq, nm);
            }
            lw.ffn_res_query = try uploadF32(self.a, self.ctx, gf, small_buf, it.ffn_rq, std.fmt.bufPrint(&nbuf, "blk.{d}.ffn_res_query.weight", .{li}) catch unreachable);

            if (glob) {
                const q_it = SmallItem{ .off = it.qkv_norms.off, .bytes = h_f32 };
                const k_it = SmallItem{ .off = it.qkv_norms.off + h_f32, .bytes = h_f32 };
                const v_it = SmallItem{ .off = it.qkv_norms.off + 2 * h_f32, .bytes = h_f32 };
                lw.q_inp_norm = try uploadF32(self.a, self.ctx, gf, small_buf, q_it, std.fmt.bufPrint(&nbuf, "blk.{d}.attn_q_inp_norm.weight", .{li}) catch unreachable);
                lw.k_inp_norm = try uploadF32(self.a, self.ctx, gf, small_buf, k_it, std.fmt.bufPrint(&nbuf, "blk.{d}.attn_k_inp_norm.weight", .{li}) catch unreachable);
                lw.v_inp_norm = try uploadF32(self.a, self.ctx, gf, small_buf, v_it, std.fmt.bufPrint(&nbuf, "blk.{d}.attn_v_inp_norm.weight", .{li}) catch unreachable);
            } else {
                const norm_ref = try uploadF32(self.a, self.ctx, gf, small_buf, it.qkv_norms, std.fmt.bufPrint(&nbuf, "blk.{d}.attn_norm.weight", .{li}) catch unreachable);
                lw.q_inp_norm = norm_ref;
                lw.k_inp_norm = norm_ref;
                lw.v_inp_norm = norm_ref;
            }
            lw.ffn_norm = try uploadF32(self.a, self.ctx, gf, small_buf, it.ffn_norm, std.fmt.bufPrint(&nbuf, "blk.{d}.ffn_norm.weight", .{li}) catch unreachable);

            lw.attn_k_conv = try uploadF32(self.a, self.ctx, gf, small_buf, it.k_conv, std.fmt.bufPrint(&nbuf, "blk.{d}.attn_k_conv.weight", .{li}) catch unreachable);
            lw.attn_v_conv = try uploadF32(self.a, self.ctx, gf, small_buf, it.v_conv, std.fmt.bufPrint(&nbuf, "blk.{d}.attn_v_conv.weight", .{li}) catch unreachable);
            lw.attn_post_conv = try uploadF32(self.a, self.ctx, gf, small_buf, it.attn_post_conv, std.fmt.bufPrint(&nbuf, "blk.{d}.attn_post_conv.weight", .{li}) catch unreachable);
            lw.ffn_post_conv = try uploadF32(self.a, self.ctx, gf, small_buf, it.ffn_post_conv, std.fmt.bufPrint(&nbuf, "blk.{d}.ffn_post_conv.weight", .{li}) catch unreachable);

            if (glob) {
                lw.k_conv_proj = try uploadF16(self.a, self.ctx, gf, small_buf, it.k_conv_proj, std.fmt.bufPrint(&nbuf, "blk.{d}.attn_k_conv_proj.weight", .{li}) catch unreachable);
                lw.v_conv_proj = try uploadF16(self.a, self.ctx, gf, small_buf, it.v_conv_proj, std.fmt.bufPrint(&nbuf, "blk.{d}.attn_v_conv_proj.weight", .{li}) catch unreachable);
            }

            lw.attn_q_clip = try uploadF32(self.a, self.ctx, gf, small_buf, it.q_clip, std.fmt.bufPrint(&nbuf, "blk.{d}.attn_q_clip.weight", .{li}) catch unreachable);
            lw.attn_rel_clip = try uploadF32(self.a, self.ctx, gf, small_buf, it.rel_clip, std.fmt.bufPrint(&nbuf, "blk.{d}.attn_rel_clip.weight", .{li}) catch unreachable);
            lw.attn_rel_bias = try uploadF16(self.a, self.ctx, gf, small_buf, it.rel_bias, std.fmt.bufPrint(&nbuf, "blk.{d}.attn_rel_bias.weight", .{li}) catch unreachable);
            lw.router_w = try uploadF16(self.a, self.ctx, gf, small_buf, it.router_w, std.fmt.bufPrint(&nbuf, "blk.{d}.ffn_gate_inp.weight", .{li}) catch unreachable);
            lw.router_bias = try uploadF32(self.a, self.ctx, gf, small_buf, it.router_b, std.fmt.bufPrint(&nbuf, "blk.{d}.exp_probs_b.bias", .{li}) catch unreachable);
        }
    }
};
