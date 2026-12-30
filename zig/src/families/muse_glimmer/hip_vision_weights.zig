//! Muse Glimmer 1.5's HIP image-tower weights: bump-packed staged checkpoint upload (packed MXFP8/NVFP4 or bf16).
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const vision_config = @import("vision_config.zig");
const VisionConfig = vision_config.VisionConfig;
const kernels = @import("hip_vision_kernels.zig");

pub const Linear = kernels.Linear;
pub const Kernels = kernels.Kernels;

const Allocator = std.mem.Allocator;

/// The tensor families the tower reads; the text loader skips them.
pub const prefixes = [_][]const u8{ "model.vision_tower.", "model.vision_adapter.", "model.vision_projection." };

/// `packed`: checkpoint codes, a layer decoded to bf16 before its products (1.73 GB); `bf16`: all at load (3.84 GB).
pub const Storage = enum { @"packed", bf16 };

pub const Layer = struct {
    norm1_w: u64,
    norm1_b: u64,
    qkv: Linear, // [3 D, D]: q, k, v rows
    qkv_b: u64,
    proj: Linear,
    proj_b: u64,
    norm2_w: u64,
    norm2_b: u64,
    fc1: Linear,
    fc1_b: u64,
    fc2: Linear,
    fc2_b: u64,
};

/// The tower's weights on the device.
pub const Weights = struct {
    gpa: Allocator,
    buffers: std.ArrayList(hip.DeviceBuffer) = .empty,
    bytes: u64 = 0,
    storage: Storage,
    patch_w: u64 = 0,
    pos: u64 = 0,
    ln_pre_w: u64 = 0,
    ln_pre_b: u64 = 0,
    ln_post_w: u64 = 0,
    ln_post_b: u64 = 0,
    layers: []Layer = &.{},
    ad1: Linear = undefined,
    ad2: Linear = undefined,
    proj: Linear = undefined,

    pub fn deinit(w: *Weights) void {
        for (w.buffers.items) |*b| b.free();
        w.buffers.deinit(w.gpa);
        w.gpa.free(w.layers);
        w.* = undefined;
    }

    fn alloc(w: *Weights, r: *const hip.Runtime, n: usize) !u64 {
        var b = try hip.DeviceBuffer.alloc(r, n);
        errdefer b.free();
        try w.buffers.append(w.gpa, b);
        w.bytes += n;
        return b.base();
    }

    const Stage = struct {
        gpa: Allocator,
        r: *const hip.Runtime,
        s: hip.Stream,
        ck: *core.Checkpoint,
        hosts: [2]hip.HostStage,
        done: [2]hip.Event,
        busy: [2]bool = .{ false, false },
        off: [2]usize = .{ 0, 0 },
        slot: usize = 0,

        fn init(gpa: Allocator, r: *const hip.Runtime, s: hip.Stream, ck: *core.Checkpoint, cap: usize) !Stage {
            const aligned_cap = std.mem.alignForward(usize, cap, 256);
            var h0 = try hip.HostStage.alloc(gpa, r, aligned_cap);
            errdefer h0.deinit(gpa);
            var h1 = try hip.HostStage.alloc(gpa, r, aligned_cap);
            errdefer h1.deinit(gpa);
            var e0 = try hip.Event.init(r, false);
            errdefer e0.deinit();
            var e1 = try hip.Event.init(r, false);
            errdefer e1.deinit();
            return .{ .gpa = gpa, .r = r, .s = s, .ck = ck, .hosts = .{ h0, h1 }, .done = .{ e0, e1 } };
        }

        fn deinit(st: *Stage) bool {
            st.s.synchronize() catch |err| {
                if (!@import("builtin").is_test) std.log.warn("muse_glimmer HIP vision stage deinit: stream synchronize failed ({s}); retaining pinned staging buffers", .{@errorName(err)});
                return false;
            };
            st.done[1].deinit();
            st.done[0].deinit();
            st.hosts[1].deinit(st.gpa);
            st.hosts[0].deinit(st.gpa);
            return true;
        }

        /// Reserves `n` bytes in the active staging slot; flips and synchronizes only when a slot fills.
        fn reserve(st: *Stage, n: usize) ![]u8 {
            const need = std.mem.alignForward(usize, n, 256);
            const cap = st.hosts[0].bytes.len;
            if (st.off[st.slot] + need > cap) {
                if (st.off[st.slot] > 0) {
                    try st.done[st.slot].record(st.s);
                    st.busy[st.slot] = true;
                    st.off[st.slot] = 0;
                }
                st.slot ^= 1;
                if (st.busy[st.slot]) {
                    try st.done[st.slot].synchronize();
                    st.busy[st.slot] = false;
                }
            }
            const at = st.off[st.slot];
            st.off[st.slot] = at + need;
            return st.hosts[st.slot].bytes[at..][0..n];
        }

        fn uploadSpan(st: *Stage, w: *Weights, sp: core.Checkpoint.Span) !u64 {
            const dst = try w.alloc(st.r, sp.len);
            try st.uploadSpanAt(sp, dst);
            return dst;
        }

        fn uploadSpanAt(st: *Stage, sp: core.Checkpoint.Span, dst: u64) !void {
            const cap = st.hosts[0].bytes.len;
            var off: usize = 0;
            while (off < sp.len) {
                const n = @min(cap, sp.len - off);
                const buf = try st.reserve(n);
                try st.ck.readParallel(&.{.{ .file_idx = sp.file_idx, .offset = sp.offset + off, .dest = buf }}, 8);
                try hip.runtime.check(st.r.api.hipMemcpyHtoDAsync(@ptrFromInt(dst + off), buf.ptr, n, st.s.handle));
                off += n;
            }
        }

        fn uploadConcat(st: *Stage, w: *Weights, spans: []const core.Checkpoint.Span) !u64 {
            var total: usize = 0;
            for (spans) |sp| total += sp.len;
            const dst = try w.alloc(st.r, total);
            if (total <= st.hosts[0].bytes.len) {
                const buf = try st.reserve(total);
                var jobs: [8]core.Checkpoint.ReadJob = undefined;
                var off: usize = 0;
                for (spans, 0..) |sp, j| {
                    jobs[j] = .{ .file_idx = sp.file_idx, .offset = sp.offset, .dest = buf[off..][0..sp.len] };
                    off += sp.len;
                }
                try st.ck.readParallel(jobs[0..spans.len], 8);
                try hip.runtime.check(st.r.api.hipMemcpyHtoDAsync(@ptrFromInt(dst), buf.ptr, total, st.s.handle));
                return dst;
            }
            var off: usize = 0;
            for (spans) |sp| {
                try st.uploadSpanAt(sp, dst + off);
                off += sp.len;
            }
            return dst;
        }

        fn readScalar(st: *Stage, sp: core.Checkpoint.Span) !f32 {
            var raw: [4]u8 = undefined;
            try st.ck.readParallel(&.{.{ .file_idx = sp.file_idx, .offset = sp.offset, .dest = &raw }}, 1);
            return @bitCast(std.mem.readInt(u32, &raw, .little));
        }
    };

    /// Packed projections stay as the checkpoint stores them; `bf16` storage decodes each on the device at load.
    pub fn load(gpa: Allocator, io: std.Io, r: *const hip.Runtime, s: hip.Stream, k: *const Kernels, dir: []const u8, c: *const VisionConfig, storage: Storage) !Weights {
        try validateConfig(c);
        var ck = try core.Checkpoint.openModelLazyPrefixes(gpa, io, dir, &prefixes);
        defer ck.close();
        var stage_drained = true;
        var w: Weights = .{ .gpa = gpa, .storage = storage };
        errdefer if (stage_drained) w.deinit();
        const D: usize = c.hidden_size;
        const F: usize = c.intermediate_size;
        const P: usize = c.projector_hidden_size;
        const K: usize = c.patchInputDim();
        const stage_cap = try stageCapChecked(c);
        var st = try Stage.init(gpa, r, s, &ck, stage_cap);
        defer stage_drained = st.deinit();
        var nb: [256]u8 = undefined;
        w.patch_w = try st.uploadSpan(&w, try ck.expectSpan("model.vision_tower.patch_embedder.patch_embedding.weight", .bf16, &.{ D, K }));
        w.pos = try st.uploadSpan(&w, try ck.expectSpan("model.vision_tower.patch_embedder.position_embedding_table.weight", .bf16, &.{ @as(usize, c.pos_emb_height) * c.pos_emb_width, D }));
        w.ln_pre_w = try w.vec(&st, "model.vision_tower.ln_pre.weight", D);
        w.ln_pre_b = try w.vec(&st, "model.vision_tower.ln_pre.bias", D);
        w.ln_post_w = try w.vec(&st, "model.vision_tower.ln_post.weight", D);
        w.ln_post_b = try w.vec(&st, "model.vision_tower.ln_post.bias", D);
        w.layers = try gpa.alloc(Layer, c.num_hidden_layers);
        for (w.layers, 0..) |*l, i| {
            l.qkv = try w.fused(&st, k, &nb, i, D);
            var qkv_b_spans: [3]core.Checkpoint.Span = undefined;
            for ([_][]const u8{ "attn.q_proj", "attn.k_proj", "attn.v_proj" }, 0..) |part, j| {
                qkv_b_spans[j] = try ck.expectSpan(try layerName(&nb, i, part, ".bias"), .bf16, &.{D});
            }
            l.qkv_b = try st.uploadConcat(&w, &qkv_b_spans);
            l.proj = try w.linear(&st, k, try layerName(&nb, i, "attn.proj", ""), D, D);
            l.fc1 = try w.linear(&st, k, try layerName(&nb, i, "mlp.fc1", ""), F, D);
            l.fc2 = try w.linear(&st, k, try layerName(&nb, i, "mlp.fc2", ""), D, F);
            l.proj_b = try w.vec(&st, try layerName(&nb, i, "attn.proj", ".bias"), D);
            l.fc1_b = try w.vec(&st, try layerName(&nb, i, "mlp.fc1", ".bias"), F);
            l.fc2_b = try w.vec(&st, try layerName(&nb, i, "mlp.fc2", ".bias"), D);
            l.norm1_w = try w.vec(&st, try layerName(&nb, i, "norm1", ".weight"), D);
            l.norm1_b = try w.vec(&st, try layerName(&nb, i, "norm1", ".bias"), D);
            l.norm2_w = try w.vec(&st, try layerName(&nb, i, "norm2", ".weight"), D);
            l.norm2_b = try w.vec(&st, try layerName(&nb, i, "norm2", ".bias"), D);
        }
        w.ad1 = try w.linear(&st, k, "model.vision_adapter.fc1", P, c.out_hidden_size);
        w.ad2 = try w.linear(&st, k, "model.vision_adapter.fc2", P, P);
        w.proj = try w.linear(&st, k, "model.vision_projection", c.text_hidden_size, P);
        if (ck.unused() != 0) return error.UnexpectedTensor;
        try s.synchronize();
        return w;
    }

    fn vec(w: *Weights, st: *Stage, name: []const u8, n: usize) !u64 {
        return st.uploadSpan(w, try st.ck.expectSpan(name, .bf16, &.{n}));
    }

    /// The checkpoint's `base`.weight [rows, cols] as it is stored, or decoded to bf16 under `bf16` storage.
    fn linear(w: *Weights, st: *Stage, k: *const Kernels, base: []const u8, rows: usize, cols: usize) !Linear {
        const l = try w.stored(st, base, rows, cols);
        return w.widen(st.r, st.s, k, l);
    }

    fn stored(w: *Weights, st: *Stage, base: []const u8, rows: usize, cols: usize) !Linear {
        var b: [256]u8 = undefined;
        var sb: [256]u8 = undefined;
        const wname = try std.fmt.bufPrint(&b, "{s}.weight", .{base});
        const meta = st.ck.meta(wname) orelse return error.MissingTensor;
        switch (meta.dtype) {
            .bf16 => return .{ .kind = .bf16, .data = try st.uploadSpan(w, try st.ck.expectSpan(wname, .bf16, &.{ rows, cols })), .rows = rows, .cols = cols },
            .f8_e4m3 => {
                if (cols % 32 != 0) return error.UnsupportedVisionWeight;
                const e = try st.ck.expectSpan(wname, .f8_e4m3, &.{ rows, cols });
                const sc = try st.ck.expectSpan(try std.fmt.bufPrint(&sb, "{s}.weight_scale_inv", .{base}), .u8, &.{ rows, cols / 32 });
                return .{ .kind = .mxfp8, .data = try st.uploadSpan(w, e), .scales = try st.uploadSpan(w, sc), .rows = rows, .cols = cols };
            },
            .u8 => {
                if (cols % 16 != 0) return error.UnsupportedVisionWeight;
                const e = try st.ck.expectSpan(wname, .u8, &.{ rows, cols / 2 });
                const sc = try st.ck.expectSpan(try std.fmt.bufPrint(&sb, "{s}.weight_scale", .{base}), .f8_e4m3, &.{ rows, cols / 16 });
                const s2 = try st.readScalar(try st.ck.expectSpan(try std.fmt.bufPrint(&sb, "{s}.weight_scale_2", .{base}), .f32, &.{1}));
                if (!std.math.isFinite(s2)) return error.UnsupportedVisionWeight;
                return .{ .kind = .nvfp4, .data = try st.uploadSpan(w, e), .scales = try st.uploadSpan(w, sc), .scale2 = s2, .rows = rows, .cols = cols };
            },
            else => return error.UnsupportedVisionWeight,
        }
    }

    /// Under `bf16` storage a packed projection is decoded into its own buffer and its codes released.
    fn widen(w: *Weights, r: *const hip.Runtime, s: hip.Stream, k: *const Kernels, l: Linear) !Linear {
        if (w.storage == .@"packed" or l.kind == .bf16) return l;
        const out = try w.alloc(r, Linear.bytes(.bf16, l.rows, l.cols));
        try k.decode(s, l, out);
        try s.synchronize();
        try w.release(l.data);
        try w.release(l.scales);
        return .{ .kind = .bf16, .data = out, .rows = l.rows, .cols = l.cols };
    }

    fn release(w: *Weights, ptr: u64) !void {
        for (w.buffers.items, 0..) |*b, i| if (b.base() == ptr) {
            w.bytes -= b.len;
            b.free();
            _ = w.buffers.swapRemove(i);
            return;
        };
        return error.UnknownVisionBuffer;
    }

    /// q, k and v rows of layer i as one [3 D, D] projection: read and uploaded end to end into one buffer.
    fn fused(w: *Weights, st: *Stage, k: *const Kernels, nb: *[256]u8, i: usize, D: usize) !Linear {
        const parts = [_][]const u8{ "attn.q_proj", "attn.k_proj", "attn.v_proj" };
        var wb: [256]u8 = undefined;
        var sb: [256]u8 = undefined;
        var kind: Linear.Kind = undefined;
        var data_spans: [3]core.Checkpoint.Span = undefined;
        var scale_spans: [3]core.Checkpoint.Span = undefined;
        var scale2: f32 = 1;
        for (parts, 0..) |name, j| {
            const base = try layerName(nb, i, name, "");
            const wname = try std.fmt.bufPrint(&wb, "{s}.weight", .{base});
            const meta = st.ck.meta(wname) orelse return error.MissingTensor;
            const pk: Linear.Kind = switch (meta.dtype) {
                .bf16 => .bf16,
                .f8_e4m3 => .mxfp8,
                .u8 => .nvfp4,
                else => return error.UnsupportedVisionWeight,
            };
            if (j == 0) kind = pk else if (pk != kind) return error.UnsupportedVisionWeight;
            switch (pk) {
                .bf16 => data_spans[j] = try st.ck.expectSpan(wname, .bf16, &.{ D, D }),
                .mxfp8 => {
                    if (D % 32 != 0) return error.UnsupportedVisionWeight;
                    data_spans[j] = try st.ck.expectSpan(wname, .f8_e4m3, &.{ D, D });
                    scale_spans[j] = try st.ck.expectSpan(try std.fmt.bufPrint(&sb, "{s}.weight_scale_inv", .{base}), .u8, &.{ D, D / 32 });
                },
                .nvfp4 => {
                    if (D % 16 != 0) return error.UnsupportedVisionWeight;
                    data_spans[j] = try st.ck.expectSpan(wname, .u8, &.{ D, D / 2 });
                    scale_spans[j] = try st.ck.expectSpan(try std.fmt.bufPrint(&sb, "{s}.weight_scale", .{base}), .f8_e4m3, &.{ D, D / 16 });
                    const s2 = try st.readScalar(try st.ck.expectSpan(try std.fmt.bufPrint(&sb, "{s}.weight_scale_2", .{base}), .f32, &.{1}));
                    if (j == 0) scale2 = s2 else if (s2 != scale2) return error.UnsupportedVisionWeight;
                },
            }
        }
        var out: Linear = .{ .kind = kind, .data = try st.uploadConcat(w, &data_spans), .scale2 = scale2, .rows = 3 * D, .cols = D };
        if (kind != .bf16) out.scales = try st.uploadConcat(w, &scale_spans);
        return w.widen(st.r, st.s, k, out);
    }
};

fn layerName(buf: *[256]u8, i: usize, part: []const u8, tail: []const u8) ![]const u8 {
    return std.fmt.bufPrint(buf, "model.vision_tower.layers.{d}.{s}{s}", .{ i, part, tail });
}

/// Rejects zero, unsupported or overflowing tower geometries before any checkpoint read or allocation.
pub fn validateConfig(c: *const VisionConfig) error{UnsupportedVisionConfig}!void {
    if (c.hidden_size == 0 or c.intermediate_size == 0 or c.num_attention_heads == 0) return error.UnsupportedVisionConfig;
    if (c.num_hidden_layers == 0 or c.num_hidden_layers > vision_config.max_vision_layers) return error.UnsupportedVisionConfig;
    if (c.patch_size == 0 or c.patch_temporal == 0 or c.merge_size != 2) return error.UnsupportedVisionConfig;
    if (c.pos_emb_height == 0 or c.pos_emb_width == 0 or c.pos_emb_height != c.pos_emb_width) return error.UnsupportedVisionConfig;
    if (c.projector_hidden_size == 0 or c.max_image_tokens == 0) return error.UnsupportedVisionConfig;
    if (c.hidden_size % c.num_attention_heads != 0 or c.headDim() != Kernels.head_dim) return error.UnsupportedVisionConfig;
    if (c.hidden_size > Kernels.norm_most) return error.UnsupportedVisionConfig;
    if (c.text_hidden_size != (VisionConfig{}).text_hidden_size) return error.UnsupportedVisionConfig;
    const out_h = std.math.mul(u32, 4, c.hidden_size) catch return error.UnsupportedVisionConfig;
    if (c.out_hidden_size != out_h) return error.UnsupportedVisionConfig;
    const pp = std.math.mul(u32, c.patch_size, c.patch_size) catch return error.UnsupportedVisionConfig;
    const rgb_pp = std.math.mul(u32, 3, pp) catch return error.UnsupportedVisionConfig;
    const K = std.math.mul(u32, c.patch_temporal, rgb_pp) catch return error.UnsupportedVisionConfig;
    if (K == 0) return error.UnsupportedVisionConfig;
    const pos_rows = std.math.mul(u64, c.pos_emb_height, c.pos_emb_width) catch return error.UnsupportedVisionConfig;
    _ = std.math.mul(u64, pos_rows, @as(u64, c.hidden_size) * 2) catch return error.UnsupportedVisionConfig;
    const max_rows = std.math.mul(u32, c.max_image_tokens, 4) catch return error.UnsupportedVisionConfig;
    _ = std.math.mul(u64, max_rows, @as(u64, K) * 4) catch return error.UnsupportedVisionConfig;
    const wide = @max(@as(u64, c.intermediate_size), 3 * @as(u64, c.hidden_size));
    _ = std.math.mul(u64, max_rows, wide * 4) catch return error.UnsupportedVisionConfig;
    _ = std.math.mul(u64, c.max_image_tokens, @as(u64, c.projector_hidden_size) * 2) catch return error.UnsupportedVisionConfig;
    _ = try stagingBytesChecked(c);
    _ = try stageCapChecked(c);
}

fn mulBytes2(a: u64, b: u64) error{UnsupportedVisionConfig}!u64 {
    const prod = std.math.mul(u64, a, b) catch return error.UnsupportedVisionConfig;
    return std.math.mul(u64, prod, 2) catch return error.UnsupportedVisionConfig;
}

fn stagingBytesChecked(c: *const VisionConfig) error{UnsupportedVisionConfig}!usize {
    const D: u64 = c.hidden_size;
    const F: u64 = c.intermediate_size;
    const P: u64 = c.projector_hidden_size;
    const dd4 = std.math.mul(u64, 4 * D, D) catch return error.UnsupportedVisionConfig;
    const df2 = std.math.mul(u64, 2 * D, F) catch return error.UnsupportedVisionConfig;
    const layer_sum = std.math.add(u64, dd4, df2) catch return error.UnsupportedVisionConfig;
    const layer_prod = std.math.mul(u64, 2, layer_sum) catch return error.UnsupportedVisionConfig;
    const layer_bytes = std.math.add(u64, layer_prod, 4 * 256) catch return error.UnsupportedVisionConfig;
    const ad1_bytes = try mulBytes2(P, c.out_hidden_size);
    const ad2_bytes = try mulBytes2(P, P);
    const proj_bytes = try mulBytes2(c.text_hidden_size, P);
    const total = @max(layer_bytes, @max(ad1_bytes, @max(ad2_bytes, proj_bytes)));
    return std.math.cast(usize, total) orelse return error.UnsupportedVisionConfig;
}

fn stageCapChecked(c: *const VisionConfig) error{UnsupportedVisionConfig}!usize {
    const D: u64 = c.hidden_size;
    const F: u64 = c.intermediate_size;
    const P: u64 = c.projector_hidden_size;
    const qkv = try mulBytes2(3 * D, D);
    const fc = try mulBytes2(F, D);
    const ad1 = try mulBytes2(P, c.out_hidden_size);
    const ad2 = try mulBytes2(P, P);
    const proj = try mulBytes2(c.text_hidden_size, P);
    const need = @max(@max(qkv, fc), @max(ad1, @max(ad2, proj)));
    return std.math.cast(usize, need) orelse return error.UnsupportedVisionConfig;
}

/// The bf16 staging size: larger of one layer's four projections or any adapter/projection matrix.
pub fn stagingBytes(c: *const VisionConfig) u64 {
    const D: u64 = c.hidden_size;
    const F: u64 = c.intermediate_size;
    const P: u64 = c.projector_hidden_size;
    const layer_bytes = 2 * (4 * D * D + 2 * D * F) + 4 * 256;
    const ad1_bytes = 2 * P * c.out_hidden_size;
    const ad2_bytes = 2 * P * P;
    const proj_bytes = 2 * @as(u64, c.text_hidden_size) * P;
    return @max(layer_bytes, @max(ad1_bytes, @max(ad2_bytes, proj_bytes)));
}

/// Weight bytes under `storage` for the 30B layout (MXFP8 attn/fc2, NVFP4 fc1, BF16 patch_w).
pub fn weightBytes(c: *const VisionConfig, storage: Storage) u64 {
    const D: u64 = c.hidden_size;
    const F: u64 = c.intermediate_size;
    const P: u64 = c.projector_hidden_size;
    const small = 2 * (D * c.patchInputDim() + @as(u64, c.pos_emb_height) * c.pos_emb_width * D + 4 * D +
        P * c.out_hidden_size + P * P + @as(u64, c.text_hidden_size) * P);
    const vectors = 2 * (9 * D + F);
    const projections: u64 = switch (storage) {
        .bf16 => 2 * (4 * D * D + 2 * D * F),
        .@"packed" => Linear.bytes(.mxfp8, 4 * D, D) + Linear.bytes(.mxfp8, D, F) + Linear.bytes(.nvfp4, F, D),
    };
    return small + c.num_hidden_layers * (vectors + projections);
}

test "weightBytes: the 30B checkpoint's tower stays BF16 for patch_w (3.84 GB bf16 / 1.73 GB packed)" {
    const c: VisionConfig = .{};
    try std.testing.expectEqual(@as(u64, 3_843_691_520), weightBytes(&c, .bf16));
    try std.testing.expectEqual(@as(u64, 1_730_769_920), weightBytes(&c, .@"packed"));
}

test "stagingBytes and validateConfig: large projector P=8192 sizes staging for ad2 and invalid geometries refuse" {
    const def: VisionConfig = .{};
    try validateConfig(&def);
    try std.testing.expectEqual(@as(u64, 73_925_632), stagingBytes(&def));

    var wide_proj: VisionConfig = .{};
    wide_proj.projector_hidden_size = 8192;
    try validateConfig(&wide_proj);
    try std.testing.expectEqual(@as(u64, 134_217_728), stagingBytes(&wide_proj));
    try std.testing.expectEqual(@as(usize, 134_217_728), try stageCapChecked(&wide_proj));

    var bad = def;
    bad.pos_emb_height = 0;
    bad.pos_emb_width = 0;
    try std.testing.expectError(error.UnsupportedVisionConfig, validateConfig(&bad));

    bad = def;
    bad.projector_hidden_size = 0;
    try std.testing.expectError(error.UnsupportedVisionConfig, validateConfig(&bad));

    bad = def;
    bad.max_image_tokens = 0;
    try std.testing.expectError(error.UnsupportedVisionConfig, validateConfig(&bad));

    bad = def;
    bad.hidden_size = 0;
    try std.testing.expectError(error.UnsupportedVisionConfig, validateConfig(&bad));

    bad = def;
    bad.num_attention_heads = 0;
    try std.testing.expectError(error.UnsupportedVisionConfig, validateConfig(&bad));

    bad = def;
    bad.pos_emb_width = 16;
    try std.testing.expectError(error.UnsupportedVisionConfig, validateConfig(&bad));
}
