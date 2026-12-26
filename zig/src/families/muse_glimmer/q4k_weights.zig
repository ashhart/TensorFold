//! GGUF Q4_K text weights on Metal: one admitted file, mapped once, seen through zero-copy page-aligned windows.
const std = @import("std");
const mtl = @import("metal");
const gguf = @import("core_bridge").gguf;
const config = @import("config.zig");
const weights = @import("weights.zig");
const admit = @import("q4k_admit.zig");
const upload = @import("q4k_upload.zig");
const q4k_kernels = @import("q4k_kernels.zig");
const Ref = @import("store.zig").Ref;

/// The one `*.gguf` file name in `dir`, or null for a safetensors checkpoint.
pub fn find(a: std.mem.Allocator, io: std.Io, dir: []const u8) !?[:0]const u8 {
    var d = try std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true });
    defer d.close(io);
    var names: std.ArrayList([]const u8) = .empty;
    defer {
        for (names.items) |n| a.free(n);
        names.deinit(a);
    }
    var it = d.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind != .file and entry.kind != .sym_link) continue;
        try names.ensureUnusedCapacity(a, 1);
        names.appendAssumeCapacity(try a.dupe(u8, entry.name));
    }
    return switch (try admit.detect(names.items)) {
        .safetensors => null,
        .gguf => |n| try std.fs.path.joinZ(a, &.{ dir, n }),
    };
}

pub const Store = struct {
    map: mtl.MappedFile,
    windows: []mtl.Buffer,
    norms: mtl.Buffer,
    a: std.mem.Allocator,

    /// Bytes the GPU sees: the whole mapping plus the BF16 norm copies.
    pub fn bytes(s: *const Store) u64 {
        return s.map.size + s.norms.length();
    }

    pub fn buffers(s: *const Store, out: *std.ArrayList(mtl.Buffer), a: std.mem.Allocator) !void {
        try out.appendSlice(a, s.windows);
        try out.append(a, s.norms);
    }

    pub fn deinit(s: *Store) void {
        for (s.windows) |w| w.deinit();
        s.a.free(s.windows);
        s.norms.deinit();
        s.map.deinit();
    }
};

pub const Loaded = struct { store: Store, model: weights.Model };

const projections = blk: {
    var n: usize = 0;
    for (admit.layer_specs) |s| n += @intFromBool(s.class == .q4k);
    break :blk n;
};
const norms_per_layer = admit.layer_specs.len - projections;

pub const Admitted = struct {
    map: mtl.MappedFile,
    plan: admit.Plan,
    pub fn deinit(value: *Admitted, a: std.mem.Allocator) void {
        value.plan.deinit(a);
        value.map.deinit();
    }
};

/// Parse and admit before GPU allocation; failures close the map before the caller reads its diagnostic.
pub fn admitMapped(a: std.mem.Allocator, path: [:0]const u8, c: config.Config, problem: *admit.Problem) !Admitted {
    const map = try mtl.MappedFile.open(path.ptr);
    errdefer map.deinit();
    var doc = try gguf.Document.parse(a, map.bytes[0..map.size], .{});
    defer doc.deinit();
    return .{ .map = map, .plan = try admit.admit(a, c, &doc, problem) };
}

/// Admit the file, then build a model whose Q4_K references use the supplied kernels.
pub fn open(a: std.mem.Allocator, device: mtl.Device, path: [:0]const u8, c: config.Config, kernels: *const q4k_kernels.Kernels, problem: *admit.Problem) !Loaded {
    const admitted = try admitMapped(a, path, c, problem);
    const map = admitted.map;
    errdefer map.deinit();
    var plan = admitted.plan;
    defer plan.deinit(a);

    const L = plan.layers.len;
    const spans = try a.alloc(upload.Span, L * projections + 2);
    defer a.free(spans);
    var si: usize = 0;
    for (plan.layers) |lay| {
        inline for (admit.layer_specs) |s| {
            if (s.class != .q4k) continue;
            const sl = @field(lay, s.field);
            spans[si] = .{ .offset = sl.offset, .bytes = sl.bytes };
            si += 1;
        }
    }
    spans[si] = .{ .offset = plan.embed.offset, .bytes = plan.embed.bytes };
    spans[si + 1] = .{ .offset = plan.lm_head.offset, .bytes = plan.lm_head.bytes };
    const max_len = device.maxBufferLength();
    const page = std.heap.pageSize();
    var places = try upload.plan(a, spans, map.size, page, if (max_len == 0) std.math.maxInt(u64) else max_len);
    defer places.deinit(a);

    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const windows = try a.alloc(mtl.Buffer, places.windows.len);
    errdefer a.free(windows);
    var made: usize = 0;
    errdefer for (windows[0..made]) |w| w.deinit();
    for (windows, places.windows) |*buf, w| {
        buf.* = try device.bufferNoCopy(@ptrCast(map.bytes.ptr + @as(usize, @intCast(w.start))), @intCast(w.len), opts);
        made += 1;
    }

    const H: usize = c.hidden;
    const norm_count = L * norms_per_layer + 1;
    const norms = try device.buffer(norm_count * H * 2, opts);
    errdefer norms.deinit();
    const norm_bytes = norms.contents()[0 .. norm_count * H * 2];
    var ni: usize = 0;
    const file = map.bytes[0..map.size];

    const layers = try a.alloc(weights.Layer, L);
    errdefer a.free(layers);
    si = 0;
    for (plan.layers, layers) |src, *dst| {
        inline for (admit.layer_specs) |s| {
            if (s.class == .q4k) {
                var r = ref(windows, places.places[si]);
                r.q4k = kernels;
                @field(dst, s.field) = slotAs(@FieldType(weights.Layer, s.field), r);
                si += 1;
            } else {
                @field(dst, s.field) = norm(norms, norm_bytes, file, @field(src, s.field), H, ni);
                ni += 1;
            }
        }
    }
    const final_norm = norm(norms, norm_bytes, file, plan.final_norm, H, ni);
    return .{
        .store = .{ .map = map, .windows = windows, .norms = norms, .a = a },
        .model = .{
            .a = a,
            .c = c,
            .embed = ref(windows, places.places[si]),
            .final_norm = final_norm,
            .lm_head = slotAs(@FieldType(weights.Model, "lm_head"), ref(windows, places.places[si + 1])),
            .layers = layers,
        },
    };
}

/// A projection as the model declares it: a bare reference, or the BF16 arm of a projection union.
pub fn slotAs(comptime T: type, r: Ref) T {
    return if (T == Ref) r else @unionInit(T, "bf16", r);
}

fn ref(windows: []const mtl.Buffer, p: upload.Place) Ref {
    return .{ .buf = windows[p.window], .off = @intCast(p.offset) };
}

fn norm(buf: mtl.Buffer, dst: []u8, file: []const u8, sl: admit.Slot, H: usize, i: usize) Ref {
    const src = file[@intCast(sl.offset)..][0..@intCast(sl.bytes)];
    upload.normBf16(src, sl.kind == .f32, dst[i * H * 2 ..][0 .. H * 2]);
    return .{ .buf = buf, .off = i * H * 2 };
}
