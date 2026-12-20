//! Auto-discovery, safetensors validation, BF16->FP32 promotion, and contiguous slab folding for HC-Cascade v4.0.
const std = @import("std");
const st = @import("core").safetensors;
const cascade_cfg = @import("hc_cascade_config.zig");
const cascade_adp = @import("hc_cascade_adapter.zig");

pub const max_refine_layers: usize = 64;
pub const max_hop2_layers: usize = 64;

pub const Range = struct { offset: usize = 0, bytes: usize = 0 };

pub const RouterRefineLayout = struct {
    down_proj: Range = .{},
    up_proj: Range = .{},
};

pub const Hop2Layout = struct {
    u_gate_w: Range = .{},
    u_gate_b: Range = .{},
    query_down: Range = .{},
    query_up: Range = .{},
    router_delta_down: Range = .{},
    router_delta_up: Range = .{},
    g_hop2_tanh: Range = .{},
    out_down: Range = .{},
    out_up: Range = .{},
};

pub const SlabLayout = struct {
    refiners: [max_refine_layers]RouterRefineLayout = @splat(.{}),
    hop2s: [max_hop2_layers]Hop2Layout = @splat(.{}),
    refine_count: usize = 0,
    hop2_count: usize = 0,
    bytes: usize = 0,

    fn alignUp(v: usize, a_align: usize) !usize {
        const mask = a_align - 1;
        return (try std.math.add(usize, v, mask)) & ~mask;
    }

    fn reserve(end: *usize, elems: usize) !Range {
        const off = try alignUp(end.*, 16);
        const bytes = try std.math.mul(usize, elems, @sizeOf(f32));
        end.* = try std.math.add(usize, off, bytes);
        return .{ .offset = off, .bytes = bytes };
    }

    pub fn of(adp: cascade_cfg.Adapter) !SlabLayout {
        try adp.validate();
        const rc = adp.routerRefineCount();
        const hc = adp.hop2Count();
        if (rc > max_refine_layers or hc > max_hop2_layers) return error.BadHcCascadeRange;
        var out: SlabLayout = .{ .refine_count = rc, .hop2_count = hc };
        const s = adp.streamDim();
        const d = adp.hidden_size;
        const e = adp.num_experts;
        const lanes = adp.hop2_target_lanes_len;
        var end: usize = 0;
        for (0..rc) |i| {
            out.refiners[i].down_proj = try reserve(&end, try std.math.mul(usize, adp.router_refine_rank, s));
            out.refiners[i].up_proj = try reserve(&end, try std.math.mul(usize, e, adp.router_refine_rank));
        }
        for (0..hc) |i| {
            out.hop2s[i].u_gate_w = try reserve(&end, s);
            out.hop2s[i].u_gate_b = try reserve(&end, 1);
            out.hop2s[i].query_down = try reserve(&end, try std.math.mul(usize, adp.hop2_query_rank, s));
            out.hop2s[i].query_up = try reserve(&end, try std.math.mul(usize, d, adp.hop2_query_rank));
            out.hop2s[i].router_delta_down = try reserve(&end, try std.math.mul(usize, adp.hop2_router_rank, d));
            out.hop2s[i].router_delta_up = try reserve(&end, try std.math.mul(usize, e, adp.hop2_router_rank));
            out.hop2s[i].g_hop2_tanh = try reserve(&end, try std.math.mul(usize, lanes, d));
            out.hop2s[i].out_down = try reserve(&end, try std.math.mul(usize, adp.hop2_out_rank, d));
            out.hop2s[i].out_up = try reserve(&end, try std.math.mul(usize, try std.math.mul(usize, lanes, d), adp.hop2_out_rank));
        }
        out.bytes = try alignUp(end, 16);
        return out;
    }
};

pub fn deviceBytes(adp: cascade_cfg.Adapter) !usize {
    return (try SlabLayout.of(adp)).bytes;
}

pub const RouterRefineRaw = struct {
    down_proj: []f32,
    up_proj: []f32,
};

pub const Hop2Raw = struct {
    u_gate_w: []f32,
    u_gate_b: []f32,
    query_down: []f32,
    query_up: []f32,
    router_delta_down: []f32,
    router_delta_up: []f32,
    g_hop2: []f32,
    out_down: []f32,
    out_up: []f32,
};

pub const RawWeights = struct {
    a: std.mem.Allocator,
    adapter: cascade_cfg.Adapter,
    precision: cascade_adp.Precision,
    digest: cascade_adp.Digest,
    refiners: []RouterRefineRaw,
    hop2s: []Hop2Raw,

    pub fn deinit(self: *RawWeights) void {
        for (self.refiners) |r| {
            self.a.free(r.down_proj);
            self.a.free(r.up_proj);
        }
        self.a.free(self.refiners);
        for (self.hop2s) |h| {
            self.a.free(h.u_gate_w);
            self.a.free(h.u_gate_b);
            self.a.free(h.query_down);
            self.a.free(h.query_up);
            self.a.free(h.router_delta_down);
            self.a.free(h.router_delta_up);
            self.a.free(h.g_hop2);
            self.a.free(h.out_down);
            self.a.free(h.out_up);
        }
        self.a.free(self.hop2s);
        self.* = undefined;
    }
};

fn unpackF32(a: std.mem.Allocator, tensor: st.Tensor) ![]f32 {
    const count = tensor.numel();
    const out = try a.alloc(f32, count);
    errdefer a.free(out);
    switch (tensor.dtype) {
        .f32 => {
            if (tensor.bytes.len != count * 4) return error.BadHcCascadeSidecar;
            for (0..count) |i| {
                const bits = std.mem.readInt(u32, tensor.bytes[i * 4 ..][0..4], .little);
                out[i] = @bitCast(bits);
            }
        },
        .bf16 => {
            if (tensor.bytes.len != count * 2) return error.BadHcCascadeSidecar;
            for (0..count) |i| {
                const h = std.mem.readInt(u16, tensor.bytes[i * 2 ..][0..2], .little);
                out[i] = @bitCast(@as(u32, h) << 16);
            }
        },
        else => return error.UnexpectedDType,
    }
    try cascade_adp.checkFiniteF32(out);
    return out;
}

fn readTensor(a: std.mem.Allocator, file: *const st.File, comptime fmt: []const u8, args: anytype) ![]f32 {
    var buf: [128]u8 = undefined;
    const name = try std.fmt.bufPrint(&buf, fmt, args);
    const tensor = file.get(name) orelse return error.MissingTensor;
    return unpackF32(a, tensor);
}

/// Validate a standalone HC-Cascade v4.0 safetensors file and promote BF16 tensors to FP32.
pub fn loadRaw(a: std.mem.Allocator, io: std.Io, safetensors_path: []const u8, adp: cascade_cfg.Adapter) !RawWeights {
    try adp.validate();
    var file = st.File.open(a, io, safetensors_path) catch |err| switch (err) {
        error.OutOfMemory, error.FileNotFound => return err,
        else => return error.BadHcCascadeSidecar,
    };
    defer file.close(io);
    const dig = cascade_adp.digest(file.map.memory);

    const Lookup = struct {
        hdr: st.Header,
        pub fn get(self: @This(), name: []const u8) ?cascade_adp.HeaderEntry {
            const e = self.hdr.get(name) orelse return null;
            const dt: ?cascade_adp.TensorDType = switch (e.dtype) {
                .f32 => .f32,
                .bf16 => .bf16,
                else => null,
            };
            var sh: [4]usize = @splat(0);
            for (0..@min(e.rank, 4)) |i| sh[i] = e.shape[i];
            return .{ .dtype = dt, .shape = sh, .rank = e.rank };
        }
    };
    const prec = try cascade_adp.check(adp, file.names.count(), Lookup{ .hdr = file.names });

    const rc = adp.routerRefineCount();
    const hc = adp.hop2Count();
    const refiners = try a.alloc(RouterRefineRaw, rc);
    var rc_done: usize = 0;
    errdefer {
        for (refiners[0..rc_done]) |r| {
            a.free(r.down_proj);
            a.free(r.up_proj);
        }
        a.free(refiners);
    }
    for (0..rc) |i| {
        const lid = adp.router_refine_start + i;
        const dn = try readTensor(a, &file, "router_refiners.{d}.down_proj.weight", .{lid});
        errdefer a.free(dn);
        const up = try readTensor(a, &file, "router_refiners.{d}.up_proj.weight", .{lid});
        refiners[i] = .{ .down_proj = dn, .up_proj = up };
        rc_done += 1;
    }

    const hop2s = try a.alloc(Hop2Raw, hc);
    var hc_done: usize = 0;
    errdefer {
        for (hop2s[0..hc_done]) |h| {
            a.free(h.u_gate_w);
            a.free(h.u_gate_b);
            a.free(h.query_down);
            a.free(h.query_up);
            a.free(h.router_delta_down);
            a.free(h.router_delta_up);
            a.free(h.g_hop2);
            a.free(h.out_down);
            a.free(h.out_up);
        }
        a.free(hop2s);
    }
    for (0..hc) |i| {
        const lid = adp.hop2_start + i;
        const ugw = try readTensor(a, &file, "hop2_cascades.{d}.u_gate_w", .{lid});
        errdefer a.free(ugw);
        const ugb = try readTensor(a, &file, "hop2_cascades.{d}.u_gate_b", .{lid});
        errdefer a.free(ugb);
        const qd = try readTensor(a, &file, "hop2_cascades.{d}.query_down", .{lid});
        errdefer a.free(qd);
        const qu = try readTensor(a, &file, "hop2_cascades.{d}.query_up", .{lid});
        errdefer a.free(qu);
        const rdd = try readTensor(a, &file, "hop2_cascades.{d}.router_delta_down", .{lid});
        errdefer a.free(rdd);
        const rdu = try readTensor(a, &file, "hop2_cascades.{d}.router_delta_up", .{lid});
        errdefer a.free(rdu);
        const gh = try readTensor(a, &file, "hop2_cascades.{d}.g_hop2", .{lid});
        errdefer a.free(gh);
        const od = try readTensor(a, &file, "hop2_cascades.{d}.out_down", .{lid});
        errdefer a.free(od);
        const ou = try readTensor(a, &file, "hop2_cascades.{d}.out_up", .{lid});
        hop2s[i] = .{
            .u_gate_w = ugw,
            .u_gate_b = ugb,
            .query_down = qd,
            .query_up = qu,
            .router_delta_down = rdd,
            .router_delta_up = rdu,
            .g_hop2 = gh,
            .out_down = od,
            .out_up = ou,
        };
        hc_done += 1;
    }

    return .{
        .a = a,
        .adapter = adp,
        .precision = prec,
        .digest = dig,
        .refiners = refiners,
        .hop2s = hop2s,
    };
}

fn writeSlice(dst: []u8, range: Range, vals: []const f32) void {
    const bytes = std.mem.sliceAsBytes(vals);
    std.debug.assert(bytes.len == range.bytes);
    @memcpy(dst[range.offset..][0..bytes.len], bytes);
}

fn writeTanhSlice(dst: []u8, range: Range, vals: []const f32) void {
    std.debug.assert(vals.len * @sizeOf(f32) == range.bytes);
    const out: [*]f32 = @ptrCast(@alignCast(dst[range.offset..].ptr));
    for (vals, 0..) |v, i| out[i] = std.math.tanh(v);
}

/// Pack validated FP32 tensors into one 16-byte-aligned slab with pre-folded `tanh(g_hop2)`.
pub fn fold(a: std.mem.Allocator, raw: *const RawWeights) !struct { slab: []align(16) u8, layout: SlabLayout } {
    const layout = try SlabLayout.of(raw.adapter);
    const slab = try a.alignedAlloc(u8, .@"16", layout.bytes);
    errdefer a.free(slab);
    @memset(slab, 0);
    for (raw.refiners, 0..) |r, i| {
        writeSlice(slab, layout.refiners[i].down_proj, r.down_proj);
        writeSlice(slab, layout.refiners[i].up_proj, r.up_proj);
    }
    for (raw.hop2s, 0..) |h, i| {
        writeSlice(slab, layout.hop2s[i].u_gate_w, h.u_gate_w);
        writeSlice(slab, layout.hop2s[i].u_gate_b, h.u_gate_b);
        writeSlice(slab, layout.hop2s[i].query_down, h.query_down);
        writeSlice(slab, layout.hop2s[i].query_up, h.query_up);
        writeSlice(slab, layout.hop2s[i].router_delta_down, h.router_delta_down);
        writeSlice(slab, layout.hop2s[i].router_delta_up, h.router_delta_up);
        writeTanhSlice(slab, layout.hop2s[i].g_hop2_tanh, h.g_hop2);
        writeSlice(slab, layout.hop2s[i].out_down, h.out_down);
        writeSlice(slab, layout.hop2s[i].out_up, h.out_up);
    }
    return .{ .slab = slab, .layout = layout };
}

pub fn DeviceWeights(comptime B: type) type {
    return struct {
        const Self = @This();
        adapter: cascade_cfg.Adapter,
        precision: cascade_adp.Precision,
        digest: cascade_adp.Digest,
        layout: SlabLayout,
        buffer: B.Buffer,

        pub fn load(a: std.mem.Allocator, io: std.Io, backend: *B, safetensors_path: []const u8, adp: cascade_cfg.Adapter) !Self {
            var raw = try loadRaw(a, io, safetensors_path, adp);
            defer raw.deinit();
            const folded = try fold(a, &raw);
            defer a.free(folded.slab);
            const buf = try backend.upload(folded.slab);
            return .{
                .adapter = adp,
                .precision = raw.precision,
                .digest = raw.digest,
                .layout = folded.layout,
                .buffer = buf,
            };
        }

        pub fn deinitDrained(self: *Self, backend: *B) void {
            backend.release(self.buffer);
            self.* = undefined;
        }
    };
}

pub const Discovered = struct {
    adapter: cascade_cfg.Adapter,
    safetensors_path: []u8,

    pub fn deinit(self: *Discovered, a: std.mem.Allocator) void {
        a.free(self.safetensors_path);
        self.* = undefined;
    }
};

const default_candidates = [_][]const u8{
    "hc_cascade_v40_qwen4_35b_fp32.safetensors",
    "hc_cascade_v40_fp32.safetensors",
    "adapter_fp32.safetensors",
    "hc_cascade_v40_qwen4_35b_bf16.safetensors",
    "hc_cascade_v40_bf16.safetensors",
    "adapter_bf16.safetensors",
    "model.safetensors",
    "adapter.safetensors",
};

fn isSafeRelativePath(rel: []const u8) bool {
    if (rel.len == 0 or rel[0] == '/' or rel[0] == '\\') return false;
    for (rel) |ch| {
        if (ch < 0x20 or ch == 0x7f or ch == '\\') return false;
    }
    var it = std.mem.splitScalar(u8, rel, '/');
    while (it.next()) |seg| {
        if (seg.len == 0 or std.mem.eql(u8, seg, ".") or std.mem.eql(u8, seg, "..")) return false;
    }
    return true;
}

fn fileExists(io: std.Io, path: []const u8) bool {
    const stat = std.Io.Dir.cwd().statFile(io, path, .{}) catch return false;
    return stat.kind == .file;
}

fn dirExists(io: std.Io, path: []const u8) bool {
    var d = std.Io.Dir.cwd().openDir(io, path, .{}) catch return false;
    d.close(io);
    return true;
}

fn findInDir(a: std.mem.Allocator, io: std.Io, dir: []const u8) !?[]u8 {
    for (default_candidates) |name| {
        const p = try std.fs.path.join(a, &.{ dir, name });
        if (fileExists(io, p)) return p;
        a.free(p);
    }
    return null;
}

fn loadDirConfig(a: std.mem.Allocator, io: std.Io, dir: []const u8, fallback: cascade_cfg.Adapter) !cascade_cfg.Adapter {
    const cfg_path = try std.fs.path.join(a, &.{ dir, "config.json" });
    defer a.free(cfg_path);
    if (!fileExists(io, cfg_path)) return fallback;
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, a, .limited(64 << 20));
    defer a.free(bytes);
    return cascade_cfg.parseSidecarWithFallback(a, bytes, fallback);
}

fn loadOptionalSiblingConfig(a: std.mem.Allocator, io: std.Io, safetensors_path: []const u8, fallback: cascade_cfg.Adapter) !cascade_cfg.Adapter {
    const ext = std.fs.path.extension(safetensors_path);
    if (ext.len > 0) {
        const stem = safetensors_path[0 .. safetensors_path.len - ext.len];
        const sib = try std.fmt.allocPrint(a, "{s}.json", .{stem});
        defer a.free(sib);
        if (fileExists(io, sib)) {
            const bytes = try std.Io.Dir.cwd().readFileAlloc(io, sib, a, .limited(1 << 20));
            defer a.free(bytes);
            return cascade_cfg.parseSidecarWithFallback(a, bytes, fallback);
        }
    }
    const parent = std.fs.path.dirname(safetensors_path) orelse ".";
    const cfg_path = try std.fs.path.join(a, &.{ parent, "config.json" });
    defer a.free(cfg_path);
    if (!fileExists(io, cfg_path)) return fallback;
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, a, .limited(64 << 20));
    defer a.free(bytes);
    if (!cascade_cfg.isSidecarJson(a, bytes)) return fallback;
    return cascade_cfg.parseSidecarWithFallback(a, bytes, fallback);
}

fn discoverExplicit(a: std.mem.Allocator, io: std.Io, raw_path: []const u8, fallback: cascade_cfg.Adapter) !?Discovered {
    if (!cascade_cfg.isActiveOverride(raw_path)) return null;
    const trimmed = std.mem.trim(u8, raw_path, " \t\r\n");
    if (dirExists(io, trimmed)) {
        const adp = try loadDirConfig(a, io, trimmed, fallback);
        const found = try findInDir(a, io, trimmed) orelse return error.HcCascadeSidecarMissing;
        return .{ .adapter = adp, .safetensors_path = found };
    }
    if (!fileExists(io, trimmed)) return error.HcCascadeSidecarMissing;
    const adp = try loadOptionalSiblingConfig(a, io, trimmed, fallback);
    return .{ .adapter = adp, .safetensors_path = try a.dupe(u8, trimmed) };
}

/// Discover an HC-Cascade v4.0 sidecar from explicit override, root `config.json["hc_cascade"]`, or `hc_cascade/`.
pub fn discover(
    a: std.mem.Allocator,
    io: std.Io,
    model_dir: []const u8,
    root_obj: std.json.ObjectMap,
    explicit_override: ?[]const u8,
) !?Discovered {
    var block_adp: ?cascade_cfg.Adapter = null;
    var block_obj: ?std.json.ObjectMap = null;
    if (root_obj.get("hc_cascade")) |val| {
        if (val != .null) {
            if (val != .object) return error.BadHcCascadeConfig;
            block_adp = try cascade_cfg.parseBundleBlock(val);
            block_obj = val.object;
        }
    }
    if (explicit_override) |raw| {
        return discoverExplicit(a, io, raw, block_adp orelse .{});
    }
    const sub_dir = try std.fs.path.join(a, &.{ model_dir, "hc_cascade" });
    defer a.free(sub_dir);
    if (block_obj) |obj| {
        var adp = block_adp.?;
        if (dirExists(io, sub_dir)) adp = try loadDirConfig(a, io, sub_dir, adp);
        for ([_][]const u8{ "sidecar_fp32", "sidecar_bf16", "sidecar" }) |key| {
            const v = obj.get(key) orelse continue;
            if (v == .null) continue;
            if (v != .string or !isSafeRelativePath(v.string)) return error.BadHcCascadeSidecar;
            const candidate = try std.fs.path.join(a, &.{ model_dir, v.string });
            if (fileExists(io, candidate)) return .{ .adapter = adp, .safetensors_path = candidate };
            a.free(candidate);
        }
        if (dirExists(io, sub_dir)) {
            if (try findInDir(a, io, sub_dir)) |found| return .{ .adapter = adp, .safetensors_path = found };
        }
        return error.HcCascadeSidecarMissing;
    }
    if (!dirExists(io, sub_dir)) return null;
    const cfg_path = try std.fs.path.join(a, &.{ sub_dir, "config.json" });
    defer a.free(cfg_path);
    const has_cfg = fileExists(io, cfg_path);
    const found = try findInDir(a, io, sub_dir);
    if (found == null) {
        if (has_cfg) return error.HcCascadeSidecarMissing;
        return null;
    }
    errdefer a.free(found.?);
    const adp = try loadDirConfig(a, io, sub_dir, .{});
    return .{ .adapter = adp, .safetensors_path = found.? };
}
