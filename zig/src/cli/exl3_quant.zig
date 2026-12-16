//! `tensorfold exl3 quant|inspect`: native Metal EXL3 checkpoint quantization and inspection.
const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;
const Environ = std.process.Environ.Map;
const core = @import("core");
const hub = @import("hub.zig");
const exec = @import("exl3_quant_exec.zig");
const st = core.safetensors;
const format = core.exl3_format;

pub const usage =
    \\usage: tensorfold exl3 quant MODEL --out DIR [--bits 4|3.5|...] [--expert-bits BITS]
    \\                             [--codebook mul1|mcg|inst3] [--hessians DIR] [--max-experts N]
    \\                             [--fast] [--refine-pass] [--suh-alpha F] [--per-group-g]
    \\                             [--intra-tile-weights] [--block-actorder] [--batch-experts N]
    \\                             [--no-out-scales] [--no-refit] [--damp F] [--seed N] [--workspace-mib N]
    \\       tensorfold exl3 inspect DIR
    \\
;

pub const Mode = enum { help, quant, inspect };

pub const Options = struct {
    mode: Mode = .quant,
    model: []const u8 = "",
    out_dir: ?[]const u8 = null,
    halves: u16 = 8,
    expert_halves: ?u16 = null,
    codebook: format.Codebook = .mul1,
    hessians_dir: ?[]const u8 = null,
    max_experts: ?usize = null,
    out_scales: bool = true,
    refit_svh: bool = true,
    damp: f64 = 0.01,
    seed: u64 = 0x5446_4558_4C33_0001,
    workspace_mib: u32 = 512,
    fast_sram: bool = false,
    refine_pass: bool = false,
    suh_alpha: f32 = 0.0,
    per_group_g: bool = false,
    intra_tile_weights: bool = false,
    block_actorder: bool = false,
    batch_experts: usize = 1,
};

pub const StackedExpertInfo = struct {
    base: []const u8,
    proj: []const u8,
    split_gate_up: bool,
    transpose_nk: bool = true,
};

pub const SiblingKind = enum { qkv, gate_up, w13 };

pub const SiblingKey = struct {
    parent: []const u8,
    kind: SiblingKind,

    pub fn eql(self: SiblingKey, other: SiblingKey) bool {
        return self.kind == other.kind and std.mem.eql(u8, self.parent, other.parent);
    }
};

/// Identifies dense linear projections sharing an identical input space within a layer.
pub fn parseSiblingGroup(name: []const u8) ?SiblingKey {
    if (!std.mem.endsWith(u8, name, ".weight")) return null;
    const prefix = name[0 .. name.len - ".weight".len];
    const dot = std.mem.lastIndexOfScalar(u8, prefix, '.');
    const parent = if (dot) |d| prefix[0..d] else "";
    const proj = if (dot) |d| prefix[d + 1 ..] else prefix;
    if (std.mem.eql(u8, proj, "q_proj") or std.mem.eql(u8, proj, "k_proj") or std.mem.eql(u8, proj, "v_proj")) {
        return .{ .parent = parent, .kind = .qkv };
    }
    if (std.mem.eql(u8, proj, "gate_proj") or std.mem.eql(u8, proj, "up_proj")) {
        return .{ .parent = parent, .kind = .gate_up };
    }
    if (std.mem.eql(u8, proj, "w1") or std.mem.eql(u8, proj, "w3")) {
        return .{ .parent = parent, .kind = .w13 };
    }
    return null;
}

/// Parses a bit-width string ("4", "3.5", "2.5", "1.5", ...) into EXL3 halves (2 * bits).
pub fn parseBits(text: []const u8) ?u16 {
    const table = .{
        .{ "1", 2 },   .{ "1.0", 2 },  .{ "1.5", 3 },  .{ "2", 4 },    .{ "2.0", 4 },
        .{ "2.5", 5 }, .{ "3", 6 },    .{ "3.0", 6 },  .{ "3.5", 7 },  .{ "4", 8 },
        .{ "4.0", 8 }, .{ "5", 10 },   .{ "5.0", 10 }, .{ "6", 12 },   .{ "6.0", 12 },
        .{ "7", 14 },  .{ "7.0", 14 }, .{ "8", 16 },   .{ "8.0", 16 },
    };
    inline for (table) |pair| {
        if (std.mem.eql(u8, text, pair[0])) return pair[1];
    }
    return null;
}

/// Parses an EXL3 codebook name ("inst3", "mcg", or "mul1").
pub fn parseCodebook(text: []const u8) ?format.Codebook {
    if (std.mem.eql(u8, text, "inst3")) return .inst3;
    if (std.mem.eql(u8, text, "mcg")) return .mcg;
    if (std.mem.eql(u8, text, "mul1")) return .mul1;
    return null;
}

fn validWidthForBook(halves: u16, cb: format.Codebook) bool {
    if (halves < 2 or halves > 16) return false;
    return (halves & 1) == 0 or (cb == .mul1 and halves <= 7);
}

/// Parses argv after `exl3`; returns null on usage errors.
pub fn parseArgs(args: []const []const u8) ?Options {
    if (args.len == 0) return null;
    if (std.mem.eql(u8, args[0], "--help") or std.mem.eql(u8, args[0], "-h") or std.mem.eql(u8, args[0], "help")) {
        return .{ .mode = .help };
    }
    if (std.mem.eql(u8, args[0], "inspect")) {
        if (args.len != 2 or std.mem.startsWith(u8, args[1], "-")) return null;
        return .{ .mode = .inspect, .model = args[1] };
    }
    if (!std.mem.eql(u8, args[0], "quant")) return null;

    var o: Options = .{ .mode = .quant };
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) return .{ .mode = .help };
        if (std.mem.eql(u8, arg, "--out") or std.mem.eql(u8, arg, "-o")) {
            if (i + 1 >= args.len) return null;
            i += 1;
            o.out_dir = args[i];
        } else if (std.mem.eql(u8, arg, "--bits") or std.mem.eql(u8, arg, "--bpw")) {
            if (i + 1 >= args.len) return null;
            i += 1;
            o.halves = parseBits(args[i]) orelse return null;
        } else if (std.mem.eql(u8, arg, "--expert-bits")) {
            if (i + 1 >= args.len) return null;
            i += 1;
            o.expert_halves = parseBits(args[i]) orelse return null;
        } else if (std.mem.eql(u8, arg, "--codebook")) {
            if (i + 1 >= args.len) return null;
            i += 1;
            o.codebook = parseCodebook(args[i]) orelse return null;
        } else if (std.mem.eql(u8, arg, "--hessians")) {
            if (i + 1 >= args.len) return null;
            i += 1;
            o.hessians_dir = args[i];
        } else if (std.mem.eql(u8, arg, "--max-experts")) {
            if (i + 1 >= args.len) return null;
            i += 1;
            o.max_experts = std.fmt.parseInt(usize, args[i], 10) catch return null;
        } else if (std.mem.eql(u8, arg, "--no-out-scales")) {
            o.out_scales = false;
        } else if (std.mem.eql(u8, arg, "--no-refit")) {
            o.refit_svh = false;
        } else if (std.mem.eql(u8, arg, "--fast")) {
            o.fast_sram = true;
        } else if (std.mem.eql(u8, arg, "--refine-pass")) {
            o.refine_pass = true;
        } else if (std.mem.eql(u8, arg, "--per-group-g")) {
            o.per_group_g = true;
        } else if (std.mem.eql(u8, arg, "--intra-tile-weights")) {
            o.intra_tile_weights = true;
        } else if (std.mem.eql(u8, arg, "--block-actorder")) {
            o.block_actorder = true;
        } else if (std.mem.eql(u8, arg, "--suh-alpha")) {
            if (i + 1 >= args.len) return null;
            i += 1;
            const v = std.fmt.parseFloat(f32, args[i]) catch return null;
            if (!std.math.isFinite(v) or v < 0.0 or v > 0.5) return null;
            o.suh_alpha = v;
        } else if (std.mem.eql(u8, arg, "--batch-experts")) {
            if (i + 1 >= args.len) return null;
            i += 1;
            const b = std.fmt.parseInt(usize, args[i], 10) catch return null;
            if (b == 0) return null;
            o.batch_experts = b;
        } else if (std.mem.eql(u8, arg, "--damp")) {
            if (i + 1 >= args.len) return null;
            i += 1;
            const d = std.fmt.parseFloat(f64, args[i]) catch return null;
            if (!std.math.isFinite(d) or d <= 0.0) return null;
            o.damp = d;
        } else if (std.mem.eql(u8, arg, "--seed")) {
            if (i + 1 >= args.len) return null;
            i += 1;
            o.seed = std.fmt.parseInt(u64, args[i], 0) catch return null;
        } else if (std.mem.eql(u8, arg, "--workspace-mib")) {
            if (i + 1 >= args.len) return null;
            i += 1;
            o.workspace_mib = std.fmt.parseInt(u32, args[i], 10) catch return null;
        } else if (std.mem.startsWith(u8, arg, "-") or o.model.len != 0) {
            return null;
        } else {
            o.model = arg;
        }
    }
    if (o.model.len == 0 or o.out_dir == null) return null;
    if (!validWidthForBook(o.halves, o.codebook)) return null;
    if (o.expert_halves) |eh| if (!validWidthForBook(eh, o.codebook)) return null;
    return o;
}

/// Entry point for `tensorfold exl3 ...`.
pub fn run(a: Allocator, io: std.Io, out: *std.Io.Writer, err: *std.Io.Writer, env: ?*const Environ, args: []const []const u8) !u8 {
    const o = parseArgs(args) orelse {
        try err.writeAll(usage);
        return 2;
    };
    return switch (o.mode) {
        .help => blk: {
            try out.writeAll(usage);
            break :blk 0;
        },
        .inspect => runInspect(a, io, out, err, env, o.model),
        .quant => runQuant(a, io, out, err, env, o),
    };
}

fn expandHome(a: Allocator, env: ?*const Environ, path: []const u8) ![]u8 {
    if (!std.mem.startsWith(u8, path, "~/")) return a.dupe(u8, path);
    const home = hub.homeDir(env) orelse return a.dupe(u8, path);
    return std.fs.path.join(a, &.{ home, path[2..] });
}

fn runInspect(a: Allocator, io: std.Io, out: *std.Io.Writer, err: *std.Io.Writer, env: ?*const Environ, raw_dir: []const u8) !u8 {
    const dir = try expandHome(a, env, raw_dir);
    defer a.free(dir);
    if (!hub.isDir(io, dir)) {
        try err.print("tensorfold exl3 inspect: {s} is not a directory\n", .{dir});
        return 1;
    }
    var scan = core.exl3_load.scan(a, io, dir) catch |e| {
        try err.print("tensorfold exl3 inspect: failed to scan {s}: {s}\n", .{ dir, @errorName(e) });
        return 1;
    };
    defer scan.deinit();

    const s = scan.summary;
    try out.print("EXL3 checkpoint: {s}\n  groups:    {d}\n  bad:       {d}\n", .{ dir, s.groups, scan.bad });
    try out.print("  codebooks: mul1={d} mcg={d} inst3={d}\n", .{ s.mul1, s.mcg, s.inst3 });
    try out.print("  scales:    suh/svh={d} su/sv={d} bias={d}\n  widths:   ", .{ s.suh_svh, s.su_sv, s.bias });
    var any_width = false;
    for (2..17) |h| {
        if (s.bits[h] == 0) continue;
        any_width = true;
        if ((h & 1) == 0) try out.print(" {d}.0bpw={d}", .{ h / 2, s.bits[h] }) else try out.print(" {d}.5bpw={d}", .{ h / 2, s.bits[h] });
    }
    if (!any_width) try out.writeAll(" none");
    try out.writeByte('\n');

    if (scan.bad > 0) {
        try err.print("tensorfold exl3 inspect: refused {d} invalid trellis tensor(s)\n", .{scan.bad});
        return 1;
    }
    return if (s.groups > 0) 0 else 1;
}

fn dtypeName(dt: st.DType) []const u8 {
    return switch (dt) {
        .bool => "BOOL",
        .u8 => "U8",
        .i8 => "I8",
        .u16 => "U16",
        .i16 => "I16",
        .f16 => "F16",
        .bf16 => "BF16",
        .u32 => "U32",
        .i32 => "I32",
        .f32 => "F32",
        .u64 => "U64",
        .i64 => "I64",
        .f64 => "F64",
        .f8_e4m3 => "F8_E4M3",
        .f8_e5m2 => "F8_E5M2",
        .f8_e8m0 => "F8_E8M0",
    };
}

fn isFloatWeightDtype(dt: st.DType) bool {
    return dt == .bf16 or dt == .f16 or dt == .f32;
}

/// Returns true for non-linear, routing, embedding, norm, or small gating projections kept in full precision.
pub fn isSkippedLinear(name: []const u8) bool {
    if (std.mem.eql(u8, name, "output.weight") or std.mem.eql(u8, name, "mlp.gate.weight") or std.mem.endsWith(u8, name, ".mlp.gate.weight")) return true;
    const skip = [_][]const u8{
        "embed",            "wte",                "wpe",              "norm",
        "lm_head",          "rotary",             "vision",           "visual",
        "router",           "shared_expert_gate", "hyper_connection", "block_inject_weight",
        "input_mix_weight", "in_proj_a",          "in_proj_b",        "indexer.",
        "gate_kernel",      "mtp.",
    };
    for (skip) |needle| {
        if (std.mem.indexOf(u8, name, needle) != null) return true;
    }
    return false;
}

/// Identifies rank-3 stacked MoE expert tensors (Qwen/Mixtral `[E,N,K]` and Ergo `[E,K,N]`).
pub fn parseStackedExpert(name: []const u8, t: st.Tensor) ?StackedExpertInfo {
    if (t.rank != 3 or !isFloatWeightDtype(t.dtype) or t.shape[0] == 0) return null;
    if (std.mem.startsWith(u8, name, "mtp.") or std.mem.indexOf(u8, name, ".mtp.") != null) return null;
    if (std.mem.endsWith(u8, name, ".feed_forward.up_proj") or std.mem.endsWith(u8, name, ".feed_forward.down_proj")) {
        if (@min(t.shape[1], t.shape[2]) < 64) return null;
        return .{ .base = name, .proj = "", .split_gate_up = false, .transpose_nk = false };
    }
    const stripped = if (std.mem.endsWith(u8, name, ".weight")) name[0 .. name.len - ".weight".len] else name;
    const marker = ".experts.";
    const idx = std.mem.lastIndexOf(u8, stripped, marker) orelse return null;
    const base = stripped[0 .. idx + marker.len - 1];
    const proj = stripped[idx + marker.len ..];
    if (std.mem.indexOfScalar(u8, proj, '.') != null) return null;
    if (std.mem.eql(u8, proj, "gate_up_proj")) {
        if ((t.shape[1] & 1) != 0 or t.shape[1] / 2 < 64 or t.shape[2] < 64) return null;
        return .{ .base = base, .proj = proj, .split_gate_up = true };
    }
    const projs = [_][]const u8{ "down_proj", "gate_proj", "up_proj", "w1", "w2", "w3" };
    for (projs) |p| {
        if (std.mem.eql(u8, proj, p)) {
            if (@min(t.shape[1], t.shape[2]) < 64) return null;
            return .{ .base = base, .proj = proj, .split_gate_up = false };
        }
    }
    return null;
}

/// Returns true for 2D floating-point linear weights eligible for EXL3 quantization.
pub fn shouldQuantize(name: []const u8, t: st.Tensor) bool {
    if (!std.mem.endsWith(u8, name, ".weight")) return false;
    if (t.rank != 2 or !isFloatWeightDtype(t.dtype)) return false;
    if (@min(t.shape[0], t.shape[1]) < 64) return false;
    return !isSkippedLinear(name);
}

fn decodeElementF32(dt: st.DType, bytes: []const u8, idx: usize) f32 {
    return switch (dt) {
        .bf16 => @bitCast(@as(u32, std.mem.readInt(u16, bytes[idx * 2 ..][0..2], .little)) << 16),
        .f16 => @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bytes[idx * 2 ..][0..2], .little)))),
        .f32 => @bitCast(std.mem.readInt(u32, bytes[idx * 4 ..][0..4], .little)),
        else => 0.0,
    };
}

pub fn loadSliceDirectF32(a: Allocator, dt: st.DType, bytes: []const u8, elem_offset: usize, count: usize) ![]f32 {
    const out = try a.alloc(f32, count);
    for (0..count) |i| out[i] = decodeElementF32(dt, bytes, elem_offset + i);
    return out;
}

pub fn loadSliceTransposedF32(a: Allocator, dt: st.DType, bytes: []const u8, elem_offset: usize, n_orig: usize, k_orig: usize) ![]f32 {
    const total = try std.math.mul(usize, k_orig, n_orig);
    const out = try a.alloc(f32, total);
    if (total == 0) return out;
    const tile: usize = 32;
    const n_tiles = (n_orig + tile - 1) / tile;
    const cpus = if (builtin.single_threaded or total < 262_144) 1 else (std.Thread.getCpuCount() catch 1);
    const nt = @min(@min(cpus, 16), n_tiles);
    const Ctx = struct {
        dt: st.DType,
        bytes: []const u8,
        out: []f32,
        elem_offset: usize,
        n_orig: usize,
        k_orig: usize,
        n_tiles: usize,
    };
    const ctx = Ctx{
        .dt = dt,
        .bytes = bytes,
        .out = out,
        .elem_offset = elem_offset,
        .n_orig = n_orig,
        .k_orig = k_orig,
        .n_tiles = n_tiles,
    };
    const worker = struct {
        fn runTiled(comptime kind: st.DType, c: Ctx, tid: usize, n_t: usize) void {
            var rt: usize = tid;
            while (rt < c.n_tiles) : (rt += n_t) {
                const r0 = rt * tile;
                const r_end = @min(r0 + tile, c.n_orig);
                var c0: usize = 0;
                while (c0 < c.k_orig) : (c0 += tile) {
                    const c_end = @min(c0 + tile, c.k_orig);
                    var r = r0;
                    while (r < r_end) : (r += 1) {
                        const row_base = c.elem_offset + r * c.k_orig;
                        var col = c0;
                        while (col < c_end) : (col += 1) {
                            c.out[col * c.n_orig + r] = decodeElementF32(kind, c.bytes, row_base + col);
                        }
                    }
                }
            }
        }

        fn run(c: Ctx, tid: usize, n_t: usize) void {
            switch (c.dt) {
                .bf16 => runTiled(.bf16, c, tid, n_t),
                .f16 => runTiled(.f16, c, tid, n_t),
                .f32 => runTiled(.f32, c, tid, n_t),
                else => runTiled(.u8, c, tid, n_t),
            }
        }
    }.run;
    if (nt <= 1) {
        worker(ctx, 0, 1);
        return out;
    }
    var threads: [16]std.Thread = undefined;
    var spawned: usize = 0;
    for (1..nt) |tid| {
        threads[spawned] = std.Thread.spawn(.{}, worker, .{ ctx, tid, nt }) catch {
            for (tid..nt) |rem| worker(ctx, rem, nt);
            break;
        };
        spawned += 1;
    }
    worker(ctx, 0, nt);
    for (threads[0..spawned]) |t| t.join();
    return out;
}

pub fn loadBiasF16(a: Allocator, t: st.Tensor) ![]f16 {
    const n = t.numel();
    const out = try a.alloc(f16, n);
    for (0..n) |i| out[i] = @floatCast(decodeElementF32(t.dtype, t.bytes, i));
    return out;
}

fn readFileAllBounded(a: Allocator, io: std.Io, path: []const u8) !?[]u8 {
    const file = std.Io.Dir.cwd().openFile(io, path, .{}) catch |e| switch (e) {
        error.FileNotFound => return null,
        else => return e,
    };
    defer file.close(io);
    const fsize: usize = @intCast((try file.stat(io)).size);
    if (fsize > (8 << 30)) return error.StreamTooLong;
    const raw = try a.alloc(u8, fsize);
    errdefer a.free(raw);
    var off: usize = 0;
    while (off < fsize) {
        const n = @min(fsize - off, 64 << 20);
        if (try file.readPositionalAll(io, raw[off..][0..n], off) != n) return error.EndOfStream;
        off += n;
    }
    return raw;
}

/// Loads an optional [k, k] Hessian directly as FP32 from .npy (<f4/<f8) or TFEXL3H1 .h.bin/.hessian.bin files.
pub fn loadHessianF32Optional(a: Allocator, io: std.Io, dir: []const u8, prefix: []const u8, k: usize) !?[]f32 {
    const elems = try std.math.mul(usize, k, k);
    for ([_][]const u8{ ".npy", ".h.npy", ".h.bin", ".hessian.bin" }) |sfx| {
        const filename = try std.fmt.allocPrint(a, "{s}{s}", .{ prefix, sfx });
        defer a.free(filename);
        const path = try std.fs.path.join(a, &.{ dir, filename });
        defer a.free(path);
        const raw = (try readFileAllBounded(a, io, path)) orelse continue;
        defer a.free(raw);
        if (std.mem.endsWith(u8, sfx, ".bin")) {
            if (raw.len < 20 or !std.mem.eql(u8, raw[0..8], "TFEXL3H1")) return error.InvalidHessianFormat;
            const h_k: usize = std.mem.readInt(u32, raw[8..12], .little);
            if (h_k != k) return error.InvalidHessianShape;
            const payload = raw[20..];
            const out = try a.alloc(f32, elems);
            errdefer a.free(out);
            if (payload.len == elems * 8) {
                for (0..elems) |i| {
                    const v: f64 = @bitCast(std.mem.readInt(u64, payload[i * 8 ..][0..8], .little));
                    out[i] = @floatCast(v);
                }
                return out;
            }
            if (payload.len == elems * 4) {
                for (0..elems) |i| out[i] = @bitCast(std.mem.readInt(u32, payload[i * 4 ..][0..4], .little));
                return out;
            }
            return error.InvalidHessianShape;
        }
        const arr = try core.npy.parse(raw);
        if (arr.rank != 2 or arr.shape[0] != k or arr.shape[1] != k) return error.InvalidHessianShape;
        const out = try a.alloc(f32, elems);
        errdefer a.free(out);
        if (std.mem.eql(u8, arr.descr, "<f4")) {
            for (0..elems) |i| out[i] = @bitCast(std.mem.readInt(u32, arr.data[i * 4 ..][0..4], .little));
            return out;
        }
        if (std.mem.eql(u8, arr.descr, "<f8")) {
            for (0..elems) |i| {
                const v: f64 = @bitCast(std.mem.readInt(u64, arr.data[i * 8 ..][0..8], .little));
                out[i] = @floatCast(v);
            }
            return out;
        }
        return error.UnsupportedHessianDtype;
    }
    return null;
}

pub fn loadHessianOptional(a: Allocator, io: std.Io, dir: []const u8, prefix: []const u8, k: usize) !?[]f64 {
    for ([_][]const u8{ ".npy", ".h.npy" }) |sfx| {
        const filename = try std.fmt.allocPrint(a, "{s}{s}", .{ prefix, sfx });
        defer a.free(filename);
        const path = try std.fs.path.join(a, &.{ dir, filename });
        defer a.free(path);
        const raw = (try readFileAllBounded(a, io, path)) orelse continue;
        defer a.free(raw);
        const arr = try core.npy.parse(raw);
        if (arr.rank != 2 or arr.shape[0] != k or arr.shape[1] != k) return error.InvalidHessianShape;
        const elems = k * k;
        const out = try a.alloc(f64, elems);
        errdefer a.free(out);
        if (std.mem.eql(u8, arr.descr, "<f8")) {
            for (0..elems) |i| out[i] = @bitCast(std.mem.readInt(u64, arr.data[i * 8 ..][0..8], .little));
            return out;
        }
        if (std.mem.eql(u8, arr.descr, "<f4")) {
            for (0..elems) |i| out[i] = @as(f32, @bitCast(std.mem.readInt(u32, arr.data[i * 4 ..][0..4], .little)));
            return out;
        }
        return error.UnsupportedHessianDtype;
    }
    return null;
}

fn copyAuxDir(a: Allocator, io: std.Io, src_dir: []const u8, out_dir: []const u8, sub: ?[]const u8) void {
    const aux = [_][]const u8{
        "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "generation_config.json",
        "vocab.json",     "merges.txt",            "tokenizer.model",         "chat_template.jinja",
        "tiktoken.model",
    };
    const cwd = std.Io.Dir.cwd();
    const sroot = if (sub) |s| (std.fs.path.join(a, &.{ src_dir, s }) catch return) else src_dir;
    defer if (sub != null) a.free(sroot);
    if (sub != null and !hub.isDir(io, sroot)) return;
    const droot = if (sub) |s| (std.fs.path.join(a, &.{ out_dir, s }) catch return) else out_dir;
    defer if (sub != null) a.free(droot);
    if (sub != null) cwd.createDirPath(io, droot) catch return;
    for (aux) |name| {
        const src = std.fs.path.join(a, &.{ sroot, name }) catch continue;
        defer a.free(src);
        const data = cwd.readFileAlloc(io, src, a, .limited(64 << 20)) catch continue;
        defer a.free(data);
        const dst = std.fs.path.join(a, &.{ droot, name }) catch continue;
        defer a.free(dst);
        cwd.writeFile(io, .{ .sub_path = dst, .data = data }) catch {};
        // Promote tokenizer-compat files into the output root when missing so grammar engines find tokenizer.json.
        if (sub != null) {
            const root_dst = std.fs.path.join(a, &.{ out_dir, name }) catch continue;
            defer a.free(root_dst);
            if (cwd.statFile(io, root_dst, .{})) |_| {} else |_| cwd.writeFile(io, .{ .sub_path = root_dst, .data = data }) catch {};
        }
    }
}

pub fn copyAuxFiles(a: Allocator, io: std.Io, src_dir: []const u8, out_dir: []const u8) void {
    copyAuxDir(a, io, src_dir, out_dir, null);
    copyAuxDir(a, io, src_dir, out_dir, "tokenizer-compat");
}

fn runQuant(a: Allocator, io: std.Io, out: *std.Io.Writer, err: *std.Io.Writer, env: ?*const Environ, o: Options) !u8 {
    if (comptime !@hasDecl(core, "exl3_quant")) {
        try err.writeAll("tensorfold exl3 quant: native Metal EXL3 quantization requires a macOS Metal build\n");
        return 1;
    }
    const eq = core.exl3_quant;
    const expanded = try expandHome(a, env, o.model);
    defer a.free(expanded);
    var cached_src: ?[]const u8 = null;
    defer if (cached_src) |p| a.free(p);
    const src_dir: []const u8 = if (hub.isDir(io, expanded)) expanded else blk: {
        const cache = try hub.cacheDir(a, env, null);
        defer a.free(cache);
        cached_src = (try hub.cachedSnapshot(a, io, cache, o.model)) orelse {
            try err.print("tensorfold exl3 quant: {s} is not a local directory or cached Hugging Face model\n", .{o.model});
            return 1;
        };
        break :blk cached_src.?;
    };
    const out_dir = try expandHome(a, env, o.out_dir.?);
    defer a.free(out_dir);
    const hess_dir: ?[]u8 = if (o.hessians_dir) |hd| try expandHome(a, env, hd) else null;
    defer if (hess_dir) |hd| a.free(hd);

    var ck = core.Checkpoint.openModel(a, io, src_dir) catch |e| {
        try err.print("tensorfold exl3 quant: cannot open checkpoint {s}: {s}\n", .{ src_dir, @errorName(e) });
        return 1;
    };
    defer ck.close();

    var paired_biases: std.StringHashMapUnmanaged(void) = .empty;
    defer {
        var it = paired_biases.keyIterator();
        while (it.next()) |k| a.free(k.*);
        paired_biases.deinit(a);
    }
    for (ck.files.items) |*f| {
        for (f.names.keys()) |name| {
            const t = try ck.get(name);
            if (!shouldQuantize(name, t)) continue;
            const prefix = name[0 .. name.len - ".weight".len];
            const bname = try std.fmt.allocPrint(a, "{s}.bias", .{prefix});
            if (ck.has(bname)) {
                errdefer a.free(bname);
                try paired_biases.put(a, bname, {});
            } else {
                a.free(bname);
            }
        }
    }

    const base_cfg = @import("checkpoint_config").optional(a, io, src_dir);
    defer if (base_cfg) |cfg| a.free(cfg);
    var writer = try eq.safetensors_writer.ShardWriter.init(a, io, out_dir, .{
        .quant_config = .{
            .bits = @as(f64, @floatFromInt(o.halves)) * 0.5,
            .head_bits = 6,
            .out_scales = o.out_scales,
            .codebook = o.codebook,
        },
        .base_config_json = base_cfg,
    });
    defer writer.deinit();

    var quantizer = try eq.Quantizer.init(a, o.workspace_mib);
    defer quantizer.deinit();

    var shard_names: std.ArrayList([]const u8) = .empty;
    defer shard_names.deinit(a);
    var shard_done: std.ArrayList(bool) = .empty;
    defer shard_done.deinit(a);
    var sib_indices: std.ArrayList(usize) = .empty;
    defer sib_indices.deinit(a);
    var sib_names: std.ArrayList([]const u8) = .empty;
    defer sib_names.deinit(a);
    var q_count: usize = 0;
    var snr_sum: f64 = 0.0;
    const exp_halves = o.expert_halves orelse o.halves;
    // Process shard-by-shard and evict each shard's file-cache pages on completion to keep RSS flat.
    for (ck.files.items) |*f| {
        shard_names.clearRetainingCapacity();
        for (f.names.keys()) |k_name| try shard_names.append(a, k_name);
        std.mem.sort([]const u8, shard_names.items, {}, struct {
            fn lt(_: void, lhs: []const u8, rhs: []const u8) bool {
                return std.mem.order(u8, lhs, rhs) == .lt;
            }
        }.lt);
        shard_done.clearRetainingCapacity();
        try shard_done.appendNTimes(a, false, shard_names.items.len);
        for (shard_names.items, 0..) |name, idx| {
            if (shard_done.items[idx] or paired_biases.contains(name)) continue;
            const t = try ck.get(name);
            if (parseStackedExpert(name, t)) |info| {
                try exec.quantizeStackedExperts(eq, a, io, out, &quantizer, &writer, info, t, exp_halves, hess_dir, o, &q_count, &snr_sum);
                shard_done.items[idx] = true;
                continue;
            }
            if (!shouldQuantize(name, t)) {
                try writer.addTensor(name, dtypeName(t.dtype), t.shape[0..t.rank], t.bytes);
                shard_done.items[idx] = true;
                continue;
            }
            if (hess_dir) |hd| {
                if (parseSiblingGroup(name)) |skey| {
                    sib_indices.clearRetainingCapacity();
                    sib_names.clearRetainingCapacity();
                    for (idx..shard_names.items.len) |j| {
                        if (shard_done.items[j]) continue;
                        const cand = shard_names.items[j];
                        if (paired_biases.contains(cand)) continue;
                        const ckey = parseSiblingGroup(cand) orelse continue;
                        if (!ckey.eql(skey)) continue;
                        const tj = try ck.get(cand);
                        if (!shouldQuantize(cand, tj) or tj.shape[1] != t.shape[1]) continue;
                        try sib_indices.append(a, j);
                        try sib_names.append(a, cand);
                    }
                    if (sib_names.items.len >= 2) {
                        const handled = try exec.quantizeSiblingGroup(
                            eq,
                            a,
                            io,
                            out,
                            &quantizer,
                            &writer,
                            &ck,
                            skey,
                            sib_names.items,
                            t.shape[1],
                            exp_halves,
                            hd,
                            o,
                            &q_count,
                            &snr_sum,
                        );
                        if (handled) {
                            for (sib_indices.items) |j| shard_done.items[j] = true;
                            continue;
                        }
                    }
                }
            }
            const prefix = name[0 .. name.len - ".weight".len];
            const w_kn = try loadSliceTransposedF32(a, t.dtype, t.bytes, 0, t.shape[0], t.shape[1]);
            defer a.free(w_kn);
            const bname = try std.fmt.allocPrint(a, "{s}.bias", .{prefix});
            defer a.free(bname);
            var bias_owned: ?[]f16 = null;
            defer if (bias_owned) |b| a.free(b);
            if (ck.has(bname)) bias_owned = try loadBiasF16(a, try ck.get(bname));
            const halves = if (std.mem.indexOf(u8, prefix, ".experts.") != null) exp_halves else o.halves;
            try exec.emitOneLinear(eq, a, io, out, &quantizer, &writer, prefix, w_kn, t.shape[1], t.shape[0], halves, bias_owned, hess_dir, o, &q_count, &snr_sum);
            shard_done.items[idx] = true;
        }
        core.checkpoint_file_cache.release(f.file.handle);
    }

    const fin = try writer.finish();
    copyAuxFiles(a, io, src_dir, out_dir);
    const mean_snr: f64 = if (q_count > 0) snr_sum / @as(f64, @floatFromInt(q_count)) else 0.0;
    try out.print("EXL3 quantized {d} layer(s) (mean snr={d:.2} dB) into {d} shard(s) at {s}\n", .{
        q_count, mean_snr, fin.num_shards, out_dir,
    });
    return 0;
}

test "MTP linear and stacked expert tensors stay unquantized for native drafting" {
    const t2d: st.Tensor = .{ .dtype = .bf16, .rank = 2, .shape = .{ 2048, 2048, 1, 1, 1 }, .bytes = &.{} };
    const t3d: st.Tensor = .{ .dtype = .bf16, .rank = 3, .shape = .{ 4, 1024, 2048, 1, 1 }, .bytes = &.{} };
    try std.testing.expect(!shouldQuantize("mtp.fc_embedding.weight", t2d));
    try std.testing.expect(!shouldQuantize("mtp.layers.0.self_attn.o_proj.weight", t2d));
    try std.testing.expect(parseStackedExpert("mtp.layers.0.mlp.experts.gate_up_proj", t3d) == null);
    try std.testing.expect(parseStackedExpert("model.language_model.layers.0.mlp.experts.gate_up_proj", t3d) != null);
}

test "parseSiblingGroup groups shared-input projections and excludes independent projections" {
    const q = parseSiblingGroup("model.layers.0.self_attn.q_proj.weight") orelse return error.TestUnexpectedResult;
    const k = parseSiblingGroup("model.layers.0.self_attn.k_proj.weight") orelse return error.TestUnexpectedResult;
    const v = parseSiblingGroup("model.layers.0.self_attn.v_proj.weight") orelse return error.TestUnexpectedResult;
    try std.testing.expect(q.eql(k) and k.eql(v) and q.kind == .qkv);
    const g = parseSiblingGroup("model.layers.0.mlp.gate_proj.weight") orelse return error.TestUnexpectedResult;
    const u = parseSiblingGroup("model.layers.0.mlp.up_proj.weight") orelse return error.TestUnexpectedResult;
    try std.testing.expect(g.eql(u) and g.kind == .gate_up);
    try std.testing.expect(!q.eql(g));
    const w1 = parseSiblingGroup("layers.1.ffn.w1.weight") orelse return error.TestUnexpectedResult;
    const w3 = parseSiblingGroup("layers.1.ffn.w3.weight") orelse return error.TestUnexpectedResult;
    try std.testing.expect(w1.eql(w3) and w1.kind == .w13);
    try std.testing.expect(parseSiblingGroup("model.layers.0.self_attn.o_proj.weight") == null);
    try std.testing.expect(parseSiblingGroup("model.layers.0.mlp.down_proj.weight") == null);
}

test "loadSliceTransposedF32 tiled parallel transpose matches reference across dtypes" {
    const a = std.testing.allocator;
    // Small non-aligned BF16 slice with non-zero elem_offset.
    {
        const n_orig: usize = 37;
        const k_orig: usize = 41;
        const off: usize = 13;
        const buf = try a.alloc(u8, (off + n_orig * k_orig) * 2);
        defer a.free(buf);
        @memset(buf, 0);
        for (0..n_orig) |r| {
            for (0..k_orig) |c| {
                const v: f32 = @as(f32, @floatFromInt(r)) * 0.25 - @as(f32, @floatFromInt(c)) * 0.125;
                const bits: u32 = @bitCast(v);
                std.mem.writeInt(u16, buf[(off + r * k_orig + c) * 2 ..][0..2], @truncate(bits >> 16), .little);
            }
        }
        const out = try loadSliceTransposedF32(a, .bf16, buf, off, n_orig, k_orig);
        defer a.free(out);
        for (0..n_orig) |r| {
            for (0..k_orig) |c| {
                const want = decodeElementF32(.bf16, buf, off + r * k_orig + c);
                try std.testing.expectEqual(want, out[c * n_orig + r]);
            }
        }
    }
    // Large F32 tensor (>= 262,144 elems) exercising the multi-threaded 32x32 tiled path.
    {
        const n_orig: usize = 515;
        const k_orig: usize = 521;
        const buf = try a.alloc(u8, n_orig * k_orig * 4);
        defer a.free(buf);
        for (0..n_orig) |r| {
            for (0..k_orig) |c| {
                const v: f32 = @as(f32, @floatFromInt((r * 7 + c * 3) % 97)) * 0.5;
                std.mem.writeInt(u32, buf[(r * k_orig + c) * 4 ..][0..4], @bitCast(v), .little);
            }
        }
        const out = try loadSliceTransposedF32(a, .f32, buf, 0, n_orig, k_orig);
        defer a.free(out);
        for (0..n_orig) |r| {
            for (0..k_orig) |c| {
                const want: f32 = @as(f32, @floatFromInt((r * 7 + c * 3) % 97)) * 0.5;
                try std.testing.expectEqual(want, out[c * n_orig + r]);
            }
        }
    }
}

test "loadHessianF32Optional loads npy f4, npy f8, and TFEXL3H1 h.bin" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    const cwd = std.Io.Dir.cwd();

    // 1. Missing file returns null.
    try std.testing.expect((try loadHessianF32Optional(a, io, dir, "missing", 2)) == null);

    // 2. .npy <f4 (2x2).
    {
        const hdr = "{'descr': '<f4', 'fortran_order': False, 'shape': (2, 2), }";
        var raw = try a.alloc(u8, 10 + hdr.len + 16);
        defer a.free(raw);
        @memcpy(raw[0..6], "\x93NUMPY");
        raw[6] = 1;
        raw[7] = 0;
        std.mem.writeInt(u16, raw[8..10], @intCast(hdr.len), .little);
        @memcpy(raw[10..][0..hdr.len], hdr);
        const vals = [_]f32{ 1.5, -0.25, -0.25, 2.0 };
        for (vals, 0..) |v, i| std.mem.writeInt(u32, raw[10 + hdr.len + i * 4 ..][0..4], @bitCast(v), .little);
        const p = try std.fs.path.join(a, &.{ dir, "layer_f4.npy" });
        defer a.free(p);
        try cwd.writeFile(io, .{ .sub_path = p, .data = raw });
        const got = (try loadHessianF32Optional(a, io, dir, "layer_f4", 2)) orelse return error.TestUnexpectedResult;
        defer a.free(got);
        for (vals, got) |w, g| try std.testing.expectEqual(w, g);
    }

    // 3. .npy <f8 (2x2).
    {
        const hdr = "{'descr': '<f8', 'fortran_order': False, 'shape': (2, 2), }";
        var raw = try a.alloc(u8, 10 + hdr.len + 32);
        defer a.free(raw);
        @memcpy(raw[0..6], "\x93NUMPY");
        raw[6] = 1;
        raw[7] = 0;
        std.mem.writeInt(u16, raw[8..10], @intCast(hdr.len), .little);
        @memcpy(raw[10..][0..hdr.len], hdr);
        const vals = [_]f64{ 3.0, 0.5, 0.5, 4.0 };
        for (vals, 0..) |v, i| std.mem.writeInt(u64, raw[10 + hdr.len + i * 8 ..][0..8], @bitCast(v), .little);
        const p = try std.fs.path.join(a, &.{ dir, "layer_f8.npy" });
        defer a.free(p);
        try cwd.writeFile(io, .{ .sub_path = p, .data = raw });
        const got = (try loadHessianF32Optional(a, io, dir, "layer_f8", 2)) orelse return error.TestUnexpectedResult;
        defer a.free(got);
        for (vals, got) |w, g| try std.testing.expectApproxEqAbs(@as(f32, @floatCast(w)), g, 1e-6);
    }

    // 4. TFEXL3H1 .h.bin (2x2 FP64).
    {
        var raw: [20 + 32]u8 = undefined;
        @memcpy(raw[0..8], "TFEXL3H1");
        std.mem.writeInt(u32, raw[8..12], 2, .little);
        std.mem.writeInt(u64, raw[12..20], 128, .little);
        const vals = [_]f64{ 5.0, 1.25, 1.25, 6.0 };
        for (vals, 0..) |v, i| std.mem.writeInt(u64, raw[20 + i * 8 ..][0..8], @bitCast(v), .little);
        const p = try std.fs.path.join(a, &.{ dir, "layer_bin.h.bin" });
        defer a.free(p);
        try cwd.writeFile(io, .{ .sub_path = p, .data = &raw });
        const got = (try loadHessianF32Optional(a, io, dir, "layer_bin", 2)) orelse return error.TestUnexpectedResult;
        defer a.free(got);
        for (vals, got) |w, g| try std.testing.expectApproxEqAbs(@as(f32, @floatCast(w)), g, 1e-6);
    }
}
