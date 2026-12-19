//! Weight decoding, tiled transpose, Hessian loading, and tokenizer aux-file copy helpers for EXL3 CLI.
const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;
const core = @import("core");
const hub = @import("hub.zig");
const st = core.safetensors;

pub fn decodeElementF32(dt: st.DType, bytes: []const u8, idx: usize) f32 {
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
