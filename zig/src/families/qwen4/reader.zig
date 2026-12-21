//! Owned read-only checkpoint maps are admitted completely before any GPU allocation or driver call.
const std = @import("std");
const checkpoint = @import("core").checkpoint;
const st = @import("core").safetensors;
const cfg = @import("config.zig");
const weights = @import("weights.zig");
const ngram = @import("hybrid_ngram");
const exl3 = @import("exl3_checkpoint.zig");
const exl3_load = @import("core").exl3_load;
const sioq_reader = @import("sioq_reader.zig");

pub const Reader = struct {
    a: std.mem.Allocator,
    checkpoint: checkpoint.Checkpoint,
    header: st.Header,
    namespace: weights.Namespace,
    stats: weights.Stats,
    /// Trellis width of the EXL3 n-gram sidecar (metadata "K"); 8 where there is no sidecar.
    ngram_k: u8 = 8,
    /// The checkpoint maps a tensor on its first `get` and no shard whole (`lazyMaps`); row lookups read, not map.
    lazy: bool = false,
    sioq: ?sioq_reader.Store = null,

    pub fn isSioq(r: *const Reader) bool {
        return r.sioq != null;
    }

    /// TF_QWEN4_LAZY_MAPS: 1 maps tensors one at a time; unset or blank is 0, except on iOS, where it is 1.
    pub fn lazyMaps() !bool {
        return @import("sys").environment.read(bool, "TF_QWEN4_LAZY_MAPS", @import("builtin").os.tag == .ios);
    }
    pub fn open(a: std.mem.Allocator, io: std.Io, dir: []const u8, c: *const cfg.Config, p: *cfg.Problem) !Reader {
        return openLayout(a, io, dir, c, .safetensors, p);
    }
    pub fn openLayout(a: std.mem.Allocator, io: std.Io, dir: []const u8, c: *const cfg.Config, shared_expert: weights.SharedExpert, p: *cfg.Problem) !Reader {
        return openLayoutWithPle(a, io, dir, c, shared_expert, null, p);
    }
    pub fn openLayoutWithPle(a: std.mem.Allocator, io: std.Io, dir: []const u8, c: *const cfg.Config, shared_expert: weights.SharedExpert, ple_dir: ?[]const u8, p: *cfg.Problem) !Reader {
        return openMapsWithPle(a, io, dir, c, shared_expert, try lazyMaps(), ple_dir, p);
    }
    /// `openLayout` with the choice of maps made by the caller: `lazy` is refused where a loader keeps mapped slices.
    pub fn openMaps(a: std.mem.Allocator, io: std.Io, dir: []const u8, c: *const cfg.Config, shared_expert: weights.SharedExpert, lazy: bool, p: *cfg.Problem) !Reader {
        return openMapsWithPle(a, io, dir, c, shared_expert, lazy, null, p);
    }
    pub fn openMapsWithPle(a: std.mem.Allocator, io: std.Io, dir: []const u8, c: *const cfg.Config, shared_expert: weights.SharedExpert, lazy: bool, ple_dir: ?[]const u8, p: *cfg.Problem) !Reader {
        if (sioq_reader.hasPureSioq(io, dir)) {
            if (lazy) return p.reject("TF_QWEN4_LAZY_MAPS=1: pure-SiOQ containers are mapped zero-copy whole");
            var header: st.Header = .empty;
            var transferred = false;
            errdefer if (!transferred) header.deinit(a);
            var store = try sioq_reader.Store.open(a, io, dir, c, ple_dir, &header, p);
            errdefer if (!transferred) store.close();
            const ns = try namespace(header, p);
            try normPolicy(ns, c, p);
            const stats = try weights.admitLayoutK(a, c, ns, header, shared_expert, p, 8);
            var out: Reader = .{ .a = a, .checkpoint = undefined, .header = header, .namespace = ns, .stats = stats, .ngram_k = 8, .lazy = false, .sioq = store };
            transferred = true;
            errdefer out.close();
            try out.constants(c, p);
            return out;
        }
        const release = @import("exlr8_release.zig");
        if (lazy and (release.is(io, dir) or (c.quant.mode == .exl3 and c.ple_count > 0 and exl3.hasSidecar(a, io, dir))))
            return p.reject("TF_QWEN4_LAZY_MAPS=1: EXLR8 release folders and EXL3 sidecar checkpoints are mapped whole");
        var ck = if (release.is(io, dir)) try release.open(a, io, dir, c, p) else blk: {
            const result = if (lazy) checkpoint.Checkpoint.openModelLazy(a, io, dir) else checkpoint.Checkpoint.openModel(a, io, dir);
            break :blk result catch |err| {
                if (err == error.BadSafetensors and c.quant.mode == .fp8_block and c.mtp_layers > 0) {
                    diagnoseShortMtp(a, io, dir, p) catch |cause| return if (cause == error.UnsupportedQwen4) cause else err;
                }
                return err;
            };
        };
        var transferred = false;
        errdefer if (!transferred) ck.close();
        var ngram_k: u8 = 8;
        if (c.quant.mode == .exl3 and c.ple_count > 0 and exl3.hasSidecar(a, io, dir)) {
            try ck.add(dir, exl3.sidecar);
            const file = &ck.files.items[ck.files.items.len - 1];
            ngram_k = try exl3.sidecarMetadata(a, file, p);
            file.adviseRandom(file.map.memory[file.data..]);
        }
        var header: st.Header = .empty;
        errdefer if (!transferred) header.deinit(a);
        for (ck.files.items) |file| {
            var it = file.names.iterator();
            while (it.next()) |e| {
                if ((try header.getOrPut(a, e.key_ptr.*)).found_existing) return p.reject(e.key_ptr.*);
                header.getPtr(e.key_ptr.*).?.* = e.value_ptr.*;
            }
        }
        const ns = try namespace(header, p);
        try normPolicy(ns, c, p);
        const stats = try weights.admitLayoutK(a, c, ns, header, shared_expert, p, ngram_k);
        var out: Reader = .{ .a = a, .checkpoint = ck, .header = header, .namespace = ns, .stats = stats, .ngram_k = ngram_k, .lazy = lazy };
        transferred = true;
        errdefer out.close();
        try out.constants(c, p);
        if (lazy) out.checkpoint.unmapLazy(0); // the constants were checked by value: an open reader has nothing mapped
        return out;
    }
    /// The drafter can attach long after open. Check the original descriptors before touching any MTP mapping.
    pub fn checkMtpExtents(r: *const Reader, p: *cfg.Problem) !void {
        for (r.checkpoint.files.items) |file| {
            if (file.snapshot != null) continue;
            const size = try file.file.length(r.checkpoint.io);
            try checkMtpRanges(file.names, size -| file.data, p);
        }
    }
    pub fn close(r: *Reader) void {
        @import("cuda_fitq_reader.zig").close(r);
        r.header.deinit(r.a);
        if (r.sioq) |*s| {
            s.close();
        } else {
            r.checkpoint.close();
        }
        r.* = undefined;
    }
    pub fn get(r: *Reader, name: []const u8) !st.Tensor {
        if (r.sioq) |*s| return s.get(name);
        if (r.checkpoint.fitq) |index| {
            const record = (try index.lookup(name, null)) orelse return error.MissingTensor;
            if (record.kind != .exact) return @import("cuda_fitq_reader.zig").get(r, record);
        }
        return r.checkpoint.get(name);
    }
    pub fn locate(r: *Reader, name: []const u8) !st.Location {
        return r.checkpoint.locate(name);
    }
    /// Tensor `name` with its dtype and shape; lazy, the header's alone with no byte mapped (`readAt` reads them).
    pub fn outline(r: *Reader, name: []const u8) !st.Tensor {
        if (!r.lazy) return r.get(name);
        const e = r.header.get(name) orelse {
            std.log.err("checkpoint has no tensor {s}", .{name});
            return error.MissingTensor;
        };
        return .{ .dtype = e.dtype, .rank = e.rank, .shape = e.shape, .bytes = &.{} };
    }
    pub fn part(r: *Reader, stem: []const u8, suffix: []const u8) !st.Tensor {
        var buf: [320]u8 = undefined;
        return r.get(try std.fmt.bufPrint(&buf, "{s}.{s}", .{ stem, suffix }));
    }
    pub fn exl3Parts(r: *Reader, stem: []const u8, n: usize, k: usize, codebook: exl3.Codebook, p: *cfg.Problem) !struct { parts: exl3_load.Parts, halves: u16, codebook: exl3.Codebook } {
        const spec = try exl3.matrixSpec(r.header, stem, n, k, codebook, p);
        return .{
            .halves = spec.halves,
            .codebook = spec.codebook,
            .parts = .{ .trellis = try r.part(stem, "trellis"), .suh = try r.part(stem, "suh"), .svh = try r.part(stem, "svh") },
        };
    }
    fn readU32(r: *Reader, name: []const u8) !u32 {
        if (!r.lazy) return std.mem.readInt(u32, (try r.get(name)).bytes[0..4], .little);
        var b4: [4]u8 = undefined;
        try r.checkpoint.readAt(name, 0, &b4);
        return std.mem.readInt(u32, &b4, .little);
    }
    pub fn constants(r: *Reader, c: *const cfg.Config, p: *cfg.Problem) !void {
        for (r.header.keys()) |name| {
            const e = r.header.get(name).?;
            if (c.quant.mode == .exl3 and std.mem.endsWith(u8, name, ".mul1")) {
                if (e.dtype != .i32 or e.rank != 0 or try r.readU32(name) != @import("core").exl3_format.Mul1Mul)
                    return p.reject(name);
            }
            if (c.quant.mode == .exl3 and std.mem.endsWith(u8, name, ".mcg")) {
                if (e.dtype != .i32 or e.rank != 0 or try r.readU32(name) != @import("core").exl3_format.McgMul)
                    return p.reject(name);
            }
            if (std.mem.endsWith(u8, name, ".input_scale") or std.mem.endsWith(u8, name, ".input_scale_2") or std.mem.endsWith(u8, name, ".weight_scale_2") or
                (std.mem.endsWith(u8, name, ".weight_scale") and e.dtype == .f32))
            {
                const value: f32 = @bitCast(try r.readU32(name));
                if (!std.math.isFinite(value)) return p.reject(name);
            }
        }
        var ordinal: usize = 0;
        for (0..c.layers) |layer| if (c.ple[layer]) {
            var b: [256]u8 = undefined;
            const heads = (c.ngram - 1) * c.ngram_heads;
            const exl3_ple = r.stats.packed_ple == .exl3;
            const stem = try std.fmt.bufPrint(&b, "{s}layers.{d}.ple.ple_embedding{s}", .{
                r.namespace.prefix(), layer, if (exl3_ple) ".ngram_embedding" else "",
            });
            var name: [320]u8 = undefined;
            const multiplier_name = try std.fmt.bufPrint(&name, "{s}.layer_multipliers", .{stem});
            const multipliers = try r.get(multiplier_name);
            for (0..c.ngram) |i| {
                if (integer(multipliers, i) != try ngram.multiplier(c.seed, ordinal, i, c.vocab)) return p.reject(multiplier_name);
            }
            const sizes = try r.part(stem, if (exl3_ple) "head_vocab_sizes" else "ngram_heads_vocab_sizes");
            const offsets = try r.part(stem, if (exl3_ple) "head_offsets" else "ngram_heads_offsets");
            var prime: u64 = c.ngram_vocab - 1;
            for (0..ordinal * heads) |_| prime = try ngram.nextPrime(prime);
            var offset: i64 = 0;
            for (0..heads) |i| {
                prime = try ngram.nextPrime(prime);
                if (integer(sizes, i) != prime or integer(offsets, i) != offset) return p.reject(stem);
                offset = try std.math.add(i64, offset, @intCast(prime));
            }
            ordinal += 1;
        };
    }
};

fn checkMtpRanges(names: st.Header, data_len: u64, p: *cfg.Problem) !void {
    for (names.keys(), names.values()) |name, entry| {
        if (entry.end > data_len and std.mem.startsWith(u8, name, "mtp.")) return p.reject(name);
    }
}

/// Both checkpoint opens discard the offending name. Reparse only on failure, without mapping any payload.
fn diagnoseShortMtp(a: std.mem.Allocator, io: std.Io, dir: []const u8, p: *cfg.Problem) !void {
    const paths = try checkpoint.shardFiles(a, io, dir);
    defer checkpoint.freeShardFiles(a, paths);
    for (paths) |path| {
        const file = try std.Io.Dir.cwd().openFile(io, path, .{});
        defer file.close(io);
        const size = try file.length(io);
        var prefix: [8]u8 = undefined;
        if (try file.readPositionalAll(io, &prefix, 0) != prefix.len) return error.BadSafetensors;
        const len = try st.headerSize(std.mem.readInt(u64, &prefix, .little), size);
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        const text = try arena.allocator().alloc(u8, len);
        if (try file.readPositionalAll(io, text, 8) != len) return error.BadSafetensors;
        // Defer the EOF check to checkMtpRanges so the diagnostic can retain the failing tensor name.
        const names = try st.parseHeaderPrefix(arena.allocator(), text, std.math.maxInt(usize), "mtp.");
        try checkMtpRanges(names, size - 8 - len, p);
    }
}

pub fn normPolicy(ns: weights.Namespace, c: *const cfg.Config, p: *cfg.Problem) !void {
    // The supplied HF model defines gamma. A converted MLX namespace does not establish its exporter's norm rule.
    if (ns == .mlx and !c.norm_explicit) return p.reject("norm_weight_mode");
}
fn integer(t: st.Tensor, i: usize) i64 {
    return std.mem.readInt(i64, t.bytes[i * 8 ..][0..8], .little);
}
pub fn namespace(header: st.Header, p: *cfg.Problem) !weights.Namespace {
    var result: ?weights.Namespace = null;
    var name: [128]u8 = undefined;
    for (std.enums.values(weights.Namespace)) |ns| {
        const key = try std.fmt.bufPrint(&name, "{s}embed_tokens.weight", .{ns.prefix()});
        if (!header.contains(key)) continue;
        if (result != null) return p.reject("embed_tokens.weight namespace");
        result = ns;
    }
    return result orelse p.reject("embed_tokens.weight");
}
