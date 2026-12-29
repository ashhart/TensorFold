//! Exact input-table payload accounting; explicit CUDA placements retain the checkpoint bytes and row order.
const std = @import("std");
const cfg = @import("config.zig");
const Reader = @import("reader.zig").Reader;
const utq = @import("core").utq;

/// All three views borrow the reader's live input-table mapping.
pub const Trellis = struct {
    words: []const u8,
    scales: []const u8,
    signs: []const u8,
    n_rt: usize,
    n_cb: usize,
    bpw_x2: u8,
    cb: utq.CodebookId,

    pub fn open(reader: *Reader, t: utq.plan.TrellisEntry) !Trellis {
        var buf: [256]u8 = undefined;
        if (!std.mem.eql(u8, t.prefix, try stem(reader, &buf)) or t.rate != .uniform or
            t.orig_n != t.nPad() or t.orig_k != t.kPad()) return error.InvalidEmbedShape;
        return .{
            .words = (try reader.part(t.prefix, "trellis")).bytes,
            .scales = (try reader.part(t.prefix, "scales")).bytes,
            .signs = (try reader.get(t.signs_name)).bytes,
            .n_rt = t.n_rt,
            .n_cb = t.n_cb,
            .cb = t.rate.uniform.codebook,
            .bpw_x2 = t.rate.uniform.bpw_x2,
        };
    }

    pub fn lookup(self: Trellis, id: usize, out: []u16) !void {
        try utq.row_decode.decodeRowBf16(self.words, self.scales, self.signs, id, self.n_rt, self.n_cb, self.bpw_x2, self.cb, out);
    }
};

pub const Residency = enum { auto, device, host };
pub const Bytes = struct {
    stored: u64 = 0,
    device: u64 = 0,
    pinned: u64 = 0,
    host_ram: u64 = 0,
    shared_head: bool = false,
};
pub const Summary = struct { device: u64, embedding: Bytes };
fn stem(reader: *const Reader, buf: []u8) ![]const u8 {
    return std.fmt.bufPrint(buf, "{s}embed_tokens", .{reader.namespace.prefix()});
}
pub fn weight(reader: *Reader) !@import("core").safetensors.Tensor {
    var buf: [256]u8 = undefined;
    return reader.get(try std.fmt.bufPrint(&buf, "{s}embed_tokens.weight", .{reader.namespace.prefix()}));
}
pub fn measure(comptime B: type, reader: *Reader, c: *const cfg.Config, mode: Residency, p: *cfg.Problem) !Bytes {
    var buf: [256]u8 = undefined;
    if (reader.utq_embedding) |t| {
        if (mode != .auto) return p.reject("UTQ trellis embeddings require automatic row staging");
        const size = try std.math.add(u64, try std.math.add(u64, t.words.len, t.scales.len), t.signs.len);
        return .{ .stored = size, .host_ram = size };
    }
    const name = try stem(reader, &buf);
    const recipe = try c.quant.of(name, p);
    if (mode == .host and c.tie_embeddings) return p.reject("--embedding-residency host: tied lm_head");
    if (mode != .auto and recipe.format != .bf16) return p.reject("--embedding-residency: explicit placement requires BF16 input embeddings");
    var out: Bytes = .{ .shared_head = c.tie_embeddings };
    const tails: []const []const u8 = switch (recipe.format) {
        .bf16 => &.{"weight"},
        .mlx4, .mlx8 => &.{ "weight", "scales", "biases" },
        .fp8 => &.{ "weight", "weight_scale" },
        .nvfp4 => &.{ "weight", "weight_scale", "weight_scale_2" },
    };
    for (tails) |tail| {
        var key: [320]u8 = undefined;
        const tensor = try reader.get(try std.fmt.bufPrint(&key, "{s}.{s}", .{ name, tail }));
        out.stored = try std.math.add(u64, out.stored, tensor.bytes.len);
        // Global scale scalars are host parameters, not separate device uploads.
        if (c.tie_embeddings and !(recipe.format == .fp8 and std.mem.eql(u8, tail, "weight_scale")) and !std.mem.eql(u8, tail, "weight_scale_2"))
            out.device = try std.math.add(u64, out.device, try B.allocationBytes(tensor.bytes.len));
    }
    out.host_ram = out.stored; // checkpoint payload mappings remain retained by the existing load-cache owner
    if (mode == .host) out.pinned = out.stored;
    if (mode == .device and !c.tie_embeddings) out.device = try B.allocationBytes(@intCast(out.stored));
    return out;
}

pub fn Held(comptime B: type) type {
    const Mapped = if (@hasDecl(B, "Mapped")) B.Mapped else void;
    return struct {
        buffer: ?B.Buffer = null,
        mapped: ?Mapped = null,
        owned_device: bool = false,
        pub fn open(b: *B, reader: *Reader, mode: Residency, tied: ?B.Buffer, p: *cfg.Problem) !@This() {
            if (mode == .auto) return .{};
            const tensor = try weight(reader);
            if (mode == .device) return if (tied) |buffer| .{ .buffer = buffer } else .{
                .buffer = try b.upload(tensor.bytes),
                .owned_device = true,
            };
            if (reader.lazy) return p.reject("--embedding-residency host: TF_QWEN4_LAZY_MAPS=1 keeps no table mapped");
            if (comptime @hasDecl(B, "Mapped")) {
                const mapped = try b.mapEmbedding(tensor.bytes);
                return .{ .buffer = mapped.buffer, .mapped = mapped };
            } else return p.reject("--embedding-residency host: backend has no mapped-host storage");
        }
        pub fn drop(h: *@This(), b: *B) void {
            if (comptime @hasDecl(B, "Mapped")) if (h.mapped) |mapped| b.unmapEmbedding(mapped);
            if (h.owned_device) b.release(h.buffer.?);
            h.* = .{};
        }
    };
}

pub fn refusal(p: *cfg.Problem, bytes: Bytes, device: u64, budget: u64, pinned_budget: u64) void {
    const text = std.fmt.bufPrint(&p.fit_hint, "; admission {d}/{d}B; embedding device {d}B/{d:.6}GiB, pinned {d}/{d}B/{d:.6}GiB, host-RAM payload {d}B/{d:.6}GiB", .{ device, budget, bytes.device, @as(f64, @floatFromInt(bytes.device)) / 0x1p30, bytes.pinned, pinned_budget, @as(f64, @floatFromInt(bytes.pinned)) / 0x1p30, bytes.host_ram, @as(f64, @floatFromInt(bytes.host_ram)) / 0x1p30 }) catch return;
    p.fit_hint_len = text.len;
}
