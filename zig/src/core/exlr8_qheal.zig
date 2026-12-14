//! Qheal substitutes only eligible finite side data, after the original stored bytes pass their checksums.
const std = @import("std");
const meta = @import("exlr8_metadata.zig");
const st = @import("safetensors.zig");
const dense = @import("exlr8_dense.zig");
const ex = @import("exlr8_experts.zig");
pub const Overlay = struct {
    view: meta.View,
    pub fn init(view: meta.View) !Overlay {
        for (view.names.keys()) |name| {
            const target = try address(name);
            if (!target.slice and !eligible(target.name, target.expert)) return error.IneligibleExlr8Overlay;
            if (target.slice and (std.mem.eql(u8, target.name, "chan") or std.mem.eql(u8, target.name, "block"))) try finite(view.get(name).?);
        }
        return .{ .view = view };
    }
    pub fn validate(o: Overlay, base: meta.View, namespace: []const u8) !void {
        for (o.view.names.keys()) |name| {
            const target = try address(name);
            if (target.slice or !std.mem.eql(u8, namespace, target.namespace)) continue;
            _ = try o.replace(base, namespace, target.name);
        }
    }
    pub fn replace(o: Overlay, base: meta.View, namespace: []const u8, name: []const u8) !st.Tensor {
        const original = base.get(name) orelse return error.Exlr8OverlayTargetMissing;
        var buf: [1024]u8 = undefined;
        const full = try std.fmt.bufPrint(&buf, "{s}.{s}", .{ namespace, name });
        const replacement = o.view.get(full) orelse return original;
        const target = try address(full);
        if (target.slice or !eligible(name, target.expert)) return error.IneligibleExlr8Overlay;
        if (original.dtype != replacement.dtype or original.rank != replacement.rank or
            !std.mem.eql(usize, &original.shape, &replacement.shape)) return error.BadExlr8OverlayShape;
        if (!target.expert and original.rank > 1) {
            const dot = std.mem.lastIndexOfScalar(u8, name, '.') orelse return error.IneligibleExlr8Overlay;
            const suffix = name[dot + 1 ..];
            for ([_][]const u8{ "suh", "svh", "s4", "s8", "scale", "e8m0" }) |allowed| {
                if (std.mem.eql(u8, suffix, allowed)) break;
            } else return error.IneligibleExlr8Overlay;
        }
        try finite(replacement);
        return replacement;
    }
    pub fn matrix(o: Overlay, base: meta.View, namespace: []const u8, m: dense.Matrix) !dense.Matrix {
        if (!try m.verify()) return error.Exlr8ChecksumMismatch;
        try o.validate(base, namespace);
        var healed = m;
        for (dense.parts(m.record.format), 0..) |_, i| {
            for (base.names.keys()) |name| {
                const original = base.get(name).?;
                if (original.bytes.ptr == m.data[i].bytes.ptr and original.bytes.len == m.data[i].bytes.len) {
                    healed.data[i] = try o.replace(base, namespace, name);
                    break;
                }
            } else return error.Exlr8OverlayTargetMissing;
        }
        healed.base_verified = true;
        try healed.check();
        return healed;
    }
    pub fn half(o: Overlay, base: meta.View, layer: usize, expert: usize, unit: usize, store: meta.Store, h: ex.Half) !ex.Half {
        if (!h.verify()) return error.Exlr8ChecksumMismatch;
        var namespace_buf: [32]u8 = undefined;
        const namespace = try std.fmt.bufPrint(&namespace_buf, "experts.L{d:0>3}", .{layer});
        try o.validate(base, namespace);
        const geometry = try @import("exlr8_layer.zig").inferGeometry(base);
        const shared = expert == geometry.experts;
        const e = if (shared) 0 else expert;
        var key: [16]u8 = undefined;
        var name: [256]u8 = undefined;
        const prefix = if (shared) "shared." else "";
        const channel = try o.replace(base, namespace, try std.fmt.bufPrint(&name, "{s}{s}.{s}.{s}", .{ prefix, try store.name(&key), h.proj.name(), if (h.proj == .down) "suh" else "svh" }));
        const blocks = try o.replace(base, namespace, try std.fmt.bufPrint(&name, "{s}{s}.{s}.{s}", .{ prefix, try store.name(&key), h.proj.name(), if (h.proj == .down) "sv_block" else "su_block" }));
        var healed = h;
        const units = channel.dim(1) / 128;
        healed.chan = std.mem.bytesAsSlice(f16, channel.bytes[(e * units + unit) * 256 ..][0..256]);
        healed.block = std.mem.bytesAsSlice(f16, blocks.bytes[e * h.dims / 64 ..][0 .. h.dims / 64]);
        healed.base_verified = true;
        return healed;
    }
};
pub const Address = struct { namespace: []const u8, name: []const u8, expert: bool = false, slice: bool = false };
pub fn address(name: []const u8) !Address {
    var fields = std.mem.splitScalar(u8, name, '.');
    const family = fields.next() orelse return error.BadExlr8OverlayNamespace;
    const expert = std.mem.eql(u8, family, "experts");
    if (std.mem.eql(u8, family, "vocab")) {
        if (name.len <= 6) return error.BadExlr8OverlayNamespace;
        return .{ .namespace = name[0..5], .name = name[6..] };
    }
    if (std.mem.eql(u8, family, "slices")) {
        const tp = fields.next() orelse return error.BadExlr8OverlayNamespace;
        const store = fields.next() orelse return error.BadExlr8OverlayNamespace;
        const rank = fields.next() orelse return error.BadExlr8OverlayNamespace;
        const layer = fields.next() orelse return error.BadExlr8OverlayNamespace;
        const tensor = fields.next() orelse return error.BadExlr8OverlayNamespace;
        if (!std.mem.startsWith(u8, tp, "tp") or !std.mem.startsWith(u8, rank, "rank") or layer.len != 4 or layer[0] != 'L' or fields.next() != null)
            return error.BadExlr8OverlayNamespace;
        const ranks = std.fmt.parseInt(usize, tp[2..], 10) catch return error.BadExlr8OverlayNamespace;
        const r = std.fmt.parseInt(usize, rank[4..], 10) catch return error.BadExlr8OverlayNamespace;
        if (ranks == 0 or r >= ranks) return error.BadExlr8OverlayNamespace;
        _ = meta.Store.named(store) catch return error.BadExlr8OverlayNamespace;
        _ = std.fmt.parseInt(u16, layer[1..], 10) catch return error.BadExlr8OverlayNamespace;
        for ([_][]const u8{ "units", "offset", "checksum", "chan", "block", "signs", "codebook" }) |allowed| {
            if (std.mem.eql(u8, tensor, allowed)) break;
        } else return error.BadExlr8OverlayNamespace;
        return .{ .namespace = name[0 .. name.len - tensor.len - 1], .name = tensor, .slice = true };
    }
    if (!expert and !std.mem.eql(u8, family, "dense") and !std.mem.eql(u8, family, "extra")) return error.BadExlr8OverlayNamespace;
    const section = fields.next() orelse return error.BadExlr8OverlayNamespace;
    if (std.mem.eql(u8, family, "extra")) for (section) |c| {
        if (!std.ascii.isAlphanumeric(c) and c != '-' and c != '_') return error.BadExlr8OverlayNamespace;
    };
    if (section.len == 0 or name.len <= family.len + section.len + 2) return error.BadExlr8OverlayNamespace;
    if (!std.mem.eql(u8, family, "extra")) {
        if (section.len != 4 or section[0] != 'L') return error.BadExlr8OverlayNamespace;
        _ = std.fmt.parseInt(u16, section[1..], 10) catch return error.BadExlr8OverlayNamespace;
    }
    const end = family.len + 1 + section.len;
    return .{ .namespace = name[0..end], .name = name[end + 1 ..], .expert = expert };
}
fn eligible(name: []const u8, expert: bool) bool {
    var fields = std.mem.splitScalar(u8, name, '.');
    while (fields.next()) |part| {
        for ([_][]const u8{ "trellis", "rows", "q4", "q8", "fp8", "bf16", "fp32", "record", "index", "checksum", "signs", "heldout_tokens" }) |bad|
            if (std.mem.eql(u8, part, bad)) return false;
        if (std.mem.startsWith(u8, part, "err_")) return false;
    }
    const dot = std.mem.lastIndexOfScalar(u8, name, '.') orelse return !expert;
    const suffix = name[dot + 1 ..];
    if (expert) {
        const proj_dot = std.mem.lastIndexOfScalar(u8, name[0..dot], '.') orelse return false;
        const proj = name[proj_dot + 1 .. dot];
        return (std.mem.eql(u8, proj, "gate") or std.mem.eql(u8, proj, "up")) and
            (std.mem.eql(u8, suffix, "svh") or std.mem.eql(u8, suffix, "su_block")) or
            std.mem.eql(u8, proj, "down") and (std.mem.eql(u8, suffix, "suh") or std.mem.eql(u8, suffix, "sv_block"));
    }
    return true;
}
pub fn finite(t: st.Tensor) !void {
    for (0..t.bytes.len / t.dtype.size()) |i| {
        const value: f64 = switch (t.dtype) {
            .f16 => @as(f16, @bitCast(std.mem.readInt(u16, t.bytes[2 * i ..][0..2], .little))),
            .bf16 => @as(f32, @bitCast(@as(u32, std.mem.readInt(u16, t.bytes[2 * i ..][0..2], .little)) << 16)),
            .f32 => @as(f32, @bitCast(std.mem.readInt(u32, t.bytes[4 * i ..][0..4], .little))),
            .f64 => @bitCast(std.mem.readInt(u64, t.bytes[8 * i ..][0..8], .little)),
            else => continue,
        };
        if (!std.math.isFinite(value)) return error.NonfiniteExlr8Overlay;
    }
}
