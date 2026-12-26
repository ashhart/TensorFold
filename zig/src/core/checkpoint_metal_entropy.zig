//! Entropy-coded MXFP4 and FP8 groups read into a Metal checkpoint: decoded at load into a shared buffer.
const std = @import("std");
const mtl = @import("metal");
const load = @import("core").entropy_weight_load;
const cm = @import("checkpoint_metal.zig");

/// Every group among one file's `keys` (named `prefix ++ key`): its plain tensors named, its parts unnamed.
pub fn attach(ck: *cm.Checkpoint, device: mtl.Device, prefix: []const u8, keys: []const []const u8) !void {
    var buf: [load.max_name + 64]u8 = undefined;
    for (keys) |k| if (std.mem.endsWith(u8, k, load.tails.meta)) {
        const base = std.fmt.bufPrint(&buf, "{s}{s}", .{ prefix, k[0 .. k.len - load.tails.meta.len] }) catch return error.BadEntropyPart;
        try one(ck, device, prefix, base);
    };
}

fn one(ck: *cm.Checkpoint, device: mtl.Device, prefix: []const u8, base: []const u8) !void {
    var buf: [load.max_name + 80]u8 = undefined;
    const meta = try part(ck, &buf, base, load.tails.meta);
    if (meta.dtype != .u32) return error.BadEntropyMeta;
    const form = try load.parse(meta.host(u8));
    const tails = [_][]const u8{ load.tails.words, load.tails.starts, load.tails.table };
    var parts: [tails.len]cm.Tensor = undefined;
    for (tails, &parts, [_]load.Part{ .words, .starts, .table }) |tail, *p, which| {
        p.* = try part(ck, &buf, base, tail);
        try load.checkPart(form, which, p.dtype, p.rank, p.shape[0]);
    }
    var scales_name: [load.max_name + 64]u8 = undefined;
    var scales: ?[]const u8 = null;
    if (form.kind == .mxfp4) {
        const t = try part(ck, &buf, base, load.tails.scales);
        if (t.dtype != .u8 or t.rank != 1 or !load.plainName(t.host(u8))) return error.BadEntropyPart;
        scales = std.fmt.bufPrint(&scales_name, "{s}{s}", .{ prefix, t.host(u8) }) catch return error.BadEntropyPart;
    } else if (ck.has(try name(&buf, base, load.tails.scales))) return error.BadEntropyPart;
    // a name a file stores plain as well, or that two groups code, has no one answer
    if (ck.has(base) or (scales != null and ck.has(scales.?))) return error.EntropyNameStored;
    const codes = form.codes.bytes;
    const at = std.mem.alignForward(usize, codes, cm.alignment);
    const total = at + if (form.scales) |s| s.bytes else 0;
    const buffer = try device.buffer(@max(total, 16), mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
    var owned = false;
    errdefer if (!owned) buffer.deinit();
    const out = buffer.contents()[0..total];
    const stored: load.Parts = .{ .words = parts[0].host(u8), .starts = parts[1].host(u8), .table = parts[2].host(u8) };
    try load.decode(ck.allocator, form, stored, out[0..codes], out[at..total]);
    try ck.own(buffer, total);
    owned = true;
    try ck.set(base, tensor(buffer, 0, form.codes));
    if (form.scales) |s| try ck.set(scales.?, tensor(buffer, at, s));
    for ([_][]const u8{ load.tails.meta, load.tails.words, load.tails.starts, load.tails.table, load.tails.scales }) |tail| {
        if (ck.tensors.fetchRemove(try name(&buf, base, tail))) |kv| ck.allocator.free(kv.key);
    }
}

fn tensor(buffer: mtl.Buffer, offset: usize, p: load.Plain) cm.Tensor {
    return .{ .buffer = buffer, .offset = offset, .bytes = p.bytes, .dtype = p.dtype, .shape = p.shape, .rank = p.rank };
}

/// A part kept in a shard buffer; one the family deferred to its file cannot be decoded at load, so it is refused.
fn part(ck: *const cm.Checkpoint, buf: []u8, base: []const u8, tail: []const u8) !cm.Tensor {
    const full = try name(buf, base, tail);
    if (ck.tensors.get(full)) |t| return t;
    return if (ck.deferred.contains(full)) error.EntropyPartDeferred else error.EntropyGroupPartial;
}

fn name(buf: []u8, base: []const u8, tail: []const u8) ![]const u8 {
    return std.fmt.bufPrint(buf, "{s}{s}", .{ base, tail }) catch error.BadEntropyPart;
}
