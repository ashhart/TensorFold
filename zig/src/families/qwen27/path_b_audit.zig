//! TF_Q27_PATH_AUDIT, a diagnostic: logs each one-row round's token id with layer-input, logits and state digests.
const std = @import("std");
const mtl = @import("metal");
const Ref = @import("projection.zig").Ref;
const layers = 32;
const width = 2560;
const plane = layers * width * 2;
const Sha = std.crypto.hash.sha2.Sha256;

pub const Audit = struct {
    data: mtl.Buffer,
    count: usize = 0,

    pub fn init(device: mtl.Device) !Audit {
        return .{ .data = try device.buffer(plane * 2, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked) };
    }

    pub fn deinit(self: *Audit) void {
        self.data.deinit();
    }

    pub fn capture(self: *Audit, glue: anytype, e: mtl.ComputeEncoder, i: usize, src: Ref) !void {
        if (i >= layers) return error.UnexpectedLayer;
        const dst = Ref{ .buffer = self.data, .offset = self.count % 2 * plane + i * width * 2 };
        try glue.unstack(e, src, dst, .{ .rows = 1, .width = width, .stride = width, .offset = 0 });
        e.barrier();
    }

    pub fn measure(self: *Audit, token: u32) void {
        const buf = self.data.contents();
        if (self.count != 0) {
            var equal: usize = 0;
            var equal_groups: usize = 0;
            for (0..layers * width / 64) |g| {
                const i = g * 128;
                const x = buf[i..][0..128];
                const y = buf[plane + i ..][0..128];
                equal_groups += @intFromBool(std.mem.eql(u8, x, y));
                for (0..64) |j| equal += @intFromBool(x[2 * j] == y[2 * j] and x[2 * j + 1] == y[2 * j + 1]);
            }
            std.log.info("Bchange id={d} same={d} groups={d}", .{ token, equal, equal_groups });
        }
        self.count += 1;
    }
};

pub fn logits(r: anytype, round: anytype, all: bool) void {
    const ref = r.model.frame.get(.logits);
    const stride = r.model.config.vocab * 2;
    if (round.windows.len != 1) return;
    const n = round.ids.len;
    for (0..if (all) n else 1) |j| {
        var hash: [32]u8 = undefined;
        Sha.hash(ref.buffer.contents()[ref.offset + j * stride ..][0..stride], &hash, .{});
        const i = if (all) j else n - 1;
        std.log.info("Blogits pos={d} input={d} digest={s}", .{ round.windows[0].start + i, round.ids[i], std.fmt.bytesToHex(hash, .lower) });
    }
}

pub fn state(r: anytype, slot: u32) !void {
    const experiment = r.path_b orelse return;
    try r.settleKeep();
    const n = r.offsets[slot];
    var hash = Sha.init(.{});
    for (0..r.gdn.budget.layers) |i| {
        hash.update(try r.gdn.committed(i, slot, true));
        hash.update(try r.gdn.committed(i, slot, false));
    }
    const Span = @import("decode_round.zig").KvSpan;
    var slices: std.ArrayList(Span) = .empty;
    defer slices.deinit(r.allocator);
    try r.kvSpans(r.allocator, slot, n, &slices);
    for (slices.items) |x| hash.update(x.buffer.contents()[x.offset..][0..x.len]);
    var digest: [32]u8 = undefined;
    hash.final(&digest);
    std.log.info("Bstate pos={d} hits={d} misses={d} digest={s}", .{ n, experiment.hits, experiment.misses, std.fmt.bytesToHex(digest, .lower) });
    if (experiment.audit) |*a| a.count = 0;
}
