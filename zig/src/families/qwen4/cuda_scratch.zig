const lifetime = @import("scratch_lifetime.zig");
const qsa = @import("cuda_attention.zig");

pub const transient = [_]usize{ 1, 7, 10, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 11 };
pub const Phase = enum(usize) { upload, prep, pool, scores, select, chunks, merge, gate, trace, consume };
pub const Layout = struct {
    requests: [transient.len]lifetime.Request,
    offsets: [transient.len]usize,
    stats: lifetime.Stats,
};

fn request(bytes: usize, first: Phase, last: Phase) lifetime.Request {
    return .{ .bytes = bytes, .first = @backingInt(first), .last = @backingInt(last) };
}

pub fn active(index: usize, z: qsa.Sizes, p: qsa.Call) bool {
    return !((index >= 13 and index <= 16 and !z.sparse) or (index >= 21 and !p.gate));
}

pub fn slot(index: usize) ?usize {
    for (transient, 0..) |value, i| if (value == index) return i;
    return null;
}

pub fn slotFor(index: usize, p: qsa.Call) ?usize {
    if (index == 11 and !p.compact_index) return null;
    return slot(index);
}

/// Each interval covers GPU execution on the inference stream, including the external gate's input.
pub fn layout(z: qsa.Sizes, p: qsa.Call) !Layout {
    var out: Layout = undefined;
    out.requests = .{
        request(z.bytes[1], .upload, .merge),
        request(z.bytes[7], .prep, .chunks),
        request(z.bytes[10], .prep, if (z.sparse) .scores else .prep),
        request(z.bytes[13], .scores, .select),
        request(z.bytes[14], .select, .chunks),
        request(z.bytes[15], .select, .merge),
        request(z.bytes[16], .select, .merge),
        request(z.bytes[17], .chunks, .merge),
        request(z.bytes[18], .chunks, .merge),
        request(z.bytes[19], .chunks, .merge),
        request(z.bytes[20], .merge, if (p.gate) .gate else .consume),
        request(z.bytes[21], .gate, .consume),
        request(z.bytes[22], .gate, .consume),
        request(if (p.compact_index) z.bytes[11] else 0, .upload, .consume),
    };
    for (&out.requests, transient) |*r, index| {
        if (!active(index, z, p)) r.bytes = 0;
        if (p.retain_scratch) r.last = @backingInt(Phase.consume);
    }
    out.stats = try lifetime.plan(&out.requests, &out.offsets);
    return out;
}
