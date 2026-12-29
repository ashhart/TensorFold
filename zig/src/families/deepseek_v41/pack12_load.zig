//! TF_DSV41_PACK12 at the start: the twins (pack12.zig) packed on the host, uploaded and read back on the GPU.

const std = @import("std");
const cuda = @import("cuda");
const dk = @import("dsv41_kernels");
const Weights = @import("cuda_weights.zig").Weights;
const Runner = @import("run.zig").Runner;

const quiet = @import("builtin").is_test; // a test's stderr is the build runner's channel
const p12 = dk.pack12;
const log = std.log.scoped(.dsv41);

fn isGate(name: []const u8) bool {
    return std.mem.endsWith(u8, name, ".moe.gate");
}

/// Bytes the twins take at most: the pool is sized before they are made.
pub fn resident(weights: *const Weights, layers: usize, parts: p12.Parts) u64 {
    var n: u64 = if (parts.mixers) 2 * layers * p12.mixer.bytes(p12.mixer.lines_max) else 0;
    var it = weights.map.iterator();
    if (parts.gates) while (it.next()) |e| if (isGate(e.key_ptr.*)) {
        n += p12.gate.most(e.value_ptr.shape[0]);
    };
    return n;
}

/// The packed matrices of one kind, on the host until all of them are.
const Batch = struct {
    a: std.mem.Allocator,
    set: *p12.Set,
    /// the BF16 matrix in work
    buf: []u16 = &.{},
    jobs: std.ArrayList(struct { w: u64, bytes: []const u8, plain: u64, lines: u8 }) = .empty,
    len: u64 = 0,
    plain: u64 = 0,
    escaped: usize = 0,
    /// matrices that stay in BF16, and one of them
    left: usize = 0,
    one: []const u8 = "",

    /// `w`'s twin, or none: `kind` finds too many values that no code gives.
    fn add(b: *Batch, kind: type, d: *const cuda.Driver, name: []const u8, w: u64, len: usize) !void {
        if (b.buf.len < len / 2) b.buf = try b.a.alloc(u16, len / 2);
        const values = b.buf[0 .. len / 2];
        try cuda.memory.download(d, w, std.mem.sliceAsBytes(values));
        const p = try kind.pack(b.a, values) orelse {
            b.left += 1;
            b.one = name;
            return;
        };
        const lines = if (kind == p12.mixer) p.lines else 0;
        try b.jobs.append(b.a, .{ .w = w, .bytes = p.bytes, .plain = len, .lines = lines });
        b.len += std.mem.alignForward(u64, p.bytes.len, 256);
        b.plain += len;
        b.escaped += if (kind == p12.mixer) p.odd else p.kept;
        b.set.digest +%= std.hash.Wyhash.hash(lines, name);
    }

    /// Uploads them; a value that does not come back bit for bit stops the start here.
    fn upload(b: *Batch, d: *const cuda.Driver, weights: *Weights, set_a: std.mem.Allocator) !void {
        if (b.left > 0) if (!quiet) log.warn("pack12: {d} matrices ({s}) stay in BF16: too many of their values fit no 12-bit code", .{ b.left, b.one });
        if (b.jobs.items.len == 0) return;
        try weights.bufs.ensureUnusedCapacity(weights.gpa, 1);
        const buf = try cuda.DeviceBuffer.alloc(d, b.len);
        weights.bufs.appendAssumeCapacity(buf);
        weights.bytes += buf.len;
        var bad = try cuda.DeviceBuffer.allocVia(d, 256, null);
        defer bad.free();
        try bad.fill8(0, null);
        const s: cuda.Stream = .borrowed(d, null);
        var at: u64 = 0;
        for (b.jobs.items) |j| {
            try buf.upload(at, j.bytes);
            const twin: p12.Twin = .{ .at = buf.ptr + at, .bytes = j.bytes.len, .plain = j.plain, .lines = j.lines };
            try b.set.twins.put(set_a, j.w, twin);
            try b.set.f.check(s, j.w, twin, bad.ptr);
            at += std.mem.alignForward(u64, j.bytes.len, 256);
        }
        try s.synchronize();
        var lost: i32 = undefined;
        try bad.download(0, std.mem.asBytes(&lost));
        if (lost == 0) return;
        if (!quiet) log.err("{s}: the GPU reads {d} values out of the 12-bit copies that are not the BF16 weights': not started", .{ p12.name, lost });
        return error.Pack12NotExact;
    }
};

/// `layers`: the backbone's. The set lives in `a`; launches use it from here on.
pub fn install(a: std.mem.Allocator, d: *const cuda.Driver, k: *dk.Kernels, weights: *Weights, r: *const Runner, layers: []const u32, parts: p12.Parts, rank: u32) !void {
    const set = try a.create(p12.Set);
    set.* = .{ .f = try k.pack12Functions() };
    const say = rank == 0 and !quiet;
    if (parts.gates) {
        var host = std.heap.ArenaAllocator.init(weights.gpa);
        defer host.deinit();
        var b: Batch = .{ .a = host.allocator(), .set = set };
        var it = weights.map.iterator();
        while (it.next()) |e| if (isGate(e.key_ptr.*)) {
            const t = e.value_ptr;
            if (t.kind != .bf16) return error.Pack12NeedsBf16;
            try b.add(p12.gate, d, e.key_ptr.*, t.ptr, t.len);
        };
        try b.upload(d, weights, a);
        if (say) log.info("pack12: {d} router gates also in 12 bits, {d:.1} MiB for {d:.1} of BF16, {d} groups of 1,024 values kept as they are; windows of up to 16 rows read them", .{ b.jobs.items.len, mib(b.len), mib(b.plain), b.escaped });
    }
    if (parts.mixers) {
        var host = std.heap.ArenaAllocator.init(weights.gpa);
        defer host.deinit();
        var b: Batch = .{ .a = host.allocator(), .set = set };
        for (layers) |L| for ([_][]const u8{ "hc_attn", "hc_ffn" }) |site| {
            const role = try std.fmt.allocPrint(b.a, "s.L{d}.{s}.fn16", .{ L, site });
            if (r.addressOf(role)) |w| try b.add(p12.mixer, d, role, w, 2 * p12.mixer.kinds * p12.mixer.columns);
        };
        try b.upload(d, weights, a);
        if (say) log.info("pack12: {d} mHC mixers also in 12 bits, {d:.1} MiB for {d:.1} of BF16, {d} values beside the codes; unsupported windows stay on BF16", .{ b.jobs.items.len, mib(b.len), mib(b.plain), b.escaped });
    }
    k.ops.pack12 = set;
}

fn mib(n: u64) f64 {
    return @as(f64, @floatFromInt(n)) / (1 << 20);
}
