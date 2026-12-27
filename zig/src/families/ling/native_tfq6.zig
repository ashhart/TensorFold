//! Maps Ling's TFQ6 files: `tfq6-*.tffp6` (attention, dense and shared MLPs) and `moe_LNN.tffp6` (routed experts).
const std = @import("std");
const mtl = @import("metal");
const tfq6 = @import("tfq6");
const config = @import("config.zig");
const pack = @import("tfq6_pack.zig");

const format = tfq6.format;
const A = std.mem.Allocator;
const Why = config.Why;
const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;

/// One dense matrix inside a validated shard; byte offsets from the file's start.
pub const Place = struct {
    words: usize,
    scales: usize,
    su: ?usize,
    sv: ?usize,
    r: u32, // rows and columns padded to 128
    c: u32,
    orig_r: u32,
    orig_c: u32,
    rate_x2: u32,
};

/// Where `module` sits in `view`, null when the shard does not hold it. Shape and uniform A16 form are checked.
pub fn place(view: format.Tfp6Shard, module: []const u8, rows: u32, cols: u32, why: *Why) !?Place {
    const m = view.find(module) orelse return null;
    if (m.origR() != rows or m.origC() != cols) {
        why.set("Ling: {s} is {d}x{d} in the TFQ6 file, the config wants {d}x{d}", .{ module, m.origR(), m.origC(), rows, cols });
        return error.InvalidTfq6Geometry;
    }
    if (m.isMixed() or m.hasA8() or m.rate_x2 < 3) {
        why.set("Ling: {s}: only uniform-rate A16 TFQ6 matrices of 1.5 bits or more are read (no --mixed-rowblk, no --a8)", .{module});
        return error.UnsupportedTfq6Form;
    }
    const h = view.header;
    return .{
        .words = @intCast(h.off_weights + m.word_off * 4),
        .scales = @intCast(h.off_scales + @as(u64, m.sc_off) * 2),
        .su = if (m.hasSu()) @intCast(h.off_su_sv + @as(u64, m.su_off) * 2) else null,
        .sv = if (m.hasSv()) @intCast(h.off_su_sv + @as(u64, m.sv_off) * 2) else null,
        .r = m.r,
        .c = m.c,
        .orig_r = m.origR(),
        .orig_c = m.origC(),
        .rate_x2 = m.rate_x2,
    };
}

pub const Matrix = struct { buf: mtl.Buffer, at: Place };

const Shard = struct { file: mtl.MappedFile, buf: mtl.Buffer, view: format.Tfp6Shard };

/// The file's own bytes. The mapping is rounded up to a page and zero filled, which would hide a cut file's end.
pub fn written(file: mtl.MappedFile) []align(std.heap.page_size_min) const u8 {
    return file.bytes[0..file.size];
}

/// Maps and validates one shard, and reads it in now so that no GPU command buffer waits on the disk.
fn openShard(device: mtl.Device, path: [:0]const u8, why: *Why) !Shard {
    const file = mtl.MappedFile.open(path) catch |e| {
        why.set("Ling: the TFQ6 file {s} cannot be opened", .{std.fs.path.basename(path)});
        return e;
    };
    errdefer file.deinit();
    const view = format.validateTfp6Shard(written(file)) catch |e| {
        why.set("Ling: the TFQ6 file {s} is damaged or cut short ({s})", .{ std.fs.path.basename(path), @errorName(e) });
        return e;
    };
    _ = file.touchResident(.{ .label = "ling" });
    return .{ .file = file, .buf = try device.bufferNoCopy(file.bytes.ptr, file.bytes.len, opts), .view = view };
}

fn closeShard(s: Shard) void {
    s.buf.deinit();
    s.file.deinit();
}

/// The files tfq6-convert wrote, found by the names in its manifest.
pub const Dense = struct {
    shards: std.ArrayList(Shard) = .empty,
    /// The widest padded sizes of any matrix handed out: the least the rotation scratch has to hold.
    widest: Rotations.Step = .{},

    pub fn open(a: A, io: std.Io, device: mtl.Device, dir: []const u8, why: *Why) !Dense {
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        const t = arena.allocator();
        var d: Dense = .{};
        errdefer d.deinit(a);
        const path = try std.fs.path.join(t, &.{ dir, pack.manifest_name });
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, t, .limited(64 << 20));
        for (try pack.shardNames(t, bytes, why)) |name| {
            const shard = try openShard(device, try std.fs.path.joinZ(t, &.{ dir, name }), why);
            errdefer closeShard(shard);
            try d.shards.append(a, shard);
        }
        return d;
    }

    /// The matrix stored for `module`, null when no shard holds it.
    pub fn find(d: *Dense, module: []const u8, rows: u32, cols: u32, why: *Why) !?Matrix {
        for (d.shards.items) |s| if (try place(s.view, module, rows, cols, why)) |at| {
            d.widest = d.widest.widest(.{ .cols = at.c, .out = at.r });
            return .{ .buf = s.buf, .at = at };
        };
        return null;
    }

    pub fn buffers(d: *const Dense, out: *std.ArrayList(mtl.Buffer), a: A) !void {
        for (d.shards.items) |s| try out.append(a, s.buf);
    }

    pub fn deinit(d: *Dense, a: A) void {
        for (d.shards.items) |s| closeShard(s);
        d.shards.deinit(a);
    }
};

/// `Tfq6ExpertDesc` in deepseek_v41/tfq6_common.metal, as weights_tfq6.zig there: offsets in words and halves.
pub const ExpertDesc = extern struct {
    w_off: [3]u64, // gate, up, down
    sc_off: [3]u32,
    su_off: [3]u32,
    sv_off: [3]u32,
    rate_x2: [3]u8,
    flags: u8, // bit 0: gate and up share their input rotation; bits 1 to 3 (A8 inputs) stay clear here
};

comptime {
    if (@sizeOf(ExpertDesc) != 64) @compileError("ExpertDesc must be 64 bytes");
}

/// One expert's descriptor; mixed row-block rates, A8 inputs and padded shapes are refused.
pub fn describe(x: tfq6.layout.Expert) !ExpertDesc {
    var d = std.mem.zeroes(ExpertDesc);
    for ([3]@TypeOf(x.gate){ x.gate, x.up, x.down }, 0..) |m, i| {
        if (m.isMixed() or m.hasA8()) return error.UnsupportedTfq6Form;
        if (!format.validRateX2(m.rate_x2)) return error.InvalidTfq6Rate;
        if (m.origR() != m.r or m.origC() != m.c) return error.InvalidTfq6Geometry;
        d.w_off[i] = m.word_off;
        d.sc_off[i] = m.sc_off;
        d.su_off[i] = if (m.hasSu()) m.su_off else format.no_vec;
        d.sv_off[i] = if (m.hasSv()) m.sv_off else format.no_vec;
        d.rate_x2[i] = @intCast(m.rate_x2);
    }
    if (d.su_off[0] == d.su_off[1]) d.flags |= 1;
    return d;
}

pub const Geometry = tfq6.layout.Geometry;

/// Validates one `moe_LNN.tffp6` image and fills `out` with its experts; the shard's header comes back.
pub fn describeAll(a: A, bytes: []const u8, g: Geometry, out: []ExpertDesc, name: []const u8, why: *Why) !format.Tfp6Header {
    const parsed = tfq6.layout.read(a, bytes, g) catch |e| {
        switch (e) {
            error.InvalidTfq6Geometry, error.InvalidTfq6ExpertCount, error.MissingTfq6ExpertProjection => why.set("Ling: {s} does not hold {d} experts of {d}x{d} ({s})", .{ name, g.experts, g.intermediate, g.hidden, @errorName(e) }),
            else => why.set("Ling: the TFQ6 file {s} is damaged or cut short ({s})", .{ name, @errorName(e) }),
        }
        return e;
    };
    defer parsed.deinit(a);
    for (parsed.routed, out) |x, *d| d.* = describe(x) catch |e| {
        why.set("Ling: {s}: only uniform-rate A16 experts with unpadded shapes are read ({s})", .{ name, @errorName(e) });
        return e;
    };
    return parsed.shard.header;
}

/// One layer's routed experts, mapped without a copy.
pub const Experts = struct {
    file: mtl.MappedFile,
    buf: mtl.Buffer,
    desc: mtl.Buffer,
    weights: usize,
    scales: usize,
    signs: usize,
    /// Every expert has the rate and sizes that ling/tfq6_window.metal is written for.
    window: bool = false,

    pub fn deinit(x: *const Experts) void {
        x.desc.deinit();
        x.buf.deinit();
        x.file.deinit();
    }
};

/// `moe_LNN.tffp6` of `layer`, or null without that file.
pub fn loadExperts(a: A, io: std.Io, device: mtl.Device, dir: []const u8, c: *const config.Config, layer: usize, why: *Why) !?Experts {
    var name_buf: [32]u8 = undefined;
    const name = try pack.expertsName(&name_buf, layer);
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = std.fmt.bufPrintSentinel(&buf, "{s}/{s}", .{ dir, name }, 0) catch return error.NameTooLong;
    std.Io.Dir.cwd().access(io, path, .{}) catch |e| switch (e) {
        error.FileNotFound => return null,
        else => return e,
    };
    const file = mtl.MappedFile.open(path) catch |e| {
        why.set("Ling: the TFQ6 file {s} cannot be opened", .{name});
        return e;
    };
    errdefer file.deinit();
    const desc = try device.buffer(@as(usize, c.experts) * @sizeOf(ExpertDesc), opts);
    errdefer desc.deinit();
    const h = try describeAll(a, written(file), .{ .experts = c.experts, .hidden = c.hidden, .intermediate = c.moe_inter }, desc.slice(ExpertDesc, c.experts), name, why);
    _ = file.touchResident(.{ .label = "ling" });
    const shard = try device.bufferNoCopy(file.bytes.ptr, file.bytes.len, opts);
    return .{ .file = file, .buf = shard, .desc = desc, .weights = @intCast(h.off_weights), .scales = @intCast(h.off_scales), .signs = @intCast(h.off_su_sv), .window = windowed(desc.slice(ExpertDesc, c.experts), c.hidden, c.moe_inter) };
}

/// The window kernels cut the sums of 4096 inputs in 8 and of 1280 in 5, and unpack 2.5-bit weights only.
pub fn windowed(experts: []const ExpertDesc, hidden: u32, inter: u32) bool {
    if (hidden != 4096 or inter != 1280) return false;
    for (experts) |d| for (d.rate_x2) |r| if (r != 5) return false;
    return true;
}

/// A step's rotated inputs in the rotation scratch: each distinct one gets a slice of its own, FP32 rows.
pub const Rotations = struct {
    pub const max = 8;
    /// A step's padded sizes, summed over its TFQ6 matrices: FP32 inputs a row and FP32 outputs a row.
    pub const Step = struct {
        cols: u32 = 0,
        out: u32 = 0,

        pub fn widest(a: Step, b: Step) Step {
            return .{ .cols = @max(a.cols, b.cols), .out = @max(a.out, b.out) };
        }
    };
    /// Two products share a rotation when they read the same rows through the same signs and padded width.
    pub const Key = struct { x: usize, x_off: usize, signs: usize, su: ?usize, c: u32, orig_c: u32 };
    pub const Slot = struct { at: usize, fresh: bool };

    keys: [max]Key = undefined,
    at: [max]usize = undefined,
    n: usize = 0,
    used: usize = 0,

    /// A step small enough for the split decoder, whose sums of `out` FP32 a row lie behind the rotated inputs.
    pub fn splits(r: *const Rotations, rows: usize, out: usize, cap: usize) bool {
        // one row's block sums of a matrix have to fit a threadgroup's 32 KiB
        for (r.keys[0..r.n]) |k| if (k.c > 32768) return false;
        return r.n > 0 and rows <= 16 and (out <= 128 * 128 or rows <= 2) and r.used + rows * out * 4 <= cap;
    }

    /// The scratch for rounds of `rows_max` rows: the widest step's inputs, and room for any split step's sums.
    pub fn scratchBytes(rows_max: usize, widest: Step) usize {
        const out: usize = widest.out;
        const few: usize = @min(out, 128 * 128); // typed: @min alone gives too narrow a type to multiply in
        return rows_max * widest.cols * 4 + @max(16 * few, 2 * out) * 4;
    }

    /// `key`'s slice in a scratch of `cap` bytes, `fresh` when nothing rotated it yet; null when it does not fit.
    pub fn place(r: *Rotations, key: Key, rows: usize, cap: usize) ?Slot {
        for (r.keys[0..r.n], r.at[0..r.n]) |k, at| if (std.meta.eql(k, key)) return .{ .at = at, .fresh = false };
        const bytes = rows * key.c * 4;
        if (r.n == max or r.used + bytes > cap) return null;
        r.keys[r.n] = key;
        r.at[r.n] = r.used;
        r.n += 1;
        r.used += bytes;
        return .{ .at = r.used - bytes, .fresh = true };
    }
};

/// The routed experts' slices of one buffer: slots, count, pairs, where, inputs x2, products, act, down, out.
pub const ExpertScratch = struct {
    at: [10]usize,
    bytes: usize,

    pub fn sizes(rows: usize, topk: usize, hidden: usize, inter: usize) [10]usize {
        const n = rows * topk;
        return .{ n * 12, 4, n * 4, n * 4, n * hidden * 2, n * hidden * 2, n * inter * 8, n * inter * 2, n * hidden * 4, n * hidden * 2 };
    }

    pub fn of(rows: usize, topk: usize, hidden: usize, inter: usize) ExpertScratch {
        var s: ExpertScratch = .{ .at = undefined, .bytes = 0 };
        for (&s.at, sizes(rows, topk, hidden, inter)) |*at, n| {
            at.* = s.bytes;
            s.bytes += std.mem.alignForward(usize, n, 256);
        }
        return s;
    }
};

/// What a graph owns for a TFQ6 pack: the dense shards and every layer's mapped experts.
pub const Pack = struct {
    dense: Dense = .{},
    experts: std.ArrayList(Experts) = .empty,

    pub fn buffers(p: *const Pack, out: *std.ArrayList(mtl.Buffer), a: A) !void {
        try p.dense.buffers(out, a);
        for (p.experts.items) |x| try out.appendSlice(a, &.{ x.buf, x.desc });
    }

    pub fn deinit(p: *Pack, a: A) void {
        for (p.experts.items) |*x| x.deinit();
        p.experts.deinit(a);
        p.dense.deinit(a);
    }
};

test {
    _ = @import("native_tfq6_test.zig");
}
