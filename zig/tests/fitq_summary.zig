//! One FITQ 1.0 record decoded on the CPU and summarised: part, stored-value, rotated and original-basis sha256s.

const std = @import("std");
const fitq = @import("fitq");

const Sha256 = std.crypto.hash.sha2.Sha256;
const Record = fitq.Record;
const decode = fitq.decode;

pub const PartHash = struct { name: []const u8, sha256: [32]u8 };

pub const Summary = struct {
    parts: [3]PartHash = undefined,
    nparts: usize = 0,
    stored: [32]u8 = undefined,
    rotated: [32]u8 = undefined,
    orig: ?[32]u8 = null,
    first: usize = 0,
    first_rotated: [16]f32 = undefined,
    first_orig: [16]f32 = undefined,
    first_stored: [16]u8 = undefined,
};

fn hashF32(h: *Sha256, vals: []const f32) void {
    var buf: [4096]u8 = undefined;
    var i: usize = 0;
    while (i < vals.len) {
        const n: usize = @min(buf.len / 4, vals.len - i);
        for (vals[i..][0..n], 0..) |v, k| std.mem.writeInt(u32, buf[4 * k ..][0..4], @bitCast(v), .little);
        h.update(buf[0 .. 4 * n]);
        i += n;
    }
}

/// `r` decoded in row steps; `orig_values`, when given, receives the original-basis values (packed / plain8).
pub fn summarize(gpa: std.mem.Allocator, file: *const fitq.File, r: *const Record, want_orig: bool, orig_values: ?*std.ArrayList(f32)) !Summary {
    var s: Summary = .{};
    for (r.refs) |p| {
        var d: [32]u8 = undefined;
        Sha256.hash(partOf(r, p.name), &d, .{});
        s.parts[s.nparts] = .{ .name = p.name, .sha256 = d };
        s.nparts += 1;
    }
    var hs = Sha256.init(.{});
    var hr = Sha256.init(.{});
    var ho = Sha256.init(.{});
    switch (r.kind) {
        .exact => {
            hs.update(r.parts.data);
            const v = try gpa.alloc(f32, r.numel());
            defer gpa.free(v);
            decode.exactF32(r, v);
            hashF32(&hr, v);
            s.first = @min(16, v.len);
            @memcpy(s.first_rotated[0..s.first], v[0..s.first]);
            @memcpy(s.first_stored[0..@min(16, r.parts.data.len)], r.parts.data[0..@min(16, r.parts.data.len)]);
        },
        .signs => {
            const b = try gpa.alloc(u8, r.n);
            defer gpa.free(b);
            decode.signBytes(r.parts.bits, b);
            hs.update(b);
            const v = try gpa.alloc(f32, r.n);
            defer gpa.free(v);
            for (b, v) |x, *o| o.* = if (x == 1) -1.0 else 1.0;
            hashF32(&hr, v);
            s.first = @min(16, v.len);
            @memcpy(s.first_rotated[0..s.first], v[0..s.first]);
            @memcpy(s.first_stored[0..s.first], b[0..s.first]);
        },
        else => {
            const matrix = r.kind == .@"packed" or r.kind == .plain8;
            const orig = want_orig and matrix;
            const rows = r.shape[0];
            const d = r.shape[1];
            const step = @min(decode.rowStep(r), rows);
            const q = try gpa.alloc(u8, step * d);
            defer gpa.free(q);
            const w = try gpa.alloc(f32, step * d);
            defer gpa.free(w);
            const o = try gpa.alloc(f32, if (orig) step * d else 0);
            defer gpa.free(o);
            const scratch = try gpa.alloc(f64, if (orig) step * d else 0);
            defer gpa.free(scratch);
            const sign_in: []const u8 = if (matrix and r.sign_in != null) file.record(r.sign_in.?).?.parts.bits else &.{};
            var lo: usize = 0;
            while (lo < rows) : (lo += step) {
                const hi = @min(rows, lo + step);
                const n = (hi - lo) * d;
                decode.rows(r, lo, hi, q, w);
                hs.update(q[0..n]);
                hashF32(&hr, w[0..n]);
                if (orig) {
                    decode.original(r, sign_in, lo, hi, w, o, scratch);
                    hashF32(&ho, o[0..n]);
                    if (orig_values) |list| try list.appendSlice(gpa, o[0..n]);
                }
                if (lo == 0) {
                    s.first = @min(16, n);
                    @memcpy(s.first_rotated[0..s.first], w[0..s.first]);
                    @memcpy(s.first_stored[0..s.first], q[0..s.first]);
                    if (orig) @memcpy(s.first_orig[0..s.first], o[0..s.first]);
                }
            }
            if (orig) s.orig = ho.finalResult();
        },
    }
    s.stored = hs.finalResult();
    s.rotated = hr.finalResult();
    return s;
}

fn partOf(r: *const Record, name: []const u8) []const u8 {
    const fields = .{ "streams", "s_row", "out_signs", "u8", "scale", "data", "bits" };
    inline for (fields) |f| if (std.mem.eql(u8, name, f)) return @field(r.parts, f);
    unreachable;
}

const Job = struct {
    gpa: std.mem.Allocator,
    file: *const fitq.File,
    out: []Summary,
    errs: []?anyerror,
    next: std.atomic.Value(usize) = .init(0),

    fn run(job: *Job) void {
        while (true) {
            const i = job.next.fetchAdd(1, .monotonic);
            if (i >= job.out.len) return;
            job.out[i] = summarize(job.gpa, job.file, &job.file.records()[i], false, null) catch |e| {
                job.errs[i] = e;
                continue;
            };
        }
    }
};

/// Every record's summary (rotated basis only) on up to `threads` threads, in name order.
pub fn all(gpa: std.mem.Allocator, file: *const fitq.File, threads: usize) ![]Summary {
    const n = file.records().len;
    const out = try gpa.alloc(Summary, n);
    errdefer gpa.free(out);
    const errs = try gpa.alloc(?anyerror, n);
    defer gpa.free(errs);
    @memset(errs, null);
    var job: Job = .{ .gpa = gpa, .file = file, .out = out, .errs = errs };
    var pool: [fitq.default_threads - 1]?std.Thread = @splat(null);
    const extra = @min(@max(threads, 1), fitq.default_threads) - 1;
    for (pool[0..extra]) |*t| t.* = std.Thread.spawn(.{}, Job.run, .{&job}) catch null;
    job.run();
    for (pool[0..extra]) |t| if (t) |thread| thread.join();
    for (errs) |e| if (e) |err| return err;
    return out;
}

/// Emits summaries as `tf-fitq-check/1` JSON.
pub fn emit(w: *std.Io.Writer, file: *const fitq.File, sums: []const Summary) !void {
    try w.writeAll("{\"format\":\"tf-fitq-check/1\",\"tensors\":{");
    for (file.records(), sums, 0..) |r, s, i| {
        if (i > 0) try w.writeByte(',');
        try std.json.Stringify.encodeJsonString(r.name, .{}, w);
        try w.print(":{{\"kind\":\"{t}\",\"shape\":[", .{r.kind});
        for (r.shape[0..r.rank], 0..) |d, k| try w.print("{s}{d}", .{ if (k > 0) "," else "", d });
        try w.writeAll("],\"parts\":{");
        for (s.parts[0..s.nparts], 0..) |p, k| try w.print("{s}\"{s}\":\"{x}\"", .{ if (k > 0) "," else "", p.name, &p.sha256 });
        try w.print("}},\"stored_sha256\":\"{x}\",\"rotated_f32_sha256\":\"{x}\"}}", .{ &s.stored, &s.rotated });
    }
    try w.writeAll("}}\n");
}
