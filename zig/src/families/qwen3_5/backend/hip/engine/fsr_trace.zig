//! HIP qwen3_5 MoE route trace writer (`--fsr-route-trace`): records routed top-k expert ids as tensorfold-fsr-v1.

const std = @import("std");
const platform = @import("sys");
const hip = @import("hip");
const core = @import("core");
const Allocator = std.mem.Allocator;

pub const Trace = core.fsr_trace.Trace(*Sink);
pub const Mode = @FieldType(Trace, "mode");

/// Buffered POSIX file sink matching Flash Next's trace file safety flags (NOFOLLOW, CLOEXEC, 0600).
pub const Sink = struct {
    fd: platform.c.fd_t,
    buffer: [4096]u8 = undefined,
    used: usize = 0,

    pub fn open(a: Allocator, path: []const u8) !*Sink {
        if (path.len == 0 or std.mem.indexOfScalar(u8, path, 0) != null) return error.BadFsrTracePath;
        const name = try std.fmt.allocPrintSentinel(a, "{s}", .{path}, 0);
        defer a.free(name);
        const fd = platform.c.open(name, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true, .NOFOLLOW = true, .CLOEXEC = true }, @as(platform.c.mode_t, 0o600));
        if (fd < 0) return error.FsrTraceOpen;
        errdefer _ = platform.c.close(fd);
        const s = try a.create(Sink);
        s.* = .{ .fd = fd };
        return s;
    }

    pub fn write(s: *Sink, text: []const u8) !void {
        var at: usize = 0;
        while (at < text.len) {
            if (s.used == s.buffer.len) try s.flush();
            const n = @min(text.len - at, s.buffer.len - s.used);
            @memcpy(s.buffer[s.used..][0..n], text[at..][0..n]);
            s.used += n;
            at += n;
        }
    }

    pub fn flush(s: *Sink) !void {
        var at: usize = 0;
        while (at < s.used) {
            const n = platform.c.write(s.fd, s.buffer[at..s.used].ptr, s.used - at);
            if (n < 0 and platform.c._errno().* == @backingInt(platform.posix.E.INTR)) continue;
            if (n <= 0) return error.FsrTraceWrite;
            at += @intCast(n);
        }
        s.used = 0;
    }

    pub fn close(s: *Sink) void {
        s.flush() catch |err| std.log.warn("HIP FSR trace flush: {s}", .{@errorName(err)});
        _ = platform.c.close(s.fd);
    }
};

/// Extract the routed top-k expert ids for `active_rows`, omitting padding rows and the trailing shared-expert slot.
pub fn extractRouted(picks: []const i32, active_rows: usize, slots: usize, top_k: usize, experts: usize, out: []u32) ![]const u32 {
    if (top_k == 0 or slots < top_k) return error.BadShape;
    const need_in = std.math.mul(usize, active_rows, slots) catch return error.BadShape;
    const need_out = std.math.mul(usize, active_rows, top_k) catch return error.BadShape;
    if (picks.len < need_in or out.len < need_out) return error.BadShape;
    var at: usize = 0;
    for (0..active_rows) |row| {
        const base = row * slots;
        for (0..top_k) |j| {
            const id = picks[base + j];
            if (id < 0 or @as(usize, @intCast(id)) >= experts) return error.InvalidExpert;
            out[at] = @intCast(id);
            at += 1;
        }
    }
    return out[0..at];
}

fn checkpointHash(dir: []const u8) u64 {
    var h: u64 = 14695981039346656037;
    for (dir) |b| h = (h ^ b) *% 1099511628211;
    return if (h == 0) 1 else h;
}

/// Per-engine eager route capture across prompt, decode, batch and MTP rounds.
pub const Recorder = struct {
    gpa: Allocator,
    d: *const hip.Runtime,
    stream: hip.abi.Stream,
    sink: *Sink,
    trace: Trace,
    layers: usize,
    experts: usize,
    top_k: usize,
    slots: usize,
    max_rows: usize,
    stride_i32: usize,
    buf_slots: usize,
    staging: []i32,
    layer_rows: []usize,
    routed: []u32,
    expected_rows: usize = 0,
    captured_layers: usize = 0,
    mtp_mode: bool = false,
    overflowed: bool = false,

    pub fn open(
        gpa: Allocator,
        d: *const hip.Runtime,
        stream: hip.abi.Stream,
        path: []const u8,
        dir: []const u8,
        layers: usize,
        experts: usize,
        top_k: usize,
        max_rows: usize,
        slot_bytes: usize,
    ) !*Recorder {
        if (layers == 0 or experts == 0 or top_k == 0 or max_rows == 0) return error.InvalidTraceHeader;
        const sink = try Sink.open(gpa, path);
        errdefer {
            sink.close();
            gpa.destroy(sink);
        }
        const trace = try Trace.init(sink, layers, experts, @max(slot_bytes, 1), checkpointHash(dir));
        const slots = top_k + 1;
        const buf_slots = @max(layers, 4);
        const stride_i32 = max_rows * slots;
        const staging = try gpa.alloc(i32, buf_slots * stride_i32);
        errdefer gpa.free(staging);
        const layer_rows = try gpa.alloc(usize, buf_slots);
        errdefer gpa.free(layer_rows);
        const routed = try gpa.alloc(u32, max_rows * top_k);
        errdefer gpa.free(routed);
        const r = try gpa.create(Recorder);
        r.* = .{
            .gpa = gpa,
            .d = d,
            .stream = stream,
            .sink = sink,
            .trace = trace,
            .layers = layers,
            .experts = experts,
            .top_k = top_k,
            .slots = slots,
            .max_rows = max_rows,
            .stride_i32 = stride_i32,
            .buf_slots = buf_slots,
            .staging = staging,
            .layer_rows = layer_rows,
            .routed = routed,
        };
        return r;
    }

    pub fn close(r: *Recorder) void {
        r.trace.close() catch {};
        r.sink.close();
        r.gpa.destroy(r.sink);
        r.gpa.free(r.routed);
        r.gpa.free(r.layer_rows);
        r.gpa.free(r.staging);
        r.gpa.destroy(r);
    }

    pub fn begin(r: *Recorder, expected_rows: usize, mtp_mode: bool) void {
        r.expected_rows = expected_rows;
        r.captured_layers = 0;
        r.mtp_mode = mtp_mode;
        r.overflowed = expected_rows > r.max_rows;
        @memset(r.layer_rows, 0);
    }

    pub fn tap(r: *Recorder) hip.ops.RouteTap {
        return .{ .ctx = r, .record = recordTap };
    }

    fn recordTap(ctx: *anyopaque, pick_dev: u64, rows: usize, slots: usize, top_k: usize) hip.ops.Error!void {
        const r: *Recorder = @ptrCast(@alignCast(ctx));
        if (r.overflowed or slots != r.slots or top_k != r.top_k) {
            r.overflowed = true;
            return;
        }
        const idx = r.captured_layers;
        if (r.mtp_mode) {
            if (idx >= r.buf_slots or rows > r.max_rows) {
                r.overflowed = true;
                return;
            }
            const dst = r.staging[idx * r.stride_i32 ..][0 .. rows * slots];
            try hip.raw.downloadAddr(r.d, pick_dev, std.mem.sliceAsBytes(dst), r.stream);
            r.layer_rows[idx] = rows;
            r.captured_layers += 1;
            return;
        }
        if (idx >= r.layers) return;
        const off = r.layer_rows[idx];
        if (off + rows > r.max_rows) {
            r.overflowed = true;
            return;
        }
        const dst = r.staging[idx * r.stride_i32 + off * slots ..][0 .. rows * slots];
        try hip.raw.downloadAddr(r.d, pick_dev, std.mem.sliceAsBytes(dst), r.stream);
        r.layer_rows[idx] = off + rows;
        if (r.layer_rows[idx] >= r.expected_rows) r.captured_layers += 1;
    }

    /// Emit recorded routes after stream sync; partial or cancelled passes emit nothing so traces stay valid.
    pub fn flush(r: *Recorder, mode: Mode, active_rows: usize, streams: usize) !void {
        defer r.captured_layers = 0;
        if (r.overflowed or active_rows == 0 or streams == 0) return;
        if (mode == .mtp) {
            for (0..r.captured_layers) |step| {
                const cap = @min(active_rows, r.layer_rows[step]);
                if (cap == 0) continue;
                const slice = r.staging[step * r.stride_i32 ..][0 .. cap * r.slots];
                const ids = try extractRouted(slice, cap, r.slots, r.top_k, r.experts, r.routed);
                try r.trace.routeMeta(.mtp, r.layers, ids, cap, streams);
            }
            return;
        }
        if (r.captured_layers < r.layers) return;
        for (0..r.layers) |layer| {
            const slice = r.staging[layer * r.stride_i32 ..][0 .. active_rows * r.slots];
            const ids = try extractRouted(slice, active_rows, r.slots, r.top_k, r.experts, r.routed);
            try r.trace.routeMeta(mode, layer, ids, active_rows, streams);
        }
    }
};

/// Open a trace recorder for a single-rank MoE engine; returns null on dense checkpoints.
pub fn openFor(e: anytype, path: []const u8) !?*Recorder {
    const spec = e.model().spec;
    if (spec.experts == 0 or e.o.world > 1) return null;
    const slot_bytes = @max(1, spec.hidden * spec.moe_width * 3 * @as(usize, @max(spec.bits, 4)) / 8);
    return try Recorder.open(e.gpa, &e.driver, e.stream.handle, path, path, spec.n_layers, spec.experts, spec.top_k, @max(e.o.batch_rows, e.o.prompt_rows), slot_bytes);
}

test "HIP FSR extractRouted strips shared expert slot and padding rows preserving tie order" {
    // 2 active rows + 1 padded row, top_k=2, slots=3 (last slot is shared expert id 128).
    const picks = [_]i32{ 4, 2, 128, 7, 7, 128, 99, 100, 128 };
    var out: [4]u32 = undefined;
    const got = try extractRouted(&picks, 2, 3, 2, 128, &out);
    try std.testing.expectEqualSlices(u32, &.{ 4, 2, 7, 7 }, got);
    // Out-of-range expert id is refused explicitly.
    const bad = [_]i32{ 4, 128, 128 };
    try std.testing.expectError(error.InvalidExpert, extractRouted(&bad, 1, 3, 2, 128, &out));
}

test "HIP FSR trace emits complete prompt, decode, batch and mtp windows in tensorfold-fsr-v1 format" {
    const MemSink = struct {
        a: Allocator,
        bytes: *std.ArrayList(u8),
        pub fn write(s: @This(), text: []const u8) !void {
            try s.bytes.appendSlice(s.a, text);
        }
    };
    const a = std.testing.allocator;
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(a);
    var tr = try core.fsr_trace.Trace(MemSink).init(.{ .a = a, .bytes = &buf }, 2, 128, 4096, 0xbeef);
    var out: [8]u32 = undefined;
    const p0 = [_]i32{ 1, 5, 128, 2, 6, 128 };
    const p1 = [_]i32{ 3, 7, 128, 4, 8, 128 };
    try tr.routeMeta(.prompt, 0, try extractRouted(&p0, 2, 3, 2, 128, &out), 2, 1);
    try tr.routeMeta(.prompt, 1, try extractRouted(&p1, 2, 3, 2, 128, &out), 2, 1);
    try tr.routeMeta(.decode, 0, try extractRouted(&p0, 1, 3, 2, 128, &out), 1, 1);
    try tr.routeMeta(.decode, 1, try extractRouted(&p1, 1, 3, 2, 128, &out), 1, 1);
    try tr.routeMeta(.batch, 0, try extractRouted(&p0, 2, 3, 2, 128, &out), 2, 2);
    try tr.routeMeta(.batch, 1, try extractRouted(&p1, 2, 3, 2, 128, &out), 2, 2);
    try tr.routeMeta(.mtp, 2, try extractRouted(&p0, 1, 3, 2, 128, &out), 1, 1);
    try tr.close();
    try std.testing.expect(std.mem.indexOf(u8, buf.items, "\"format\":\"tensorfold-fsr-v1\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, buf.items, "\"mode\":\"prompt\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, buf.items, "\"mode\":\"decode\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, buf.items, "\"mode\":\"batch\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, buf.items, "\"mode\":\"mtp\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, buf.items, "\"event\":\"closed\",\"windows\":4") != null);
}
