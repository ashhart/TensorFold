//! PLE specializes maintained Flash Next bodies, with explicit F32 convolution weights and kept row tails.
const std = @import("std");
const cfg = @import("config.zig");
const hc = @import("hc_layout.zig");
const wo = @import("core").weight_only;
pub const names = [_][]const u8{ "qwen4_ple_gate", "qwen4_ple_conv" };
pub const BatchStream = extern struct { tail: u64, tail_out: u64, stride_el: u64, row0: i32, rows: i32 };
const prelude = "#include <metal_stdlib>\nusing namespace metal;\ntypedef bfloat bfloat16_t;\n";
/// Float to BF16 on the bits, nearest even, NaN kept quiet: no GPU generation's implicit conversion is trusted.
pub const rounding_helper =
    \\inline bfloat q4_bf16(float x) {
    \\  const uint u = as_type<uint>(x);
    \\  if ((u & 0x7fffffffu) > 0x7f800000u) return as_type<bfloat>(uint16_t((u >> 16) | 0x40u));
    \\  return as_type<bfloat>(uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16));
    \\}
    \\
;
pub fn source(a: std.mem.Allocator, c: *const cfg.Config) ![]u8 {
    return sourceWith(@import("flashnext_sources"), a, c);
}
pub fn sourceWith(comptime sources: type, a: std.mem.Allocator, c: *const cfg.Config) ![]u8 {
    return fromWith(sources, a, c, @embedFile("../../../kernels/metal/flashnext/q4_ple_gate_6b4b48a5b2338042.metal"), @embedFile("../../../kernels/metal/flashnext/q4_ple_conv_f30f7bbf4be76b4e.metal"));
}
/// `text` with every implicit `bfloat(x)` cast spelled q4_bf16(x): the same operands and order, one rounding each.
pub fn explicitRounding(a: std.mem.Allocator, text: []const u8) ![]u8 {
    if (std.mem.indexOf(u8, text, "q4_bf16(") != null or std.mem.indexOf(u8, text, "bfloat(") == null) return error.Qwen4PleRounding;
    return std.mem.replaceOwned(u8, a, text, "bfloat(", "q4_bf16(");
}
/// The direct and batched convolutions with explicit rounding; the helper comes from the library's prelude.
pub fn batchBody(a: std.mem.Allocator, c: *const cfg.Config) ![]u8 {
    const implicit = try batchBodyImplicit(a, c);
    defer a.free(implicit);
    return explicitRounding(a, implicit);
}
/// The direct and batched convolutions as written, implicit casts kept: the contract test's arithmetic reference.
pub fn batchBodyImplicit(a: std.mem.Allocator, c: *const cfg.Config) ![]u8 {
    try (hc.Geometry{ .hidden = c.hidden, .streams = c.streams }).validate();
    if (c.ple_conv < 1 or c.ngram < 2) return error.Qwen4PleGeometry;
    return std.fmt.allocPrint(a,
        \\[[max_total_threads_per_threadgroup(256)]]
        \\[[kernel]] void qwen4_ple_conv_direct(
        \\  const device bfloat16_t* TAIL [[buffer(0)]],
        \\  const device bfloat16_t* NORMED [[buffer(1)]],
        \\  const device float* CW [[buffer(2)]],
        \\  const device bfloat16_t* GATED [[buffer(3)]],
        \\  device bfloat16_t* H [[buffer(4)]],
        \\  device bfloat16_t* TAIL_OUT [[buffer(5)]],
        \\  constant ulong& TAIL_STRIDE_EL [[buffer(6)]],
        \\  uint3 thread_position_in_grid [[thread_position_in_grid]]) {{
        \\  constexpr int S = {d}, D = {d}, TAPS = {d}, DIL = {d}, W = S * D, TAIL_ROWS = (TAPS - 1) * DIL;
        \\  const int c = int(thread_position_in_grid.x), r = int(thread_position_in_grid.y);
        \\  float y = 0.0f;
        \\  for (int j = 0; j < TAPS; j++) {{
        \\    const int src = r + DIL * j;
        \\    const float xv = src < TAIL_ROWS ? float(TAIL[size_t(src) * W + c]) : float(NORMED[size_t(src - TAIL_ROWS) * W + c]);
        \\    y = fma(CW[c * TAPS + j], xv, y);
        \\  }}
        \\  const float yb = float(bfloat(y));
        \\  const float silu = float(bfloat(yb >= 0.0f ? yb / (1.0f + metal::precise::exp(-yb)) : (yb * metal::precise::exp(yb)) / (1.0f + metal::precise::exp(yb))));
        \\  const size_t at = size_t(r) * W + c;
        \\  H[at] = bfloat(float(H[at]) + float(bfloat(float(GATED[at]) + silu)));
        \\  device bfloat16_t* tout = TAIL_OUT + size_t(r) * TAIL_STRIDE_EL;
        \\  for (int s = 0; s < TAIL_ROWS; s++) {{
        \\    const int src = r + 1 + s;
        \\    tout[size_t(s) * W + c] = src < TAIL_ROWS ? TAIL[size_t(src) * W + c] : NORMED[size_t(src - TAIL_ROWS) * W + c];
        \\  }}
        \\}}
        \\struct Q4PleBatchStream {{ const device bfloat16_t* tail; device bfloat16_t* tail_out; ulong stride_el; int row0; int rows; }};
        \\[[max_total_threads_per_threadgroup(256)]]
        \\[[kernel]] void qwen4_ple_conv_batch(
        \\  const constant Q4PleBatchStream* STREAMS [[buffer(0)]],
        \\  constant uint& N_STREAMS [[buffer(1)]],
        \\  const device bfloat16_t* NORMED [[buffer(2)]],
        \\  const device float* CW [[buffer(3)]],
        \\  const device bfloat16_t* GATED [[buffer(4)]],
        \\  device bfloat16_t* H [[buffer(5)]],
        \\  uint3 thread_position_in_grid [[thread_position_in_grid]]) {{
        \\  constexpr int S = {d}, D = {d}, TAPS = {d}, DIL = {d}, W = S * D, TAIL_ROWS = (TAPS - 1) * DIL;
        \\  const int c = int(thread_position_in_grid.x), gr = int(thread_position_in_grid.y);
        \\  uint si = 0u;
        \\  while (si + 1u < N_STREAMS && gr >= STREAMS[si].row0 + STREAMS[si].rows) ++si;
        \\  const constant Q4PleBatchStream& st = STREAMS[si];
        \\  const int r = gr - st.row0;
        \\  const device bfloat16_t* normed = NORMED + size_t(st.row0) * W;
        \\  float y = 0.0f;
        \\  for (int j = 0; j < TAPS; j++) {{
        \\    const int src = r + DIL * j;
        \\    const float xv = src < TAIL_ROWS ? float(st.tail[size_t(src) * W + c]) : float(normed[size_t(src - TAIL_ROWS) * W + c]);
        \\    y = fma(CW[c * TAPS + j], xv, y);
        \\  }}
        \\  const float yb = float(bfloat(y));
        \\  const float silu = float(bfloat(yb >= 0.0f ? yb / (1.0f + metal::precise::exp(-yb)) : (yb * metal::precise::exp(yb)) / (1.0f + metal::precise::exp(yb))));
        \\  const size_t at = size_t(gr) * W + c;
        \\  H[at] = bfloat(float(H[at]) + float(bfloat(float(GATED[at]) + silu)));
        \\  device bfloat16_t* tout = st.tail_out + size_t(r) * st.stride_el;
        \\  for (int s = 0; s < TAIL_ROWS; s++) {{
        \\    const int src = r + 1 + s;
        \\    tout[size_t(s) * W + c] = src < TAIL_ROWS ? st.tail[size_t(src) * W + c] : normed[size_t(src - TAIL_ROWS) * W + c];
        \\  }}
        \\}}
        \\
    , .{ c.streams, c.hidden, c.ple_conv, c.ngram, c.streams, c.hidden, c.ple_conv, c.ngram });
}
pub fn batchSource(a: std.mem.Allocator, c: *const cfg.Config) ![]u8 {
    const body = try batchBody(a, c);
    defer a.free(body);
    return std.mem.concat(a, u8, &.{ prelude, rounding_helper, body });
}
/// The gate and convolution library with every BF16 rounding through q4_bf16, defined once after the prelude.
pub fn from(a: std.mem.Allocator, c: *const cfg.Config, original: []const u8, conv: []const u8) ![]u8 {
    return fromWith(@import("flashnext_sources"), a, c, original, conv);
}
pub fn fromWith(comptime sources: type, a: std.mem.Allocator, c: *const cfg.Config, original: []const u8, conv: []const u8) ![]u8 {
    const implicit = try fromImplicitWith(sources, a, c, original, conv);
    defer a.free(implicit);
    const explicit = try explicitRounding(a, implicit);
    defer a.free(explicit);
    return sources.geometry.once(a, explicit, prelude, prelude ++ rounding_helper);
}
pub fn fromImplicit(a: std.mem.Allocator, c: *const cfg.Config, original: []const u8, conv: []const u8) ![]u8 {
    return fromImplicitWith(@import("flashnext_sources"), a, c, original, conv);
}
pub fn fromImplicitWith(comptime sources: type, a: std.mem.Allocator, c: *const cfg.Config, original: []const u8, conv: []const u8) ![]u8 {
    const edit = sources.geometry;
    try (hc.Geometry{ .hidden = c.hidden, .streams = c.streams }).validate();
    if (c.ple_conv < 1 or c.ngram < 2) return error.Qwen4PleGeometry;
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    var gate: []const u8 = try edit.once(mem, try edit.reservedFunction(mem, original, "custom_kernel_q4_ple_gate_6b4b48a5b2338042_bfloat16_t_bfloat16_t_float_float_float_floatc_bfloat16_t_bfloat16_t", "[[kernel]]", 256), "custom_kernel_q4_ple_gate_6b4b48a5b2338042_bfloat16_t_bfloat16_t_float_float_float_floatc_bfloat16_t_bfloat16_t", names[0]);
    var body: []const u8 = try edit.once(mem, try edit.reservedFunction(mem, conv, "custom_kernel_q4_ple_conv_f30f7bbf4be76b4e_bfloat16_t_float_bfloat16_t_bfloat16_t_bfloat16_t", "[[kernel]]", 256), "custom_kernel_q4_ple_conv_f30f7bbf4be76b4e_bfloat16_t_float_bfloat16_t_bfloat16_t_bfloat16_t", names[1]);
    for ([_][2][]const u8{
        .{ "constexpr int S = 4;", try std.fmt.allocPrint(mem, "constexpr int S = {d};", .{c.streams}) },
        .{ "constexpr int D = 2560;", try std.fmt.allocPrint(mem, "constexpr int D = {d};", .{c.hidden}) },
    }) |e| {
        gate = try edit.once(mem, gate, e[0], e[1]);
        body = try edit.once(mem, body, e[0], e[1]);
    }
    body = try edit.once(mem, body, "constexpr int TAPS = 4;", try std.fmt.allocPrint(mem, "constexpr int TAPS = {d};", .{c.ple_conv}));
    body = try edit.once(mem, body, "constexpr int DIL = 3;", try std.fmt.allocPrint(mem, "constexpr int DIL = {d};", .{c.ngram}));
    gate = try edit.once(mem, gate, "float(bfloat(gd)) / float(bfloat(metal::precise::sqrt(float(D))))", "float(bfloat(gd)) / metal::precise::sqrt(float(D))");
    // Unordered g1 falls through to itself so NaN reaches sigmoid; both zeros avoid the clamped root.
    gate = try edit.once(mem, gate, "metal::sign(g1) * root", "(g1 > 0.0f ? root : (g1 < 0.0f ? -root : g1))");
    // torch SiLU reads the BF16 convolution result and rounds the activation once.
    body = try edit.once(mem, body, "float(bfloat(yb * bsig(yb)))", "float(bfloat(yb >= 0.0f ? yb / (1.0f + metal::precise::exp(-yb)) : (yb * metal::precise::exp(yb)) / (1.0f + metal::precise::exp(yb))))");
    return std.mem.concat(a, u8, &.{ prelude, try edit.function(original, "inline float bsig("), "\n", gate, "\n", body, "\n" });
}
pub fn Kernels(comptime metal: type) type {
    return struct {
        const Self = @This();
        pub const View = struct { buffer: metal.Buffer, offset: usize = 0, len: usize };
        device: metal.Device,
        c: *const cfg.Config,
        pipes: [2]metal.Pipeline = undefined,
        conv_direct: ?metal.Pipeline = null,
        conv_batch: ?metal.Pipeline = null,
        count: usize = 0,
        control: @import("ple_control_source.zig").Control = .production,
        pub fn load(a: std.mem.Allocator, d: metal.Device, c: *const cfg.Config) !Self {
            return loadControl(a, d, c, .production);
        }
        pub fn loadControl(a: std.mem.Allocator, d: metal.Device, c: *const cfg.Config, control: @import("ple_control_source.zig").Control) !Self {
            const production = try source(a, c);
            defer a.free(production);
            const base = try @import("ple_control_source.zig").metal(a, production, control);
            defer a.free(base);
            const batch_src = if (control == .production) try batchBody(a, c) else null;
            defer if (batch_src) |b| a.free(b);
            const text = if (batch_src) |b| try std.mem.concat(a, u8, &.{ base, "\n", b }) else base;
            defer if (batch_src != null) a.free(text);
            const lib = try metal.Library.fromSource(d, text, metal.CompileOptions.mlx());
            defer lib.deinit();
            var out: Self = .{ .device = d, .c = c, .control = control };
            errdefer out.deinit();
            for (names, 0..) |name, i| {
                out.pipes[i] = try metal.Pipeline.init(d, lib, name, false);
                out.count += 1;
                if (out.pipes[i].maxThreads() < 256 or out.pipes[i].simdWidth() != 32) return error.Qwen4PleThreads;
            }
            if (control == .production) if (comptime @hasDecl(metal.ComputeEncoder, "useResources") and @hasField(metal.Buffer, "id")) {
                if (metal.Pipeline.init(d, lib, "qwen4_ple_conv_direct", false)) |p| {
                    if (p.maxThreads() >= 256 and p.simdWidth() == 32) out.conv_direct = p else p.deinit();
                } else |_| {}
                if (metal.Pipeline.init(d, lib, "qwen4_ple_conv_batch", false)) |p| {
                    if (p.maxThreads() >= 256 and p.simdWidth() == 32) out.conv_batch = p else p.deinit();
                } else |_| {}
            };
            return out;
        }
        /// The owner drains every inference command before releasing the pipelines.
        pub fn deinit(k: *Self) void {
            for (k.pipes[0..k.count]) |pipe| pipe.deinit();
            if (k.conv_direct) |p| p.deinit();
            if (k.conv_batch) |p| p.deinit();
            k.* = undefined;
        }
        /// Batched PLE gate + conv for 2..64 streams in 2 total dispatches (bit-exact to per-stream direct).
        pub fn encodeBatch(k: *const Self, session: anytype, total_rows: usize, v: [8]View, streams: []const BatchStream, res_ids: anytype) !bool {
            if (comptime !(@hasDecl(metal.ComputeEncoder, "useResources") and @hasField(metal.Buffer, "id"))) return false;
            const cb_pipe = k.conv_batch orelse return false;
            const c = k.c;
            const wide = c.wide();
            if (k.control != .production or total_rows == 0 or total_rows > 8192 or total_rows * wide > std.math.maxInt(i32)) return false;
            if (streams.len < 2 or streams.len > 64 or session.queue.deviceId() != k.device.id) return false;
            var e = try session.encoder();
            e.setPipeline(k.pipes[0]);
            for (v[0..5], 0..) |view, i| e.setBuffer(view.buffer, view.offset, i);
            e.setBytes(std.mem.asBytes(&c.eps), 5);
            e.setBuffer(v[5].buffer, v[5].offset, 6);
            e.setBuffer(v[6].buffer, v[6].offset, 7);
            e.dispatchGroups(metal.Size.of(c.streams, total_rows, 1), metal.Size.of(256, 1, 1));
            e.barrier();
            if (res_ids.len != 0) {
                if (comptime @hasDecl(@TypeOf(session.*), "declareResources")) {
                    session.declareResources(e, res_ids, metal.ResourceUsage.read | metal.ResourceUsage.write);
                } else {
                    e.useResources(res_ids, metal.ResourceUsage.read | metal.ResourceUsage.write);
                }
            }
            e.setPipeline(cb_pipe);
            const n_s: u32 = @intCast(streams.len);
            e.setBytes(std.mem.sliceAsBytes(streams), 0);
            e.setBytes(std.mem.asBytes(&n_s), 1);
            e.setBuffer(v[6].buffer, v[6].offset, 2);
            e.setBuffer(v[7].buffer, v[7].offset, 3);
            e.setBuffer(v[5].buffer, v[5].offset, 4);
            e.setBuffer(v[1].buffer, v[1].offset, 5);
            e.dispatchThreads(metal.Size.of(wide, total_rows, 1), metal.Size.of(256, 1, 1));
            e.barrier();
            return true;
        }
        pub fn encode(k: *const Self, session: anytype, rows: usize, v: [11]View, tail_stride: usize) !void {
            return k.encodeMode(session, rows, v, tail_stride, 0, false);
        }
        pub fn encodeLastOnly(k: *const Self, session: anytype, rows: usize, v: [11]View, tail_stride: usize, last_only: bool) !void {
            return k.encodeMode(session, rows, v, tail_stride, 0, last_only);
        }
        pub fn testEncode(k: *const Self, session: anytype, rows: usize, v: [11]View, tail_stride: usize, repeat: u32) !void {
            return k.encodeMode(session, rows, v, tail_stride, repeat, false);
        }
        fn encodeMode(k: *const Self, session: anytype, rows: usize, v: [11]View, tail_stride: usize, repeat: u32, last_only: bool) !void {
            const c = k.c;
            const wide = c.wide();
            if (rows == 0 or rows > 8192 or rows * wide > std.math.maxInt(i32) or tail_stride % 16 != 0) return error.Qwen4PleGeometry;
            const tail = (c.ple_conv - 1) * c.ngram * wide * 2;
            const out_tail_need = if (last_only) tail else (rows - 1) * tail_stride + tail;
            const needs = [_]usize{ rows * (wide + c.hidden) * 2, rows * wide * 2, wide * 4, wide * 4, wide * 4, rows * wide * 2, rows * wide * 2, (tail + rows * wide * 2), wide * c.ple_conv * 4, tail, out_tail_need };
            if (session.queue.deviceId() != k.device.id) return error.Qwen4PleContext;
            var ranges: [11]wo.Range = undefined;
            for (v, needs, 0..) |view, n, i| {
                if (view.buffer.deviceId() != k.device.id) return error.Qwen4PleContext;
                if (view.offset > view.buffer.length() or view.len > view.buffer.length() - view.offset or view.len < n) return error.Qwen4PleBuffer;
                const address = try std.math.add(usize, @intCast(view.buffer.gpuAddress()), view.offset);
                if (address == 0 or address % @as(usize, if ((i >= 2 and i <= 4) or i == 8) 4 else 2) != 0) return error.Qwen4PleAlignment;
                _ = try std.math.add(usize, address, view.len);
                ranges[i] = .{ .address = address, .len = view.len };
            }
            for ([_]usize{ 5, 6, 7, 10 }) |i| for (0..11) |j| {
                if (i == j) continue;
                const x = ranges[i];
                const y = ranges[j];
                if (if (x.address <= y.address) y.address - x.address < x.len else x.address - y.address < y.len) return error.Qwen4PleAlias;
            };
            var e = try session.encoder();
            e.setPipeline(k.pipes[0]);
            if (k.control == .repeat) @import("metal_control.zig").bind(e, repeat);
            for (v[0..5], 0..) |view, i| e.setBuffer(view.buffer, view.offset, i);
            e.setBytes(std.mem.asBytes(&c.eps), 5);
            e.setBuffer(v[5].buffer, v[5].offset, 6);
            e.setBuffer(v[6].buffer, v[6].offset, 7);
            e.dispatchGroups(metal.Size.of(c.streams, rows, 1), metal.Size.of(256, 1, 1));
            e.barrier();
            if (!last_only and rows <= 16 and k.control == .production) if (k.conv_direct) |cd| {
                e.setPipeline(cd);
                const bind = [_]View{ v[9], v[6], v[8], v[5], v[1], v[10] };
                for (bind, 0..) |view, i| e.setBuffer(view.buffer, view.offset, i);
                const stride_el: u64 = @intCast(tail_stride / 2);
                e.setBytes(std.mem.asBytes(&stride_el), 6);
                e.dispatchThreads(metal.Size.of(wide, rows, 1), metal.Size.of(256, 1, 1));
                e.barrier();
                return;
            };
            try session.copy(v[7].buffer, v[7].offset, v[9].buffer, v[9].offset, tail);
            try session.copy(v[7].buffer, v[7].offset + tail, v[6].buffer, v[6].offset, rows * wide * 2);
            e = try session.encoder();
            e.setPipeline(k.pipes[1]);
            if (k.control == .repeat) @import("metal_control.zig").bind(e, repeat);
            const bind = [_]View{ v[7], v[8], v[5], v[1], v[1] };
            for (bind, 0..) |view, i| e.setBuffer(view.buffer, view.offset, i);
            e.dispatchThreads(metal.Size.of(wide, rows, 1), metal.Size.of(256, 1, 1));
            e.barrier();
            if (last_only) {
                try session.copy(v[10].buffer, v[10].offset, v[7].buffer, v[7].offset + rows * wide * 2, tail);
            } else {
                for (0..rows) |r| try session.copy(v[10].buffer, v[10].offset + r * tail_stride, v[7].buffer, v[7].offset + (r + 1) * wide * 2, tail);
            }
        }
    };
}
