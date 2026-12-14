//! Living Weights SwiGLU shared-expert pocket for GLM-5.3-Flash on Metal and exact sidecar shards (#1567).
const std = @import("std");
const mtl = @import("metal");
const living = @import("living");
const core = @import("core");
const ks = @import("kernel_sources");
const cfg = @import("config.zig");
pub const Config = cfg.Config;

const st = core.safetensors;
const se = core.shard_edit;
const Allocator = std.mem.Allocator;

/// Living Weights family descriptor for GLM-5.3-Flash MLX 4-bit shared experts (MoE layers 3..N-1).
pub const family: living.Family = .{
    .model_type = "glm5_next",
    .names = .{
        .layers = "model.language_model.layers.",
        .expert = "mlp.shared_experts.",
        .inputs = &.{ "gate_proj", "up_proj" },
    },
    .neuron = .{ .act = .swiglu, .margin = 0.5, .sharp = 16 },
    .quant = .{ .bits = 4, .group = 64 },
    .keys = .{ .scope = "text_config", .width = "moe_intermediate_size" },
    .experts = .pattern,
};

pub const max_pocket: usize = 128;
pub const shard_filename = "pocket.safetensors";

/// Builds the GLM-5.3-Flash pocket layout: skips dense layers 0..dense_layers-1, widens MoE layers only.
pub fn layoutOf(c: *const cfg.Config, pocket_written: usize) !living.Layout {
    if (c.layers > living.family.max_layers or c.dense_layers >= c.layers) return error.BadConfig;
    if (pocket_written >= c.shared_inter) return error.BadConfig;
    var moe_layers: living.Layers = .empty;
    for (c.dense_layers..c.layers) |l| moe_layers.set(l);
    return .fromExperts(c.hidden, c.shared_inter - pocket_written, c.layers, moe_layers);
}

/// Host FP32 representation of one layer's SwiGLU pocket (gate, up, down [cap, hidden] f32).
pub const LayerHost = struct {
    gate: []f32,
    up: []f32,
    down: []f32,
    cap: usize,
    used: usize = 0,

    pub fn deinit(self: LayerHost, a: Allocator) void {
        a.free(self.gate);
        a.free(self.up);
        a.free(self.down);
    }
};

/// Slices a layer's active pocket neurons across tensor-parallel ranks without changing saved bytes.
pub fn rankRange(used: usize, rank: usize, world: usize) ![2]usize {
    if (world == 0 or rank >= world) return error.BadRank;
    const base = used / world;
    const rem = used % world;
    const lo = rank * base + @min(rank, rem);
    const hi = lo + base + @as(usize, if (rank < rem) 1 else 0);
    return .{ lo, hi };
}

/// Exact FP32 reference forward for a single SwiGLU pocket layer (matches Metal GPU and trainer forward).
pub fn forwardRef(
    x_bf16: []const u16,
    gate: []const f32,
    up: []const f32,
    down: []const f32,
    row_scales: []const f32,
    y_bf16: []u16,
    rows: usize,
    hidden: usize,
    used: usize,
) void {
    std.debug.assert(used <= max_pocket); // z_buf holds max_pocket neurons
    if (used == 0) return;
    for (0..rows) |r| {
        const rs = row_scales[r];
        if (rs == 0.0) continue;
        const xr = x_bf16[r * hidden ..][0..hidden];
        const yr = y_bf16[r * hidden ..][0..hidden];
        var z_buf: [max_pocket]f32 = undefined;
        for (0..used) |q| {
            var sg: f32 = 0.0;
            var su: f32 = 0.0;
            const gr = gate[q * hidden ..][0..hidden];
            const ur = up[q * hidden ..][0..hidden];
            for (0..hidden) |i| {
                const xv: f32 = @bitCast(@as(u32, xr[i]) << 16);
                sg += xv * gr[i];
                su += xv * ur[i];
            }
            const silu_g = sg / (1.0 + @exp(-sg));
            z_buf[q] = rs * silu_g * su;
        }
        for (0..hidden) |j| {
            var acc: f32 = 0.0;
            for (0..used) |q| acc += z_buf[q] * down[q * hidden + j];
            const prev: f32 = @bitCast(@as(u32, yr[j]) << 16);
            yr[j] = core.bf16_round.bits(prev + acc);
        }
    }
}

/// Writes exact FP32 pocket tensors to an atomic sidecar safetensors shard (identical bytes for any TP rank count).
pub fn saveShard(
    a: Allocator,
    io: std.Io,
    dir: []const u8,
    layers: []const ?LayerHost,
    hidden: usize,
) !usize {
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const al = arena_state.allocator();

    var items: std.ArrayList(se.New) = .empty;
    for (layers, 0..) |slot, l| {
        const p = slot orelse continue;
        if (p.used == 0) continue;
        if (p.used > p.cap or p.used > max_pocket or p.gate.len != p.cap * hidden or p.up.len != p.cap * hidden or p.down.len != p.cap * hidden) {
            return error.BadPocket;
        }
        const n = p.used * hidden;
        const shape = try al.dupe(usize, &.{ p.used, hidden });
        try items.append(al, .{
            .name = try std.fmt.allocPrint(al, "layers.{d}.pocket.gate", .{l}),
            .dtype = .f32,
            .shape = shape,
            .bytes = std.mem.sliceAsBytes(p.gate[0..n]),
        });
        try items.append(al, .{
            .name = try std.fmt.allocPrint(al, "layers.{d}.pocket.up", .{l}),
            .dtype = .f32,
            .shape = shape,
            .bytes = std.mem.sliceAsBytes(p.up[0..n]),
        });
        try items.append(al, .{
            .name = try std.fmt.allocPrint(al, "layers.{d}.pocket.down", .{l}),
            .dtype = .f32,
            .shape = shape,
            .bytes = std.mem.sliceAsBytes(p.down[0..n]),
        });
    }

    var json: std.Io.Writer.Allocating = .init(al);
    try json.writer.writeAll("{\"__metadata__\":{\"format\":\"tensorfold-pocket-f32\",\"version\":\"1\"}");
    var data_off: usize = 0;
    for (items.items) |it| {
        try json.writer.print(
            ",\"{s}\":{{\"dtype\":\"F32\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}",
            .{ it.name, it.shape[0], it.shape[1], data_off, data_off + it.bytes.len },
        );
        data_off += it.bytes.len;
    }
    try json.writer.writeAll("}");
    const hdr = json.written();
    const total = 8 + hdr.len + data_off;
    const out = try al.alloc(u8, total);
    std.mem.writeInt(u64, out[0..8], hdr.len, .little);
    @memcpy(out[8..][0..hdr.len], hdr);
    var pos = 8 + hdr.len;
    for (items.items) |it| {
        @memcpy(out[pos..][0..it.bytes.len], it.bytes);
        pos += it.bytes.len;
    }

    const tmp_path = try std.fs.path.join(al, &.{ dir, try tmpName(al) });
    const final_path = try std.fs.path.join(al, &.{ dir, shard_filename });
    const cwd = std.Io.Dir.cwd();
    try cwd.writeFile(io, .{ .sub_path = tmp_path, .data = out });
    try cwd.rename(tmp_path, cwd, final_path, io);
    return total;
}

var tmp_serial = std.atomic.Value(u32).init(0);

/// A save's own temporary name (process id and a serial), so two saves into one folder never share a file.
pub fn tmpName(a: Allocator) ![]u8 {
    return std.fmt.allocPrint(a, "{s}.tmp-{d}-{d}", .{ shard_filename, std.c.getpid(), tmp_serial.fetchAdd(1, .monotonic) });
}

/// Loads exact FP32 pocket tensors back from `pocket.safetensors` bit-for-bit across restarts.
pub fn loadShard(
    a: Allocator,
    io: std.Io,
    dir: []const u8,
    num_layers: usize,
    hidden: usize,
) ![]?LayerHost {
    const out = try a.alloc(?LayerHost, num_layers);
    @memset(out, null);
    errdefer {
        for (out) |slot| if (slot) |p| p.deinit(a);
        a.free(out);
    }
    const path = try std.fs.path.join(a, &.{ dir, shard_filename });
    defer a.free(path);
    var file = st.File.open(a, io, path) catch |e| switch (e) {
        error.FileNotFound => return out,
        else => return e,
    };
    defer file.close(io);

    var nbuf: [64]u8 = undefined;
    for (0..num_layers) |l| {
        const gn = try std.fmt.bufPrint(&nbuf, "layers.{d}.pocket.gate", .{l});
        const gt = file.get(gn) orelse continue;
        if (gt.dtype != .f32 or gt.rank != 2 or gt.shape[1] != hidden or gt.shape[0] == 0 or gt.shape[0] > max_pocket) {
            return error.BadPocket;
        }
        const used = gt.shape[0];
        const n = used * hidden;
        const gate = try a.alloc(f32, n);
        errdefer a.free(gate);
        const up = try a.alloc(f32, n);
        errdefer a.free(up);
        const down = try a.alloc(f32, n);
        errdefer a.free(down);
        if (gt.bytes.len != n * 4) return error.BadPocket;
        @memcpy(std.mem.sliceAsBytes(gate), gt.bytes);
        const un = try std.fmt.bufPrint(&nbuf, "layers.{d}.pocket.up", .{l});
        const ut = file.get(un) orelse return error.BadPocket;
        if (ut.dtype != .f32 or ut.rank != 2 or ut.shape[0] != used or ut.shape[1] != hidden) return error.BadPocket;
        if (ut.bytes.len != n * 4) return error.BadPocket;
        @memcpy(std.mem.sliceAsBytes(up), ut.bytes);
        const dn = try std.fmt.bufPrint(&nbuf, "layers.{d}.pocket.down", .{l});
        const dt = file.get(dn) orelse return error.BadPocket;
        if (dt.dtype != .f32 or dt.rank != 2 or dt.shape[0] != used or dt.shape[1] != hidden) return error.BadPocket;
        if (dt.bytes.len != n * 4) return error.BadPocket;
        @memcpy(std.mem.sliceAsBytes(down), dt.bytes);
        out[l] = .{ .gate = gate, .up = up, .down = down, .cap = used, .used = used };
    }
    return out;
}

/// Device buffers for one layer's SwiGLU pocket on Metal.
pub const LayerDevice = struct {
    gate: mtl.Buffer,
    up: mtl.Buffer,
    down: mtl.Buffer,
    cap: usize,
    used: usize = 0,

    pub fn deinit(self: LayerDevice) void {
        self.gate.deinit();
        self.up.deinit();
        self.down.deinit();
    }
};

/// Metal GPU runtime for GLM-5.3-Flash Living Weights shared-expert pockets (0 dispatches when untaught).
pub const Pockets = struct {
    a: Allocator,
    device: mtl.Device,
    hidden: usize,
    layers: []?LayerDevice,
    in_pipe: ?mtl.Pipeline = null,
    out_pipe: ?mtl.Pipeline = null,
    z_scratch: ?mtl.Buffer = null,
    max_rows: usize = 0,

    pub fn init(a: Allocator, device: mtl.Device, hidden: usize, num_layers: usize) !Pockets {
        const layers = try a.alloc(?LayerDevice, num_layers);
        @memset(layers, null);
        return .{ .a = a, .device = device, .hidden = hidden, .layers = layers };
    }

    pub fn deinit(self: *Pockets) void {
        for (self.layers) |*slot| if (slot.*) |d| {
            d.deinit();
            slot.* = null;
        };
        if (self.z_scratch) |b| b.deinit();
        if (self.in_pipe) |p| p.deinit();
        if (self.out_pipe) |p| p.deinit();
        self.a.free(self.layers);
        self.* = undefined;
    }

    fn ensurePipelines(self: *Pockets, rows: usize) !void {
        if (self.in_pipe == null) {
            const lib = try mtl.Library.fromSource(self.device, ks.glm_pocket, mtl.CompileOptions.mlx());
            defer lib.deinit();
            self.in_pipe = try mtl.Pipeline.init(self.device, lib, "tf_glm_pocket_in", false);
            errdefer {
                self.in_pipe.?.deinit();
                self.in_pipe = null;
            }
            self.out_pipe = try mtl.Pipeline.init(self.device, lib, "tf_glm_pocket_out", false);
        }
        if (rows > self.max_rows) {
            const next = try self.device.buffer(@max(rows * max_pocket * 4, 256), mtl.ResourceOptions.shared);
            if (self.z_scratch) |old| old.deinit();
            self.z_scratch = next;
            self.max_rows = rows;
        }
    }

    pub fn set(self: *Pockets, layer: usize, gate: []const f32, up: []const f32, down: []const f32, used: usize) !void {
        if (layer >= self.layers.len or self.hidden == 0 or gate.len % self.hidden != 0) return error.BadPocket;
        const cap = gate.len / self.hidden;
        if (cap == 0 or cap > max_pocket or up.len != gate.len or down.len != gate.len or used > cap) return error.BadPocket;
        const nbytes = gate.len * 4;
        const gb = try self.device.buffer(nbytes, mtl.ResourceOptions.shared);
        errdefer gb.deinit();
        const ub = try self.device.buffer(nbytes, mtl.ResourceOptions.shared);
        errdefer ub.deinit();
        const db = try self.device.buffer(nbytes, mtl.ResourceOptions.shared);
        errdefer db.deinit();
        @memcpy(gb.contents()[0..nbytes], std.mem.sliceAsBytes(gate));
        @memcpy(ub.contents()[0..nbytes], std.mem.sliceAsBytes(up));
        @memcpy(db.contents()[0..nbytes], std.mem.sliceAsBytes(down));
        if (self.layers[layer]) |old| old.deinit();
        self.layers[layer] = .{ .gate = gb, .up = ub, .down = db, .cap = cap, .used = used };
    }

    /// Encodes pocket add into `y_bf16`; returns false and encodes nothing when the layer is untaught (`used == 0`).
    pub fn encodeAdd(
        self: *Pockets,
        enc: mtl.ComputeEncoder,
        layer: usize,
        x_bf16: mtl.Buffer,
        y_bf16: mtl.Buffer,
        row_scales: mtl.Buffer,
        rows: u32,
    ) !bool {
        if (layer >= self.layers.len or rows == 0) return false;
        const p = self.layers[layer] orelse return false;
        if (p.used == 0) return false;
        try self.ensurePipelines(rows);
        const dims = [4]u32{ rows, @intCast(self.hidden), @intCast(p.used), 0 };
        const z = self.z_scratch.?;

        enc.setPipeline(self.in_pipe.?);
        enc.setBuffer(x_bf16, 0, 0);
        enc.setBuffer(p.gate, 0, 1);
        enc.setBuffer(p.up, 0, 2);
        enc.setBuffer(row_scales, 0, 3);
        enc.setBuffer(z, 0, 4);
        enc.setValue(dims, 5);
        enc.dispatchThreads(mtl.Size.of(p.used * 32, rows, 1), mtl.Size.of(32, 1, 1));
        enc.barrier();

        enc.setPipeline(self.out_pipe.?);
        enc.setBuffer(z, 0, 0);
        enc.setBuffer(p.down, 0, 1);
        enc.setBuffer(y_bf16, 0, 2);
        enc.setValue(dims, 3);
        enc.dispatchThreads(mtl.Size.of(self.hidden, rows, 1), mtl.Size.of(@min(self.hidden, 256), 1, 1));
        return true;
    }
};
