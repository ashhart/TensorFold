//! MOSS-Image runtime LoRAs on Metal, never merged: core.runtime_lora checks adapters; GPU adds per projection.
const std = @import("std");
const mtl = @import("metal");
const sys = @import("sys");
const host = @import("host.zig");
const ks = @import("kernels.zig");
const st = @import("../../core/safetensors.zig");
const rl = @import("../../core/runtime_lora.zig");
const Ref = @import("../../core/qwen_vl/weights.zig").Ref;

/// A request's choice: an adapter's name in the folder and the strength it runs at.
pub const Pick = struct { name: []const u8, scale: f32 };

/// A projection a LoRA may target: dotted name, weight and optional bias on Metal, n out, k in, its stored bytes.
pub const Target = struct { module: []const u8, w: Ref, bias: ?Ref = null, n: usize, k: usize, bytes: []const u8 };

pub fn refKey(r: Ref) u64 {
    return r.buf.gpuAddress() + r.off;
}

/// One projection's factors on Metal: A as bf16 pieces summing to the file's A exactly, B fp32, alpha / rank.
pub const Factor = struct {
    a: mtl.Buffer,
    b: mtl.Buffer,
    rank: usize,
    parts: usize,
    n: usize,
    k: usize,
    scale: f32,
    exact_scale: f64,
};

const Adapter = struct {
    arena: std.heap.ArenaAllocator,
    factors: std.StringArrayHashMapUnmanaged(Factor) = .empty,
    bytes: usize = 0,
    used: u64 = 0,

    fn deinit(ad: *Adapter, gpa: std.mem.Allocator) void {
        for (ad.factors.values()) |f| {
            f.a.deinit();
            f.b.deinit();
        }
        ad.factors.deinit(gpa);
        ad.arena.deinit();
    }
};

pub const Use = struct { f: *const Factor, scale: f32 };

/// A request's LoRA the folder lacks or that fails a check: that request fails alone, the engine keeps serving.
pub const Refusal = error{
    LoraNotFound,
    LoraCacheFull,
    LoraUnreadable,
    LoraKeys,
    LoraMissingFactor,
    LoraModules,
    LoraScaleOverflow,
    BadAlpha,
    BadLoraName,
    BadLoraScale,
    DuplicateFactor,
    EmptyAdapter,
    InexactAdapterFactor,
    InvalidAdapterConfig,
    InvalidAlpha,
    InvalidRank,
    InvalidTargetModules,
    MalformedAdapterName,
    MismatchedTensorShape,
    MissingFactor,
    MissingTargetFactors,
    NonFiniteAdapter,
    TargetModuleNotAllowed,
    UnsupportedAdapterDType,
    UnsupportedAdapterType,
    UnsupportedLoRAVariant,
    UnsupportedTargetModules,
    UntargetedModule,
};

pub fn isRefusal(e: anyerror) bool {
    inline for (@typeInfo(Refusal).error_set.error_names.?) |x| if (e == @field(anyerror, x)) return true;
    return false;
}

fn refusal(e: anyerror) anyerror {
    if (e == error.OutOfMemory or isRefusal(e)) return e;
    return error.LoraUnreadable;
}

fn fp32Scale(v: f64) !f32 {
    const s: f32 = @floatCast(v);
    return if (std.math.isFinite(s)) s else error.LoraScaleOverflow;
}

const max_parts = 3;

fn cut(v: f32) ?[max_parts]u16 {
    var rest = v;
    var out: [max_parts]u16 = @splat(0);
    for (&out) |*p| {
        p.* = @truncate(@as(u32, @bitCast(rest)) >> 16);
        if (p.* & 0x7F80 == 0 and p.* & 0x7F != 0) return null;
        rest -= host.widen(p.*);
    }
    return if (rest == 0) out else null;
}

const Pieces = struct { halves: []u16, parts: usize };

fn pieces(gpa: std.mem.Allocator, values: []const f32) !Pieces {
    const all = try gpa.alloc(u16, max_parts * values.len);
    var parts: usize = 1;
    for (values, 0..) |v, i| {
        const p = cut(v) orelse return error.InexactAdapterFactor;
        for (p, 0..) |h, j| {
            all[j * values.len + i] = h;
            if (h & 0x7FFF != 0) parts = @max(parts, j + 1);
        }
    }
    return .{ .halves = all[0 .. parts * values.len], .parts = parts };
}

/// What cached adapters may hold on the device: $TF_LORA_CACHE_MIB, else 4096 MiB.
pub fn cacheBytes() !usize {
    const count = try sys.environment.value(usize, "TF_LORA_CACHE_MIB", sys.environment.Process.get(.{}, "TF_LORA_CACHE_MIB"), 4096);
    return std.math.mul(usize, count, 1 << 20) catch error.InvalidEnvironment;
}

fn mib(bytes: usize) f64 {
    return @as(f64, @floatFromInt(bytes)) / (1 << 20);
}

fn victim(adapters: []const *Adapter, tick: u64) ?usize {
    var best: ?usize = null;
    for (adapters, 0..) |ad, i| if (ad.used != tick and (best == null or ad.used < adapters[best.?].used)) {
        best = i;
    };
    return best;
}

/// The LoRA folder: $TF_LORA_DIR, else `<checkpoint>/loras`; owned by the caller.
pub fn folder(gpa: std.mem.Allocator, checkpoint: []const u8) ![]u8 {
    if (try sys.environment.path("TF_LORA_DIR", sys.environment.Process.get(.{}, "TF_LORA_DIR"))) |dir| return gpa.dupe(u8, dir);
    return std.fs.path.join(gpa, &.{ checkpoint, "loras" });
}

pub fn validName(name: []const u8) bool {
    if (name.len == 0 or name.len > 128 or name[0] == '.') return false;
    for (name) |c| if (!(std.ascii.isAlphanumeric(c) or c == '.' or c == '_' or c == '-')) return false;
    return true;
}

const prefixes = [_][]const u8{ "model.diffusion_model.", "diffusion_model.", "base_model.model.", "transformer.", "lora_unet_", "lora_transformer_" };
const Side = enum { a, b, alpha };
const suffixes = [_]struct { []const u8, Side }{
    .{ ".lora_down.weight", .a }, .{ ".lora_up.weight", .b },        .{ ".lora_A.weight", .a },
    .{ ".lora_B.weight", .b },    .{ ".lora_A.default.weight", .a }, .{ ".lora_B.default.weight", .b },
    .{ ".alpha", .alpha },
};

fn split(name: []const u8) ?struct { module: []const u8, side: Side } {
    var rest = name;
    strip: while (true) {
        for (prefixes) |p| if (std.mem.startsWith(u8, rest, p)) {
            rest = rest[p.len..];
            continue :strip;
        };
        break;
    }
    for (suffixes) |s| if (std.mem.endsWith(u8, rest, s[0])) return .{ .module = rest[0 .. rest.len - s[0].len], .side = s[1] };
    return null;
}

fn scalar(t: st.Tensor) !f64 {
    if (t.numel() != 1) return error.BadAlpha;
    return switch (t.dtype) {
        .f32 => @as(f32, @bitCast(std.mem.readInt(u32, t.bytes[0..4], .little))),
        .bf16 => host.widen(std.mem.readInt(u16, t.bytes[0..2], .little)),
        .f16 => @as(f16, @bitCast(std.mem.readInt(u16, t.bytes[0..2], .little))),
        else => error.BadAlpha,
    };
}

fn readFile(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, name: []const u8, base: rl.BaseIdentity, shapes: []const rl.Target, targets: *const std.StringHashMapUnmanaged(Target)) !rl.Prepared {
    var scratch: std.heap.ArenaAllocator = .init(gpa);
    defer scratch.deinit();
    const a = scratch.allocator();
    var path = try std.fs.path.join(a, &.{ dir, name, "adapter_model.safetensors" });
    const peft_config: ?[]const u8 = std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(a, &.{ dir, name, "adapter_config.json" }), a, .limited(1 << 26)) catch |e| switch (e) {
        error.FileNotFound, error.NotDir => null,
        else => return e,
    };
    if (peft_config == null) path = try std.fmt.allocPrint(a, "{s}/{s}.safetensors", .{ dir, name });
    var file = st.File.open(gpa, io, path) catch |e| {
        std.log.err("lora {s}: cannot open {s} ({s})", .{ name, path, @errorName(e) });
        return error.LoraNotFound;
    };
    defer file.close(io);

    const named = try a.alloc(rl.NamedTensor, file.names.count());
    var count: usize = 0;
    var rank: ?usize = null;
    var alpha: ?f64 = null;
    var mixed = false;
    var downs: usize = 0;
    var alphas: usize = 0;
    var missed: usize = 0;
    for (file.names.keys()) |key| {
        const sp = split(key) orelse {
            std.log.err("lora {s}: {s} is not a LoRA factor (lora_down/lora_up/alpha or lora_A/lora_B)", .{ name, key });
            return error.LoraKeys;
        };
        const t = targets.get(sp.module) orelse {
            if (missed < 4) std.log.err("lora {s}: {s} names no projection of this transformer", .{ name, sp.module });
            missed += 1;
            continue;
        };
        const tensor = file.get(key).?;
        switch (sp.side) {
            .alpha => {
                const v = try scalar(tensor);
                if (alpha) |was| mixed = mixed or was != v else alpha = v;
                alphas += 1;
                continue;
            },
            .a => {
                downs += 1;
                if (tensor.rank == 2) {
                    if (rank) |was| mixed = mixed or was != tensor.dim(0) else rank = tensor.dim(0);
                }
            },
            .b => {},
        }
        const side = if (sp.side == .a) "lora_A" else "lora_B";
        named[count] = .{ .name = try std.fmt.allocPrint(a, "base_model.model.{s}.{s}.weight", .{ t.module, side }), .tensor = tensor };
        count += 1;
    }
    if (missed > 0) {
        std.log.err("lora {s}: {d} of its tensors match no projection here (a LoRA for another model?)", .{ name, missed });
        return error.LoraModules;
    }
    var synth: []const u8 = undefined;
    const cfg: rl.Config = if (peft_config) |text| rl.parseConfig(a, text) catch |e| {
        std.log.err("lora {s}: adapter_config.json refused ({s})", .{ name, @errorName(e) });
        return e;
    } else blk: {
        if (mixed or (alphas != 0 and alphas != downs)) {
            std.log.err("lora {s}: its modules differ in rank or alpha; one of each is what this engine reads", .{name});
            return error.UnsupportedLoRAVariant;
        }
        const r = rank orelse return error.LoraMissingFactor;
        if (alpha == null) std.log.info("lora {s}: no alpha and no adapter_config.json, so alpha = rank (scale 1)", .{name});
        const al = alpha orelse @as(f64, @floatFromInt(r));
        synth = try std.fmt.allocPrint(a, "{{\"peft_type\":\"LORA\",\"r\":{d},\"lora_alpha\":{d}}}", .{ r, al });
        break :blk .{ .rank = r, .alpha = al, .scale = al / @as(f64, @floatFromInt(r)) };
    };
    const id = rl.AdapterIdentity.fromBytes(peft_config orelse synth, file.map.memory);
    return rl.prepare(gpa, base, id, cfg, named[0..count], shapes) catch |e| {
        std.log.err("lora {s}: runtime_lora rejected it ({s})", .{ name, @errorName(e) });
        return e;
    };
}

const sample_bytes = 4096;

fn baseIdentity(shapes: []const rl.Target, targets: *const std.StringHashMapUnmanaged(Target)) rl.BaseIdentity {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update("tensorfold.moss_image.projections.v2\x00");
    for (shapes) |s| {
        const bytes = targets.get(s.module).?.bytes;
        var w: [24]u8 = undefined;
        std.mem.writeInt(u64, w[0..8], s.n, .little);
        std.mem.writeInt(u64, w[8..16], s.k, .little);
        std.mem.writeInt(u64, w[16..24], bytes.len, .little);
        h.update(s.module);
        h.update("\x00BF16\x00");
        h.update(&w);
        const n = @min(sample_bytes, bytes.len);
        h.update(bytes[0..n]);
        h.update(bytes[bytes.len - n ..]);
    }
    return rl.BaseIdentity.fromDigest(h.finalResult());
}

pub const Bank = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    device: mtl.Device,
    dir: []const u8,
    adapters: std.StringArrayHashMapUnmanaged(*Adapter) = .empty,
    cap: usize,
    held: usize = 0,
    tick: u64 = 0,
    active: std.AutoHashMapUnmanaged(u64, std.ArrayList(Use)) = .empty,
    picked: std.ArrayList(Pick) = .empty,
    low: ?mtl.Buffer = null,
    low_cap: usize = 0,
    sums: ?mtl.Buffer = null,
    sums_cap: usize = 0,
    shapes: []rl.Target = &.{},
    base: rl.BaseIdentity = undefined,

    pub fn init(gpa: std.mem.Allocator, io: std.Io, device: mtl.Device, dir: []const u8, targets: *const std.StringHashMapUnmanaged(Target)) !*Bank {
        const b = try gpa.create(Bank);
        errdefer gpa.destroy(b);
        b.* = .{ .gpa = gpa, .io = io, .device = device, .dir = try gpa.dupe(u8, dir), .cap = try cacheBytes() };
        errdefer gpa.free(b.dir);
        try b.layout(targets);
        std.log.info("loras: from {s}", .{dir});
        return b;
    }

    pub fn deinit(b: *Bank) void {
        b.clearActive();
        b.active.deinit(b.gpa);
        b.clearPicked();
        b.picked.deinit(b.gpa);
        for (b.adapters.keys(), b.adapters.values()) |k, ad| {
            ad.deinit(b.gpa);
            b.gpa.destroy(ad);
            b.gpa.free(k);
        }
        b.adapters.deinit(b.gpa);
        if (b.low) |l| l.deinit();
        if (b.sums) |s| s.deinit();
        b.gpa.free(b.shapes);
        b.gpa.free(b.dir);
        b.gpa.destroy(b);
    }

    fn fewer(_: void, x: rl.Target, y: rl.Target) bool {
        return std.mem.order(u8, x.module, y.module) == .lt;
    }

    fn layout(b: *Bank, targets: *const std.StringHashMapUnmanaged(Target)) !void {
        var list: std.ArrayList(rl.Target) = .empty;
        errdefer list.deinit(b.gpa);
        var it = targets.iterator();
        while (it.next()) |e| if (std.mem.eql(u8, e.key_ptr.*, e.value_ptr.module))
            try list.append(b.gpa, .{ .module = e.value_ptr.module, .n = e.value_ptr.n, .k = e.value_ptr.k, .storage = .{ .dense = .bf16 } });
        b.shapes = try list.toOwnedSlice(b.gpa);
        std.mem.sort(rl.Target, b.shapes, {}, fewer);
        b.base = baseIdentity(b.shapes, targets);
    }

    fn clearActive(b: *Bank) void {
        var it = b.active.valueIterator();
        while (it.next()) |l| l.deinit(b.gpa);
        b.active.clearRetainingCapacity();
    }

    fn clearPicked(b: *Bank) void {
        for (b.picked.items) |p| b.gpa.free(p.name);
        b.picked.clearRetainingCapacity();
    }

    fn same(b: *const Bank, picks: []const Pick) bool {
        if (picks.len != b.picked.items.len) return false;
        for (picks, b.picked.items) |p, q| if (p.scale != q.scale or !std.mem.eql(u8, p.name, q.name)) return false;
        return true;
    }

    pub fn select(b: *Bank, picks: []const Pick, targets: *const std.StringHashMapUnmanaged(Target)) !void {
        if (b.same(picks)) return;
        b.tick += 1;
        b.clearActive();
        b.clearPicked();
        errdefer {
            b.clearActive();
            b.clearPicked();
        }
        for (picks) |p| {
            if (!validName(p.name)) return error.BadLoraName;
            if (!std.math.isFinite(p.scale)) return error.BadLoraScale;
            const ad = try b.adapter(p.name, targets);
            if (p.scale != 0) for (ad.factors.keys(), ad.factors.values()) |module, *f| {
                const t = targets.get(module) orelse return error.LoraModules;
                const got = try b.active.getOrPut(b.gpa, refKey(t.w));
                if (!got.found_existing) got.value_ptr.* = .empty;
                const scale = try fp32Scale(@as(f64, f.scale) * p.scale);
                try got.value_ptr.append(b.gpa, .{ .f = f, .scale = scale });
            };
            try b.picked.append(b.gpa, .{ .name = try b.gpa.dupe(u8, p.name), .scale = p.scale });
        }
    }

    pub fn uses(b: *const Bank, w: Ref) ?[]const Use {
        const l = b.active.getPtr(refKey(w)) orelse return null;
        return l.items;
    }

    pub fn ensureScratch(b: *Bank, rows: usize, max_n: usize) !void {
        if (b.active.count() == 0) return;
        var max_r: usize = 1;
        var it = b.active.valueIterator();
        while (it.next()) |l| for (l.items) |u| {
            max_r = @max(max_r, u.f.rank);
        };
        try b.grow(&b.sums, &b.sums_cap, rows * max_n * 4);
        try b.grow(&b.low, &b.low_cap, rows * max_r * 4);
    }

    pub fn sumsRef(b: *const Bank) Ref {
        return .{ .buf = b.sums.?, .off = 0 };
    }

    pub fn add(b: *const Bank, k: *const ks.Kernels, e: mtl.ComputeEncoder, list: []const Use, x: Ref, sum: Ref, rows: usize, n: usize, dim_k: usize) void {
        const low: Ref = .{ .buf = b.low.?, .off = 0 };
        for (list) |u| {
            const r = u.f.rank;
            const piece_bytes = r * dim_k * 2;
            for (0..u.f.parts) |p| {
                k.loraA(e, x, .{ .buf = u.f.a, .off = p * piece_bytes }, low, rows, r, dim_k, p > 0);
            }
            k.loraB(e, low, .{ .buf = u.f.b, .off = 0 }, sum, rows, n, r, u.scale);
        }
    }

    fn grow(b: *Bank, slot: *?mtl.Buffer, cap: *usize, need: usize) !void {
        if (cap.* >= need) return;
        const buf = try b.device.buffer(need, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
        if (slot.*) |old| old.deinit();
        slot.* = buf;
        cap.* = need;
    }

    fn upload(b: *Bank, bytes: []const u8) !mtl.Buffer {
        const buf = try b.device.buffer(bytes.len, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
        @memcpy(buf.contents()[0..bytes.len], bytes);
        return buf;
    }

    fn adapter(b: *Bank, name: []const u8, targets: *const std.StringHashMapUnmanaged(Target)) !*Adapter {
        if (b.adapters.get(name)) |ad| {
            ad.used = b.tick;
            return ad;
        }
        const started = mtl.clock.seconds();
        var prepared = readFile(b.gpa, b.io, b.dir, name, b.base, b.shapes, targets) catch |e| {
            const r = refusal(e);
            if (r != e) std.log.err("lora {s}: cannot be read ({s})", .{ name, @errorName(e) });
            return r;
        };
        defer prepared.deinit();
        var staging: std.heap.ArenaAllocator = .init(b.gpa);
        defer staging.deinit();
        const staged = try staging.allocator().alloc(Pieces, prepared.overlays.len);
        var need: usize = 0;
        for (prepared.overlays, staged) |o, *p| {
            _ = fp32Scale(o.scale) catch |e| {
                std.log.err("lora {s}: alpha / rank = {e} is past fp32's range", .{ name, o.scale });
                return e;
            };
            p.* = pieces(staging.allocator(), o.a) catch |e| {
                if (e == error.InexactAdapterFactor) std.log.err("lora {s}: {s} has an A value whose bf16 pieces would be subnormal", .{ name, o.module });
                return e;
            };
            need += p.halves.len * 2 + o.b.len * 4;
        }
        try b.makeRoom(name, need);
        const ad = try b.gpa.create(Adapter);
        errdefer b.gpa.destroy(ad);
        ad.* = .{ .arena = .init(b.gpa), .used = b.tick };
        errdefer ad.deinit(b.gpa);
        for (prepared.overlays, staged) |o, p| {
            const da = try b.upload(std.mem.sliceAsBytes(p.halves));
            errdefer da.deinit();
            const db = try b.upload(std.mem.sliceAsBytes(o.b));
            errdefer db.deinit();
            try ad.factors.put(b.gpa, try ad.arena.allocator().dupe(u8, o.module), .{ .a = da, .b = db, .rank = o.rank, .parts = p.parts, .n = o.n, .k = o.k, .scale = try fp32Scale(o.scale), .exact_scale = o.scale });
            ad.bytes += p.halves.len * 2 + o.b.len * 4;
        }
        std.log.info("lora {s}: {d} projections, rank {d}, scale {d}, {d} MiB on Metal, {d:.2} s (overlay key {x})", .{ name, ad.factors.count(), prepared.rank, prepared.scale, ad.bytes >> 20, mtl.clock.seconds() - started, prepared.cache_key.digest[0..6] });
        const key = try b.gpa.dupe(u8, name);
        errdefer b.gpa.free(key);
        try b.adapters.put(b.gpa, key, ad);
        b.held += ad.bytes;
        return ad;
    }

    fn makeRoom(b: *Bank, name: []const u8, need: usize) !void {
        while (b.held + need > b.cap) {
            const i = victim(b.adapters.values(), b.tick) orelse {
                std.log.err("lora {s}: needs {d:.1} MiB; with this request's other LoRAs ({d:.1} MiB) that passes TF_LORA_CACHE_MIB ({d:.1} MiB)", .{ name, mib(need), mib(b.held), mib(b.cap) });
                return error.LoraCacheFull;
            };
            const key = b.adapters.keys()[i];
            const ad = b.adapters.values()[i];
            b.held -= ad.bytes;
            ad.deinit(b.gpa);
            b.gpa.destroy(ad);
            b.gpa.free(key);
            b.adapters.swapRemoveAt(i);
        }
    }
};

test "metal_lora host checks: names, key splitting, exact bf16 pieces, scale overflow and refusals" {
    try std.testing.expect(validName("style_v1-a.safetensors"));
    try std.testing.expect(!validName("") and !validName(".hidden") and !validName("../escape") and !validName("a/b"));
    const sp1 = split("model.diffusion_model.layers.0.proj.q.lora_down.weight").?;
    try std.testing.expectEqualStrings("layers.0.proj.q", sp1.module);
    try std.testing.expectEqual(Side.a, sp1.side);
    const sp2 = split("base_model.model.transformer.layers.1.proj.o.lora_B.default.weight").?;
    try std.testing.expectEqualStrings("layers.1.proj.o", sp2.module);
    try std.testing.expectEqual(Side.b, sp2.side);
    const sp3 = split("diffusion_model.layers.2.proj.v.alpha").?;
    try std.testing.expectEqualStrings("layers.2.proj.v", sp3.module);
    try std.testing.expectEqual(Side.alpha, sp3.side);
    try std.testing.expect(split("layers.0.proj.q.weight") == null);
    const vals = [_]f32{ 0.0, 1.5, -0.33333334, 123.45679 };
    const p = try pieces(std.testing.allocator, &vals);
    defer std.testing.allocator.free(p.halves.ptr[0 .. max_parts * vals.len]);
    try std.testing.expect(p.parts >= 2 and p.parts <= max_parts);
    for (vals, 0..) |v, i| {
        var sum: f32 = 0;
        for (0..p.parts) |j| sum += host.widen(p.halves[j * vals.len + i]);
        try std.testing.expectEqual(v, sum);
    }
    try std.testing.expect(cut(@as(f32, @bitCast(@as(u32, 0x0001_0000)))) == null);
    try std.testing.expectEqual(@as(f32, 2.0), try fp32Scale(2.0));
    try std.testing.expectError(error.LoraScaleOverflow, fp32Scale(1e300));
    try std.testing.expect(isRefusal(error.LoraNotFound) and isRefusal(error.LoraCacheFull));
    try std.testing.expect(!isRefusal(error.OutOfMemory));
}
