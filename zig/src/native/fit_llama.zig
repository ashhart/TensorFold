//! Llama on Metal priced by its own load: the shards' data, the two scratch frames, each stream's caches, its ceiling.
const std = @import("std");
const core = @import("tensorfold");
const fl = core.llama;
const kv_pool = core.kv_pool;
const fit_contract = core.fit_contract;
const Config = fl.config.Config;

/// The model types native/metal.zig opens with the Llama engine.
pub const model_types = [_][]const u8{ "llama", "mistral", "qwen2", "nanbeige" };

/// One load's costs beside its streams: what native/llama.zig charges before it admits a window and streams.
pub const Quote = struct {
    config: Config,
    scratch: u64,

    pub fn init(c: Config) Quote {
        return .{ .config = c, .scratch = fl.state.scratchBytes(&c, fl.state.batch_rows) + fl.state.scratchBytes(&c, fl.state.promptRows(&c)) };
    }

    /// What kv_pool's plan needs for `streams` streams of a `context` window: the first whole, each other a page more.
    pub fn streamBytes(q: *const Quote, context: u32, streams: u32) error{MemoryAccountingOverflow}!u64 {
        const l = layout(fl.state.cacheBytes(&q.config, @as(usize, context) + 1));
        const each = std.math.add(u64, l.fixed_bytes, (1 + @as(u64, l.runPages())) * l.pageBytes()) catch return error.MemoryAccountingOverflow;
        const rest = std.math.mul(u64, each, streams -| 1) catch return error.MemoryAccountingOverflow;
        return std.math.add(u64, l.fixed_bytes, rest) catch error.MemoryAccountingOverflow;
    }

    fn extra(ctx: *const anyopaque, context: u32, streams: u32) error{MemoryAccountingOverflow}!u64 {
        const q: *const Quote = @ptrCast(@alignCast(ctx));
        return std.math.add(u64, q.scratch, try q.streamBytes(context, streams)) catch error.MemoryAccountingOverflow;
    }
};

/// metal_admit.layout: a stream's caches are all fixed, and a one-byte page keeps kv_pool's arithmetic whole.
pub fn layout(stream_bytes: u64) kv_pool.Layout {
    return .{ .fixed_bytes = stream_bytes, .token_bytes = 1, .page_tokens = 1, .snap_bytes = 0 };
}

/// The family for a qualified checkpoint: `weights` its shards' data, `load_limit` budget.caches(ram, set, text, 0).
pub fn price(a: std.mem.Allocator, c: Config, weights: u64, load_limit: u64, checkpoint: [32]u8) !fit_contract.Family {
    const q = try a.create(Quote);
    q.* = .init(c);
    const trained: u32 = @intCast(@min(c.context, fl.state.max_capacity));
    const windows = std.math.divCeil(u32, trained, 256) catch unreachable;
    const streams: u32 = @intCast(std.math.clamp(core.low_memory_plan.max_cells / windows, 1, 64));
    var id: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash("llama-metal-load-v1", &id, .{});
    return .{
        .name = "Llama Metal",
        .limits = .{ .trained_context = trained, .default_context = trained, .max_streams = streams, .cache_target = 1 << 30, .cache_floor = 0 },
        .load_limit = load_limit,
        .costs = .{ .model = .{
            .checkpoint = checkpoint,
            .weight_bytes = weights,
            .max_context = trained,
            .max_streams = streams,
            .kv = .{},
            .extra = .{ .id = id, .ctx = q, .device = Quote.extra },
        }, .placements = try a.dupe(core.low_memory_plan.Placement, &.{.{ .name = "resident", .checkpoint = checkpoint, .target = .{ .device = weights } }}) },
    };
}

/// What the loader holds of `dir`: every shard file's whole data section, as checkpoint addFile maps it with no prefix.
pub fn resident(a: std.mem.Allocator, io: std.Io, dir: []const u8) !u64 {
    const files = try core.checkpoint_host.shardFiles(a, io, dir);
    defer core.checkpoint_host.freeShardFiles(a, files);
    var total: u64 = 0;
    for (files) |path| {
        const file = try std.Io.Dir.cwd().openFile(io, path, .{});
        defer file.close(io);
        const size = try file.length(io);
        var head: [8]u8 = undefined;
        if (size < 8 or try file.readPositionalAll(io, &head, 0) != 8) return error.BadSafetensors;
        total += size - 8 - try core.safetensors.headerSize(std.mem.readInt(u64, &head, .little), size);
    }
    return total;
}

fn unpriced(meta: core.fit_checkpoint.Metadata, detail: []const u8) fit_contract.Family {
    return fit_contract.unpriced("Llama Metal", meta.trained_context, detail);
}

/// A Llama checkpoint on this Mac priced from its config, shard headers, RAM and working set; null for other families.
pub fn family(a: std.mem.Allocator, io: std.Io, dir: []const u8, meta: core.fit_checkpoint.Metadata) !?fit_contract.Family {
    for (model_types) |t| {
        if (std.mem.eql(u8, meta.model_type, t)) break;
    } else return null;
    const c = Config.read(a, io, dir) catch |err| {
        if (err == error.OutOfMemory) return err;
        return unpriced(meta, try std.fmt.allocPrint(a, "the native Llama engine cannot load this checkpoint ({s})", .{@errorName(err)}));
    };
    if ((try c.qualification()).role != .served) return unpriced(meta, "a drafter-only Llama checkpoint is not served");
    if (c.weights == .tfq5) return unpriced(meta, "TFQ5 Llama: the .tffp5 store's device bytes are known only after its load");
    const M = @import("metal");
    const pool = M.objc.Pool.push();
    defer pool.pop();
    const device = M.Device.init() catch return unpriced(meta, "no Metal device");
    defer device.deinit();
    if (!c.row_prompts and !fl.contracts.available(device)) return unpriced(meta, "this Llama's prompt path needs Metal 4 tensor units (an M5 or later)");
    var ram: u64 = 0;
    var len: usize = @sizeOf(u64);
    if (std.c.sysctlbyname("hw.memsize", &ram, &len, null, 0) != 0) ram = 0;
    const text: ?[]const u8 = if (std.c.getenv("LLAMA_LOAD_LIMIT_GB")) |v| std.mem.span(v) else null;
    const limit = fl.budget.caches(ram, device.maxWorkingSet(), text, 0) catch
        return unpriced(meta, "LLAMA_LOAD_LIMIT_GB is not a load limit: give a number of GB above 0 and at most this Mac's RAM");
    return try price(a, c, try resident(a, io, dir), limit, meta.identity);
}
