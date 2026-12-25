//! Chunk-pipelined TP reduce plan: elements cut into aligned chunks, each received, reduced, then published.
const std = @import("std");

pub const Error = error{ InvalidWorld, InvalidAlign, InvalidChunk, TooFewSlots, TooLarge };

/// Element types a rank sends and the reduce publishes; sums are fp32 either way.
pub const Elem = enum {
    f32,
    bf16,

    pub fn size(e: Elem) u32 {
        return if (e == .f32) 4 else 2;
    }
};

/// The tensor-parallel worlds the plan takes.
pub const worlds = [_]u8{ 2, 4, 8 };
/// Pipeline stages a chunk passes, one step each: receive, reduce in rank order, publish.
pub const stages = 3;
/// The largest chunk alignment the plan accepts.
pub const max_align = 4096;

pub const Config = struct {
    elems: u64, // elements every rank holds and the reduce publishes
    elem: Elem = .f32,
    world: u8,
    chunk_bytes: u64, // bytes a chunk, a multiple of align_bytes; the last chunk may be shorter
    align_bytes: u32 = 64, // every chunk starts this aligned from the buffer's start
    slots: u32 = stages, // chunk buffers in flight: arrivals run up to slots chunks ahead of publishing
};

/// One chunk: elements first..first+elems-1, at bytes offset..offset+bytes-1 of each rank and the output.
pub const Chunk = struct { index: u32, first: u64, elems: u64, offset: u64, bytes: u64 };

/// What one pipeline step does: the chunk it receives, the chunk it reduces and the chunk it publishes.
pub const Step = struct { receive: ?u32 = null, reduce: ?u32 = null, publish: ?u32 = null };

pub const Schedule = struct {
    cfg: Config,
    chunk_elems: u64,
    chunks: u32,

    pub fn init(cfg: Config) Error!Schedule {
        if (std.mem.indexOfScalar(u8, &worlds, cfg.world) == null) return error.InvalidWorld;
        const a = cfg.align_bytes;
        if (a < cfg.elem.size() or a > max_align or !std.math.isPowerOfTwo(a)) return error.InvalidAlign;
        if (cfg.chunk_bytes < a or cfg.chunk_bytes % a != 0) return error.InvalidChunk;
        if (cfg.slots < stages) return error.TooFewSlots;
        if (cfg.elems > std.math.maxInt(u64) / 8) return error.TooLarge;
        const per = cfg.chunk_bytes / cfg.elem.size();
        const count = (cfg.elems + per - 1) / per;
        if (count > std.math.maxInt(u32)) return error.TooLarge;
        return .{ .cfg = cfg, .chunk_elems = per, .chunks = @intCast(count) };
    }

    /// Chunk i's elements and bytes; only the last chunk is short.
    pub fn chunk(s: Schedule, i: u32) Chunk {
        std.debug.assert(i < s.chunks);
        const first = @as(u64, i) * s.chunk_elems;
        const elems = @min(s.chunk_elems, s.cfg.elems - first);
        const size = s.cfg.elem.size();
        return .{ .index = i, .first = first, .elems = elems, .offset = first * size, .bytes = elems * size };
    }

    /// The chunk holding element e.
    pub fn chunkOf(s: Schedule, e: u64) u32 {
        std.debug.assert(e < s.cfg.elems);
        return @intCast(e / s.chunk_elems);
    }

    /// Steps the whole pipeline takes: one per chunk, plus the steps the last chunk needs to drain.
    pub fn steps(s: Schedule) u32 {
        return if (s.chunks == 0) 0 else s.chunks + stages - 1;
    }

    /// Step t receives chunk t, reduces chunk t-1 and publishes chunk t-2, where those exist.
    pub fn step(s: Schedule, t: u32) Step {
        std.debug.assert(t < s.steps());
        var out: Step = .{};
        if (t < s.chunks) out.receive = t;
        if (t >= 1 and t - 1 < s.chunks) out.reduce = t - 1;
        if (t >= 2 and t - 2 < s.chunks) out.publish = t - 2;
        return out;
    }

    /// The buffer slot chunk i uses; chunks less than slots apart never share one.
    pub fn slotOf(s: Schedule, i: u32) u32 {
        return i % s.cfg.slots;
    }

    /// Bytes of one rank's chunk buffer, the largest chunk.
    pub fn chunkBytes(s: Schedule) u64 {
        return @min(s.chunk_elems, s.cfg.elems) * s.cfg.elem.size();
    }

    /// Staging bytes the whole pipeline holds at most: every slot, every rank's chunk.
    pub fn stagingBytes(s: Schedule) u64 {
        return @as(u64, s.cfg.slots) * s.cfg.world * s.chunkBytes();
    }

    /// Bytes of every rank's input and of the output.
    pub fn tensorBytes(s: Schedule) u64 {
        return s.cfg.elems * s.cfg.elem.size();
    }
};
