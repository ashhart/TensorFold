//! Connect rank liveness before resolving page settings or constructing the engine.
const std = @import("std");

/// Every rank resolves its page mode within the same watched failure boundary as engine construction.
pub fn open(io: std.Io, p: anytype, text: ?[]const u8, initial: anytype, watch: anytype, args: anytype, comptime after: anytype, comptime report: anytype) @typeInfo(@TypeOf(after)).@"fn".return_type.? {
    if (p.world > 1) try watch.start(io, p.rank, p.world);
    return resolved(p, text, initial, args, after, report) catch |err| {
        watch.fail(@errorName(err));
        return err;
    };
}

fn resolved(p: anytype, text: ?[]const u8, initial: anytype, args: anytype, comptime after: anytype, comptime report: anytype) @typeInfo(@TypeOf(after)).@"fn".return_type.? {
    var settings = initial;
    settings.pages = try paging(text, p.world, settings.kv8);
    settings.kv_split = try splitting(settings.kv_split, p.world, settings.pages, settings.kv_host != 0);
    report(args, Report{ .text = text, .rank = p.rank, .world = p.world, .kv8 = settings.kv8, .kvt = settings.kvt, .pages = settings.pages });
    return after(args, settings);
}

pub fn log(_: anytype, selection: Report) void {
    std.log.info("glm kv selection: {f}", .{selection});
}

/// A configuration selection, before construction; the resolved boolean is the one passed to the engine.
pub const Report = struct {
    text: ?[]const u8,
    rank: usize,
    world: usize,
    kv8: bool,
    kvt: bool = false,
    pages: bool,

    pub fn format(r: Report, writer: *std.Io.Writer) !void {
        const v = r.text orelse "auto";
        const mode = if (std.mem.eql(u8, v, "auto")) "auto" else if (std.mem.eql(u8, v, "off") or std.mem.eql(u8, v, "0")) "off" else "on";
        try writer.print("{s}; TF_KV_PAGES={s} ({s}); rank {d} of {d}; cache {s}", .{
            if (r.pages) "pool pages" else "window per stream",
            mode,
            if (r.text == null) "default" else "env",
            r.rank,
            r.world,
            if (r.kv8) "fp8" else if (r.kvt) "tfq4.5" else "bf16",
        });
    }
};

/// TF_KV_PAGES as `open` takes it: empty or whitespace-only text is unset, so `auto`.
pub fn pagesText() ?[:0]const u8 {
    return @import("core").profile.given(.TF_KV_PAGES);
}

/// TF_GLM_KV_SPLIT at `world` ranks: refused at one rank (first: auto pages are off there), off pages, host pages.
pub fn splitting(on: bool, world: usize, pages: bool, host: bool) !bool {
    if (!on) return false;
    if (world < 2) return error.KvSplitNeedsRanks;
    if (!pages) return error.KvSplitNeedsPages;
    if (host) return error.KvSplitOnHost;
    return true;
}

/// TF_GLM_KV_SPLIT with TF_KV_SHARE is refused: the shared store's pages would be of any owner's class.
pub fn sharing(split: bool, share: usize) !void {
    if (split and share > 0) return error.KvSplitShare;
}

/// TF_KV_PAGES: auto pages bf16 from 2+ ranks and keeps FP8 windows; on/1/all pages either format; others fail.
pub fn paging(text: ?[]const u8, world: usize, kv8: bool) !bool {
    const v = text orelse "auto";
    if (std.mem.eql(u8, v, "auto")) return world >= 2 and !kv8;
    if (std.mem.eql(u8, v, "0") or std.mem.eql(u8, v, "off")) return false;
    for ([_][]const u8{ "on", "1", "all" }) |on| if (std.mem.eql(u8, v, on)) return true;
    return error.BadKvPages; // refused on every rank by name, not read as on
}

/// TF_GLM_KV_SPLIT's refusals in the server's words (`cuda_native.explain` asks here for the errors it does not name).
pub fn explain(err: anyerror) ?[]const u8 {
    return switch (err) {
        error.KvSplitNeedsRanks => "TF_GLM_KV_SPLIT splits rows over ranks: it needs TF_GLM_WORLD 2 or more",
        error.KvSplitNeedsPages => "TF_GLM_KV_SPLIT needs KV pages: unset TF_KV_PAGES or set it to auto or on (fp8 KV keeps windows)",
        error.KvSplitOnHost => "TF_GLM_KV_SPLIT keeps the KV pages on the device: unset TF_GLM_KV_HOST",
        error.KvSplitShare => "TF_GLM_KV_SPLIT books each stream's pages from its owner's class, and TF_KV_SHARE's pages come from any: unset one",
        error.ClassTooSmall => "TF_GLM_KV_SPLIT: one owner class of the KV pages holds less than one stream's window (the log gives the numbers): lower --context, raise --parallel, or serve without TF_GLM_KV_SPLIT",
        error.KvRanksNeedFullGlm => "TF_GLM_KV_RANKS puts full GLM's latent rows (576 values, an index key a row) over its ranks: unset it for other models",
        error.KvRanksAlone => "TF_GLM_KV_RANKS needs TF_KV_PAGES=0, TF_GLM_PROMPT_PAIR=0 and --prompt-cache-gib 0, and no --kv-cache fp8, TF_GLM_KV_SPLIT, TF_GLM_KV_HOST or TF_GLM_GRAPHS",
        error.KvRanksOneStream => "TF_GLM_KV_RANKS serves one stream for now: leave --parallel out, or give --parallel 1",
        error.KvRanksLists, error.KvRanksTooFar => "TF_GLM_KV_RANKS lost track of a window's rows: unset it, and report this",
        error.KvtNeedsFullGlm => "TF_GLM_KV4 stores full GLM's latent rows (512 values and 64 roped ones, an index key a row): unset it for other models",
        error.KvtNeedsRanks => "TF_GLM_KV4=tfq4.5 stores rows over the ranks: set TF_GLM_KV_RANKS=1 too",
        error.KvRanksKeepNoStates => "TF_GLM_KV_RANKS keeps no prompt states yet: serve with --prompt-cache-gib 0",
        error.ResidueMismatch => "a rank was sent a KV page of another owner's class (a bug: the ranks' books disagree)",
        error.BadClasses => "the KV pages do not split into the owner classes (a multiple of the ranks, at most 16)",
        else => null,
    };
}
