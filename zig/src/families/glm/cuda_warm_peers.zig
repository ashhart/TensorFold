//! Connect GLM's explicit prompt-exchange peers before weights consume the registration budget.
const std = @import("std");
const cuda = @import("cuda");
const deadline = @import("cuda_warm_deadline.zig");

pub const bytes = 4 << 20;

/// What the exchange uses: every peer's send/receive (split), the neighbours' (ring), or all-gathers alone (gather).
pub const Peers = enum {
    every,
    neighbours,
    gather,

    /// bi's two directions are the send and the receive this posts with each neighbour, so it warms as ring.
    pub fn of(split: bool, ring: bool) Peers {
        return if (!split) .gather else if (ring) .neighbours else .every;
    }
};

/// A rank's start before the weights: TF_GLM_LINK_GRAPHS's links (a refusal shows the text it had), then the warm-up.
pub fn start(io: std.Io, d: *const cuda.Driver, g: *cuda.tp_group.Group, peers: Peers, diag: *const cuda.p2p_report.Session) !void {
    var why: []const u8 = "";
    const value = @import("sys").environment.rawText("TF_GLM_LINK_GRAPHS");
    openLinks(io, d, g, peers, value, &why) catch |err| {
        if (why.len > 0) std.log.err("TF_GLM_LINK_GRAPHS=\"{f}\": {s}", .{ std.zig.fmtString(value orelse ""), why });
        return err;
    };
    try warm(io, d, g, peers, diag);
}

const malformed = "expected two NCCL graph files, the previous link's then the next one's (prev.xml,next.xml)";

/// TF_GLM_LINK_GRAPHS (`value`), each link's NCCL graph, on a ring of four: its links (ring_links), every rank or none.
pub fn openLinks(io: std.Io, d: *const cuda.Driver, g: *cuda.tp_group.Group, peers: Peers, value: ?[]const u8, problem: *[]const u8) !void {
    const parsed = graphs(value);
    const named = parsed catch null;
    if (peers != .neighbours or g.world != 4) {
        _ = parsed catch |err| {
            problem.* = malformed;
            return err;
        };
        if (named == null) return;
        problem.* = "links carry TF_GLM_PREFILL_REDUCE=ring or bi on four ranks";
        return error.LinkGraphsUnused;
    }
    // a rank that can't use its own text or files still votes (unfit), so every rank refuses before any split
    const local = localOf(io, parsed, problem);
    g.links = cuda.ring_links.open(&g.lib, d, g.comm, g.rank, g.world, named, local) catch |err| {
        _ = parsed catch |own| return own;
        if (err == error.LinkGraphsDiffer) problem.* = "set on some ranks only; every rank or none";
        if (err == error.GraphPathTooLong) problem.* = "a link file's path or NCCL_GRAPH_FILE is 512 bytes or longer";
        if (err == error.LinkGraphsUnfit and local == .fit) problem.* = "another rank can't use its TF_GLM_LINK_GRAPHS or link files";
        return err;
    };
}

/// This rank's vote from its TF_GLM_LINK_GRAPHS (`parsed`): none, files that fit, or a text or files it can't use.
pub fn localOf(io: std.Io, parsed: error{LinkGraphs}!?[2][]const u8, problem: *[]const u8) cuda.ring_links.Local {
    const named = parsed catch {
        problem.* = malformed;
        return .unfit;
    };
    const n = named orelse return .none;
    return if (fits(io, n, problem)) .fit else .unfit;
}

/// Whether this rank's files read and give its end of each link (prev `rank="1"`, next `"0"`); NCCL doesn't check it.
pub fn fits(io: std.Io, named: [2][]const u8, problem: *[]const u8) bool {
    // NCCL keeps at most 64 channels (MAXCHANNELS); a link file's are about 110 bytes each, so 64 KiB is plenty.
    var buf: [64 << 10]u8 = undefined;
    const wrong = [2][]const u8{
        "the previous link's file (the first) needs rank=\"1\" on its gpu entries",
        "the next link's file (the second) needs rank=\"0\" on its gpu entries",
    };
    for (named, [2]u8{ 1, 0 }, wrong) |path, want, why| {
        const text: []const u8 = std.Io.Dir.cwd().readFile(io, path, &buf) catch "";
        if (text.len == 0 or text.len == buf.len) {
            problem.* = "a link file is missing, empty or over 64 KiB";
            return false;
        }
        if (!names(text, want)) {
            problem.* = why;
            return false;
        }
    }
    return true;
}

/// Every `gpu` element's `rank` attribute is `want`, or it has none (NCCL then finds this rank's GPU by `dev`).
pub fn names(text: []const u8, want: u8) bool {
    var at: usize = 0;
    while (std.mem.indexOfPos(u8, text, at, "<gpu")) |from| {
        var i = from + "<gpu".len;
        at = i;
        if (i < text.len and !space(text[i]) and text[i] != '/' and text[i] != '>') continue; // another element's name
        // the attributes as XML allows them: whitespace between and around `=`, either quote
        while (true) {
            while (i < text.len and space(text[i])) i += 1;
            if (i >= text.len) return false;
            if (text[i] == '/' or text[i] == '>') break;
            const key = i;
            while (i < text.len and !space(text[i]) and text[i] != '=' and text[i] != '/' and text[i] != '>') i += 1;
            const name = text[key..i];
            while (i < text.len and space(text[i])) i += 1;
            if (i >= text.len or text[i] != '=') return false;
            i += 1;
            while (i < text.len and space(text[i])) i += 1;
            if (i >= text.len or (text[i] != '"' and text[i] != '\'')) return false;
            const close = std.mem.indexOfScalarPos(u8, text, i + 1, text[i]) orelse return false;
            const value = text[i + 1 .. close];
            i = close + 1;
            if (!std.mem.eql(u8, name, "rank")) continue;
            const rank = std.fmt.parseInt(u32, value, 0) catch return false;
            if (rank != want) return false;
        }
        at = i;
    }
    return true;
}

fn space(c: u8) bool {
    return c == ' ' or c == '\t' or c == '\r' or c == '\n';
}

/// TF_GLM_LINK_GRAPHS's two files, the previous link's then the next one's; null when it is unset, empty or blank.
pub fn graphs(value: ?[]const u8) error{LinkGraphs}!?[2][]const u8 {
    const text = std.mem.trim(u8, value orelse return null, " \t\r\n");
    if (text.len == 0) return null;
    var parts = std.mem.splitScalar(u8, text, ',');
    const prev = parts.first();
    const next = parts.next() orelse return error.LinkGraphs;
    if (prev.len == 0 or next.len == 0 or parts.next() != null) return error.LinkGraphs;
    return .{ prev, next };
}

/// When TF_GLM_LINK_GRAPHS names links and NCCL_COMM_SPLIT_SHARE_RESOURCES is unset, sets it to 1 before NCCL's init.
pub fn shareLinks() void {
    const named = (graphs(@import("sys").environment.rawText("TF_GLM_LINK_GRAPHS")) catch null) != null;
    if (named and std.c.getenv("NCCL_COMM_SPLIT_SHARE_RESOURCES") == null) _ = @import("sys").env.setenv("NCCL_COMM_SPLIT_SHARE_RESOURCES", "1", 0);
}

pub fn warm(io: std.Io, d: *const cuda.Driver, g: *cuda.tp_group.Group, peers: Peers, diag: *const cuda.p2p_report.Session) !void {
    return warmWith(d, g, peers, Clock{ .io = io }, deadline.timeout_ms, Action{ .g = g, .peers = peers, .diag = diag });
}

/// Production uses 300 s; host fixtures shorten only this injected clock/deadline and termination action.
pub fn warmWith(d: *const cuda.Driver, g: *cuda.tp_group.Group, peers: Peers, clock: anytype, limit_ms: u64, action: anytype) !void {
    if (g.world <= 1) return;
    try deadline.run(clock, limit_ms, action, Work{ .d = d, .g = g, .peers = peers }, Work.run);
}

const Work = struct {
    d: *const cuda.Driver,
    g: *cuda.tp_group.Group,
    peers: Peers,
    fn run(a: Work) !void {
        const d = a.d;
        const g = a.g;
        const peers = a.peers;
        var buf = try cuda.DeviceBuffer.alloc(d, 2 * bytes * g.world);
        defer buf.free();
        var stream = try cuda.Stream.init(d, false);
        defer stream.deinit();
        try post(g, stream, buf.ptr, peers);
        try stream.synchronize();
    }
};

const Clock = struct {
    io: std.Io,
    pub fn now(c: Clock) u64 {
        return @intCast(@divTrunc(std.Io.Clock.awake.now(c.io).toNanoseconds(), std.time.ns_per_ms));
    }
    pub fn pause(c: Clock) void {
        std.Io.sleep(c.io, .fromMilliseconds(10), .awake) catch {};
    }
};

const Action = struct {
    g: *cuda.tp_group.Group,
    peers: Peers,
    diag: *const cuda.p2p_report.Session,
    pub fn expired(a: Action) void {
        timeoutWith(a.g, a.peers, a.diag, cuda.tp_watch, log);
    }
};

fn log(text: []const u8) void {
    std.log.err("{s}", .{text});
}

/// Publish the named cause before abort can release a blocked NCCL call with a less specific error.
pub fn timeoutWith(g: *cuda.tp_group.Group, peers: Peers, diag: *const cuda.p2p_report.Session, watch: anytype, sink: cuda.startup_log.Sink) void {
    var raw: [64 << 10]u8 = undefined;
    const how = cuda.startup_watch.transport(diag.capture.read(&raw), @intCast(g.rank));
    var buf: [2048]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    timeoutLine(&w, g.rank, g.world, peers, g.links != null, how) catch {};
    sink(w.buffered());
    watch.fail("PeerWarmupTimedOut");
    g.abort();
    watch.stop();
}

pub fn timeoutLine(w: *std.Io.Writer, rank: usize, world: usize, peers: Peers, links: bool, how: u3) !void {
    if (peers == .gather) {
        try w.print("rank {d}: peer warm-up: 4 MiB all-gather", .{rank});
    } else if (peers == .neighbours and links) {
        try w.print("rank {d}: peer warm-up: 4 MiB all-gather, then a broadcast on each link", .{rank});
    } else {
        try w.print("rank {d}: peer warm-up: 4 MiB send/recv with rank(s) ", .{rank});
        const plan: cuda.relay_plan.Relay = .{ .rank = rank, .world = world, .n = 0 };
        var first = true;
        for (0..world) |peer| {
            if (peer == rank or (peers == .neighbours and peer != plan.next() and peer != plan.prev())) continue;
            try w.print("{s}{d}", .{ if (first) "" else ",", peer });
            first = false;
        }
    }
    try w.print(" not finished after {d} s (NCCL transport {s}); PeerWarmupTimedOut; stopping every rank", .{ deadline.timeout_ms / 1000, cuda.startup_watch.transportName(how) });
}

/// The 4 MiB send/receive, to neighbours only for ring and bi; gather connects its all-gather and posts none.
pub fn post(g: *const cuda.tp_group.Group, stream: cuda.Stream, buffer: u64, peers: Peers) !void {
    if (g.world == 0 or g.rank >= g.world) return error.BadWorld;
    if (g.world == 1) return;
    // NCCL picks a receive's port by channel, not by peer: on a switchless ring some face a rank without the peer
    if (peers == .gather) return gather(g, stream, buffer);
    if (peers == .neighbours) if (g.links) |l| return onLinks(g, l, stream, buffer);
    const plan: cuda.relay_plan.Relay = .{ .rank = g.rank, .world = g.world, .n = 0 };
    try g.lib.check(g.lib.api.ncclGroupStart(), "ncclGroupStart");
    const posted: anyerror!void = posting: {
        for (0..g.world) |peer| {
            if (peer == g.rank or (peers == .neighbours and peer != plan.next() and peer != plan.prev())) continue;
            g.send(stream, buffer + peer * bytes, bytes, peer) catch |err| break :posting err;
            g.recv(stream, buffer + (g.world + peer) * bytes, bytes, peer) catch |err| break :posting err;
        }
        break :posting {};
    };
    const closed = g.lib.api.ncclGroupEnd();
    // split's warm-up is its first exchange with every rank; from four ranks a ring has some that are not neighbours
    const refuse = peers == .every and g.world >= 4;
    if (closed != 0 and refuse) refuseSplit(g.rank); // before check, which stops every rank and hands the others its name
    const ended = g.lib.check(closed, if (refuse) "REFUSE TF_GLM_PREFILL_REDUCE=split at ncclGroupEnd" else "ncclGroupEnd");
    try posted;
    try ended;
}

/// The latest rank that refused split, which a test build keeps instead of printing the refusal.
pub var refused_rank: ?usize = null;

fn refuseSplit(rank: usize) void {
    if (@import("builtin").is_test) {
        refused_rank = rank;
        return;
    }
    std.debug.print("REFUSE TF_GLM_PREFILL_REDUCE=split: rank {d} could not finish its start-up exchange with every other rank; split sends every rank's rows to every other, and a fabric where some ranks reach only their neighbours (a ring of four without a switch) needs TF_GLM_PREFILL_REDUCE=gather\n", .{rank});
}

fn gather(g: *const cuda.tp_group.Group, stream: cuda.Stream, buffer: u64) !void {
    return g.lib.check(g.lib.api.ncclAllGather(buffer + g.rank * bytes, buffer, bytes, .u8, g.comm, stream.handle), "ncclAllGather");
}

/// The ring on links: the world's all-gather (the main stream's), then a broadcast a link, odd ranks' previous first.
fn onLinks(g: *const cuda.tp_group.Group, l: cuda.ring_links.Links, stream: cuda.Stream, buffer: u64) !void {
    try gather(g, stream, buffer);
    // the four links connect two at a time: (0,1) and (2,3), then (1,2) and (3,0); no wait circles the ring
    const order: [2]cuda.nccl.Comm = if (g.rank % 2 == 0) .{ l.next, l.prev } else .{ l.prev, l.next };
    for (order, 0..) |link, i| {
        const at = buffer + (g.world + i) * bytes;
        try g.lib.check(g.lib.api.ncclBroadcast(at, at, bytes, .u8, 0, link, stream.handle), "ncclBroadcast");
    }
}
