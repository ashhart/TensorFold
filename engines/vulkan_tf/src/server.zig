// Cross-platform Windows Winsock2 and Linux POSIX OpenAI HTTP/SSE server for vulkan_tf.
const std = @import("std");
const builtin = @import("builtin");
const gpu = @import("gpu.zig");
const os = @import("os.zig");
const model_mod = @import("model.zig");
const tok_mod = @import("tokenizer.zig");
const samp_mod = @import("sampler.zig");
const pcache_mod = @import("prefix_cache.zig");
const drafter_mod = @import("drafter.zig");
const batch_mod = @import("batch.zig");
const vision_mod = @import("vision.zig");
const inkling2 = @import("inkling2.zig");
const paged_kv = @import("paged_kv.zig");

const Model = model_mod.Model;
const Tokenizer = tok_mod.Tokenizer;
const is_windows = builtin.os.tag == .windows;
const is_macos = builtin.os.tag == .macos;

const net = struct {
    const Socket = if (is_windows) usize else c_int;
    const invalid_sock: Socket = if (is_windows) std.math.maxInt(usize) else -1;

    const SockAddrIn = if (is_macos) extern struct {
        sin_len: u8 = @sizeOf(@This()),
        sin_family: u8 = 2,
        sin_port: u16,
        sin_addr: u32,
        sin_zero: [8]u8 = @splat(0),
    } else extern struct {
        sin_family: u16 = 2,
        sin_port: u16,
        sin_addr: u32,
        sin_zero: [8]u8 = @splat(0),
    };

    const AF_INET: c_int = 2;
    const SOCK_STREAM: c_int = 1;
    const IPPROTO_TCP: c_int = 6;
    const TCP_NODELAY: c_int = 1;
    const SOL_SOCKET: c_int = if (is_windows or is_macos) 0xffff else 1;
    const SO_REUSEADDR: c_int = if (is_windows or is_macos) 0x0004 else 2;
    const SO_NOSIGPIPE: c_int = 0x1022;
    const MSG_NOSIGNAL: c_int = if (!is_windows and !is_macos) 0x4000 else 0;
    const SIGPIPE: c_int = 13;
    const SIG_IGN: usize = 1;

    const WSAData = extern struct {
        raw: [512]u8 align(8) = @splat(0),
    };

    const win = struct {
        extern "ws2_32" fn WSAStartup(wVersionRequired: u16, lpWSAData: *WSAData) callconv(.winapi) c_int;
        extern "ws2_32" fn WSACleanup() callconv(.winapi) c_int;
        extern "ws2_32" fn socket(af: c_int, sock_type: c_int, protocol: c_int) callconv(.winapi) usize;
        extern "ws2_32" fn setsockopt(s: usize, level: c_int, optname: c_int, optval: [*]const u8, optlen: c_int) callconv(.winapi) c_int;
        extern "ws2_32" fn bind(s: usize, name: *const SockAddrIn, namelen: c_int) callconv(.winapi) c_int;
        extern "ws2_32" fn listen(s: usize, backlog: c_int) callconv(.winapi) c_int;
        extern "ws2_32" fn accept(s: usize, addr: ?*anyopaque, addrlen: ?*c_int) callconv(.winapi) usize;
        extern "ws2_32" fn recv(s: usize, buf: [*]u8, len: c_int, flags: c_int) callconv(.winapi) c_int;
        extern "ws2_32" fn send(s: usize, buf: [*]const u8, len: c_int, flags: c_int) callconv(.winapi) c_int;
        extern "ws2_32" fn closesocket(s: usize) callconv(.winapi) c_int;
    };

    const posix = struct {
        extern "c" fn socket(domain: c_int, sock_type: c_int, protocol: c_int) c_int;
        extern "c" fn setsockopt(fd: c_int, level: c_int, optname: c_int, optval: *const anyopaque, optlen: u32) c_int;
        extern "c" fn bind(fd: c_int, addr: *const SockAddrIn, len: u32) c_int;
        extern "c" fn listen(fd: c_int, backlog: c_int) c_int;
        extern "c" fn accept(fd: c_int, addr: ?*anyopaque, len: ?*u32) c_int;
        extern "c" fn recv(fd: c_int, buf: [*]u8, count: usize, flags: c_int) isize;
        extern "c" fn send(fd: c_int, buf: [*]const u8, count: usize, flags: c_int) isize;
        extern "c" fn close(fd: c_int) c_int;
        extern "c" fn signal(sig: c_int, handler: usize) usize;
    };

    fn startup() !void {
        if (comptime is_windows) {
            var wsa = WSAData{};
            if (win.WSAStartup(0x0202, &wsa) != 0) return error.SocketInitFailed;
        } else {
            _ = posix.signal(SIGPIPE, SIG_IGN);
        }
    }

    fn cleanup() void {
        if (comptime is_windows) {
            _ = win.WSACleanup();
        }
    }

    fn openListen(host: []const u8, port: u16) !Socket {
        const s: Socket = if (comptime is_windows)
            win.socket(AF_INET, SOCK_STREAM, IPPROTO_TCP)
        else
            posix.socket(AF_INET, SOCK_STREAM, 0);
        if (s == invalid_sock or (!is_windows and s < 0)) return error.SocketFailed;
        errdefer closeSock(s);

        const one: c_int = 1;
        setOptInt(s, SOL_SOCKET, SO_REUSEADDR, one);

        const ipv4 = parseIpv4(host) orelse 0x7F000001;
        const addr = SockAddrIn{
            .sin_port = std.mem.nativeToBig(u16, port),
            .sin_addr = std.mem.nativeToBig(u32, ipv4),
        };
        if (comptime is_windows) {
            if (win.bind(s, &addr, @sizeOf(SockAddrIn)) != 0) return error.BindFailed;
            if (win.listen(s, 64) != 0) return error.ListenFailed;
        } else {
            if (posix.bind(s, &addr, @sizeOf(SockAddrIn)) < 0) return error.BindFailed;
            if (posix.listen(s, 64) < 0) return error.ListenFailed;
        }
        return s;
    }

    fn setOptInt(s: Socket, level: c_int, opt: c_int, val: c_int) void {
        const v = val;
        if (comptime is_windows) {
            _ = win.setsockopt(s, level, opt, @ptrCast(&v), @sizeOf(c_int));
        } else {
            _ = posix.setsockopt(s, level, opt, &v, @sizeOf(c_int));
        }
    }

    fn acceptClient(srv: Socket) ?Socket {
        const c: Socket = if (comptime is_windows)
            win.accept(srv, null, null)
        else
            posix.accept(srv, null, null);
        if (c == invalid_sock or (!is_windows and c < 0)) return null;
        setOptInt(c, IPPROTO_TCP, TCP_NODELAY, 1);
        if (comptime is_macos) {
            setOptInt(c, SOL_SOCKET, SO_NOSIGPIPE, 1);
        }
        return c;
    }

    fn recvChunk(s: Socket, buf: []u8) isize {
        if (comptime is_windows) {
            const n = win.recv(s, buf.ptr, @intCast(@min(buf.len, 0x7FFF_FFFF)), 0);
            return @intCast(n);
        } else {
            return posix.recv(s, buf.ptr, buf.len, 0);
        }
    }

    fn sendAll(s: Socket, data: []const u8) bool {
        var off: usize = 0;
        while (off < data.len) {
            const rem = data.len - off;
            const n: isize = if (comptime is_windows)
                @intCast(win.send(s, data.ptr + off, @intCast(@min(rem, 0x7FFF_FFFF)), 0))
            else
                posix.send(s, data.ptr + off, rem, MSG_NOSIGNAL);
            if (n <= 0) return false;
            off += @intCast(n);
        }
        return true;
    }

    fn closeSock(s: Socket) void {
        if (comptime is_windows) {
            _ = win.closesocket(s);
        } else {
            _ = posix.close(s);
        }
    }
};

const StopMatcher = struct {
    stops: [8][]const u8 = undefined,
    count: usize = 0,
    max_len: usize = 0,

    fn parse(obj: std.json.ObjectMap) StopMatcher {
        var sm = StopMatcher{};
        const sv = obj.get("stop") orelse return sm;
        switch (sv) {
            .string => |s| {
                if (s.len > 0) {
                    sm.stops[0] = s;
                    sm.count = 1;
                    sm.max_len = s.len;
                }
            },
            .array => |arr| {
                for (arr.items) |item| {
                    if (sm.count >= 8) break;
                    if (item == .string and item.string.len > 0) {
                        sm.stops[sm.count] = item.string;
                        sm.count += 1;
                        if (item.string.len > sm.max_len) sm.max_len = item.string.len;
                    }
                }
            },
            else => {},
        }
        return sm;
    }

    fn findEarliest(self: StopMatcher, text: []const u8) ?usize {
        var best: ?usize = null;
        for (self.stops[0..self.count]) |s| {
            if (std.mem.indexOf(u8, text, s)) |pos| {
                if (best == null or pos < best.?) best = pos;
            }
        }
        return best;
    }
};

pub const ServerOptions = struct {
    drafter: ?*drafter_mod.DFlashDrafter = null,
    vision: ?*vision_mod.VisionEncoder = null,
    enable_prefix_cache: bool = true,
};

pub const Backend = union(enum) {
    standard: *Model,
    inkling2: *inkling2.Inkling2Model,
};

pub fn ink2PrefixReuseLen(
    prev_tokens: []const u32,
    prompt_tokens: []const u32,
    model_pos: u32,
    has_pending_dspark_commit: bool,
    enable_prefix_cache: bool,
) usize {
    if (!enable_prefix_cache) return 0;
    if (has_pending_dspark_commit) return 0;
    if (prev_tokens.len == 0) return 0;
    if (prompt_tokens.len <= prev_tokens.len) return 0;
    if (@as(usize, model_pos) != prev_tokens.len) return 0;
    if (!std.mem.eql(u32, prompt_tokens[0..prev_tokens.len], prev_tokens)) return 0;
    return prev_tokens.len;
}

const Inkling2SystemPrefixes = struct {
    shared: usize = 0,
    full: usize = 0,
};

fn findInkling2SharedPrefixBytes(rendered: []const u8) usize {
    const system = "<|message_system|>";
    const text = system ++ "<|content_text|>";
    const end_message = "<|end_message|>";
    var offset: usize = 0;
    while (std.mem.startsWith(u8, rendered[offset..], system)) {
        const end = std.mem.indexOfPos(u8, rendered, offset + system.len, end_message) orelse break;
        const block = rendered[offset..end];
        if (std.mem.startsWith(u8, block, text)) {
            const body = block[text.len..];
            // OpenAI-compatible OMP providers can coalesce the system blocks.
            for (0..body.len) |i| {
                if (i != 0 and body[i - 1] != '\n') continue;
                if (std.mem.startsWith(u8, body[i..], "<project-context>") or
                    std.mem.startsWith(u8, body[i..], "<memories>"))
                {
                    return if (i == 0) offset else offset + text.len + i;
                }
            }
        }
        offset = end + end_message.len;
    }
    return 0;
}

pub fn findInkling2SystemPrefixEnd(tok: *const Tokenizer, prompt_ids: []const u32) usize {
    const sys_id = tok.piece_to_id.get("<|message_system|>") orelse return 0;
    const end_id = tok.piece_to_id.get("<|end_message|>") orelse return 0;
    var i: usize = 0;
    while (i < prompt_ids.len and prompt_ids[i] == sys_id) {
        const end = std.mem.indexOfScalarPos(u32, prompt_ids, i + 1, end_id) orelse break;
        i = end + 1;
    }
    return i;
}

pub fn shouldSaveInk2Snapshot(new_len: usize, cur_len: usize, max_snap_toks: usize) bool {
    if (new_len < 512 or new_len > max_snap_toks) return false;
    if (cur_len == 0) return true;
    return (new_len >= 2048) or (new_len * 2 >= cur_len);
}

const Inkling2Snapshots = struct {
    const recent_prompt = 4;
    const shared_prefix = recent_prompt + 1;
    const branch_start = shared_prefix + 2;
    const branch_count = 8;
    const max_tokens = 65536;

    // System prefixes are ordered by recency, independently of the last conversation.
    entries: [branch_start + branch_count]?inkling2.PrefixSnapshot = @splat(null),
    next_branch: usize = 0,
    disk_path: ?[]u8 = null,
    disk_pending: bool = true,

    fn bestMatch(self: *const Inkling2Snapshots, prompt: []const u32, live_len: usize) ?usize {
        var best: ?usize = null;
        var best_len = live_len;
        for (&self.entries, 0..) |*slot, i| {
            const snap = if (slot.*) |*s| s else continue;
            const len = snap.tokens.len;
            if (len > best_len and len < prompt.len and std.mem.eql(u32, prompt[0..len], snap.tokens)) {
                best = i;
                best_len = len;
            }
        }
        return best;
    }

    fn touch(self: *Inkling2Snapshots, i: usize) void {
        if (i == shared_prefix + 1) {
            std.mem.swap(?inkling2.PrefixSnapshot, &self.entries[shared_prefix], &self.entries[i]);
            return;
        }
        if (i >= recent_prompt or i == 0) return;
        const snap = self.entries[i];
        std.mem.copyBackwards(?inkling2.PrefixSnapshot, self.entries[1 .. i + 1], self.entries[0..i]);
        self.entries[0] = snap;
    }

    fn storeSystem(self: *Inkling2Snapshots, a: std.mem.Allocator, ctx: *gpu.Context, snap: inkling2.PrefixSnapshot) void {
        var keep: usize = 0;
        var tokens = snap.tokens.len;
        while (keep < recent_prompt - 1) : (keep += 1) {
            const existing = if (self.entries[keep]) |*s| s else break;
            tokens += existing.tokens.len;
            if (tokens > max_tokens) break;
        }
        for (self.entries[keep..recent_prompt]) |*slot| {
            if (slot.*) |*old| old.deinit(a, ctx);
            slot.* = null;
        }
        std.mem.copyBackwards(?inkling2.PrefixSnapshot, self.entries[1 .. keep + 1], self.entries[0..keep]);
        self.entries[0] = snap;
    }

    fn storeShared(self: *Inkling2Snapshots, a: std.mem.Allocator, ctx: *gpu.Context, snap: inkling2.PrefixSnapshot) void {
        const newest = &self.entries[shared_prefix];
        const oldest = &self.entries[shared_prefix + 1];
        if (oldest.*) |*old| old.deinit(a, ctx);
        oldest.* = newest.*;
        if (oldest.*) |*old| {
            if (old.tokens.len + snap.tokens.len > max_tokens) {
                old.deinit(a, ctx);
                oldest.* = null;
            }
        }
        newest.* = snap;
    }

    fn storeBranch(self: *Inkling2Snapshots, a: std.mem.Allocator, ctx: *gpu.Context, snap: inkling2.PrefixSnapshot) void {
        const slot = &self.entries[branch_start + self.next_branch];
        if (slot.*) |*old| old.deinit(a, ctx);
        slot.* = snap;
        self.next_branch = (self.next_branch + 1) % branch_count;
    }
};

pub fn runInkling2Generate(
    a: std.mem.Allocator,
    m: *inkling2.Inkling2Model,
    prompt_ids: []const u32,
    opts: model_mod.GenOptions,
    draft_depth: u32,
    enable_prefix_cache: bool,
    prev_tokens: ?*std.ArrayListUnmanaged(u32),
    cb: model_mod.TokenCallback,
    user_data: ?*anyopaque,
) !model_mod.GenStats {
    return runInkling2GenerateEx(a, m, prompt_ids, opts, draft_depth, enable_prefix_cache, prev_tokens, null, .{}, cb, user_data);
}

pub fn runInkling2GenerateEx(
    a: std.mem.Allocator,
    m: *inkling2.Inkling2Model,
    prompt_ids: []const u32,
    opts: model_mod.GenOptions,
    draft_depth: u32,
    enable_prefix_cache: bool,
    prev_tokens: ?*std.ArrayListUnmanaged(u32),
    snaps: ?*Inkling2Snapshots,
    prefixes: Inkling2SystemPrefixes,
    cb: model_mod.TokenCallback,
    user_data: ?*anyopaque,
) !model_mod.GenStats {
    const t_total0 = os.nowMs();
    const ms = m.stats();
    const max_toks: u32 = @intCast(@min(@as(usize, opts.max_tokens), @as(usize, ms.max_context) -| prompt_ids.len));
    const sp = opts.sampling;
    const has_penalties = (sp.repetition_penalty != 1.0 and sp.repetition_penalty > 0.0) or
        sp.frequency_penalty != 0.0 or sp.presence_penalty != 0.0;
    const force_dspark_greedy = blk: {
        if (os.getEnv("VULKAN_TF_DSPARK_GREEDY")) |raw| {
            const trimmed = std.mem.trim(u8, raw, " \t\r\n");
            if (std.mem.eql(u8, trimmed, "1")) break :blk true;
        }
        break :blk false;
    };
    const is_greedy = force_dspark_greedy or ((sp.temperature <= 1e-6) and !has_penalties);

    var rng = samp_mod.Rng.init(sp.seed);
    var recent: std.ArrayList(u32) = .empty;
    defer recent.deinit(a);
    if (has_penalties) try recent.appendSlice(a, prompt_ids);

    errdefer if (prev_tokens) |pt| pt.clearRetainingCapacity();

    const live_cached: usize = if (prev_tokens) |pt|
        ink2PrefixReuseLen(pt.items, prompt_ids, m.pos, m.pending_dspark_commit != null, enable_prefix_cache)
    else
        0;

    const best_snap_idx = if (enable_prefix_cache and snaps != null)
        snaps.?.bestMatch(prompt_ids, live_cached)
    else
        null;

    const tp0 = os.nowMs();
    var cached_tokens: usize = 0;
    if (best_snap_idx) |si| {
        const sn = &snaps.?.entries[si].?;
        try m.restorePrefixSnapshot(sn);
        cached_tokens = sn.tokens.len;
        if (prev_tokens) |pt| {
            pt.clearRetainingCapacity();
            pt.appendSlice(a, sn.tokens) catch pt.clearRetainingCapacity();
        }
        snaps.?.touch(si);
    } else if (live_cached > 0) {
        cached_tokens = live_cached;
    } else {
        if (prev_tokens) |pt| pt.clearRetainingCapacity();
        m.reset();
    }

    var prefilled = cached_tokens;
    if (enable_prefix_cache) {
        if (snaps) |cache| {
            const shared_end = prefixes.shared;
            const persist_shared = cache.disk_pending and cache.disk_path != null and shared_end >= 512;
            if (persist_shared) cache.disk_pending = false;
            if (shared_end > prefilled and shared_end < prompt_ids.len and
                shouldSaveInk2Snapshot(shared_end, 0, Inkling2Snapshots.max_tokens))
            {
                try m.prefill(prompt_ids[prefilled..shared_end], false);
                prefilled = shared_end;
                if (m.savePrefixSnapshot(a, prompt_ids[0..shared_end])) |snap| {
                    cache.storeShared(a, m.ctx, snap);
                    if (persist_shared) {
                        m.writeSharedPrefixSnapshot(cache.disk_path.?, &cache.entries[Inkling2Snapshots.shared_prefix].?) catch {
                            os.writeStderr("[PREFIX] Could not save shared Inkling prefix\n");
                        };
                    }
                } else |_| {}
            }
            const cur_s0_len = if (cache.entries[0]) |s0| s0.tokens.len else 0;
            if (prefixes.full > prefilled and prefixes.full < prompt_ids.len and
                shouldSaveInk2Snapshot(prefixes.full, cur_s0_len, Inkling2Snapshots.max_tokens))
            {
                try m.prefill(prompt_ids[prefilled..prefixes.full], false);
                prefilled = prefixes.full;
                if (m.savePrefixSnapshot(a, prompt_ids[0..prefixes.full])) |snap| {
                    cache.storeSystem(a, m.ctx, snap);
                } else |_| {}
            }
            if (m.global_pages != null and prompt_ids.len > 512) {
                // Retain exact recurrent state at recent complete page boundaries.
                // Keep earlier cold prefill at its normal chunk size.
                const last_page = (prompt_ids.len - 1) / paged_kv.page_tokens;
                const first_page = @max(prefilled / paged_kv.page_tokens + 1, last_page -| (Inkling2Snapshots.branch_count - 1));
                if (first_page <= last_page) {
                    for (first_page..last_page + 1) |page| {
                        const end = page * paged_kv.page_tokens;
                        if (end < 512) continue;
                        try m.prefill(prompt_ids[prefilled..end], false);
                        prefilled = end;
                        if (m.savePrefixSnapshot(a, prompt_ids[0..end])) |snap| {
                            cache.storeBranch(a, m.ctx, snap);
                        } else |_| {}
                    }
                }
            }
        }
    }
    try m.prefill(prompt_ids[prefilled..], true);
    if (prev_tokens) |pt| {
        pt.appendSlice(a, prompt_ids[cached_tokens..]) catch pt.clearRetainingCapacity();
    }

    if (enable_prefix_cache) {
        if (snaps) |cache| {
            const recent_slot = &cache.entries[Inkling2Snapshots.recent_prompt];
            const cur_s1_len: usize = if (recent_slot.*) |s1| s1.tokens.len else 0;
            const keep_s1 = (prompt_ids.len > prefixes.full) and shouldSaveInk2Snapshot(prompt_ids.len, cur_s1_len, Inkling2Snapshots.max_tokens);
            if (keep_s1) {
                if (m.savePrefixSnapshot(a, prompt_ids)) |new_s1| {
                    if (recent_slot.*) |*old_s1| old_s1.deinit(a, m.ctx);
                    recent_slot.* = new_s1;
                } else |_| {}
            }
        }
    }

    var next_tok: u32 = if (max_toks == 0)
        0
    else if (is_greedy)
        try m.argmaxNext()
    else
        try m.sampleNext(sp, &rng, if (has_penalties) recent.items else &.{});
    const prefill_ms = os.nowMs() - tp0;

    var generated: u32 = 0;
    var spec_steps: u64 = 0;
    var spec_drafted: u64 = 0;
    var spec_accepted: u64 = 0;
    const eff_depth: u32 = if (draft_depth == 0) 7 else std.math.clamp(draft_depth, 1, 7);

    const td0 = os.nowMs();
    if (m.hasDSpark()) {
        if (generated < max_toks and (!opts.stop_on_eos or next_tok != ms.eos_id)) {
            const keep_first = if (cb) |f| f(user_data, next_tok) else true;
            if (keep_first) {
                if (has_penalties) try recent.append(a, next_tok);
                generated += 1;
                var cur_tok = next_tok;
                var step_buf: [8]u32 = undefined;
                while (generated < max_toks) {
                    const rem: usize = @intCast(max_toks - generated);
                    const slice = step_buf[0..@min(step_buf.len, rem)];
                    const sr = if (is_greedy)
                        try m.forwardSpeculativeStep(cur_tok, eff_depth, slice)
                    else
                        try m.forwardSpeculativeStepSampled(cur_tok, eff_depth, sp, &rng, if (has_penalties) recent.items else &.{}, slice);
                    spec_steps += 1;
                    spec_drafted += sr.drafted;
                    spec_accepted += sr.accepted;
                    if (prev_tokens) |pt| {
                        if (sr.count > 0 and pt.items.len + sr.count == @as(usize, m.pos)) {
                            pt.append(a, cur_tok) catch pt.clearRetainingCapacity();
                            if (sr.count > 1 and pt.items.len > 0) {
                                pt.appendSlice(a, slice[0 .. sr.count - 1]) catch pt.clearRetainingCapacity();
                            }
                        } else {
                            pt.clearRetainingCapacity();
                        }
                    }
                    var stop_now = false;
                    for (slice[0..sr.count]) |t| {
                        if (opts.stop_on_eos and t == ms.eos_id) {
                            stop_now = true;
                            break;
                        }
                        if (cb) |f| {
                            if (!f(user_data, t)) {
                                stop_now = true;
                                break;
                            }
                        }
                        if (has_penalties) try recent.append(a, t);
                        generated += 1;
                        if (generated >= max_toks) break;
                    }
                    if (stop_now or sr.count == 0) break;
                    cur_tok = slice[sr.count - 1];
                }
            }
        }
        m.flushDSpark() catch {
            if (prev_tokens) |pt| pt.clearRetainingCapacity();
        };
    } else {
        while (generated < max_toks) {
            if (opts.stop_on_eos and next_tok == ms.eos_id) break;
            if (cb) |f| {
                if (!f(user_data, next_tok)) break;
            }
            if (has_penalties) try recent.append(a, next_tok);
            generated += 1;
            if (generated >= max_toks) break;
            try m.decodeStep(next_tok, true);
            if (prev_tokens) |pt| {
                if (pt.items.len + 1 == @as(usize, m.pos)) {
                    pt.append(a, next_tok) catch pt.clearRetainingCapacity();
                } else {
                    pt.clearRetainingCapacity();
                }
            }
            next_tok = if (is_greedy)
                try m.argmaxNext()
            else
                try m.sampleNext(sp, &rng, if (has_penalties) recent.items else &.{});
        }
    }
    const decode_ms = os.nowMs() - td0;
    const total_ms = os.nowMs() - t_total0;
    const decode_steps: u32 = if (generated > 1) generated - 1 else 0;
    const tps: f64 = if (decode_steps > 0 and decode_ms > 0.0)
        @as(f64, @floatFromInt(decode_steps)) / (decode_ms / 1000.0)
    else
        0.0;

    return .{
        .prompt_tokens = @intCast(prompt_ids.len),
        .completion_tokens = generated,
        .rounds = if (spec_steps > 0) @intCast(spec_steps) else generated,
        .drafts_accepted = @intCast(spec_accepted),
        .drafts_proposed = @intCast(spec_drafted),
        .cached_tokens = @intCast(cached_tokens),
        .prefill_ms = prefill_ms,
        .decode_ms = decode_ms,
        .total_ms = total_ms,
        .tok_per_sec = tps,
    };
}

pub const ServerEngine = struct {
    a: std.mem.Allocator,
    ctx: *gpu.Context,
    backend: Backend,
    tok: *Tokenizer,
    model_name: []const u8,
    drafter: ?*drafter_mod.DFlashDrafter = null,
    vision: ?*vision_mod.VisionEncoder = null,
    enable_prefix_cache: bool = true,
    draft_depth: u32 = 7,
    prefix_cache: ?pcache_mod.HybridPrefixCache = null,
    dflash_runner: ?drafter_mod.DFlashRunner = null,
    wave_runner: ?batch_mod.WaveRunner = null,
    wave_unsupported: bool = false,
    ink2_prev_tokens: std.ArrayListUnmanaged(u32) = .empty,
    ink2_snaps: Inkling2Snapshots = .{},

    pub fn init(a: std.mem.Allocator, ctx: *gpu.Context, model: *Model, tok: *Tokenizer, model_name: []const u8) ServerEngine {
        return initEx(a, ctx, model, tok, model_name, .{});
    }

    pub fn initEx(
        a: std.mem.Allocator,
        ctx: *gpu.Context,
        model: *Model,
        tok: *Tokenizer,
        model_name: []const u8,
        opts: ServerOptions,
    ) ServerEngine {
        return .{
            .a = a,
            .ctx = ctx,
            .backend = .{ .standard = model },
            .tok = tok,
            .model_name = model_name,
            .drafter = opts.drafter,
            .vision = opts.vision,
            .enable_prefix_cache = opts.enable_prefix_cache,
        };
    }

    pub fn initInkling2(
        a: std.mem.Allocator,
        ctx: *gpu.Context,
        ink2_model: *inkling2.Inkling2Model,
        tok: *Tokenizer,
        model_name: []const u8,
        draft_depth: u32,
    ) ServerEngine {
        const eff_depth: u32 = if (draft_depth == 0) 7 else std.math.clamp(draft_depth, 1, 7);
        return .{
            .a = a,
            .ctx = ctx,
            .backend = .{ .inkling2 = ink2_model },
            .tok = tok,
            .model_name = model_name,
            .draft_depth = eff_depth,
            .wave_unsupported = true,
        };
    }

    pub fn deinit(self: *ServerEngine) void {
        self.ink2_prev_tokens.deinit(self.a);
        if (self.ink2_snaps.disk_path) |path| self.a.free(path);
        for (&self.ink2_snaps.entries) |*slot| {
            if (slot.*) |*sn| {
                sn.deinit(self.a, self.ctx);
                slot.* = null;
            }
        }
        if (self.wave_runner) |*wr| {
            wr.deinit();
            self.wave_runner = null;
        }
        if (self.dflash_runner) |*dr| {
            dr.deinit();
            self.dflash_runner = null;
        }
        if (self.prefix_cache) |*pc| {
            pc.deinit();
            self.prefix_cache = null;
        }
    }

    fn archName(self: *const ServerEngine) []const u8 {
        return switch (self.backend) {
            .standard => |m| @tagName(m.c.arch),
            .inkling2 => "inkling2_loop",
        };
    }

    fn maxContext(self: *const ServerEngine) u32 {
        return switch (self.backend) {
            .standard => |m| m.max_context,
            .inkling2 => |m| m.max_context,
        };
    }

    fn useWmma(self: *const ServerEngine) bool {
        return switch (self.backend) {
            .standard => |m| m.use_wmma,
            .inkling2 => |m| m.use_wmma,
        };
    }

    fn hasSpeculative(self: *const ServerEngine) bool {
        return switch (self.backend) {
            .standard => self.drafter != null,
            .inkling2 => |m| m.hasDSpark(),
        };
    }

    fn hasPrefixCache(self: *const ServerEngine) bool {
        return switch (self.backend) {
            .standard => |m| self.enable_prefix_cache and m.c.numShortConvLayers() == 0,
            .inkling2 => self.enable_prefix_cache,
        };
    }

    fn hasQk4Packed(self: *const ServerEngine) bool {
        return switch (self.backend) {
            .standard => |m| m.w.qk4_packed_tensors > 0,
            .inkling2 => |m| !m.use_tfq3,
        };
    }

    fn hasTfq3(self: *const ServerEngine) bool {
        return switch (self.backend) {
            .standard => |m| m.w.tfq3_tensors > 0,
            .inkling2 => |m| m.use_tfq3,
        };
    }

    pub fn serve(self: *ServerEngine, port: u16) !void {
        return self.serveHost("127.0.0.1", port);
    }

    pub fn serveHost(self: *ServerEngine, host: []const u8, port: u16) !void {
        if (self.enable_prefix_cache and self.backend == .inkling2) {
            const model = self.backend.inkling2;
            if (os.getEnv("VULKAN_TF_INK2_PREFIX_CACHE_DIR")) |dir| {
                if (dir.len != 0) {
                    self.ink2_snaps.disk_path = model.sharedPrefixDiskPath(self.a, dir) catch null;
                    if (self.ink2_snaps.disk_path) |path| {
                        if (model.readSharedPrefixSnapshot(path)) |snap| {
                            self.ink2_snaps.storeShared(self.a, self.ctx, snap);
                            var line: [112]u8 = undefined;
                            if (std.fmt.bufPrint(&line, "[PREFIX] Restored {d} shared Inkling tokens from disk\n", .{snap.pos})) |msg| {
                                os.writeStderr(msg);
                            } else |_| {}
                        } else |_| {}
                    }
                }
            }
        }
        try net.startup();
        defer net.cleanup();

        const srv = try net.openListen(host, port);
        defer net.closeSock(srv);

        var msg_buf: [512]u8 = undefined;
        if (std.fmt.bufPrint(&msg_buf, "TensorFold vulkan_tf HTTP server listening on http://{s}:{d} (model={s}, device={s}, arch={s}, wmma={}, uma={}, vision={}, spec={}, max_context={d})\n", .{
            host,
            port,
            self.model_name,
            self.ctx.deviceName(),
            self.archName(),
            self.useWmma(),
            self.ctx.caps.is_uma,
            self.vision != null,
            self.hasSpeculative(),
            self.maxContext(),
        })) |s| {
            os.writeStdout(s);
        } else |_| {}

        while (true) {
            const client = net.acceptClient(srv) orelse continue;
            self.handleClient(client) catch |err| {
                std.debug.print("HTTP request error: {}\n", .{err});
                sendError(client, 500, "internal_error", "internal server error");
            };
            net.closeSock(client);
        }
    }

    fn ensurePrefixCache(self: *ServerEngine) ?*pcache_mod.HybridPrefixCache {
        const m = switch (self.backend) {
            .standard => |sm| sm,
            .inkling2 => return null,
        };
        if (!self.enable_prefix_cache or m.c.numShortConvLayers() > 0) return null;
        if (self.prefix_cache == null) {
            const im_end = resolveTurnEndId(self.a, self.tok);
            self.prefix_cache = pcache_mod.HybridPrefixCache.init(self.a, m, 8, im_end) catch return null;
        }
        return &self.prefix_cache.?;
    }

    fn ensureDFlashRunner(self: *ServerEngine) !?*drafter_mod.DFlashRunner {
        if (self.backend != .standard) return null;
        const d = self.drafter orelse return null;
        if (self.dflash_runner == null) {
            self.dflash_runner = try drafter_mod.DFlashRunner.init(self.a, d);
        }
        return &self.dflash_runner.?;
    }

    fn ensureWaveRunner(self: *ServerEngine) ?*batch_mod.WaveRunner {
        const m = switch (self.backend) {
            .standard => |sm| sm,
            .inkling2 => return null,
        };
        if (self.wave_unsupported) return null;
        if (self.wave_runner == null) {
            const ms: u32 = @min(m.max_context, 2048);
            self.wave_runner = batch_mod.WaveRunner.init(self.a, m, batch_mod.max_streams, ms) catch {
                self.wave_unsupported = true;
                return null;
            };
        }
        return &self.wave_runner.?;
    }

    fn handleClient(self: *ServerEngine, sock: net.Socket) !void {
        var req_buf: std.ArrayList(u8) = .empty;
        defer req_buf.deinit(self.a);

        var chunk: [8192]u8 = undefined;
        var header_end: ?usize = null;
        var content_len: usize = 0;

        while (true) {
            const n = net.recvChunk(sock, &chunk);
            if (n <= 0) break;
            try req_buf.appendSlice(self.a, chunk[0..@intCast(n)]);
            if (header_end == null) {
                if (std.mem.indexOf(u8, req_buf.items, "\r\n\r\n")) |pos| {
                    header_end = pos + 4;
                    content_len = parseContentLength(req_buf.items[0..pos]);
                }
            }
            if (header_end) |he| {
                if (req_buf.items.len >= he + content_len) break;
            }
            if (req_buf.items.len > 32 * 1024 * 1024) return error.RequestTooLarge;
        }

        const he = header_end orelse return;
        const header_text = req_buf.items[0..he];
        const body = req_buf.items[he..@min(req_buf.items.len, he + content_len)];

        const line_end = std.mem.indexOf(u8, header_text, "\r\n") orelse return;
        const first_line = header_text[0..line_end];
        var parts = std.mem.splitScalar(u8, first_line, ' ');
        const method = parts.next() orelse return;
        const raw_path = parts.next() orelse return;
        const path = if (std.mem.indexOfScalar(u8, raw_path, '?')) |q| raw_path[0..q] else raw_path;

        if (std.mem.eql(u8, method, "OPTIONS")) {
            _ = net.sendAll(sock, "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\nConnection: close\r\n\r\n");
            return;
        }

        if (std.mem.eql(u8, method, "GET") and std.mem.eql(u8, path, "/health")) {
            const txt = try std.fmt.allocPrint(self.a, "{{\"status\":\"ok\",\"engine\":\"tensorfold-vulkan_tf\",\"version\":\"0.1.0\",\"device\":\"{s}\",\"arch\":\"{s}\",\"chat_style\":\"{s}\",\"wmma\":{},\"uma\":{},\"ray_query\":{},\"vision\":{},\"speculative\":{},\"prefix_cache\":{},\"paged_kv\":{},\"qk4_packed\":{},\"tfq3\":{},\"model\":\"{s}\",\"max_context\":{d}}}", .{
                self.ctx.deviceName(),
                self.archName(),
                @tagName(self.tok.chat_style),
                self.useWmma(),
                self.ctx.caps.is_uma,
                self.ctx.caps.has_ray_query,
                self.vision != null,
                self.hasSpeculative(),
                self.hasPrefixCache(),
                self.backend == .inkling2 and self.backend.inkling2.global_pages != null,
                self.hasQk4Packed(),
                self.hasTfq3(),
                self.model_name,
                self.maxContext(),
            });
            defer self.a.free(txt);
            sendJson(sock, 200, txt);
            return;
        }

        if (std.mem.eql(u8, method, "GET") and std.mem.eql(u8, path, "/v1/models")) {
            const txt = try std.fmt.allocPrint(self.a, "{{\"object\":\"list\",\"data\":[{{\"id\":\"{s}\",\"object\":\"model\",\"owned_by\":\"tensorfold\",\"arch\":\"{s}\",\"context_length\":{d},\"vision\":{}}}]}}", .{
                self.model_name, self.archName(), self.maxContext(), self.vision != null,
            });
            defer self.a.free(txt);
            sendJson(sock, 200, txt);
            return;
        }

        if (std.mem.eql(u8, method, "POST") and (std.mem.eql(u8, path, "/v1/chat/completions") or std.mem.eql(u8, path, "/v1/completions"))) {
            const is_chat = std.mem.eql(u8, path, "/v1/chat/completions");
            try self.handleCompletion(sock, body, is_chat);
            return;
        }

        if (std.mem.eql(u8, method, "POST") and std.mem.eql(u8, path, "/v1/stream-parallel")) {
            try self.handleStreamParallel(sock, body);
            return;
        }

        sendError(sock, 404, "not_found_error", "endpoint not found");
    }

    fn handleCompletion(self: *ServerEngine, sock: net.Socket, body: []const u8, is_chat: bool) !void {
        const parsed = std.json.parseFromSlice(std.json.Value, self.a, body, .{}) catch {
            sendError(sock, 400, "invalid_request_error", "invalid JSON body");
            return;
        };
        defer parsed.deinit();
        if (parsed.value != .object) {
            sendError(sock, 400, "invalid_request_error", "JSON body must be an object");
            return;
        }
        const obj = parsed.value.object;

        const max_tokens: usize = getJsonUsize(obj, "max_tokens", getJsonUsize(obj, "max_completion_tokens", 8192));
        const stream = getJsonBool(obj, "stream", false);
        var include_usage = true;
        if (obj.get("stream_options")) |so| {
            if (so == .object) include_usage = getJsonBool(so.object, "include_usage", true);
        }
        var enable_thinking = getJsonBool(obj, "enable_thinking", false);
        if (obj.get("chat_template_kwargs")) |ctk| {
            if (ctk == .object) enable_thinking = getJsonBool(ctk.object, "enable_thinking", enable_thinking);
        }

        const rep_pen = getJsonF32(obj, "repetition_penalty", 1.0);
        const sampling = samp_mod.SamplingParams{
            .temperature = getJsonF32(obj, "temperature", 0.0),
            .top_p = getJsonF32(obj, "top_p", 1.0),
            .top_k = @intCast(getJsonUsize(obj, "top_k", 0)),
            .min_p = getJsonF32(obj, "min_p", 0.0),
            .seed = @intCast(getJsonUsize(obj, "seed", 42)),
            .repetition_penalty = if (rep_pen > 0.0) rep_pen else 1.0,
            .frequency_penalty = getJsonF32(obj, "frequency_penalty", 0.0),
            .presence_penalty = getJsonF32(obj, "presence_penalty", 0.0),
        };
        const stop_matcher = StopMatcher.parse(obj);

        var image_sources: std.ArrayList([]const u8) = .empty;
        defer image_sources.deinit(self.a);
        if (obj.get("images")) |iv| {
            if (iv == .array) {
                for (iv.array.items) |it| {
                    if (it == .string and it.string.len > 0) try image_sources.append(self.a, it.string);
                }
            }
        }

        var user_text_flat: std.ArrayList(u8) = .empty;
        defer user_text_flat.deinit(self.a);

        var plain_prompt_ids: ?[]u32 = null;
        defer if (plain_prompt_ids) |p| self.a.free(p);
        var shared_prefix_end: usize = 0;
        var tok_ms: f64 = 0.0;

        if (is_chat) {
            const msgs_val = obj.get("messages") orelse {
                sendError(sock, 400, "invalid_request_error", "missing messages");
                return;
            };
            if (msgs_val != .array) {
                sendError(sock, 400, "invalid_request_error", "messages must be an array");
                return;
            }
            var msgs = try self.a.alloc(Tokenizer.ChatMessage, msgs_val.array.items.len);
            defer self.a.free(msgs);
            var tmp_strs: std.ArrayList([]u8) = .empty;
            defer {
                for (tmp_strs.items) |s| self.a.free(s);
                tmp_strs.deinit(self.a);
            }
            for (msgs_val.array.items, 0..) |item, i| {
                if (item != .object) {
                    sendError(sock, 400, "invalid_request_error", "each message must be an object");
                    return;
                }
                const mo = item.object;
                const role_v = mo.get("role") orelse {
                    sendError(sock, 400, "invalid_request_error", "message missing role");
                    return;
                };
                if (role_v != .string) {
                    sendError(sock, 400, "invalid_request_error", "message role must be a string");
                    return;
                }
                const role = role_v.string;
                var content: []const u8 = "";
                if (mo.get("content")) |cv| {
                    if (cv == .string) {
                        content = cv.string;
                    } else if (cv == .array) {
                        var txt_acc: std.ArrayList(u8) = .empty;
                        errdefer txt_acc.deinit(self.a);
                        for (cv.array.items) |part| {
                            if (part != .object) continue;
                            const po = part.object;
                            if (po.get("image_url")) |iu| {
                                if (iu == .string and iu.string.len > 0) {
                                    try image_sources.append(self.a, iu.string);
                                } else if (iu == .object) {
                                    if (iu.object.get("url")) |uv| {
                                        if (uv == .string and uv.string.len > 0) try image_sources.append(self.a, uv.string);
                                    }
                                }
                            } else if (po.get("image")) |imv| {
                                if (imv == .string and imv.string.len > 0) try image_sources.append(self.a, imv.string);
                            }
                            if (po.get("text")) |tv| {
                                if (tv == .string) try txt_acc.appendSlice(self.a, tv.string);
                            }
                        }
                        const owned = try txt_acc.toOwnedSlice(self.a);
                        try tmp_strs.append(self.a, owned);
                        content = owned;
                    }
                }
                if (content.len > 0) {
                    if (user_text_flat.items.len > 0) try user_text_flat.append(self.a, '\n');
                    try user_text_flat.appendSlice(self.a, content);
                }
                msgs[i] = .{ .role = role, .content = content };
            }
            if (image_sources.items.len == 0) {
                const t_enc0 = os.nowMs();
                const rendered = if (self.tok.chat_style == .inkling2)
                    try formatInkling2ChatRequest(self.a, obj, msgs_val.array.items)
                else
                    try self.tok.formatChatStyleMessages(self.a, msgs, true, enable_thinking);
                defer self.a.free(rendered);
                plain_prompt_ids = try self.tok.encode(self.a, rendered);
                if (self.enable_prefix_cache and self.tok.chat_style == .inkling2) {
                    const shared_bytes = findInkling2SharedPrefixBytes(rendered);
                    if (shared_bytes > 0) {
                        const static_ids = try self.tok.encode(self.a, rendered[0..shared_bytes]);
                        defer self.a.free(static_ids);
                        // A BPE token can straddle the boundary in a coalesced message.
                        shared_prefix_end = std.mem.findDiff(u32, static_ids, plain_prompt_ids.?) orelse static_ids.len;
                    }
                }
                tok_ms = os.nowMs() - t_enc0;
            }
        } else {
            const p = obj.get("prompt") orelse {
                sendError(sock, 400, "invalid_request_error", "missing prompt");
                return;
            };
            if (p != .string) {
                sendError(sock, 400, "invalid_request_error", "prompt must be a string");
                return;
            }
            try user_text_flat.appendSlice(self.a, p.string);
            if (image_sources.items.len == 0) {
                plain_prompt_ids = try self.tok.encode(self.a, p.string);
            }
        }

        // Encode multimodal images when image_url entries are supplied.
        var vis_embs_all: std.ArrayList(f32) = .empty;
        defer vis_embs_all.deinit(self.a);
        var vis_prompt_ids: ?[]u32 = null;
        defer if (vis_prompt_ids) |vp| self.a.free(vp);
        var vis_img_tok_id: u32 = 0;

        if (image_sources.items.len > 0) {
            const vis = self.vision orelse {
                sendError(sock, 400, "invalid_request_error", "model does not include a vision encoder");
                return;
            };
            var img_counts: std.ArrayList(u32) = .empty;
            defer img_counts.deinit(self.a);
            for (image_sources.items) |src| {
                var enc = vis.encodeImage(self.a, src) catch {
                    sendError(sock, 400, "invalid_request_error", "failed to decode or encode image");
                    return;
                };
                defer enc.deinit(self.a);
                try vis_embs_all.appendSlice(self.a, enc.embs);
                try img_counts.append(self.a, enc.num_tokens);
            }
            vis_prompt_ids = try vision_mod.buildMultimodalPrompt(
                self.a,
                self.tok,
                vis.c,
                user_text_flat.items,
                img_counts.items,
                is_chat,
                enable_thinking,
            );
            vis_img_tok_id = vis.c.image_token_id;
        }

        const prompt_ids: []const u32 = vis_prompt_ids orelse plain_prompt_ids.?;
        if (prompt_ids.len == 0) {
            sendError(sock, 400, "invalid_request_error", "empty prompt");
            return;
        }
        const max_ctx = self.maxContext();
        if (prompt_ids.len >= max_ctx) {
            const msg = try std.fmt.allocPrint(self.a, "prompt length ({d} tokens) exceeds max_context ({d})", .{ prompt_ids.len, max_ctx });
            defer self.a.free(msg);
            sendError(sock, 400, "invalid_request_error", msg);
            return;
        }
        const avail_tokens: usize = @as(usize, max_ctx) - prompt_ids.len;
        const max_tokens_clamped: u32 = @intCast(@min(max_tokens, avail_tokens));

        const Ink2Phase = enum { idle, after_model, thinking, text, tool_json };

        const EmitCtx = struct {
            a: std.mem.Allocator,
            sock: net.Socket,
            tok: *Tokenizer,
            model_name: []const u8,
            is_chat: bool,
            is_inkling2: bool,
            stream: bool,
            stops: StopMatcher,
            pending: std.ArrayList(u8) = .empty,
            full_text: std.ArrayList(u8) = .empty,
            full_reasoning: std.ArrayList(u8) = .empty,
            tool_calls: std.ArrayList(ParsedToolCall) = .empty,
            ink2_phase: Ink2Phase = .idle,
            ink2_header: std.ArrayList(u8) = .empty,
            ink2_tool_buf: std.ArrayList(u8) = .empty,
            hit_stop: bool = false,

            fn deinit(s: *@This()) void {
                s.pending.deinit(s.a);
                s.full_text.deinit(s.a);
                s.full_reasoning.deinit(s.a);
                for (s.tool_calls.items) |*tc| tc.deinit(s.a);
                s.tool_calls.deinit(s.a);
                s.ink2_header.deinit(s.a);
                s.ink2_tool_buf.deinit(s.a);
            }

            fn writeDeltaField(s: *@This(), field: []const u8, text: []const u8) void {
                if (text.len == 0) return;
                var buf: std.ArrayList(u8) = .empty;
                defer buf.deinit(s.a);
                if (s.is_chat) {
                    buf.appendSlice(s.a, "data: {\"id\":\"vulkan_tf\",\"object\":\"chat.completion.chunk\",\"model\":\"") catch return;
                    appendJsonEscaped(s.a, &buf, s.model_name) catch return;
                    buf.appendSlice(s.a, "\",\"choices\":[{\"index\":0,\"delta\":{\"") catch return;
                    buf.appendSlice(s.a, field) catch return;
                    buf.appendSlice(s.a, "\":\"") catch return;
                    appendJsonEscaped(s.a, &buf, text) catch return;
                    buf.appendSlice(s.a, "\"},\"finish_reason\":null}]}\n\n") catch return;
                } else {
                    buf.appendSlice(s.a, "data: {\"id\":\"vulkan_tf\",\"object\":\"text_completion\",\"model\":\"") catch return;
                    appendJsonEscaped(s.a, &buf, s.model_name) catch return;
                    buf.appendSlice(s.a, "\",\"choices\":[{\"index\":0,\"text\":\"") catch return;
                    appendJsonEscaped(s.a, &buf, text) catch return;
                    buf.appendSlice(s.a, "\"},\"finish_reason\":null}]}\n\n") catch return;
                }
                if (!net.sendAll(s.sock, buf.items)) s.hit_stop = true;
            }

            fn writeDelta(s: *@This(), text: []const u8) void {
                s.writeDeltaField("content", text);
            }

            fn writeToolCallDelta(s: *@This(), idx: usize, tc: ParsedToolCall) void {
                var buf: std.ArrayList(u8) = .empty;
                defer buf.deinit(s.a);
                buf.appendSlice(s.a, "data: {\"id\":\"vulkan_tf\",\"object\":\"chat.completion.chunk\",\"model\":\"") catch return;
                appendJsonEscaped(s.a, &buf, s.model_name) catch return;
                var id_hdr: [96]u8 = undefined;
                const hdr = std.fmt.bufPrint(&id_hdr, "\",\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{{\"index\":{d},\"id\":\"", .{idx}) catch return;
                buf.appendSlice(s.a, hdr) catch return;
                appendJsonEscaped(s.a, &buf, tc.id) catch return;
                buf.appendSlice(s.a, "\",\"type\":\"function\",\"function\":{\"name\":\"") catch return;
                appendJsonEscaped(s.a, &buf, tc.name) catch return;
                buf.appendSlice(s.a, "\",\"arguments\":\"") catch return;
                appendJsonEscaped(s.a, &buf, tc.args_json) catch return;
                buf.appendSlice(s.a, "\"}}]},\"finish_reason\":null}]}\n\n") catch return;
                if (!net.sendAll(s.sock, buf.items)) s.hit_stop = true;
            }

            fn emitContentText(s: *@This(), piece: []const u8) bool {
                if (piece.len == 0) return true;
                if (!s.stream) {
                    s.full_text.appendSlice(s.a, piece) catch return false;
                    if (s.stops.count > 0) {
                        if (s.stops.findEarliest(s.full_text.items)) |pos| {
                            s.full_text.items.len = pos;
                            s.hit_stop = true;
                            return false;
                        }
                    }
                    return true;
                }
                if (s.stops.count == 0) {
                    s.writeDelta(piece);
                    return !s.hit_stop;
                }
                s.pending.appendSlice(s.a, piece) catch return false;
                if (s.stops.findEarliest(s.pending.items)) |pos| {
                    s.writeDelta(s.pending.items[0..pos]);
                    s.pending.clearRetainingCapacity();
                    s.hit_stop = true;
                    return false;
                }
                const hold = s.stops.max_len - 1;
                if (s.pending.items.len > hold) {
                    const flush_n = s.pending.items.len - hold;
                    s.writeDelta(s.pending.items[0..flush_n]);
                    std.mem.copyForwards(u8, s.pending.items[0..hold], s.pending.items[flush_n..]);
                    s.pending.items.len = hold;
                }
                return !s.hit_stop;
            }

            fn finalizeToolCall(s: *@This()) void {
                const tc = parseInkling2ToolPayload(s.a, s.tool_calls.items.len, s.ink2_header.items, s.ink2_tool_buf.items) catch return;
                const idx = s.tool_calls.items.len;
                s.tool_calls.append(s.a, tc) catch {
                    var tmp = tc;
                    tmp.deinit(s.a);
                    return;
                };
                if (s.stream) {
                    s.writeToolCallDelta(idx, s.tool_calls.items[idx]);
                }
            }

            fn onInk2Piece(s: *@This(), piece: []const u8) bool {
                if (std.mem.eql(u8, piece, "<|content_model_end_sampling|>")) {
                    if (s.ink2_phase == .tool_json and s.ink2_tool_buf.items.len > 0) {
                        s.finalizeToolCall();
                        s.ink2_tool_buf.clearRetainingCapacity();
                    }
                    s.ink2_phase = .idle;
                    return false;
                }
                if (std.mem.eql(u8, piece, "<|message_model|>")) {
                    s.ink2_phase = .after_model;
                    s.ink2_header.clearRetainingCapacity();
                    return true;
                }
                if (std.mem.eql(u8, piece, "<|content_thinking|>")) {
                    s.ink2_phase = .thinking;
                    return true;
                }
                if (std.mem.eql(u8, piece, "<|content_text|>")) {
                    s.ink2_phase = .text;
                    return true;
                }
                if (std.mem.eql(u8, piece, "<|content_invoke_tool_json|>") or std.mem.eql(u8, piece, "<|content_invoke_tool_text|>")) {
                    s.ink2_phase = .tool_json;
                    s.ink2_tool_buf.clearRetainingCapacity();
                    return true;
                }
                if (std.mem.eql(u8, piece, "<|end_message|>")) {
                    if (s.ink2_phase == .tool_json) {
                        s.finalizeToolCall();
                        s.ink2_tool_buf.clearRetainingCapacity();
                    }
                    s.ink2_header.clearRetainingCapacity();
                    s.ink2_phase = .idle;
                    return !s.hit_stop;
                }
                switch (s.ink2_phase) {
                    .after_model => {
                        s.ink2_header.appendSlice(s.a, piece) catch return false;
                        return true;
                    },
                    .thinking => {
                        if (s.stream) {
                            s.writeDeltaField("reasoning_content", piece);
                            return !s.hit_stop;
                        }
                        s.full_reasoning.appendSlice(s.a, piece) catch return false;
                        return true;
                    },
                    .tool_json => {
                        s.ink2_tool_buf.appendSlice(s.a, piece) catch return false;
                        return true;
                    },
                    .text, .idle => return s.emitContentText(piece),
                }
            }

            fn onTok(raw: ?*anyopaque, tok_id: u32) bool {
                const s: *@This() = @ptrCast(@alignCast(raw.?));
                if (s.hit_stop) return false;
                const piece = s.tok.decodeToken(tok_id);
                if (s.is_inkling2) return s.onInk2Piece(piece);
                return s.emitContentText(piece);
            }

            fn flushRemainder(s: *@This()) void {
                if (s.is_inkling2 and s.ink2_phase == .tool_json and s.ink2_tool_buf.items.len > 0) {
                    s.finalizeToolCall();
                    s.ink2_tool_buf.clearRetainingCapacity();
                    s.ink2_phase = .idle;
                }
                if (!s.hit_stop and s.pending.items.len > 0) {
                    s.writeDelta(s.pending.items);
                    s.pending.clearRetainingCapacity();
                }
            }
        };

        var emit_ctx = EmitCtx{
            .a = self.a,
            .sock = sock,
            .tok = self.tok,
            .model_name = self.model_name,
            .is_chat = is_chat,
            .is_inkling2 = is_chat and (self.tok.chat_style == .inkling2),
            .stream = stream,
            .stops = stop_matcher,
        };
        defer emit_ctx.deinit();

        if (stream) {
            _ = net.sendAll(sock, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n");
        }

        const has_penalties = (sampling.repetition_penalty != 1.0 and sampling.repetition_penalty > 0.0) or
            sampling.frequency_penalty != 0.0 or sampling.presence_penalty != 0.0;
        const is_greedy = (sampling.temperature <= 1e-6) and !has_penalties;

        const gen_opts = model_mod.GenOptions{
            .max_tokens = max_tokens_clamped,
            .sampling = sampling,
            .stop_on_eos = true,
        };

        var stats: model_mod.GenStats = .{};
        switch (self.backend) {
            .standard => |m| {
                if (vis_embs_all.items.len > 0) {
                    try m.reset();
                    const tp0 = os.nowMs();
                    const first_tok = try m.prefillWithEmbeddings(prompt_ids, vis_embs_all.items, vis_img_tok_id);
                    const pp_ms = os.nowMs() - tp0;
                    stats = try m.generateFromFirstToken(prompt_ids, first_tok, 0, pp_ms, gen_opts, EmitCtx.onTok, &emit_ctx, null);
                } else if (self.drafter != null and is_greedy) {
                    const runner = (try self.ensureDFlashRunner()).?;
                    stats = try runner.generateModel(prompt_ids, max_tokens_clamped, true, EmitCtx.onTok, &emit_ctx);
                } else if (self.ensurePrefixCache()) |pc| {
                    const pf = try pc.prefillCached(prompt_ids, !is_greedy);
                    var gen_toks: std.ArrayList(u32) = .empty;
                    defer gen_toks.deinit(self.a);
                    stats = try m.generateFromFirstToken(
                        prompt_ids,
                        pf.next_tok,
                        @intCast(pf.cached_tokens),
                        pf.prefill_ms + pf.restore_ms,
                        gen_opts,
                        EmitCtx.onTok,
                        &emit_ctx,
                        &gen_toks,
                    );
                    if (m.pos > prompt_ids.len and gen_toks.items.len > 0) {
                        const fed = @min(gen_toks.items.len, @as(usize, m.pos) - prompt_ids.len);
                        const last_next = if (fed < gen_toks.items.len) gen_toks.items[fed] else 0;
                        pc.commitGenerated(gen_toks.items[0..fed], last_next) catch {};
                    }
                } else {
                    stats = try m.generate(prompt_ids, gen_opts, EmitCtx.onTok, &emit_ctx);
                }
            },
            .inkling2 => |ink2| {
                const prefixes: Inkling2SystemPrefixes = .{
                    .shared = shared_prefix_end,
                    .full = findInkling2SystemPrefixEnd(self.tok, prompt_ids),
                };
                stats = try runInkling2GenerateEx(
                    self.a,
                    ink2,
                    prompt_ids,
                    gen_opts,
                    self.draft_depth,
                    self.enable_prefix_cache,
                    &self.ink2_prev_tokens,
                    &self.ink2_snaps,
                    prefixes,
                    EmitCtx.onTok,
                    &emit_ctx,
                );
                var log_buf: [256]u8 = undefined;
                if (std.fmt.bufPrint(&log_buf, "[REQ] prompt={d} cached={d} new={d} gen={d} tok={d:.1}ms prefill={d:.1}ms decode={d:.1}ms tps={d:.1}\n", .{
                    stats.prompt_tokens,
                    stats.cached_tokens,
                    stats.prompt_tokens -| stats.cached_tokens,
                    stats.completion_tokens,
                    tok_ms,
                    stats.prefill_ms,
                    stats.decode_ms,
                    stats.tok_per_sec,
                })) |ls| {
                    os.writeStderr(ls);
                } else |_| {}
            },
        }

        emit_ctx.flushRemainder();
        const finish_reason: []const u8 = if (emit_ctx.tool_calls.items.len > 0)
            "tool_calls"
        else if (emit_ctx.hit_stop or stats.completion_tokens < max_tokens_clamped)
            "stop"
        else
            "length";

        if (stream) {
            const obj_kind = if (is_chat) "chat.completion.chunk" else "text_completion";
            if (include_usage) {
                const done_chunk = try std.fmt.allocPrint(self.a, "data: {{\"id\":\"vulkan_tf\",\"object\":\"{s}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"cached_tokens\":{d},\"tok_per_sec\":{d:.1}}}}}\n\ndata: [DONE]\n\n", .{
                    obj_kind, finish_reason, stats.prompt_tokens, stats.completion_tokens, stats.prompt_tokens + stats.completion_tokens, stats.cached_tokens, stats.tok_per_sec,
                });
                defer self.a.free(done_chunk);
                _ = net.sendAll(sock, done_chunk);
            } else {
                const done_chunk = try std.fmt.allocPrint(self.a, "data: {{\"id\":\"vulkan_tf\",\"object\":\"{s}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{s}\"}}]}}\n\ndata: [DONE]\n\n", .{
                    obj_kind, finish_reason,
                });
                defer self.a.free(done_chunk);
                _ = net.sendAll(sock, done_chunk);
            }
            return;
        }

        var json_buf: std.ArrayList(u8) = .empty;
        defer json_buf.deinit(self.a);
        if (is_chat) {
            try json_buf.appendSlice(self.a, "{\"id\":\"vulkan_tf\",\"object\":\"chat.completion\",\"model\":\"");
            try appendJsonEscaped(self.a, &json_buf, self.model_name);
            try json_buf.appendSlice(self.a, "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\"");
            if (emit_ctx.full_text.items.len == 0 and emit_ctx.tool_calls.items.len > 0) {
                try json_buf.appendSlice(self.a, ",\"content\":null");
            } else {
                try json_buf.appendSlice(self.a, ",\"content\":\"");
                try appendJsonEscaped(self.a, &json_buf, emit_ctx.full_text.items);
                try json_buf.append(self.a, '"');
            }
            if (emit_ctx.full_reasoning.items.len > 0) {
                try json_buf.appendSlice(self.a, ",\"reasoning_content\":\"");
                try appendJsonEscaped(self.a, &json_buf, emit_ctx.full_reasoning.items);
                try json_buf.append(self.a, '"');
            }
            if (emit_ctx.tool_calls.items.len > 0) {
                try json_buf.appendSlice(self.a, ",\"tool_calls\":[");
                for (emit_ctx.tool_calls.items, 0..) |tc, ti| {
                    if (ti > 0) try json_buf.append(self.a, ',');
                    try json_buf.appendSlice(self.a, "{\"id\":\"");
                    try appendJsonEscaped(self.a, &json_buf, tc.id);
                    try json_buf.appendSlice(self.a, "\",\"type\":\"function\",\"function\":{\"name\":\"");
                    try appendJsonEscaped(self.a, &json_buf, tc.name);
                    try json_buf.appendSlice(self.a, "\",\"arguments\":\"");
                    try appendJsonEscaped(self.a, &json_buf, tc.args_json);
                    try json_buf.appendSlice(self.a, "\"}}");
                }
                try json_buf.append(self.a, ']');
            }
            try json_buf.appendSlice(self.a, "},\"finish_reason\":\"");
            try json_buf.appendSlice(self.a, finish_reason);
            try json_buf.appendSlice(self.a, "\"}]");
        } else {
            try json_buf.appendSlice(self.a, "{\"id\":\"vulkan_tf\",\"object\":\"text_completion\",\"model\":\"");
            try appendJsonEscaped(self.a, &json_buf, self.model_name);
            try json_buf.appendSlice(self.a, "\",\"choices\":[{\"index\":0,\"text\":\"");
            try appendJsonEscaped(self.a, &json_buf, emit_ctx.full_text.items);
            try json_buf.appendSlice(self.a, "\",\"finish_reason\":\"");
            try json_buf.appendSlice(self.a, finish_reason);
            try json_buf.appendSlice(self.a, "\"}]");
        }
        const usage = try std.fmt.allocPrint(self.a, ",\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"cached_tokens\":{d},\"rounds\":{d},\"drafts_accepted\":{d},\"drafts_proposed\":{d},\"prefill_ms\":{d:.2},\"decode_ms\":{d:.2},\"tok_per_sec\":{d:.1}}}}}", .{
            stats.prompt_tokens,
            stats.completion_tokens,
            stats.prompt_tokens + stats.completion_tokens,
            stats.cached_tokens,
            stats.rounds,
            stats.drafts_accepted,
            stats.drafts_proposed,
            stats.prefill_ms,
            stats.decode_ms,
            stats.tok_per_sec,
        });
        defer self.a.free(usage);
        try json_buf.appendSlice(self.a, usage);
        sendJson(sock, 200, json_buf.items);
    }

    fn handleStreamParallel(self: *ServerEngine, sock: net.Socket, body: []const u8) !void {
        const parsed = std.json.parseFromSlice(std.json.Value, self.a, body, .{}) catch {
            sendError(sock, 400, "invalid_request_error", "invalid JSON body");
            return;
        };
        defer parsed.deinit();
        if (parsed.value != .object) {
            sendError(sock, 400, "invalid_request_error", "JSON body must be an object");
            return;
        }
        const obj = parsed.value.object;
        const stream = getJsonBool(obj, "stream", false);
        const def_max_tokens: u32 = @intCast(getJsonUsize(obj, "max_tokens", 128));
        const def_temp: f32 = getJsonF32(obj, "temperature", 0.0);
        const seed: u64 = @intCast(getJsonUsize(obj, "seed", 42));

        var shared_str: []const u8 = "";
        if (obj.get("shared_prompt")) |v| {
            if (v == .string) shared_str = v.string;
        } else if (obj.get("shared_prefix")) |v| {
            if (v == .string) shared_str = v.string;
        }

        var raw_deltas: std.ArrayList([]const u8) = .empty;
        defer raw_deltas.deinit(self.a);
        var stream_max: std.ArrayList(u32) = .empty;
        defer stream_max.deinit(self.a);
        var stream_temp: std.ArrayList(f32) = .empty;
        defer stream_temp.deinit(self.a);
        var use_full_prompts = false;

        if (obj.get("delta_prompts")) |dpv| {
            if (dpv != .array) {
                sendError(sock, 400, "invalid_request_error", "delta_prompts must be an array");
                return;
            }
            for (dpv.array.items) |it| {
                if (it != .string) {
                    sendError(sock, 400, "invalid_request_error", "delta_prompts entries must be strings");
                    return;
                }
                try raw_deltas.append(self.a, it.string);
                try stream_max.append(self.a, def_max_tokens);
                try stream_temp.append(self.a, def_temp);
            }
        } else if (obj.get("streams")) |sv| {
            if (sv != .array) {
                sendError(sock, 400, "invalid_request_error", "streams must be an array");
                return;
            }
            for (sv.array.items) |it| {
                if (it == .string) {
                    try raw_deltas.append(self.a, it.string);
                    try stream_max.append(self.a, def_max_tokens);
                    try stream_temp.append(self.a, def_temp);
                } else if (it == .object) {
                    const so = it.object;
                    const dv = so.get("delta") orelse so.get("prompt");
                    const ds = if (dv != null and dv.? == .string) dv.?.string else "";
                    try raw_deltas.append(self.a, ds);
                    try stream_max.append(self.a, @intCast(getJsonUsize(so, "max_tokens", def_max_tokens)));
                    try stream_temp.append(self.a, getJsonF32(so, "temperature", def_temp));
                }
            }
        } else if (obj.get("prompts")) |pv| {
            if (pv != .array) {
                sendError(sock, 400, "invalid_request_error", "prompts must be an array");
                return;
            }
            use_full_prompts = true;
            for (pv.array.items) |it| {
                if (it != .string) {
                    sendError(sock, 400, "invalid_request_error", "prompts entries must be strings");
                    return;
                }
                try raw_deltas.append(self.a, it.string);
                try stream_max.append(self.a, def_max_tokens);
                try stream_temp.append(self.a, def_temp);
            }
        } else {
            sendError(sock, 400, "invalid_request_error", "missing delta_prompts, streams, or prompts");
            return;
        }

        const n_streams = raw_deltas.items.len;
        if (n_streams == 0 or n_streams > batch_mod.max_streams) {
            sendError(sock, 400, "invalid_request_error", "stream count must be between 1 and 16");
            return;
        }

        if (obj.get("max_tokens")) |mv| {
            if (mv == .array) {
                for (0..@min(mv.array.items.len, n_streams)) |i| {
                    if (mv.array.items[i] == .integer and mv.array.items[i].integer >= 0) {
                        stream_max.items[i] = @intCast(mv.array.items[i].integer);
                    }
                }
            }
        }
        if (obj.get("temperature")) |tv| {
            if (tv == .array) {
                for (0..@min(tv.array.items.len, n_streams)) |i| {
                    stream_temp.items[i] = switch (tv.array.items[i]) {
                        .float => |f| @floatCast(f),
                        .integer => |iv| @floatFromInt(iv),
                        else => stream_temp.items[i],
                    };
                }
            }
        }

        var owned_tok_lists: std.ArrayList([]u32) = .empty;
        defer {
            for (owned_tok_lists.items) |sl| self.a.free(sl);
            owned_tok_lists.deinit(self.a);
        }

        var shared_ids: []const u32 = &.{};
        var delta_slices: [batch_mod.max_streams][]const u32 = undefined;

        if (use_full_prompts) {
            var full_slices: [batch_mod.max_streams][]const u32 = undefined;
            for (0..n_streams) |i| {
                const enc = try self.tok.encode(self.a, raw_deltas.items[i]);
                try owned_tok_lists.append(self.a, enc);
                full_slices[i] = enc;
            }
            const lcp = batch_mod.longestCommonPrefix(full_slices[0..n_streams]);
            shared_ids = full_slices[0][0..lcp];
            for (0..n_streams) |i| delta_slices[i] = full_slices[i][lcp..];
        } else {
            if (shared_str.len > 0) {
                const enc_s = try self.tok.encode(self.a, shared_str);
                try owned_tok_lists.append(self.a, enc_s);
                shared_ids = enc_s;
            }
            for (0..n_streams) |i| {
                if (raw_deltas.items[i].len > 0) {
                    const enc_d = try self.tok.encode(self.a, raw_deltas.items[i]);
                    try owned_tok_lists.append(self.a, enc_d);
                    delta_slices[i] = enc_d;
                } else {
                    delta_slices[i] = &.{};
                }
            }
        }

        const max_ctx = self.maxContext();
        var specs: [batch_mod.max_streams]batch_mod.StreamSpec = undefined;
        for (0..n_streams) |i| {
            const total_in = shared_ids.len + delta_slices[i].len;
            if (total_in == 0 or total_in >= max_ctx) {
                sendError(sock, 400, "invalid_request_error", "stream prompt empty or exceeds max_context");
                return;
            }
            const avail: u32 = @intCast(@as(usize, max_ctx) - total_in);
            specs[i] = .{
                .delta_tokens = delta_slices[i],
                .max_tokens = @min(stream_max.items[i], avail),
                .sampling = .{
                    .temperature = stream_temp.items[i],
                    .seed = seed +% i,
                },
            };
        }

        const WaveEmit = struct {
            a: std.mem.Allocator,
            sock: net.Socket,
            tok: *Tokenizer,
            stream: bool,
            texts: [batch_mod.max_streams]std.ArrayList(u8) = @splat(.empty),
            counts: [batch_mod.max_streams]usize = @splat(0),
            dead: bool = false,

            fn deinit(w: *@This(), n: usize) void {
                for (0..n) |i| w.texts[i].deinit(w.a);
            }

            fn onWaveTok(raw: ?*anyopaque, sid: usize, tok_id: u32) bool {
                const w: *@This() = @ptrCast(@alignCast(raw.?));
                if (w.dead) return false;
                const piece = w.tok.decodeToken(tok_id);
                w.counts[sid] += 1;
                if (!w.stream) {
                    w.texts[sid].appendSlice(w.a, piece) catch return false;
                    return true;
                }
                var buf: std.ArrayList(u8) = .empty;
                defer buf.deinit(w.a);
                var hdr: [96]u8 = undefined;
                const hs = std.fmt.bufPrint(&hdr, "data: {{\"stream\":{d},\"token_id\":{d},\"text\":\"", .{ sid, tok_id }) catch return false;
                buf.appendSlice(w.a, hs) catch return false;
                appendJsonEscaped(w.a, &buf, piece) catch return false;
                buf.appendSlice(w.a, "\"}\n\n") catch return false;
                if (!net.sendAll(w.sock, buf.items)) {
                    w.dead = true;
                    return false;
                }
                return true;
            }
        };

        var emit = WaveEmit{
            .a = self.a,
            .sock = sock,
            .tok = self.tok,
            .stream = stream,
        };
        defer emit.deinit(n_streams);

        if (stream) {
            _ = net.sendAll(sock, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n");
        }

        var wstats: batch_mod.WaveStats = .{
            .num_streams = n_streams,
            .prefix_tokens = shared_ids.len,
        };

        if (self.ensureWaveRunner()) |wr| {
            wstats = try wr.streamParallel(shared_ids, specs[0..n_streams], WaveEmit.onWaveTok, &emit);
        } else {
            const t_all = os.nowMs();
            var full_ids: std.ArrayList(u32) = .empty;
            defer full_ids.deinit(self.a);
            for (0..n_streams) |sid| {
                full_ids.clearRetainingCapacity();
                try full_ids.appendSlice(self.a, shared_ids);
                try full_ids.appendSlice(self.a, specs[sid].delta_tokens);
                const SeqCtx = struct {
                    emit: *WaveEmit,
                    sid: usize,
                    fn cb(raw: ?*anyopaque, tid: u32) bool {
                        const c: *@This() = @ptrCast(@alignCast(raw.?));
                        return WaveEmit.onWaveTok(c.emit, c.sid, tid);
                    }
                };
                var sctx = SeqCtx{ .emit = &emit, .sid = sid };
                const st = switch (self.backend) {
                    .standard => |m| try m.generate(full_ids.items, .{
                        .max_tokens = specs[sid].max_tokens,
                        .sampling = specs[sid].sampling,
                        .stop_on_eos = true,
                    }, SeqCtx.cb, &sctx),
                    .inkling2 => |ink2| try runInkling2Generate(
                        self.a,
                        ink2,
                        full_ids.items,
                        .{
                            .max_tokens = specs[sid].max_tokens,
                            .sampling = specs[sid].sampling,
                            .stop_on_eos = true,
                        },
                        self.draft_depth,
                        false,
                        &self.ink2_prev_tokens,
                        SeqCtx.cb,
                        &sctx,
                    ),
                };
                wstats.per_stream_tokens[sid] = st.completion_tokens;
                wstats.total_generated += st.completion_tokens;
                wstats.prefill_ms += st.prefill_ms;
                wstats.decode_ms += st.decode_ms;
            }
            if (wstats.decode_ms <= 0.0) wstats.decode_ms = os.nowMs() - t_all;
        }

        if (stream) {
            const done = try std.fmt.allocPrint(self.a, "data: {{\"done\":true,\"usage\":{{\"prefix_tokens\":{d},\"cached_tokens\":{d},\"total_generated\":{d},\"tok_per_sec\":{d:.1}}}}}\n\ndata: [DONE]\n\n", .{
                wstats.prefix_tokens, wstats.cached_tokens, wstats.total_generated, wstats.decodeTokPerSec(),
            });
            defer self.a.free(done);
            _ = net.sendAll(sock, done);
            return;
        }

        var json_buf: std.ArrayList(u8) = .empty;
        defer json_buf.deinit(self.a);
        try json_buf.appendSlice(self.a, "{\"object\":\"parallel.wave\",\"model\":\"");
        try appendJsonEscaped(self.a, &json_buf, self.model_name);
        try json_buf.appendSlice(self.a, "\",\"streams\":[");
        for (0..n_streams) |i| {
            if (i > 0) try json_buf.append(self.a, ',');
            var s_hdr: [64]u8 = undefined;
            const sh = std.fmt.bufPrint(&s_hdr, "{{\"index\":{d},\"text\":\"", .{i}) catch unreachable;
            try json_buf.appendSlice(self.a, sh);
            try appendJsonEscaped(self.a, &json_buf, emit.texts[i].items);
            var s_tail: [64]u8 = undefined;
            const stail = std.fmt.bufPrint(&s_tail, "\",\"tokens\":{d}}}", .{emit.counts[i]}) catch unreachable;
            try json_buf.appendSlice(self.a, stail);
        }
        const tail = try std.fmt.allocPrint(self.a, "],\"usage\":{{\"prefix_tokens\":{d},\"cached_tokens\":{d},\"total_generated\":{d},\"prefill_ms\":{d:.2},\"decode_ms\":{d:.2},\"tok_per_sec\":{d:.1}}}}}", .{
            wstats.prefix_tokens, wstats.cached_tokens, wstats.total_generated, wstats.prefill_ms, wstats.decode_ms, wstats.decodeTokPerSec(),
        });
        defer self.a.free(tail);
        try json_buf.appendSlice(self.a, tail);
        sendJson(sock, 200, json_buf.items);
    }
};

fn resolveTurnEndId(a: std.mem.Allocator, tok: *const Tokenizer) u32 {
    const s = tok.turnEndToken();
    if (s.len == 0) return 0;
    const ids = tok.encode(a, s) catch return 0;
    defer a.free(ids);
    return if (ids.len == 1) ids[0] else 0;
}

fn parseContentLength(headers: []const u8) usize {
    var it = std.mem.splitSequence(u8, headers, "\r\n");
    while (it.next()) |line| {
        if (line.len >= 15 and std.ascii.eqlIgnoreCase(line[0..15], "content-length:")) {
            const val = std.mem.trim(u8, line[15..], " \t");
            return std.fmt.parseInt(usize, val, 10) catch 0;
        }
    }
    return 0;
}

fn parseIpv4(host: []const u8) ?u32 {
    if (std.mem.eql(u8, host, "localhost")) return 0x7F000001;
    var parts = std.mem.splitScalar(u8, host, '.');
    var out: u32 = 0;
    var count: usize = 0;
    while (parts.next()) |p| {
        if (count >= 4) return null;
        const v = std.fmt.parseInt(u8, p, 10) catch return null;
        out = (out << 8) | @as(u32, v);
        count += 1;
    }
    return if (count == 4) out else null;
}

fn sendError(sock: net.Socket, status: u16, err_type: []const u8, msg: []const u8) void {
    var buf: [512]u8 = undefined;
    const body = std.fmt.bufPrint(&buf, "{{\"error\":{{\"message\":\"{s}\",\"type\":\"{s}\"}}}}", .{ msg, err_type }) catch
        "{\"error\":{\"message\":\"request error\",\"type\":\"invalid_request_error\"}}";
    sendJson(sock, status, body);
}

fn sendJson(sock: net.Socket, status: u16, body: []const u8) void {
    var hdr_buf: [256]u8 = undefined;
    const status_txt = switch (status) {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        else => "Internal Server Error",
    };
    const hdr = std.fmt.bufPrint(&hdr_buf, "HTTP/1.1 {d} {s}\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n", .{
        status, status_txt, body.len,
    }) catch return;
    _ = net.sendAll(sock, hdr);
    _ = net.sendAll(sock, body);
}

fn appendJsonEscaped(a: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    for (s) |ch| {
        switch (ch) {
            '"' => try out.appendSlice(a, "\\\""),
            '\\' => try out.appendSlice(a, "\\\\"),
            '\n' => try out.appendSlice(a, "\\n"),
            '\r' => try out.appendSlice(a, "\\r"),
            '\t' => try out.appendSlice(a, "\\t"),
            0x00...0x08, 0x0B, 0x0C, 0x0E...0x1F => {
                var esc: [6]u8 = undefined;
                const e = std.fmt.bufPrint(&esc, "\\u{x:0>4}", .{ch}) catch unreachable;
                try out.appendSlice(a, e);
            },
            else => try out.append(a, ch),
        }
    }
}

fn getJsonUsize(obj: std.json.ObjectMap, key: []const u8, fallback: usize) usize {
    const v = obj.get(key) orelse return fallback;
    return switch (v) {
        .integer => |i| if (i >= 0) @intCast(i) else fallback,
        else => fallback,
    };
}

fn getJsonF32(obj: std.json.ObjectMap, key: []const u8, fallback: f32) f32 {
    const v = obj.get(key) orelse return fallback;
    return switch (v) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => fallback,
    };
}

fn getJsonBool(obj: std.json.ObjectMap, key: []const u8, fallback: bool) bool {
    const v = obj.get(key) orelse return fallback;
    return switch (v) {
        .bool => |b| b,
        else => fallback,
    };
}

const ParsedToolCall = struct {
    id: []u8,
    name: []u8,
    args_json: []u8,

    fn deinit(self: *ParsedToolCall, a: std.mem.Allocator) void {
        a.free(self.id);
        a.free(self.name);
        a.free(self.args_json);
    }
};

fn appendCompactJson(a: std.mem.Allocator, out: *std.ArrayList(u8), v: std.json.Value, sort_keys: bool) !void {
    switch (v) {
        .null => try out.appendSlice(a, "null"),
        .bool => |b| try out.appendSlice(a, if (b) "true" else "false"),
        .integer => |i| {
            var nb: [32]u8 = undefined;
            const s = std.fmt.bufPrint(&nb, "{d}", .{i}) catch unreachable;
            try out.appendSlice(a, s);
        },
        .float => |f| {
            var nb: [48]u8 = undefined;
            const s = std.fmt.bufPrint(&nb, "{d}", .{f}) catch unreachable;
            try out.appendSlice(a, s);
        },
        .number_string => |ns| try out.appendSlice(a, ns),
        .string => |s| {
            try out.append(a, '"');
            try appendJsonEscaped(a, out, s);
            try out.append(a, '"');
        },
        .array => |arr| {
            try out.append(a, '[');
            for (arr.items, 0..) |it, idx| {
                if (idx > 0) try out.append(a, ',');
                try appendCompactJson(a, out, it, sort_keys);
            }
            try out.append(a, ']');
        },
        .object => |obj| {
            try out.append(a, '{');
            if (sort_keys and obj.count() > 1) {
                var keys = try a.alloc([]const u8, obj.count());
                defer a.free(keys);
                var ki: usize = 0;
                var it = obj.iterator();
                while (it.next()) |e| {
                    keys[ki] = e.key_ptr.*;
                    ki += 1;
                }
                std.mem.sort([]const u8, keys, {}, struct {
                    fn lt(_: void, lhs: []const u8, rhs: []const u8) bool {
                        return std.mem.order(u8, lhs, rhs) == .lt;
                    }
                }.lt);
                for (keys, 0..) |k, idx| {
                    if (idx > 0) try out.append(a, ',');
                    try out.append(a, '"');
                    try appendJsonEscaped(a, out, k);
                    try out.appendSlice(a, "\":");
                    try appendCompactJson(a, out, obj.get(k).?, sort_keys);
                }
            } else {
                var idx: usize = 0;
                var it = obj.iterator();
                while (it.next()) |e| {
                    if (idx > 0) try out.append(a, ',');
                    try out.append(a, '"');
                    try appendJsonEscaped(a, out, e.key_ptr.*);
                    try out.appendSlice(a, "\":");
                    try appendCompactJson(a, out, e.value_ptr.*, sort_keys);
                    idx += 1;
                }
            }
            try out.append(a, '}');
        },
    }
}

fn resolveInkling2Effort(obj: std.json.ObjectMap, buf: *[16]u8) []const u8 {
    if (obj.get("reasoning_effort")) |rv| {
        switch (rv) {
            .string => |raw| {
                const s = std.mem.trim(u8, raw, " \t\r\n");
                if (std.ascii.eqlIgnoreCase(s, "none") or std.ascii.eqlIgnoreCase(s, "off")) return "0";
                if (std.ascii.eqlIgnoreCase(s, "minimal")) return "0.1";
                if (std.ascii.eqlIgnoreCase(s, "low")) return "0.2";
                if (std.ascii.eqlIgnoreCase(s, "medium")) return "0.7";
                if (std.ascii.eqlIgnoreCase(s, "high")) return "0.9";
                if (std.ascii.eqlIgnoreCase(s, "xhigh") or std.ascii.eqlIgnoreCase(s, "max")) return "0.99";
            },
            .float => |f| {
                const c = std.math.clamp(f, 0.0, 0.99);
                if (c <= 0.0) return "0";
                return std.fmt.bufPrint(buf, "{d:.2}", .{c}) catch "0.9";
            },
            .integer => |i| {
                if (i <= 0) return "0";
                return "0.99";
            },
            else => {},
        }
    }
    if (obj.get("enable_thinking")) |ev| {
        if (ev == .bool) return if (ev.bool) "0.9" else "0";
    }
    if (obj.get("chat_template_kwargs")) |ctk| {
        if (ctk == .object) {
            if (ctk.object.get("enable_thinking")) |ev| {
                if (ev == .bool) return if (ev.bool) "0.9" else "0";
            }
        }
    }
    return "0.9";
}

fn lookupToolNameById(msgs: []const std.json.Value, tool_call_id: []const u8) ?[]const u8 {
    for (msgs) |item| {
        if (item != .object) continue;
        const mo = item.object;
        const rv = mo.get("role") orelse continue;
        if (rv != .string or !std.mem.eql(u8, rv.string, "assistant")) continue;
        const tcs = mo.get("tool_calls") orelse continue;
        if (tcs != .array) continue;
        for (tcs.array.items) |tc| {
            if (tc != .object) continue;
            const idv = tc.object.get("id") orelse continue;
            if (idv != .string or !std.mem.eql(u8, idv.string, tool_call_id)) continue;
            const fnv = tc.object.get("function") orelse continue;
            if (fnv != .object) continue;
            const nv = fnv.object.get("name") orelse continue;
            if (nv == .string and nv.string.len > 0) return nv.string;
        }
    }
    return null;
}

pub fn formatInkling2ChatRequest(a: std.mem.Allocator, obj: std.json.ObjectMap, msgs: []const std.json.Value) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);

    if (obj.get("tools")) |tv| {
        if (tv == .array and tv.array.items.len > 0) {
            try out.appendSlice(a, "<|message_system|>tool_declare<|content_xml|>[");
            var emitted_tools: usize = 0;
            for (tv.array.items) |t_item| {
                if (t_item != .object) continue;
                const to = t_item.object;
                const fn_obj = if (to.get("function")) |fv| (if (fv == .object) fv.object else to) else to;
                const name_v = fn_obj.get("name") orelse continue;
                if (name_v != .string or name_v.string.len == 0) continue;
                const desc_s: []const u8 = if (fn_obj.get("description")) |dv| (if (dv == .string) dv.string else "") else "";
                const type_s: []const u8 = if (to.get("type")) |ty| (if (ty == .string and ty.string.len > 0) ty.string else "function") else "function";
                if (emitted_tools > 0) try out.append(a, ',');
                try out.appendSlice(a, "{\"description\":\"");
                try appendJsonEscaped(a, &out, desc_s);
                try out.appendSlice(a, "\",\"name\":\"");
                try appendJsonEscaped(a, &out, name_v.string);
                try out.appendSlice(a, "\",\"parameters\":");
                if (fn_obj.get("parameters")) |pv| {
                    try appendCompactJson(a, &out, pv, true);
                } else {
                    try out.appendSlice(a, "{}");
                }
                try out.appendSlice(a, ",\"type\":\"");
                try appendJsonEscaped(a, &out, type_s);
                try out.appendSlice(a, "\"}");
                emitted_tools += 1;
            }
            try out.appendSlice(a, "]<|end_message|>");
        }
    }

    var eff_buf: [16]u8 = undefined;
    const effort = resolveInkling2Effort(obj, &eff_buf);
    var effort_emitted = false;

    for (msgs) |item| {
        if (item != .object) continue;
        const mo = item.object;
        const rv = mo.get("role") orelse continue;
        if (rv != .string) continue;
        const raw_role = rv.string;
        const is_sys = std.mem.eql(u8, raw_role, "system") or std.mem.eql(u8, raw_role, "developer");
        const is_asst = std.mem.eql(u8, raw_role, "assistant") or std.mem.eql(u8, raw_role, "model");
        const is_tool = std.mem.eql(u8, raw_role, "tool");

        if (!effort_emitted and !is_sys) {
            try out.appendSlice(a, "<|message_system|><|content_text|>Thinking effort level: ");
            try out.appendSlice(a, effort);
            try out.appendSlice(a, "<|end_message|>");
            effort_emitted = true;
        }

        const rtok: []const u8 = if (is_sys)
            "<|message_system|>"
        else if (is_asst)
            "<|message_model|>"
        else if (is_tool)
            "<|message_tool|>"
        else
            "<|message_user|>";

        var header_name: []const u8 = "";
        if (is_tool) {
            if (mo.get("name")) |nv| {
                if (nv == .string and nv.string.len > 0) header_name = nv.string;
            }
            if (header_name.len == 0) {
                if (mo.get("tool_call_id")) |idv| {
                    if (idv == .string and idv.string.len > 0) {
                        header_name = lookupToolNameById(msgs, idv.string) orelse "";
                    }
                }
            }
        } else if (is_asst) {
            if (mo.get("name")) |nv| {
                if (nv == .string and nv.string.len > 0) header_name = nv.string;
            }
        }

        const has_rc = is_asst and blk: {
            const rc = mo.get("reasoning_content") orelse break :blk false;
            break :blk (rc == .string and rc.string.len > 0);
        };
        const has_tcs = is_asst and blk: {
            const tc = mo.get("tool_calls") orelse break :blk false;
            break :blk (tc == .array and tc.array.items.len > 0);
        };

        if (has_rc) {
            try out.appendSlice(a, rtok);
            try out.appendSlice(a, header_name);
            try out.appendSlice(a, "<|content_thinking|>");
            try out.appendSlice(a, mo.get("reasoning_content").?.string);
            try out.appendSlice(a, "<|end_message|>");
        }

        if (mo.get("content")) |cv| {
            if (cv == .string) {
                if (cv.string.len > 0 or !(is_asst and (has_tcs or has_rc))) {
                    try out.appendSlice(a, rtok);
                    try out.appendSlice(a, header_name);
                    try out.appendSlice(a, "<|content_text|>");
                    try out.appendSlice(a, cv.string);
                    try out.appendSlice(a, "<|end_message|>");
                }
            } else if (cv == .array) {
                for (cv.array.items) |part| {
                    if (part == .string) {
                        try out.appendSlice(a, rtok);
                        try out.appendSlice(a, header_name);
                        try out.appendSlice(a, "<|content_text|>");
                        try out.appendSlice(a, part.string);
                        try out.appendSlice(a, "<|end_message|>");
                    } else if (part == .object) {
                        if (part.object.get("text")) |tv| {
                            if (tv == .string) {
                                try out.appendSlice(a, rtok);
                                try out.appendSlice(a, header_name);
                                try out.appendSlice(a, "<|content_text|>");
                                try out.appendSlice(a, tv.string);
                                try out.appendSlice(a, "<|end_message|>");
                            }
                        }
                    }
                }
            } else if (!(is_asst and (has_tcs or has_rc))) {
                try out.appendSlice(a, rtok);
                try out.appendSlice(a, header_name);
                try out.appendSlice(a, "<|content_text|><|end_message|>");
            }
        } else if (!(is_asst and (has_tcs or has_rc))) {
            try out.appendSlice(a, rtok);
            try out.appendSlice(a, header_name);
            try out.appendSlice(a, "<|content_text|><|end_message|>");
        }

        if (has_tcs) {
            for (mo.get("tool_calls").?.array.items) |tc_val| {
                if (tc_val != .object) continue;
                const fn_v = tc_val.object.get("function") orelse continue;
                if (fn_v != .object) continue;
                const fn_name_v = fn_v.object.get("name") orelse continue;
                if (fn_name_v != .string or fn_name_v.string.len == 0) continue;
                try out.appendSlice(a, "<|message_model|>");
                try out.appendSlice(a, fn_name_v.string);
                try out.appendSlice(a, "<|content_invoke_tool_json|>{\"name\":\"");
                try appendJsonEscaped(a, &out, fn_name_v.string);
                try out.appendSlice(a, "\",\"args\":");
                if (fn_v.object.get("arguments")) |av| {
                    if (av == .string) {
                        const parsed_args = std.json.parseFromSlice(std.json.Value, a, av.string, .{}) catch null;
                        if (parsed_args) |pa| {
                            defer pa.deinit();
                            try appendCompactJson(a, &out, pa.value, true);
                        } else {
                            try out.appendSlice(a, "{}");
                        }
                    } else if (av == .object) {
                        try appendCompactJson(a, &out, av, true);
                    } else {
                        try out.appendSlice(a, "{}");
                    }
                } else {
                    try out.appendSlice(a, "{}");
                }
                try out.appendSlice(a, "}<|end_message|>");
            }
        }

        if (is_asst) {
            try out.appendSlice(a, "<|content_model_end_sampling|>");
        }
    }

    if (!effort_emitted) {
        try out.appendSlice(a, "<|message_system|><|content_text|>Thinking effort level: ");
        try out.appendSlice(a, effort);
        try out.appendSlice(a, "<|end_message|>");
    }

    return out.toOwnedSlice(a);
}

pub fn parseInkling2ToolPayload(a: std.mem.Allocator, index: usize, header_name: []const u8, payload: []const u8) !ParsedToolCall {
    const trimmed = std.mem.trim(u8, payload, " \t\r\n");
    const hdr_trimmed = std.mem.trim(u8, header_name, " \t\r\n");
    var name_owned: ?[]u8 = null;
    errdefer if (name_owned) |no| a.free(no);
    var args_owned: ?[]u8 = null;
    errdefer if (args_owned) |ao| a.free(ao);

    if (std.json.parseFromSlice(std.json.Value, a, trimmed, .{})) |parsed| {
        defer parsed.deinit();
        if (parsed.value == .object) {
            const o = parsed.value.object;
            if (o.get("name")) |nv| {
                if (nv == .string and nv.string.len > 0) {
                    name_owned = try a.dupe(u8, nv.string);
                }
            }
            if (o.get("args") orelse o.get("arguments")) |av| {
                if (av == .string) {
                    args_owned = try a.dupe(u8, av.string);
                } else {
                    var ab: std.ArrayList(u8) = .empty;
                    errdefer ab.deinit(a);
                    try appendCompactJson(a, &ab, av, false);
                    args_owned = try ab.toOwnedSlice(a);
                }
            } else {
                var ab: std.ArrayList(u8) = .empty;
                errdefer ab.deinit(a);
                try appendCompactJson(a, &ab, parsed.value, false);
                args_owned = try ab.toOwnedSlice(a);
            }
        }
    } else |_| {}

    const id_s = try std.fmt.allocPrint(a, "call_{d}", .{index});
    errdefer a.free(id_s);
    const name_s = name_owned orelse try a.dupe(u8, if (hdr_trimmed.len > 0) hdr_trimmed else "tool");
    name_owned = null;
    errdefer a.free(name_s);
    const args_s = args_owned orelse try a.dupe(u8, if (trimmed.len > 0) trimmed else "{}");
    return .{ .id = id_s, .name = name_s, .args_json = args_s };
}

test "inkling2 multi-turn prefix reuse matcher" {
    const prev = [_]u32{ 10, 20, 30, 40 };
    const next_ok = [_]u32{ 10, 20, 30, 40, 50, 60 };
    const next_same = [_]u32{ 10, 20, 30, 40 };
    const next_short = [_]u32{ 10, 20 };
    const next_mismatch = [_]u32{ 10, 20, 99, 40, 50 };

    try std.testing.expectEqual(@as(usize, 4), ink2PrefixReuseLen(&prev, &next_ok, 4, false, true));
    try std.testing.expectEqual(@as(usize, 0), ink2PrefixReuseLen(&prev, &next_ok, 4, false, false));
    try std.testing.expectEqual(@as(usize, 0), ink2PrefixReuseLen(&prev, &next_ok, 4, true, true));
    try std.testing.expectEqual(@as(usize, 0), ink2PrefixReuseLen(&prev, &next_ok, 3, false, true));
    try std.testing.expectEqual(@as(usize, 0), ink2PrefixReuseLen(&prev, &next_ok, 5, false, true));
    try std.testing.expectEqual(@as(usize, 0), ink2PrefixReuseLen(&.{}, &next_ok, 0, false, true));
    try std.testing.expectEqual(@as(usize, 0), ink2PrefixReuseLen(&prev, &next_same, 4, false, true));
    try std.testing.expectEqual(@as(usize, 0), ink2PrefixReuseLen(&prev, &next_short, 4, false, true));
    try std.testing.expectEqual(@as(usize, 0), ink2PrefixReuseLen(&prev, &next_mismatch, 4, false, true));
}

test "inkling2 prefix snapshot eviction protects anchors from short side prompts" {
    const cap: usize = 65536;
    try std.testing.expect(!shouldSaveInk2Snapshot(256, 0, cap));
    try std.testing.expect(shouldSaveInk2Snapshot(640, 0, cap));
    try std.testing.expect(shouldSaveInk2Snapshot(12000, 0, cap));
    try std.testing.expect(!shouldSaveInk2Snapshot(640, 12000, cap));
    try std.testing.expect(!shouldSaveInk2Snapshot(1500, 12000, cap));
    try std.testing.expect(shouldSaveInk2Snapshot(12000, 28667, cap));
    try std.testing.expect(shouldSaveInk2Snapshot(12500, 12000, cap));
    try std.testing.expect(!shouldSaveInk2Snapshot(70000, 12000, cap));
}

test "inkling2 system snapshots retain a reused prefix across other sessions" {
    const a = std.testing.allocator;
    var ctx: gpu.Context = undefined;
    var cache: Inkling2Snapshots = .{};
    defer for (&cache.entries) |*slot| {
        if (slot.*) |*snap| snap.deinit(a, &ctx);
    };

    for (1..5) |value| {
        cache.storeSystem(a, &ctx, .{ .tokens = try a.dupe(u32, &.{@intCast(value)}) });
    }
    const first = &.{ 1, 99 };
    const hit = cache.bestMatch(first, 0) orelse return error.TestExpectedEqual;
    cache.touch(hit);
    cache.storeSystem(a, &ctx, .{ .tokens = try a.dupe(u32, &.{5}) });
    try std.testing.expect(cache.bestMatch(first, 0) != null);
    try std.testing.expect(cache.bestMatch(&.{ 2, 99 }, 0) == null);
    try std.testing.expect(cache.bestMatch(first, 1) == null);
}

test "inkling2 shares the prefix before project context, preserving each folder suffix" {
    const tools = "<|message_system|>tool_declare<|content_xml|>[]<|end_message|>";
    const system = "<|message_system|><|content_text|>";
    const shared = tools ++ system ++ "Shared instructions\n\n";
    const a = shared ++ "<project-context>\nFolder A<|end_message|><|message_user|>";
    const b = shared ++ "<project-context>\nFolder B<|end_message|><|message_user|>";
    try std.testing.expectEqualStrings(shared, a[0..findInkling2SharedPrefixBytes(a)]);
    try std.testing.expectEqualStrings(shared, b[0..findInkling2SharedPrefixBytes(b)]);
    const split = tools ++ system ++ "Shared instructions<|end_message|>";
    try std.testing.expectEqual(split.len, findInkling2SharedPrefixBytes(split ++ system ++ "<project-context>\nFolder A<|end_message|>"));
    try std.testing.expectEqual(@as(usize, 0), findInkling2SharedPrefixBytes(system ++ "An inline <project-context> reference<|end_message|>"));
}

test "inkling2 chat request formatting and tool call payload parsing" {
    const a = std.testing.allocator;
    const req_json =
        \\{"reasoning_effort":"medium","tools":[{"type":"function","function":{"name":"read","description":"Read file","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}}],"messages":[{"role":"system","content":"You are helpful."},{"role":"user","content":"Read a.txt"},{"role":"assistant","reasoning_content":"Check a.txt","content":null,"tool_calls":[{"id":"call_0","type":"function","function":{"name":"read","arguments":"{\"path\":\"a.txt\"}"}}]},{"role":"tool","tool_call_id":"call_0","content":"hello"}]}
    ;
    const parsed = try std.json.parseFromSlice(std.json.Value, a, req_json, .{});
    defer parsed.deinit();
    const obj = parsed.value.object;
    const rendered = try formatInkling2ChatRequest(a, obj, obj.get("messages").?.array.items);
    defer a.free(rendered);

    try std.testing.expect(std.mem.indexOf(u8, rendered, "<|message_system|>tool_declare<|content_xml|>[") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "<|message_system|><|content_text|>Thinking effort level: 0.7<|end_message|>") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "<|message_model|><|content_thinking|>Check a.txt<|end_message|>") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "<|message_model|>read<|content_invoke_tool_json|>{\"name\":\"read\",\"args\":{\"path\":\"a.txt\"}}<|end_message|><|content_model_end_sampling|>") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "<|message_tool|>read<|content_text|>hello<|end_message|>") != null);

    var tc = try parseInkling2ToolPayload(a, 0, "read", "{\"name\":\"read\",\"args\":{\"path\":\"a.txt\"}}");
    defer tc.deinit(a);
    try std.testing.expectEqualStrings("call_0", tc.id);
    try std.testing.expectEqualStrings("read", tc.name);
    try std.testing.expectEqualStrings("{\"path\":\"a.txt\"}", tc.args_json);
}
