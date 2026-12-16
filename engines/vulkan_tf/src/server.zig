//! Vulkan HTTP server ownership, listener and endpoint routing.
const Inkling2Snapshots = @import("server_inkling.zig").Inkling2Snapshots;
const Model = @import("model.zig").Model;
const Tokenizer = @import("tokenizer.zig").Tokenizer;
const appendJsonEscaped = @import("server_request.zig").appendJsonEscaped;
const batch_mod = @import("batch.zig");
const drafter_mod = @import("drafter.zig");
pub const findInkling2SystemPrefixEnd = @import("server_inkling.zig").findInkling2SystemPrefixEnd;
pub const formatInkling2ChatRequest = @import("server_request.zig").formatInkling2ChatRequest;
const gpu = @import("gpu.zig");
pub const ink2PrefixReuseLen = @import("server_inkling.zig").ink2PrefixReuseLen;
const inkling2 = @import("inkling2.zig");
const net = @import("server_net.zig").net;
const qwen4 = @import("server_qwen4.zig");
const os = @import("os.zig");
const http = @import("server_http.zig");
const origin = @import("server_origin.zig");
pub const parseInkling2ToolPayload = @import("server_request.zig").parseInkling2ToolPayload;
const pcache_mod = @import("prefix_cache.zig");
const slots_mod = @import("server_slots.zig");
pub const runInkling2Generate = @import("server_inkling.zig").runInkling2Generate;
pub const runInkling2GenerateEx = @import("server_inkling.zig").runInkling2GenerateEx;
const sendError = @import("server_http.zig").sendError;
const sendJson = @import("server_http.zig").sendJson;
pub const shouldSaveInk2Snapshot = @import("server_inkling.zig").shouldSaveInk2Snapshot;
const std = @import("std");
const vision_mod = @import("vision.zig");

/// The serving receive/dispatch boundary, also driven by host transports without sockets or a GPU.
pub fn receiveAndDispatch(a: std.mem.Allocator, source: anytype, comptime recvFn: anytype, max_bytes: usize, context: anytype, comptime dispatchFn: anytype) !void {
    var request: std.ArrayList(u8) = .empty;
    defer request.deinit(a);
    var chunk: [8192]u8 = undefined;
    while (true) {
        const received = recvFn(source, &chunk);
        if (received <= 0) {
            if (request.items.len == 0) return;
            return error.IncompleteRequest;
        }
        const n: usize = @intCast(received);
        _ = try http.checkedTotalRequestBytes(request.items.len, n, max_bytes);
        try request.appendSlice(a, chunk[0..n]);
        const head = (try http.parseRequestHead(request.items, max_bytes)) orelse continue;
        if (request.items.len < head.total_bytes) continue;
        try dispatchFn(context, head, request.items[head.header_end..head.total_bytes]);
        return;
    }
}

pub const ServerOptions = struct {
    drafter: ?*drafter_mod.DFlashDrafter = null,
    vision: ?*vision_mod.VisionEncoder = null,
    enable_prefix_cache: bool = true,
};

pub const Backend = union(enum) {
    standard: *Model,
    inkling2: *inkling2.Inkling2Model,
    qwen4: qwen4.Backend,
};

pub const ServerEngine = struct {
    stream_started: bool = false,
    /// Which Host and Origin a request may carry; `serveHost` sets it from the address it listens on.
    origin: origin.Policy = .{},
    a: std.mem.Allocator,
    ctx: ?*gpu.Context = null,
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
    slots: ?slots_mod.SlotTable = null,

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
        var srv: ServerEngine = .{
            .a = a,
            .ctx = ctx,
            .backend = .{ .inkling2 = ink2_model },
            .tok = tok,
            .model_name = model_name,
            .draft_depth = eff_depth,
            .wave_unsupported = true,
        };
        if (slots_mod.prefixTokensFromEnv() catch slotsFatal("Error: VULKAN_TF_INK2_PREFIX_CACHE_TOKENS must be an unsigned integer.\n", .{})) |n| {
            srv.ink2_snaps.max_tokens = n;
        }
        const want = slots_mod.slotCountFromEnv() catch
            slotsFatal("Error: VULKAN_TF_INK2_SLOTS must be an unsigned integer.\n", .{});
        if (want > 1) srv.admitSlots(ink2_model, want);
        return srv;
    }

    fn slotsFatal(comptime fmt: []const u8, args: anytype) noreturn {
        std.debug.print(fmt, args);
        std.process.exit(2);
    }

    fn admitSlots(self: *ServerEngine, m: *inkling2.Inkling2Model, count: u32) void {
        const ctx = self.ctx.?;
        self.initSlots(count) catch |err| switch (err) {
            error.Unsupported => slotsFatal("Error: VULKAN_TF_INK2_SLOTS requires the Inkling-2 backend.\n", .{}),
            else => slotsFatal("Error: failed to allocate {d} context slots: {}.\n", .{ count, err }),
        };
        const heap = gpu.deviceLocalHeapBytes(&ctx.mem_props);
        const per_slot = slots_mod.slotContextBytes(m);
        const live_allocated: u64 = if (m.global_pages == null) 1 else 0;
        const required = ctx.device_bytes_allocated + per_slot * (count - live_allocated);
        if (required > heap) {
            slotsFatal("Error: VULKAN_TF_INK2_SLOTS={d} at this context size requires ~{d} MiB of device memory ({d} MiB allocated + {d} x ~{d} MiB slot context); the device-local heap provides {d} MiB ({d} MiB free).\n", .{
                count,
                required / (1024 * 1024),
                ctx.device_bytes_allocated / (1024 * 1024),
                count - live_allocated,
                per_slot / (1024 * 1024),
                heap / (1024 * 1024),
                (heap -| ctx.device_bytes_allocated) / (1024 * 1024),
            });
        }
        if (m.global_pages == null) {
            std.debug.print("[SLOTS] note: VULKAN_TF_INK2_PAGED_KV=1 is the supported path for VULKAN_TF_INK2_SLOTS > 1 (copy-on-write slot switches).\n", .{});
        }
    }

    pub fn initQwen4(a: std.mem.Allocator, backend: qwen4.Backend, tok: *Tokenizer, model_name: []const u8) ServerEngine {
        return .{ .a = a, .backend = .{ .qwen4 = backend }, .tok = tok, .model_name = model_name, .enable_prefix_cache = false };
    }

    pub fn initSlots(self: *ServerEngine, count: usize) !void {
        if (count <= 1) return;
        if (self.backend != .inkling2) return error.Unsupported;
        self.slots = try slots_mod.SlotTable.init(self.a, count);
    }

    pub fn deinit(self: *ServerEngine) void {
        self.ink2_prev_tokens.deinit(self.a);
        if (self.slots) |*table| {
            table.deinit(self.ctx.?);
            self.slots = null;
        }
        if (self.ink2_snaps.disk_path) |path| self.a.free(path);
        for (&self.ink2_snaps.entries) |*slot| {
            if (slot.*) |*sn| {
                sn.deinit(self.a, self.ctx.?);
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
            .qwen4 => "qwen4_moe",
        };
    }

    pub fn maxContext(self: *const ServerEngine) u32 {
        return switch (self.backend) {
            .standard => |m| m.max_context,
            .inkling2 => |m| m.max_context,
            .qwen4 => |m| m.context,
        };
    }

    fn useWmma(self: *const ServerEngine) bool {
        return switch (self.backend) {
            .standard => |m| m.use_wmma,
            .inkling2 => |m| m.use_wmma,
            .qwen4 => false,
        };
    }

    fn hasSpeculative(self: *const ServerEngine) bool {
        return switch (self.backend) {
            .standard => self.drafter != null,
            .inkling2 => |m| m.hasDSpark(),
            .qwen4 => false,
        };
    }

    fn hasPrefixCache(self: *const ServerEngine) bool {
        return switch (self.backend) {
            .standard => |m| self.enable_prefix_cache and m.c.numShortConvLayers() == 0,
            .inkling2 => self.enable_prefix_cache,
            .qwen4 => false,
        };
    }

    fn hasQk4Packed(self: *const ServerEngine) bool {
        return switch (self.backend) {
            .standard => |m| m.w.qk4_packed_tensors > 0,
            .inkling2 => |m| !m.use_tfq3,
            .qwen4 => false,
        };
    }

    fn hasTfq3(self: *const ServerEngine) bool {
        return switch (self.backend) {
            .standard => |m| m.w.tfq3_tensors > 0,
            .inkling2 => |m| m.use_tfq3,
            .qwen4 => false,
        };
    }

    fn deviceName(self: *const ServerEngine) []const u8 {
        return if (self.backend == .qwen4) self.backend.qwen4.device else self.ctx.?.deviceName();
    }

    fn isUma(self: *const ServerEngine) bool {
        return if (self.backend == .qwen4) self.backend.qwen4.uma else self.ctx.?.caps.is_uma;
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
                            self.ink2_snaps.storeShared(self.a, self.ctx.?, snap);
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

        const cors_setting = os.getEnv("VULKAN_TF_CORS_ORIGIN") orelse "";
        const bound = @import("server_net.zig").parseIpv4(host) orelse 0x7F000001;
        self.origin = .{ .loopback = (bound >> 24) == 127, .allowed = origin.allow(cors_setting) };
        if (cors_setting.len != 0 and self.origin.allowed.len == 0)
            os.writeStderr("VULKAN_TF_CORS_ORIGIN is not an origin such as http://localhost:3000; no other origin is allowed\n");
        const srv = try net.openListen(host, port);
        defer net.closeSock(srv);

        var msg_buf: [512]u8 = undefined;
        if (std.fmt.bufPrint(&msg_buf, "TensorFold vulkan_tf HTTP server listening on http://{s}:{d} (model={s}, device={s}, arch={s}, wmma={}, uma={}, vision={}, spec={}, max_context={d})\n", .{
            host,
            port,
            self.model_name,
            self.deviceName(),
            self.archName(),
            self.useWmma(),
            self.isUma(),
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
                const failure = if (err != error.OutOfDeviceMemory) null else if (self.ctx) |ctx| ctx.last_memory_failure else null;
                if (failure) |details| {
                    var reply: [1024]u8 = undefined;
                    _ = net.sendAll(client, @import("memory_status.zig").response(details, self.stream_started, &reply));
                } else http.sendRequestFailureWith(client, net.sendAll, std.heap.c_allocator, self.stream_started, err);
            };
            net.closeSock(client);
        }
    }

    pub fn ensurePrefixCache(self: *ServerEngine) ?*pcache_mod.HybridPrefixCache {
        const m = switch (self.backend) {
            .standard => |sm| sm,
            .inkling2, .qwen4 => return null,
        };
        if (!self.enable_prefix_cache or m.c.numShortConvLayers() > 0) return null;
        if (self.prefix_cache == null) {
            const im_end = resolveTurnEndId(self.a, self.tok);
            self.prefix_cache = pcache_mod.HybridPrefixCache.init(self.a, m, 8, im_end) catch return null;
        }
        return &self.prefix_cache.?;
    }

    pub fn ensureDFlashRunner(self: *ServerEngine) !?*drafter_mod.DFlashRunner {
        if (self.backend != .standard) return null;
        const d = self.drafter orelse return null;
        if (self.dflash_runner == null) {
            self.dflash_runner = try drafter_mod.DFlashRunner.init(self.a, d);
        }
        return &self.dflash_runner.?;
    }

    pub fn ensureWaveRunner(self: *ServerEngine, n: usize) !?*batch_mod.WaveRunner {
        const m = switch (self.backend) {
            .standard => |sm| sm,
            .inkling2, .qwen4 => return null,
        };
        if (self.wave_unsupported) return null;
        if (self.wave_runner == null) {
            const ms: u32 = @min(m.max_context, 2048);
            self.wave_runner = batch_mod.WaveRunner.init(self.a, m, n, ms) catch |err| {
                if (err != error.Unsupported) return err;
                self.wave_unsupported = true;
                return null;
            };
        }
        try self.wave_runner.?.ensureCapacity(n);
        return &self.wave_runner.?;
    }

    pub fn beginRequest(self: *ServerEngine) void {
        self.stream_started = false;
        if (self.ctx) |ctx| {
            ctx.last_memory_failure = null;
            ctx.requested_context = 0;
        }
    }

    fn handleClient(self: *ServerEngine, sock: net.Socket) !void {
        self.beginRequest();
        const Client = struct {
            engine: *ServerEngine,
            socket: net.Socket,
            fn dispatch(client: @This(), head: http.RequestHead, body: []const u8) !void {
                return client.engine.dispatchRequest(client.socket, head, body);
            }
        };
        const max_bytes: usize = if (self.backend == .qwen4) qwen4.max_request_bytes else 32 * 1024 * 1024;
        receiveAndDispatch(self.a, sock, net.recvChunk, max_bytes, Client{ .engine = self, .socket = sock }, Client.dispatch) catch |err| {
            switch (err) {
                error.RequestTooLarge => sendError(sock, 413, "invalid_request_error", "HTTP request exceeds size limit"),
                error.InvalidRequestLine, error.InvalidHeader, error.ConflictingContentLength, error.TransferEncodingNotSupported, error.IncompleteRequest => sendError(sock, 400, "invalid_request_error", "invalid HTTP request framing"),
                else => return err,
            }
        };
    }

    fn dispatchRequest(self: *ServerEngine, sock: net.Socket, head: http.RequestHead, body: []const u8) !void {
        const method = head.method;
        const path = head.path;

        if (self.origin.refuses(head.head)) |why| {
            sendError(sock, 403, "forbidden", why.message());
            return;
        }

        if (std.mem.eql(u8, method, "OPTIONS")) {
            var options_head: [origin.head_max]u8 = undefined;
            _ = net.sendAll(sock, origin.preflight(&options_head));
            return;
        }

        if (std.mem.eql(u8, method, "GET") and std.mem.eql(u8, path, "/health")) {
            if (self.backend == .qwen4 and !self.backend.qwen4.available(self.backend.qwen4.ctx)) {
                sendError(sock, 503, "engine_unavailable", "Qwen4 Ultra inference is unavailable");
                return;
            }
            const device = try jsonEscapedAlloc(self.a, self.deviceName());
            defer self.a.free(device);
            const name = try jsonEscapedAlloc(self.a, self.model_name);
            defer self.a.free(name);
            const txt = try std.fmt.allocPrint(self.a, "{{\"status\":\"ok\",\"engine\":\"tensorfold-vulkan_tf\",\"version\":\"0.1.0\",\"device\":\"{s}\",\"arch\":\"{s}\",\"chat_style\":\"{s}\",\"wmma\":{},\"uma\":{},\"ray_query\":{},\"vision\":{},\"speculative\":{},\"prefix_cache\":{},\"paged_kv\":{},\"qk4_packed\":{},\"tfq3\":{},\"model\":\"{s}\",\"max_context\":{d},\"slots\":{d}}}", .{
                device,
                self.archName(),
                @tagName(self.tok.chat_style),
                self.useWmma(),
                self.isUma(),
                if (self.ctx) |ctx| ctx.caps.has_ray_query else false,
                self.vision != null,
                self.hasSpeculative(),
                self.hasPrefixCache(),
                self.backend == .inkling2 and self.backend.inkling2.global_pages != null,
                self.hasQk4Packed(),
                self.hasTfq3(),
                name,
                self.maxContext(),
                if (self.slots) |*t| t.slots.len else 1,
            });
            defer self.a.free(txt);
            sendJson(sock, 200, txt);
            return;
        }

        if (std.mem.eql(u8, method, "GET") and std.mem.eql(u8, path, "/v1/models")) {
            const name = try jsonEscapedAlloc(self.a, self.model_name);
            defer self.a.free(name);
            const txt = try std.fmt.allocPrint(self.a, "{{\"object\":\"list\",\"data\":[{{\"id\":\"{s}\",\"object\":\"model\",\"owned_by\":\"tensorfold\",\"arch\":\"{s}\",\"context_length\":{d},\"vision\":{}}}]}}", .{
                name, self.archName(), self.maxContext(), self.vision != null,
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

        if (std.mem.eql(u8, method, "GET") and std.mem.eql(u8, path, "/v1/slots")) {
            var buf: std.ArrayList(u8) = .empty;
            defer buf.deinit(self.a);
            try buf.appendSlice(self.a, "{\"object\":\"list\",\"data\":[");
            if (self.slots) |*table| {
                for (table.slots, 0..) |*s, i| {
                    if (i > 0) try buf.append(self.a, ',');
                    const entry = try std.fmt.allocPrint(self.a, "{{\"index\":{d},\"live\":{},\"bound\":{},\"tokens\":{d}}}", .{
                        i, i == table.live, s.session != null, s.tokens.items.len,
                    });
                    defer self.a.free(entry);
                    try buf.appendSlice(self.a, entry);
                }
            }
            try buf.appendSlice(self.a, "]}");
            sendJson(sock, 200, buf.items);
            return;
        }

        if (std.mem.eql(u8, method, "POST") and std.mem.eql(u8, path, "/v1/slots/release")) {
            const parsed = std.json.parseFromSlice(std.json.Value, self.a, body, .{}) catch {
                sendError(sock, 400, "invalid_request_error", "invalid JSON body");
                return;
            };
            defer parsed.deinit();
            const sid: ?[]const u8 = if (parsed.value == .object) blk: {
                if (parsed.value.object.get("session_id")) |v| {
                    if (v == .string) break :blk v.string;
                }
                break :blk null;
            } else null;
            if (sid == null or sid.?.len == 0) {
                sendError(sock, 400, "invalid_request_error", "missing session_id");
                return;
            }
            const released = self.releaseSlotSession(sid.?);
            const txt = try std.fmt.allocPrint(self.a, "{{\"released\":{}}}", .{released});
            defer self.a.free(txt);
            sendJson(sock, if (released) 200 else 404, txt);
            return;
        }

        sendError(sock, 404, "not_found_error", "endpoint not found");
    }

    pub const handleCompletion = @import("server_completion.zig").Methods.handleCompletion;

    pub const handleStreamParallel = @import("server_parallel.zig").Methods.handleStreamParallel;

    pub const activateSlot = slots_mod.Methods.activateSlot;
    pub const releaseSlotSession = slots_mod.Methods.releaseSlotSession;
};

fn jsonEscapedAlloc(a: std.mem.Allocator, s: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    try appendJsonEscaped(a, &out, s);
    return out.toOwnedSlice(a);
}

fn resolveTurnEndId(a: std.mem.Allocator, tok: *const Tokenizer) u32 {
    const s = tok.turnEndToken();
    if (s.len == 0) return 0;
    const ids = tok.encode(a, s) catch return 0;
    defer a.free(ids);
    return if (ids.len == 1) ids[0] else 0;
}

test {
    _ = @import("server_inkling.zig");
    _ = @import("server_request.zig");
}

test "health and model listings JSON-escape the served model and device names" {
    if (comptime @import("builtin").os.tag == .windows) return error.SkipZigTest;
    const model_mod = @import("model.zig");
    const Fake = struct {
        extern "c" fn socketpair(domain: c_int, kind: c_int, protocol: c_int, sv: *[2]c_int) c_int;
        extern "c" fn shutdown(fd: c_int, how: c_int) c_int;
        fn available(_: *anyopaque) bool {
            return true;
        }
        fn encode(_: *anyopaque, _: std.mem.Allocator, _: qwen4.Prompt) anyerror![]u32 {
            return error.Unsupported;
        }
        fn generate(_: *anyopaque, _: []const u32, _: u32, _: model_mod.TokenCallback, _: ?*anyopaque) anyerror!model_mod.GenStats {
            return error.Unsupported;
        }
    };
    const a = std.testing.allocator;
    var tok = try Tokenizer.loadFromSlice(a, "{\"model\":{\"vocab\":{\"a\":0},\"merges\":[]}}");
    defer tok.deinit();
    var backend_ctx: u8 = 0;
    const name = "team \"a\\b\"\n";
    const device = "GPU \"x\"";
    var srv = ServerEngine.initQwen4(a, .{
        .ctx = &backend_ctx,
        .device = device,
        .context = 4096,
        .uma = false,
        .available = Fake.available,
        .encode = Fake.encode,
        .generate = Fake.generate,
    }, &tok, name);
    defer srv.deinit();
    for ([_][]const u8{ "/health", "/v1/models" }) |path| {
        var sv: [2]c_int = undefined;
        if (Fake.socketpair(1, 1, 0, &sv) != 0) return error.SocketPairFailed;
        defer net.closeSock(sv[0]);
        defer net.closeSock(sv[1]);
        const head: http.RequestHead = .{ .method = "GET", .target = path, .path = path, .version = "HTTP/1.1", .content_length = 0, .header_end = 0, .total_bytes = 0 };
        try srv.dispatchRequest(sv[0], head, "");
        if (Fake.shutdown(sv[0], 1) != 0) return error.ShutdownFailed;
        var wire: std.ArrayList(u8) = .empty;
        defer wire.deinit(a);
        var buf: [2048]u8 = undefined;
        while (true) {
            const n = net.recvChunk(sv[1], &buf);
            if (n < 0) return error.ReceiveFailed;
            if (n == 0) break;
            try wire.appendSlice(a, buf[0..@intCast(n)]);
        }
        const body_at = (std.mem.indexOf(u8, wire.items, "\r\n\r\n") orelse return error.MissingBody) + 4;
        const parsed = try std.json.parseFromSlice(std.json.Value, a, wire.items[body_at..], .{});
        defer parsed.deinit();
        const obj = parsed.value.object;
        if (std.mem.eql(u8, path, "/health")) {
            try std.testing.expectEqualStrings(name, obj.get("model").?.string);
            try std.testing.expectEqualStrings(device, obj.get("device").?.string);
        } else {
            try std.testing.expectEqualStrings(name, obj.get("data").?.array.items[0].object.get("id").?.string);
        }
    }
}
