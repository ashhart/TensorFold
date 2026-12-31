//! Method and path dispatch, as ``do_GET``, ``do_POST`` and ``do_DELETE`` route them.
const speech = @import("speech.zig");
const speech_edit = @import("speech_edit.zig");
const images = @import("images_generations.zig");
const images_edits = @import("images_edits.zig");
const videos = @import("videos_generations.zig");
const embeddings = @import("embeddings.zig");
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const http_conn = @import("http_conn.zig");
const http_body = @import("http_body.zig");
const auth = @import("auth.zig");
const auth_scope = @import("auth_scope.zig");
const cancel_ids = @import("cancel_ids.zig");
const openai = @import("openai.zig");
const responses = @import("responses.zig");
const responses_count = @import("responses_count.zig");
const chat_render = @import("chat_render.zig");
const prefill_route = @import("prefill_route.zig");
const anthropic = @import("anthropic.zig");
const gemini = @import("gemini.zig");
const gemini_route = @import("gemini_route.zig");
const ollama = @import("ollama.zig");
const tokens = @import("tokens.zig");
const decisions = @import("decisions.zig");
const systemone = @import("systemone.zig");
const status = @import("status_routes.zig");
const oecp = @import("oecp.zig");
const witness = @import("witness.zig");
const memory = @import("memory_routes.zig");
const slide = @import("slide.zig");
const myelin_routes = @import("myelin.zig");
const recall = @import("recall_routes.zig");
const imprint = @import("imprint_routes.zig");
const flush = @import("cache_flush.zig");
const touch = @import("cache_touch.zig");
const handover_routes = @import("handover_routes.zig");
const session_routes = @import("session_routes.zig");
const slide_forget = @import("slide_forget.zig");
const media_jobs = @import("media_job_routes.zig");
const voice_routes = @import("drama_voice_routes.zig");
const Server = @import("server.zig").Server;
const request_gate = @import("request_gate.zig");
const admission = @import("request_admission.zig");
const log = @import("log.zig");
const wait = @import("wait_reason.zig");
const Conn = http_conn.Conn;
const Allocator = std.mem.Allocator;

/// DELETE's per-fact route: the fact's id follows it.
const fact_path = "/v1/slide/fact/";
/// DELETE's per-voice route under --manage-voices: the voice's name follows it.
const voice_path = "/v1/voices/";

/// Whether the optional switch handler is registered; authentication uses the same route table condition.
pub fn hasSwitchRoute(srv: *const Server) bool {
    return srv.switch_state != null;
}

pub fn dispatch(srv: *Server, conn: *Conn, a: Allocator) void {
    const m = conn.method;
    const path = auth.routePath(conn.path);
    // DELETE routes that read their own body: the dispatch must leave it on the connection for them
    const delete_body = std.mem.eql(u8, m, "DELETE") and
        (std.mem.eql(u8, path, "/v1/slide/facts") or std.mem.startsWith(u8, path, fact_path) or
            (srv.config.handover and std.mem.eql(u8, path, handover_routes.delete_path)) or media_jobs.itemPath(path) != null);
    // SGLang takes its rerank route by PUT as well as POST: the same handler, admission and key scope
    const put_rerank = std.mem.eql(u8, m, "PUT") and auth_scope.putRoute(path);
    if (!std.mem.eql(u8, m, "POST") and !put_rerank and !delete_body and !consumeBody(conn, a)) return;
    if (std.mem.eql(u8, m, "GET")) return get(srv, conn, a);
    if (std.mem.eql(u8, m, "POST") or put_rerank) return post(srv, conn, a);
    if (std.mem.eql(u8, m, "DELETE")) {
        const route = auth.routePath(conn.path);
        const local = @import("keyless_local.zig");
        if (local.deleting(srv, route)) |what| if (!local.allows(srv, conn)) return local.refuse(conn, a, what, delete_body);
        // the folded-memory deletes borrow the engine's memory vtable: counted, and refused like inference
        if (std.mem.eql(u8, route, "/v1/slide/graph") or std.mem.eql(u8, route, "/v1/slide/facts") or std.mem.startsWith(u8, route, fact_path)) {
            const model_switch_install = @import("model_switch_install.zig");
            const lease = model_switch_install.enter(srv);
            defer lease.release(srv);
            if (lease.why) |why| return leaseRefusal(conn, a, why, !delete_body);
            if (std.mem.eql(u8, route, "/v1/slide/graph")) return slide.forget(srv, conn, a);
            if (std.mem.eql(u8, route, "/v1/slide/facts")) return @import("slide_forget_many.zig").route(srv, conn, a);
            return slide_forget.route(srv, conn, a, route[fact_path.len..]);
        }
        if (std.mem.eql(u8, route, recall.path)) return recall.empty(srv, conn, a);
        // forgotten states are the engine's memory: counted, and refused while it unloads or reloads (#4816)
        if (std.mem.eql(u8, route, "/v1/imprint")) {
            const model_switch_install = @import("model_switch_install.zig");
            const lease = model_switch_install.enter(srv);
            defer lease.release(srv);
            if (lease.why) |why| return leaseRefusal(conn, a, why, !delete_body);
            return imprint.forget(srv, conn, a);
        }
        if (srv.config.voice.manage and std.mem.startsWith(u8, route, voice_path)) return voice_routes.delete(srv, conn, a, route[voice_path.len..]);
        if (std.mem.eql(u8, route, handover_routes.delete_path)) {
            if (srv.config.handover) return handover_routes.delete(srv, conn, a);
            return unknown(conn, a);
        }
        if (videos.looksLike(conn.path)) {
            if (videos.path(conn.path)) |node| return videos.delete(srv, conn, a, node);
            return videos.reject(conn, a);
        }
        // delete routes for slide, recall, imprint, voices, handover, videos, media jobs, and responses
        if (media_jobs.itemPath(route)) |id| return media_jobs.remove(srv, conn, a, id);
        return responses.delete(srv, conn, a, responses.route(route));
    }
    const message = std.fmt.allocPrint(a, "Unsupported method ({s})", .{http_conn.pyRepr(a, m) catch m}) catch return;
    conn.sendError(a, 501, message, null) catch {};
}

fn consumeBody(conn: *Conn, a: Allocator) bool {
    const body = http_body.read(conn, a, http_body.unread_limit) catch {
        conn.close = true;
        conn.sendError(a, 500, "out of memory", null) catch {};
        return false;
    };
    switch (body) {
        .ok => return true,
        .refused => |message| {
            conn.sendError(a, 400, message, null) catch {};
            return false;
        },
    }
}

pub const oom_body = "{\"error\":{\"message\":\"out of memory\",\"type\":\"server_error\",\"param\":null,\"code\":\"out_of_memory\"}}";
pub const pressure_body = "{\"error\":{\"message\":\"memory pressure: retry shortly\",\"type\":\"invalid_request_error\",\"param\":null,\"code\":\"memory_pressure\"}}";

/// Zero-allocation 500 JSON reply when request allocation fails before a response is sent.
pub fn sendOom(conn: *Conn) void {
    conn.close = true;
    conn.sendJsonWith(500, oom_body, &.{.{ "Connection", "close" }});
}

/// Zero-allocation 503 memory-pressure reply when allocating the structured error body itself fails.
pub fn sendPressure(conn: *Conn) void {
    conn.close = true;
    conn.sendJsonWith(503, pressure_body, &.{ .{ "Retry-After", std.fmt.comptimePrint("{d}", .{retry_after_s}) }, .{ "Connection", "close" } });
}

/// Zero-allocation error fallback matching `cx` when allocating the structured error JSON fails.
pub fn sendRefusalFallback(conn: *Conn, cx: *const @import("errors.zig").Cx) void {
    if (cx.kind == .capacity and cx.code != null and std.mem.eql(u8, cx.code.?, wait.memory_pressure)) return sendPressure(conn);
    sendOom(conn);
}

/// Python's ``json.dumps(payload)`` sent as a JSON reply.
pub fn sendValue(conn: *Conn, a: Allocator, code: u16, payload: json.Value) void {
    const body = json.stringify(a, payload, .{}) catch return sendOom(conn);
    if (code == 503) if (payload.get("error")) |err| if (err.get("retry_after")) |retry| {
        if (retry.int64()) |seconds| if (seconds > 0) {
            var text: [24]u8 = undefined;
            const value = std.fmt.bufPrint(&text, "{d}", .{seconds}) catch return;
            return conn.sendJsonWith(code, body, &.{.{ "Retry-After", value }});
        };
    };
    conn.sendJson(code, body);
}

/// The API's own error shape: message, type, param and code, wrapped in ``{"error": ...}``.
pub fn errorValue(a: Allocator, message: []const u8, kind: []const u8, code: []const u8) !json.Value {
    const err = try json.newObject(a);
    try err.put(a, "message", .{ .string = message });
    try err.put(a, "type", .{ .string = kind });
    try err.put(a, "param", .null);
    try err.put(a, "code", .{ .string = code });
    const o = try json.newObject(a);
    try o.put(a, "error", .{ .object = err });
    return .{ .object = o };
}

pub fn unknown(conn: *Conn, a: Allocator) void {
    const message = std.fmt.allocPrint(a, "unknown path {s}", .{conn.requestPath(a)}) catch return;
    const body = std.fmt.allocPrint(a, "{{\"error\": {{\"message\": {s}}}}}", .{json.quote(a, message, .{}) catch return}) catch return;
    conn.sendJson(404, body);
}

fn get(srv: *Server, conn: *Conn, a: Allocator) void {
    const route = auth.routePath(conn.path);
    if (std.mem.eql(u8, route, "/v1/voices")) {
        // the listing names the resident engine's voices: a switch between models owns it (#4816)
        const model_switch = @import("model_switch.zig");
        const held = model_switch.lockRead(srv);
        defer model_switch.unlockRead(srv);
        if (held) return waiting(conn, false, wait.engine_switching);
        if (srv.info.speech == null) return unknown(conn, a);
        const value = @import("speech_voices.zig").listing(srv, a) catch return;
        return sendValue(conn, a, 200, value);
    }
    if (std.mem.eql(u8, route, "/v1/audio/decoders")) {
        const sp = srv.info.speech orelse return unknown(conn, a);
        if (srv.zonos == null) return unknown(conn, a);
        return sendValue(conn, a, 200, @import("zonos_speech.zig").decoders(a, sp) catch return);
    }
    if (std.mem.eql(u8, route, "/v1/audio/controls")) {
        const bundle = (if (srv.zonos) |state| state.bundle else null) orelse return unknown(conn, a);
        return sendValue(conn, a, 200, @import("zonos_steer.zig").document(a, bundle) catch return);
    }
    if (std.mem.eql(u8, route, "/memory") or std.mem.eql(u8, route, "/v1/memory"))
        return memory.get(srv, conn, a) catch {};
    if (responses.route(route)) |rid| {
        if (rid.len > 0) return responses.get(srv, conn, a, rid);
        if (@import("ws_upgrade.zig").requested(conn)) return @import("responses_ws.zig").serve(srv, conn, a);
    }
    if (media_jobs.contentPath(route)) |content| return media_jobs.get(srv, conn, a, content, null);
    if (media_jobs.itemPath(route)) |id| return media_jobs.get(srv, conn, a, null, id);
    if (std.mem.eql(u8, route, "/metrics") or std.mem.eql(u8, route, "/v1/metrics")) return status.metrics(srv, conn, a);
    if (std.mem.eql(u8, route, "/v1/load")) return @import("load_metrics.zig").get(srv, conn, a);
    if (std.mem.eql(u8, route, @import("sioq_switch_types.zig").stats_path)) return @import("sioq_switch_http.zig").getStats(srv, conn, a);
    if (std.mem.eql(u8, route, @import("sioq_switch_types.zig").cost_path)) return @import("sioq_switch_http.zig").getCost(srv, conn, a);
    if (std.mem.eql(u8, route, "/dashboard")) return status.dashboard(srv, conn, a);
    if (std.mem.eql(u8, route, "/stats")) return status.stats(srv, conn, a);
    if (std.mem.eql(u8, route, "/myelin")) return myelin_routes.view(srv, conn, a);
    if (std.mem.eql(u8, route, "/v1/myelin/status")) return myelin_routes.status(srv, conn, a);
    if (std.mem.eql(u8, route, "/v1/myelin/events")) return myelin_routes.events(srv, conn, a);
    if (std.mem.eql(u8, route, "/v1/myelin/source")) return myelin_routes.source(srv, conn, a);
    if (std.mem.eql(u8, route, "/v1/myelin/receipts")) return myelin_routes.receipts(srv, conn, a);
    if (std.mem.eql(u8, route, "/v1/myelin/graph")) return myelin_routes.graph(srv, conn, a);
    if (std.mem.eql(u8, route, "/v1/myelin/export-pckg")) return myelin_routes.exportPckg(srv, conn, a);
    if (std.mem.eql(u8, route, "/v1/myelin/hive/status")) return myelin_routes.hiveStatus(srv, conn, a);
    if (std.mem.eql(u8, route, "/v1/myelin/hive/landscape")) return myelin_routes.hiveLandscape(srv, conn, a);
    if (std.mem.eql(u8, route, "/slide")) return slide.view(srv, conn, a);
    if (std.mem.startsWith(u8, route, "/slide/")) return slide.script(srv, conn, a, route["/slide/".len..]);
    if (std.mem.eql(u8, route, "/v1/slide/graph")) {
        // the graph is read out of the resident engine: a switch between models owns it (#4816)
        const model_switch = @import("model_switch.zig");
        const held = model_switch.lockRead(srv);
        defer model_switch.unlockRead(srv);
        if (held) return waiting(conn, false, wait.engine_switching);
        return slide.graph(srv, conn, a);
    }
    if (std.mem.eql(u8, route, "/v1/slide/inflight")) return @import("slide_memory.zig").inflightStatus(srv, conn, a);
    if (std.mem.eql(u8, route, recall.path)) return recall.get(srv, conn, a);
    if (std.mem.eql(u8, route, "/v1/benchmark/manifest")) return status.manifestRoute(srv, conn, a) catch {};
    if (std.mem.eql(u8, route, witness.path)) return witness.route(srv, conn, a);
    if (std.mem.eql(u8, route, "/.well-known/oecp")) return oecp.capabilities(srv, conn, a);
    if (std.mem.eql(u8, route, "/v1/oecp/capabilities")) return oecp.capabilities(srv, conn, a);
    if (std.mem.eql(u8, route, "/v1/oecp/stats")) return oecp.stats(srv, conn, a);
    if (std.mem.eql(u8, route, "/v1/boot/progress") or std.mem.eql(u8, route, "/v1/status")) if (@import("core").boot_progress.active.load(.acquire)) |state| return @import("early_health.zig").respond(state, conn, a, @import("early_health.zig").now(srv.io));
    if (route.len == 0 or std.mem.eql(u8, route, "/health")) return status.health(srv, conn, a) catch {};
    if (videos.looksLike(conn.path)) {
        if (videos.path(conn.path)) |node| return videos.get(srv, conn, a, node);
        return videos.reject(conn, a);
    }
    if (std.mem.eql(u8, route, "/api/tags")) return ollama.tags(srv, conn, a);
    if (std.mem.eql(u8, route, "/api/show")) return ollama.show(srv, conn, a);
    if (std.mem.eql(u8, route, "/api/ps")) return ollama.ps(srv, conn, a);
    if (std.mem.eql(u8, route, "/api/version")) return ollama.version(srv, conn, a);
    if (gemini_route.isModelsList(route)) return gemini.models(srv, conn, a);
    if (gemini_route.isModelSubpath(route)) return gemini.model(srv, conn, a, route);
    if (auth_scope.modelId(route)) |id| return status.model(srv, conn, a, id) catch {};
    if (std.mem.endsWith(u8, route, "/models")) return status.models(srv, conn, a) catch {};
    unknown(conn, a);
}

/// A refused route's body is read and dropped, so it cannot reach the next request on this connection.
fn discardBody(conn: *Conn, a: Allocator) void {
    _ = http_body.read(conn, a, http_body.limit) catch {};
}

fn post(srv: *Server, conn: *Conn, a: Allocator) void {
    const route = auth.routePath(conn.path);
    if (cancel_ids.match(route)) |rid| { // an admin action: answered at once, outside admission
        discardBody(conn, a);
        return cancel_ids.post(srv, conn, a, rid);
    }
    if (@import("responses_background.zig").cancelPath(route)) |rid| { // cancel bypasses admission
        discardBody(conn, a);
        return @import("responses_background.zig").cancel(srv, conn, a, rid);
    }
    if (videos.cancelPath(conn.path)) |vid| { // cancel bypasses admission
        discardBody(conn, a);
        return videos.cancel(srv, conn, a, vid);
    }
    // an admin action outside admission: it waits for requests, holding no slot
    if (std.mem.eql(u8, route, flush.path)) {
        return flush.post(srv, conn, a);
    }
    if (std.mem.eql(u8, route, touch.path)) return touch.post(srv, conn, a);
    if (media_jobs.cancelPath(route)) |id| {
        discardBody(conn, a);
        return media_jobs.post(srv, conn, a, id);
    }
    if (std.mem.eql(u8, route, media_jobs.collection)) return media_jobs.post(srv, conn, a, null);
    if (std.mem.eql(u8, route, "/v1/myelin/mode")) return myelin_routes.mode(srv, conn, a);
    if (std.mem.eql(u8, route, "/v1/myelin/step")) return myelin_routes.step(srv, conn, a);
    if (std.mem.eql(u8, route, "/v1/myelin/reset")) return myelin_routes.reset(srv, conn, a);
    if (std.mem.eql(u8, route, "/v1/myelin/install")) return myelin_routes.install(srv, conn, a);
    if (std.mem.eql(u8, route, "/v1/myelin/uninstall")) return myelin_routes.uninstall(srv, conn, a);
    if (std.mem.eql(u8, route, "/v1/myelin/check")) return myelin_routes.check(srv, conn, a);
    if (std.mem.eql(u8, route, "/v1/myelin/profile")) return myelin_routes.profile(srv, conn, a);
    if (std.mem.eql(u8, route, "/v1/myelin/graph/inspect")) return myelin_routes.inspectGraph(srv, conn, a);
    if (std.mem.eql(u8, route, "/v1/myelin/graph/fuse")) return myelin_routes.fuseGraph(srv, conn, a);
    if (std.mem.eql(u8, route, "/v1/myelin/hive/sync")) return myelin_routes.hiveSync(srv, conn, a);
    if (session_routes.match(route)) |op| return session_routes.post(srv, conn, a, op);
    // --allow-switch: an admin action outside admission, refused nowhere else when the flag is off (404)
    if (hasSwitchRoute(srv) and std.mem.eql(u8, route, @import("model_switch.zig").path)) {
        return @import("model_switch.zig").post(srv, conn, a, readBodyOrEmpty(conn, a));
    }
    if (srv.switch_sched != null and std.mem.eql(u8, route, @import("model_switch_prefetch.zig").path)) {
        const local = @import("keyless_local.zig");
        if (!local.allows(srv, conn)) return local.refuse(conn, a, "prefetch a switch model", true);
        return @import("model_switch_prefetch.zig").post(srv, conn, a, readBodyOrEmpty(conn, a));
    }
    if (srv.switch_sched != null and std.mem.eql(u8, route, @import("sioq_switch_types.zig").config_path)) {
        const local = @import("keyless_local.zig");
        if (!local.allows(srv, conn)) return local.refuse(conn, a, "reconfigure the SiOQ switch scheduler", true);
        return @import("sioq_switch_http.zig").postConfig(srv, conn, a, readBodyOrEmpty(conn, a));
    }
    if (srv.switch_sched != null) {
        if (std.mem.endsWith(u8, route, "/chat/completions") or std.mem.endsWith(u8, route, "/completions")) {
            return @import("sioq_switch_http.zig").handleOpenAi(srv, conn, a, std.mem.endsWith(u8, route, "/chat/completions"));
        }
        if (anthropic.route(conn.path) and !std.mem.endsWith(u8, route, "/count_tokens")) return @import("sioq_switch_http.zig").handleAnthropic(srv, conn, a);
        if (responses.route(route)) |rid| if (rid.len == 0) return @import("sioq_switch_http.zig").handleResponses(srv, conn, a);
    }
    // token and apply-template routes borrow the text and media expanders: counted, and refused like inference
    for (tokens.paths) |r| if (std.mem.eql(u8, route, r)) {
        const model_switch_install = @import("model_switch_install.zig");
        const lease = model_switch_install.enter(srv);
        defer lease.release(srv);
        // POST: the dispatcher skipped the body here
        if (lease.why) |why| return leaseRefusal(conn, a, why, false);
        return tokens.post(srv, conn, a, route);
    };
    const is_edit = std.mem.eql(u8, route, speech_edit.route) or std.mem.eql(u8, route, speech_edit.align_route);
    const is_speech = std.mem.eql(u8, route, "/v1/audio/speech") or is_edit;
    const is_voices = srv.config.voice.manage and std.mem.eql(u8, route, "/v1/voices");
    const is_images = std.mem.eql(u8, route, "/v1/images/generations");
    const is_image_edit = std.mem.eql(u8, route, "/v1/images/edits");
    const is_videos = @import("video_route.zig").creates(conn.path);
    const is_embedding = std.mem.eql(u8, route, "/v1/embeddings");
    const is_anthropic = anthropic.route(conn.path);
    const is_responses = if (responses.route(route)) |rid| rid.len == 0 else false;
    const is_input_tokens = responses_count.route(route);
    const is_render = chat_render.route(route);
    const is_prefill = prefill_route.route(route);
    const is_decisions = std.mem.endsWith(u8, route, "/decisions");
    const is_systemone = std.mem.endsWith(u8, route, "/systemone");
    const is_slide = std.mem.eql(u8, route, "/v1/slide/learn");
    const is_slide_consolidate = std.mem.eql(u8, route, "/v1/slide/consolidate");
    const local = @import("keyless_local.zig");
    if (is_slide_consolidate and !local.allows(srv, conn)) return local.refuse(conn, a, "consolidate the learned facts", true);
    const is_pin = std.mem.startsWith(u8, route, @import("slide_pin.zig").prefix) and std.mem.endsWith(u8, route, "/pin");
    const forgetting = std.mem.eql(u8, route, "/v1/imprint/forget");
    if (forgetting and !local.allows(srv, conn)) return local.refuse(conn, a, "forget a saved conversation", true);
    const imprint_op: ?api.ImprintOp = if (forgetting) .forget_one else if (std.mem.eql(u8, route, "/v1/imprint/resume")) .where else if (std.mem.eql(u8, route, "/v1/imprint/load")) .load else null;
    const is_chat = std.mem.endsWith(u8, route, "/chat/completions");
    const handover_post = if (srv.config.handover) handover_routes.postRoute(route) else null;
    const is_rerank = @import("score_routes.zig").route(route);
    const is_ocr = std.mem.eql(u8, route, "/ocr") or std.mem.eql(u8, route, "/v1/ocr");
    const is_ollama_chat = std.mem.eql(u8, route, "/api/chat");
    const is_ollama_generate = std.mem.eql(u8, route, "/api/generate");
    const is_ollama_embed = std.mem.eql(u8, route, "/api/embed");
    const is_ollama_embeddings = std.mem.eql(u8, route, "/api/embeddings");
    const is_ollama_show = std.mem.eql(u8, route, "/api/show");
    const gemini_post = gemini_route.parsePost(a, route) catch return;
    switch (gemini_post) {
        .invalid => |msg| {
            discardBody(conn, a);
            return gemini_route.sendError(conn, a, 400, msg);
        },
        .unknown_action => |msg| {
            discardBody(conn, a);
            return gemini_route.sendError(conn, a, 404, msg);
        },
        .none, .ok => {},
    }
    const is_gemini = gemini_post == .ok;
    if (videos.looksLike(conn.path) and !is_videos) { // malformed video shapes never reach chat or suffix routes
        discardBody(conn, a);
        return videos.reject(conn, a);
    }
    if (!is_voices and !is_ocr and !is_rerank and !is_embedding and !is_speech and !is_images and !is_image_edit and !is_videos and !is_slide and !is_slide_consolidate and !is_pin and imprint_op == null and handover_post == null and !is_anthropic and !is_gemini and !is_responses and !is_input_tokens and !is_render and !is_prefill and !is_decisions and !is_systemone and !is_chat and !is_ollama_chat and !is_ollama_generate and !is_ollama_embed and !is_ollama_embeddings and !is_ollama_show and !std.mem.endsWith(u8, route, "/completions")) {
        discardBody(conn, a);
        return unknown(conn, a);
    }
    const group: api.load_ledger.RouteGroup = if (is_chat or is_render or is_prefill or is_ollama_chat or is_ollama_generate or is_gemini) .chat_completions else if (is_responses or is_input_tokens) .responses else if (is_anthropic) .messages else if (is_embedding or is_ollama_embed or is_ollama_embeddings) .embeddings else if (is_speech) .speech else if (std.mem.endsWith(u8, route, "/completions")) .completions else .other;
    const is_text = is_ocr or is_speech or is_anthropic or is_gemini or is_responses or is_input_tokens or is_render or is_prefill or is_decisions or is_systemone or is_chat or is_ollama_chat or is_ollama_generate or std.mem.endsWith(u8, route, "/completions");
    const kind: request_gate.RouteKind = .{ .text = is_text, .embedding = is_embedding or is_ollama_embed or is_ollama_embeddings, .rerank = is_rerank, .systemone = is_systemone };
    if (is_videos) { // these refuse before admission, an idle wake or reading the body
        if (srv.config.confidential) return videos.refuseConfidential(conn, a);
        if (srv.info.video == null) return videos.refuseNotSupported(conn, a);
    }
    var entered = request_gate.enterConn(srv, conn, a, conn.key_digest, group, kind);
    defer entered.held.release();
    conn.lease = if (entered.held.lease) |*lease| lease else null; // n choices count each against the caps
    defer conn.lease = null;
    if (entered.refusal) |refusal| {
        if (is_gemini) return gemini_route.refuse(conn, a, refusal, false);
        return refuse(conn, a, is_anthropic, refusal, false);
    }
    if (is_edit) return speech_edit.post(srv, conn, a, std.mem.eql(u8, route, speech_edit.align_route)) catch {};
    if (std.mem.eql(u8, route, "/v1/audio/speech")) return speech.post(srv, conn, a) catch {};
    if (is_voices) return voice_routes.post(srv, conn, a);
    if (is_images) return images.post(srv, conn, a) catch {};
    if (is_image_edit) return images_edits.post(srv, conn, a) catch {};
    if (is_videos) return videos.post(srv, conn, a, &entered.held);
    if (is_embedding) return embeddings.post(srv, conn, a);
    if (is_ollama_chat) return ollama.chat(srv, conn, a);
    if (is_ollama_generate) return ollama.generate(srv, conn, a);
    if (is_ollama_embed) return ollama.embed(srv, conn, a);
    if (is_ollama_embeddings) return ollama.embeddingsLegacy(srv, conn, a);
    if (is_ollama_show) return ollama.show(srv, conn, a);
    if (is_slide) return slide.learn(srv, conn, a);
    if (is_slide_consolidate) return @import("slide_memory.zig").consolidate(srv, conn, a);
    if (is_pin) return @import("slide_pin.zig").route(srv, conn, a, route);
    if (imprint_op) |op| return imprint.post(srv, conn, a, op);
    if (handover_post) |h| return handover_routes.post(srv, conn, a, h);
    if (is_rerank) return @import("score_routes.zig").post(srv, conn, a);
    if (is_decisions) return decisions.post(srv, conn, a);
    if (is_systemone) return systemone.post(srv, conn, a);
    if (is_anthropic) return anthropic.post(srv, conn, a);
    if (is_gemini) return gemini.post(srv, conn, a, gemini_post.ok);
    if (is_input_tokens) return responses_count.post(srv, conn, a);
    if (is_render) return chat_render.post(srv, conn, a);
    if (is_prefill) return prefill_route.post(srv, conn, a);
    if (is_responses) return responses.postGated(srv, conn, a, &entered.held);
    if (is_ocr) return @import("ocr/route.zig").post(srv, conn, a, route);
    openai.post(srv, conn, a, is_chat);
}

fn readBodyOrEmpty(conn: *Conn, a: Allocator) []const u8 {
    return if (http_body.read(conn, a, http_body.limit)) |body| switch (body) {
        .ok => |b| b,
        .refused => "",
    } else |_| "";
}

/// `refuse` in the OpenAI error shape, for a route handled outside this file (`/v1/sessions/control`).
pub fn gateRefusal(conn: *Conn, a: Allocator, refusal: request_gate.Refusal) void {
    refuse(conn, a, false, refusal, false);
}

/// A gate refusal's reply; `body_read` skips discarding when the handler already consumed the body.
pub fn refuse(conn: *Conn, a: Allocator, anthropic_shape: bool, refusal: request_gate.Refusal, body_read: bool) void {
    if (!body_read and refusal != .overloaded) discardBody(conn, a);
    switch (refusal) {
        .draining => draining(conn, anthropic_shape),
        .switching => waiting(conn, anthropic_shape, wait.engine_switching),
        .overloaded => |r| overloaded(conn, anthropic_shape, r),
        .model_kind => |body| conn.sendJson(400, body),
        .waiting => |w| {
            log.line("idle reload failed: {s}", .{w.problem});
            waiting(conn, anthropic_shape, w.wait);
        },
    }
}

/// 429 with Retry-After in the API's own error shape; the unread body is left behind with the connection.
pub fn overloaded(conn: *Conn, anthropic_shape: bool, refusal: admission.Refusal) void {
    var buf: [320]u8 = undefined;
    const body = (if (anthropic_shape)
        std.fmt.bufPrint(&buf, "{{\"type\": \"error\", \"error\": {{\"type\": \"rate_limit_error\", \"message\": \"{s}\"}}}}", .{admission.message(refusal.reason)})
    else
        std.fmt.bufPrint(&buf, "{{\"error\": {{\"message\": \"{s}\", \"type\": \"rate_limit_error\", \"param\": null, \"code\": \"{s}\"}}}}", .{ admission.message(refusal.reason), admission.code(refusal.reason) })) catch unreachable;
    conn.close = true;
    conn.startResponse(429, null) catch return;
    conn.addHeader("Content-Type", "application/json") catch return;
    var retry: [16]u8 = undefined;
    conn.addHeader("Retry-After", std.fmt.bufPrint(&retry, "{d}", .{refusal.retry_after_s}) catch unreachable) catch return;
    var len: [24]u8 = undefined;
    conn.addHeader("Content-Length", std.fmt.bufPrint(&len, "{d}", .{body.len}) catch unreachable) catch return;
    conn.addHeader("Connection", "close") catch return;
    conn.finish(body) catch {};
}

/// Tests only: the gap between a request's count and its drain check, where a stop must still see it counted.
pub var counted_hook: ?*const fn () void = null;

/// Seconds a refused client is told to wait while the server drains for a restart (Retry-After).
pub const retry_after_s = 30;
pub const restarting = wait.restarting.message;

/// A request that arrives while a stop drains: 503, Retry-After, the API's own error shape; the connection closes.
pub fn draining(conn: *Conn, anthropic_shape: bool) void {
    waiting(conn, anthropic_shape, wait.restarting);
}

/// A wait's 503 in the route's error shape: the code names why, and the client retries after Retry-After.
pub fn waiting(conn: *Conn, anthropic_shape: bool, w: wait.Wait) void {
    var buf: [512]u8 = undefined;
    sendDraining(conn, if (anthropic_shape) wait.anthropicBody(&buf, w) else wait.body(&buf, w));
}

/// An admin route's lease refusal: the gate's 503 shapes; `body_read` says the dispatcher read the body.
fn leaseRefusal(conn: *Conn, a: Allocator, why: @import("model_switch_install.zig").LeaseError, body_read: bool) void {
    if (!body_read) discardBody(conn, a);
    switch (why) {
        .draining => draining(conn, false),
        .switching => waiting(conn, false, wait.engine_switching),
    }
}

/// 503 with Retry-After and Connection: close, `body` as JSON.
pub fn sendDraining(conn: *Conn, body: []const u8) void {
    conn.close = true;
    conn.startResponse(503, null) catch return;
    conn.addHeader("Content-Type", "application/json") catch return;
    conn.addHeader("Retry-After", std.fmt.comptimePrint("{d}", .{retry_after_s})) catch return;
    var len: [24]u8 = undefined;
    conn.addHeader("Content-Length", std.fmt.bufPrint(&len, "{d}", .{body.len}) catch unreachable) catch return;
    conn.addHeader("Connection", "close") catch return;
    conn.finish(body) catch {};
}
