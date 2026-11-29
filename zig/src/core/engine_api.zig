//! The engine a server drives (``Engine``), and ``LaneHost``: the lane core served on one thread, rounds left to it.
const std = @import("std");
const lanes = @import("lanes");
const Allocator = std.mem.Allocator;
pub const profile = @import("profile");
/// Memory-paced reads share the prompt cache's module owner.
pub const paced_read = @import("paced_read.zig");
pub const tfvideo = @import("tfvideo.zig");
pub const DraftSources = @import("draft_sources.zig").Sources;
pub const glp = @import("glp.zig");
/// The server's name for one request, unique while the process lives.
pub const Id = u64;
/// One request's sampling (Python's exact_sampling.Sampling); a request without one decodes greedily.
pub const Sampling = lanes.Sampling;
/// presence_penalty and frequency_penalty, applied where ``Info.penalties``.
pub const Penalties = lanes.Penalties;
pub const EmbeddingInfo = lanes.embedding.Info;
pub const EmbeddingBatch = lanes.embedding.Batch;
pub const embedding_vector = @import("embedding_vector.zig");
pub const load_ledger = @import("load_ledger.zig");
pub const kv_ledger = @import("kv_ledger.zig");
pub const execution_witness = @import("engine_witness.zig");
pub const myelin_api = @import("myelin_api.zig");
pub const MyelinMode = myelin_api.MyelinMode;
pub const MyelinInstallSpec = myelin_api.MyelinInstallSpec;
pub const MyelinApi = myelin_api.MyelinApi;
pub const MyelinHook = myelin_api.MyelinHook;

/// One image of a request (``Request.images``): the tower's input and the placeholder rows its output replaces.
pub const Image = lanes.stream.Image;
pub const Audio = lanes.stream.Audio;

/// A prompt's reproducible seed (``seed_for``), for requests that name none.
pub const seedFor = lanes.sampling.seedFor;

/// A committed token's log probability under the target's raw distribution, with the best tokens at its position.
pub const LogprobRow = lanes.LogprobRow;

pub const CallGate = @import("engine_request_controls.zig").CallGate;
pub const Structure = @import("engine_request_controls.zig").Structure;

pub const grammar = lanes.grammar;
pub const pocket_usage = lanes.pocket_usage;
pub const Request = @import("engine_request.zig").Request;
pub const Stop = @import("engine_request.zig").Stop;

/// Image and video input an engine serves, and --vision's limits (engine_vision.zig).
const vision_types = @import("engine_vision.zig");
pub const PreparedImage = vision_types.PreparedImage;
pub const Piece = vision_types.Piece;
pub const Vision = vision_types.Vision;
pub const VideoSource = vision_types.VideoSource;
pub const FrameSink = vision_types.FrameSink;
pub const PreparedVideo = vision_types.PreparedVideo;
pub const VideoOffer = vision_types.VideoOffer;
pub const PreparedAudio = vision_types.PreparedAudio;
pub const AudioOffer = vision_types.AudioOffer;
pub const VisionOpen = vision_types.VisionOpen;
pub const ImageShare = vision_types.ImageShare;
pub const Size = vision_types.Size;
pub const visionGate = vision_types.gate;
pub const visionDeclared = vision_types.declared;
pub const visionWords = vision_types.words;
pub const ocr = @import("engine_ocr.zig");

pub const SpeechRequest = @import("speech_api.zig").SpeechRequest;
pub const SpeechResult = @import("speech_api.zig").SpeechResult;
pub const SpeechInfo = @import("speech_api.zig").SpeechInfo;
pub const SpeechSubmitError = error{ Closed, Busy, InvalidRequest, Unsupported };
pub const EncodeVoiceError = error{ BadWav, Closed, Failed, OutOfMemory };
pub const ImageRequest = @import("image_api.zig").ImageRequest;
pub const ImageResult = @import("image_api.zig").ImageResult;
pub const ImageInfo = @import("image_api.zig").ImageInfo;
pub const ImagePreview = @import("image_api.zig").ImagePreview;
pub const ImageObserver = @import("image_api.zig").ImageObserver;
pub const LoraPick = @import("image_api.zig").LoraPick;
pub const ImageSubmitError = error{ Closed, Busy, InvalidRequest, Unsupported };

pub const VideoRequest = @import("video_api.zig").VideoRequest;
pub const VideoResult = @import("video_api.zig").VideoResult;
pub const VideoInfo = @import("video_api.zig").VideoInfo;
pub const VideoProgress = @import("video_api.zig").VideoProgress;
pub const VideoObserver = @import("video_api.zig").VideoObserver;
pub const VideoError = @import("video_api.zig").VideoError;
pub const VideoSubmitError = error{ Closed, Busy, InvalidRequest, Unsupported };

pub const Reason = enum { stop, length, cancelled, failed, silence };
pub const speech_guard = @import("speech_guard.zig");

pub const Stats = @import("engine_stats.zig").Stats;
/// ``done`` of a prompt's ``total`` rows are in the cache, ``cached`` of them restored from a kept prefix.
pub const Progress = struct { done: u32, total: u32, cached: u32 };

/// A failed reply's machine-readable cause, independent of its human-facing message.
pub const FailureCode = enum { handover_not_loaded };

pub const Event = union(enum) {
    /// The prompt is in the cache: ``cached`` of its tokens came from a kept prefix.
    prefilled: u32,
    /// A ``return_progress`` prompt's rows so far, each higher; the last, ``done == total``, precedes ``prefilled``.
    progress: Progress,
    /// The next ``tokens`` event's logprob rows, one a token (``logprobs`` requests); valid only during the call.
    logprobs: []const LogprobRow,
    /// The prompt's rows, one a prompt token after the first, right after ``prefilled`` (``prompt_logprobs`` requests).
    prompt_logprobs: []const LogprobRow,
    /// Tokens committed for this request, in order; valid only during the call.
    tokens: []const u32,
    audio: usize,
    /// The reply ended; nothing follows. ``message`` says why a failed reply failed.
    finished: struct { reason: Reason, stats: Stats = .{}, message: []const u8 = "", failure_code: ?FailureCode = null },
};

/// Where a request's events go. Called on the engine's thread: it must return at once and not re-enter the engine.
pub const Sink = struct { ctx: *anyopaque, event: *const fn (ctx: *anyopaque, id: Id, event: *const Event) void };

pub const Benchmark = @import("benchmark_info.zig").Snapshot;
/// A reranker's label tokens: a prompt's relevance score is sigmoid(yes - no) of their last-row logits.
pub const Rerank = struct { yes: u32, no: u32 };
pub const CudaPoolSizing = @import("cuda_pool_sizing.zig").CudaPoolSizing;

pub const DraftKv = lanes.config.DraftKv;

/// What the engine serves, fixed once it has loaded.
pub const Info = struct {
    draft_kv: ?DraftKv = null,
    /// The loaded world; multi-rank engines override the local engine's one before publication.
    benchmark_ranks: ?u32 = 1,
    /// Frozen public startup inventory, owned by the engine; never invokes an HTTP-thread collective.
    benchmark_group: ?[]const u8 = null,
    name: []const u8 = "lanes",
    text_generation: bool = true,
    embeddings: ?lanes.embedding.Info = null,
    readouts: ?lanes.readout.Info = null, // non-null: the engine answers readout requests and nothing else
    speech: ?SpeechInfo = null,
    /// The engine serves one picture a request through `submit_image`; null: no image capability.
    image: ?ImageInfo = null,
    /// The engine serves one clip a request through `submit_video`; null: no video capability.
    video: ?VideoInfo = null,
    lanes: u32 = 1,
    /// Server preflight prompt-plus-reply limit (0: the engine owns admission).
    context_window: u32 = 0,
    /// Discovery-only limit for an engine that keeps its existing prefill admission and error policy.
    reported_context_window: ?u32 = null,
    context_fitted: bool = false,
    /// What the engine enforces; the server refuses requests that need more.
    call_gates: bool = false,
    /// The engine observes loop_guard requests in its lane stream.
    loop_guard: bool = false,
    /// The engine enforces a token budget while the think block is open.
    thinking_budget: bool = true,
    /// The model can emit a reasoning block; false: all reply text is answer content, whatever enable_thinking renders.
    reasoning: bool = true,
    /// The reply opens its own think block or answers without one: text that does not open a block is all answer.
    reasoning_optional: bool = false,
    thinking_switch: bool = false, // server-set from the chat template (Server.init): an explicit thinking off is honoured
    thinking_applicable: bool = false, // server-set from the tokenizer (Server.init): the thinking close marker is one token
    /// The engine stops the reply after the think block at Request.answer_max (every lane engine: Info.ofLanes).
    answer_limit: bool = false,
    /// Accepted-path pocket activity is reported once per completed external request, with no extra forward.
    pocket_usage: bool = false,
    structures: bool = false,
    /// Requests may ask for ``logprobs`` (the engine's lanes give the target's rows).
    logprobs: bool = false,
    /// Requests' presence_penalty and frequency_penalty change the draws (false: nonzero is refused).
    penalties: bool = false,
    /// Requests may ask for ``prompt_logprobs`` (a prompt pass from 0 that reads every row).
    prompt_logprobs: bool = false,
    /// Prompt rows a prefill chunk at most, for the server's chunk starts (0: the engine cuts prompts itself).
    prefill_step: u32 = 0,
    /// The minimum distance between template message cuts; exact-start families may keep adjacent turns.
    prefill_min_chunk: u32 = 256,
    /// The engine keeps prompt states between requests, so ``prefilled`` counts the tokens it restored.
    prompt_cache: bool = false,
    /// Requests may carry cache_salt: its prompt cache goes by Request.cacheKey() (the lane host's), apart per salt.
    cache_salt: bool = false,
    /// Startup cache budget and the smallest state admitted by the family's existing keep plan.
    prompt_cache_capacity: ?PromptCacheCapacity = null,
    /// The policy the engine runs under, one line (`/health` shows it); empty: none.
    policy: []const u8 = "",
    /// A line the server prints once at startup (the engine's memory plan); empty: none.
    startup: []const u8 = "",
    /// Frozen CUDA pool sizing inputs; the device report reads these without entering a device context.
    cuda_pool_after_warmup: ?CudaPoolSizing = null,
    /// A prompt-only request (max_tokens 0) keeps its end state: the server prefills each reply for the next turn.
    warm_turns: bool = false,
    /// Where grammar requests keep prompt states: shared, or their own (the server then skips their warm passes).
    structured_states: enum { shared, own } = .shared,
    /// The engine decodes plain whatever a request asks: no drafter loaded, or this chip is faster plain.
    plain_only: bool = false,
    /// Available proposals, independent of a request's choice to use them.
    draft_sources: DraftSources = .{},
    /// The immutable retained-prefix plan applied at startup, not a process memory limit or current cache occupancy.
    prompt_cache_plan: ?PromptCachePlan = null,
    /// --decode-share: the reply's share of a fill step's wall time beside live decoders; null: the engine's default.
    decode_share: ?f64 = null,
    /// engine-level default for --decode-share: long fills only; the flag wins; the env beats it; others pass null.
    default_decode_share: ?f64 = null,
    /// The engine scores decisions (`score`) and writes no text: the server refuses text requests.
    decides: bool = false,
    /// The engine is a reranker (it scores through `score`): the server answers POST /v1/rerank only when set.
    rerank: ?Rerank = null,
    /// Decisions may carry pictures (`Decision.pictures`).
    pictures: bool = false,
    /// Image input (--vision); null: text only.
    vision: ?Vision = null,
    /// Audio input (a speech model's encoder); null: none.
    audio: ?AudioOffer = null,
    ocr: ?ocr.Ocr = null, // OCR reader for /v1/ocr and /ocr; null: no OCR routes
    /// The engine decodes greedily only: the server refuses a request with a temperature before admitting it.
    greedy_only: bool = false,
    /// The learner reads conversation prompts at any length through taps.
    slide_conversations: bool = false,
    /// Folded Memory Weights v3 is active for `--slide` (fast weight compilation & exact deletion).
    folded_memory: bool = false,
    /// Whether a request's caches fit beside the running streams' now (null: a free lane does); else it waits in order.
    admit: ?Admit = null,
    /// A byte budget each request promises its caches from as it is admitted (null: none); never beside `admit`.
    ledger: ?Ledger = null,
    /// --execution-witness: this engine's attestation of its supported path (null: an unsupported path).
    witness: ?execution_witness.Source = null,

    pub const Capability = @import("engine_capabilities.zig").Capability;

    /// One loaded flag for both discovery and request checks; optional user features report presence.
    pub inline fn capability(i: Info, comptime key: Capability) bool {
        return @import("engine_capabilities.zig").read(i, key);
    }

    /// What a lane engine's streams enforce themselves (core/lanes/stream.zig): loop guards and answer limits.
    pub fn ofLanes(i: Info) Info {
        var out = i;
        out.loop_guard = true;
        out.answer_limit = true;
        return out;
    }
};

pub const Admit = @import("engine_admission.zig").Admit;
pub const Ledger = @import("engine_admission.zig").Ledger;

pub const PromptCacheCapacity = @import("engine_cache_plan.zig").PromptCacheCapacity;
pub const PromptCachePlan = @import("engine_cache_plan.zig").PromptCachePlan;

/// A native family's model type, weight formats and explicit raw-text capability.
pub const Family = struct {
    model_type: []const u8,
    formats: []const []const u8,
    raw_text: bool = true,
    /// Formats it serves only for decisions (a readout head beside the checkpoint), not for chat.
    decision_formats: []const []const u8 = &.{},
};

/// The math an NVFP4 checkpoint runs: its own (FP4 rows into NVFP4 layers, FP8 into FP8 ones), or bf16 rows throughout.
pub const Precision = enum { checkpoint, full };

/// Where a supported CUDA family's input embedding rows live while serving.
pub const EmbeddingResidency = enum { auto, device, host };

/// Which of --tp and --rank the command line named (a CUDA family's rank aliases fill the rest).
pub const Given = struct { tp: bool = false, rank: bool = false };

/// What a server asks of the engine it opens: the checkpoint, and the serve flags an engine reads.
pub const Open = struct {
    pub const slideRefusal = @import("engine_slide.zig").refusal;
    pub const fsrRefusal = @import("engine_fsr.zig").refusal;
    dir: []const u8,
    model_type: []const u8,
    context: ?i64 = null,
    max_frames: ?u32 = null,
    silence: speech_guard.Config = .{},
    /// Allocate an independent backbone state per speech lane; Metal Drama only.
    cfg_enabled: bool = false,
    /// Submit the two independent CFG sequences in one Metal command buffer, not vectorized GEMM.
    cfg_batched: bool = false,
    lanes: u32 = 8,
    /// --parallel named a number: an engine whose memory fits fewer streams refuses instead of serving fewer.
    lanes_fixed: bool = false,
    drafts: bool = true,
    /// --drafter: a draft model's directory (Qwen3.8-27B's DFlash2; null: none), and --drafter-bits: 4, or 0 for bf16.
    drafter: ?[]const u8 = null,
    drafter_name: ?[]const u8 = null, // the supplied --drafter name, before resolving its directory
    drafter_bits: u8 = 4,
    rope_yarn: ?f64 = null, // --rope-yarn: YaRN over the checkpoint's trained window; families without it refuse
    /// --record: each stream's committed rows and tapped features written under this folder, for drafter training.
    record: ?[]const u8 = null,
    /// --glp: the control vector the engine applies to the residual stream (null: none).
    glp: ?glp.Glp = null,
    speed_up: ?[]const u8 = null,
    prompt_cache_gib: ?f64 = null,
    prompt_cache_over_cap: bool = false,
    ssd_experts_gib: ?f64 = null,
    ple_on_ssd: bool = false,
    fsr_trace: ?[]const u8 = null,
    /// --learn: where shared prompt states are kept on disk for later sessions and servers (null: off).
    learn: ?[]const u8 = null,
    /// --learn-min-free-gib: filesystem space kept free before any learned-state write.
    learn_min_free_gib: f64 = 4,
    /// --learn-gib: what learned states may take on disk, every model and build together.
    learn_gib: f64 = 32,
    /// --learn-conversations: every kept state written behind to disk too, not only shared cuts (under `learn`).
    learn_conversations: bool = false,
    /// --learn-daily-gib: what learned states may write a day under the root, every model together.
    learn_daily_gib: f64 = 32,
    learn_reclaim_others: bool = false, // --learn-reclaim-others: sibling identities count against learn_gib, oldest first gone
    /// --spill-max-age: seconds a conversation state stays on disk, and an unopened older build's set (0: no limit).
    learn_max_age_s: u64 = 0,
    /// --spill-gib: states evicted from RAM go to the store `learn_conversations` opens (off: written behind).
    spill: prompt_cache.rows.Spill = .off,
    /// --slide: Sliding Weights learns into the served weights, live (off: learn requests are refused).
    slide: bool = false,
    slide_forget: bool = false,
    /// --recall: the server attaches Recall's record once the engine loads; an engine that reads none refuses first.
    recall: bool = false,
    kv8: bool = false, // --kv-cache fp8: e4m3 attention caches, an fp32 scale a row (families whose Options take kv8)
    prompt_int8: bool = false, // --prompt-precision int8: prompt matmuls on int8 activations (Options taking prompt_int8)
    /// --device and --segments (CUDA); null: the backend's environment fallback, then its default.
    device: ?u32 = null,
    segments: ?u32 = null,
    /// --precision (CUDA): an NVFP4 checkpoint's math, NVIDIA's own or full precision; null: the family's default.
    precision: ?Precision = null,
    /// --embedding-residency: where supported CUDA families keep input embedding rows.
    embedding_residency: ?EmbeddingResidency = null,
    /// --mtp-drafts and --mtp-confidence; null: the engine's defaults.
    mtp_drafts: ?u32 = null,
    mtp_confidence: ?f64 = null,
    /// --decode-share: the reply's share of a fill step's wall time beside live decoders; null: the engine's default.
    decode_share: ?f64 = null,
    /// Kept prompt entries (--checkpoint-slots); null: the engine's plan.
    keep: ?i64 = null,
    /// Tensor parallelism: `rank` of `tp` (named on the command line when `given` says so); rank 0 listens on `master`.
    tp: u32 = 1,
    execution_witness: bool = false, // --execution-witness: an engine on a supported path attests it (Info.witness)
    rank: u32 = 0,
    given: Given = .{},
    /// The build's release (rank aliases retire by it) and where `tp` came from, for the start-up line.
    release: []const u8 = "",
    launch_from: []const u8 = "",
    master: []const u8 = "",
    master_port: u16 = 29551,
    /// --policy: the engine's policy as `key=value,...`; empty: its defaults.
    policy: []const u8 = "",
    /// --vision: load the checkpoint's image tower (null: text only; an engine without one refuses).
    vision: ?VisionOpen = null,
    /// --loops: passes over a looped model's recurrent block (Dory's; null: the checkpoint's own count).
    loops: ?u32 = null,
    /// --myelin: live self-evolving Metal 4 kernel synthesis, 0-ULP verification, and hot-swap runtime.
    myelin: bool = false,
    myelin_cache_dir: ?[]const u8 = null,
    myelin_no_cache: bool = false,
    /// --myelin-day0: Day-0 serves a model type no Metal engine claims, if its config and tensors pass day0_admit.zig.
    myelin_day0: bool = false,
    loop_adapter: ?[]const u8 = null, // a looped adapter file, its .json beside it; only the memory preflight reads it
};

pub const Decision = @import("engine_decision.zig").Decision;

/// An opened engine; ``close`` stops its thread and frees its backend.
pub const Opened = struct {
    engine: Engine,
    close: *const fn (ctx: *anyopaque) void,
    ctx: *anyopaque,
    /// A drain's deadline: rounds end at the next boundary, what is left fails with `reason`; null: `close` alone.
    halt: ?*const fn (ctx: *anyopaque, reason: []const u8) void = null,
    follow: ?*const fn (*anyopaque) anyerror!void = null,
};

/// A backend's words for its own refusals (a request it cannot serve); null: the error's name.
pub const Explain = struct { ctx: ?*anyopaque = null, text: *const fn (ctx: ?*anyopaque, err: anyerror) ?[]const u8 };

pub const HealthSource = @import("engine_status.zig").HealthSource;
pub const Memory = @import("engine_status.zig").Memory;
pub const MemorySource = @import("engine_status.zig").MemorySource;
pub const Status = @import("engine_status.zig").Status;
pub const retained_backing = &@import("engine_status.zig").retained_backing;

/// A backend's non-loading admission plan, its per-domain readings and the process ledger a close is proven by.
pub const Domain = @import("engine_plan.zig").Domain;
pub const Plan = @import("engine_plan.zig").Plan;
pub const Owned = @import("engine_plan.zig").Owned;
pub const Release = @import("engine_plan.zig").Release;
pub const SubmitError = error{ Closed, Busy, InvalidSpans, Stale, InvalidRequest, MemoryPressure }; // Stale: put-back has not reached the device

/// What a request refused under critical memory pressure says (a 503).
pub const pressure_message = "the system is under critical memory pressure: the server takes no new requests until it eases; retry shortly";

/// What a reply refused or ended for `Stale` says, a submit's error and a queued job's failure alike.
pub const stale_message = "a Living Weights delete could not be put back on the device: send the delete again to retry it, or restart the server";

/// The longest engine refusal message the server keeps; a longer one is cut at a UTF-8 boundary.
pub const refusal_bytes = 256;

/// A worked example for the learner: token ids, the answer from `start`; `decide`: its assistant header's last row.
pub const Example = struct { ids: []const u32, start: u32, decide: u32, subject: u32 = 0, value: u32 = 0, context: u32 = 0 }; // subject: the row of its last token; value: the row before its answer's value (0: none); context: the rows of a conversation before its own turn, which other examples share (0: none)

/// One fact's lesson (Sliding Weights): answers, held-out answers, near misses, and prompts that must not move.
pub const LearnRequest = @import("learning_api.zig").LearnRequest;
pub const Neuron = @import("learning_api.zig").Neuron;
pub const NeuronKey = @import("learning_api.zig").NeuronKey;
pub const LearnPhase = @import("learning_api.zig").LearnPhase;
pub const LearnProgress = @import("learning_api.zig").LearnProgress;
pub const LearnEvent = @import("learning_api.zig").LearnEvent;
pub const LearnSink = @import("learning_api.zig").LearnSink;
pub const LearnError = @import("learning_api.zig").LearnError;
pub const Learner = @import("learning_api.zig").Learner;
pub const pocket_audit = @import("pocket_audit.zig");
pub const memory_api = @import("memory_api.zig");
pub const MemoryOp = memory_api.MemoryOp;
pub const MemoryResult = memory_api.MemoryResult;
pub const MemoryController = memory_api.MemoryController;
pub const MemorySnapHandle = memory_api.SnapHandle;

pub const Engine = struct {
    ctx: *anyopaque,
    vtable: *const VTable,

    pub const VTable = struct {
        info: *const fn (ctx: *anyopaque) Info,
        submit: *const fn (ctx: *anyopaque, id: Id, request: *const Request, sink: Sink) SubmitError!void,
        submit_speech: ?*const fn (*anyopaque, Id, *const SpeechRequest, Sink) SpeechSubmitError!void = null,
        submit_image: ?*const fn (*anyopaque, Id, *const ImageRequest, Sink) ImageSubmitError!void = null,
        /// One clip a request; a `finished` (cancelled) event follows an observer's false or `cancel`.
        submit_video: ?*const fn (*anyopaque, Id, *const VideoRequest, Sink) VideoSubmitError!void = null,
        /// Ends a request between rounds; its ``finished`` (cancelled) still arrives. Unknown ids are ignored.
        cancel: *const fn (ctx: *anyopaque, id: Id) void,
        status: *const fn (ctx: *anyopaque, out: *Status, stream_tokens: []u32) void,
        /// Device memory in bytes, the peak since the last reset; null when the backend keeps no count.
        memory: *const fn (ctx: *anyopaque, reset_peak: bool) ?Memory,
        /// The engine's queue as a keepalive target, or null when the backend is not Metal.
        keepalive: ?*const fn (ctx: *anyopaque) ?keepalive.Target = null,
        /// One logit per label at the row after `prompt`, and the vocabulary logsumexp when `mass` (else 0).
        score: ?*const fn (ctx: *anyopaque, prompt: []const u32, labels: []const u32, logits: []f64, mass: bool) error{Failed}!f64 = null,
        /// Each branch's label logits at its last row after the decision's shared trunk.
        decide: ?*const fn (ctx: *anyopaque, d: *Decision) error{ Failed, Refused }!void = null,
        /// Queue `request` for the family's learner; it stays valid until `done`. Null: this engine does not learn.
        learn: ?*const fn (ctx: *anyopaque, request: *const LearnRequest, sink: LearnSink) LearnError!void = null,
        /// Recall's record for every later request's drafts and writes, before any request (null: no record read).
        recall: ?*const fn (ctx: *anyopaque, store: *lanes.recall_store.Store) void = null,
        /// A kept-state question for the engine thread (valid until `done`, for good once withdrawn); false: refused.
        imprint: ?*const fn (ctx: *anyopaque, ask: *ImprintAsk) bool = null,
        /// A planned stop's first half: no more work, disk writes finished under a deadline, the engine thread joined.
        drain: ?*const fn (ctx: *anyopaque) void = null,
        /// The server's load-ledger producer at attach, null at detach (load_ledger.zig); null entry: no engine group.
        load: ?*const fn (ctx: *anyopaque, producer: ?load_ledger.Producer) void = null,
        /// Asked once per whole request: the returned message is the refusal, up to `refusal_bytes`; null: accepted.
        refusal: ?*const fn (ctx: *anyopaque, request: *const Request, out: []u8) ?[]const u8 = null,
        /// A reference WAV file's codec rows in `gpa`, on the speech engine's own thread; null: it encodes no voices.
        encode_voice: ?*const fn (ctx: *anyopaque, gpa: Allocator, wav: []const u8) EncodeVoiceError![][10]i32 = null,
        /// Folded Memory Weights v3 synchronous op on the engine thread; null when not attached.
        memory_op: ?*const fn (ctx: *anyopaque, op: *const MemoryOp) MemoryResult = null,
        /// TensorFold Myelin live telemetry and control API when opened with --myelin; null otherwise.
        myelin: ?*const fn (ctx: *anyopaque) ?MyelinApi = null,
    };

    pub fn info(e: Engine) Info {
        var out = e.vtable.info(e.ctx);
        // A video advertisement is real only for a serving engine with usable bounds.
        if (out.video) |v| out.video = v.advertised(e.vtable.submit_video != null);
        return out;
    }
    pub fn submit(e: Engine, id: Id, request: *const Request, sink: Sink) SubmitError!void {
        try @import("cache_modes.zig").validate(request.decode_spans);
        const info_ = e.info();
        if (request.embedding != null and request.readout != null) return error.InvalidRequest;
        if (request.readout != null) {
            lanes.readout.admit(info_, request) catch return error.InvalidRequest;
        } else if (request.embedding) |batch| {
            const cap = info_.embeddings orelse return error.InvalidRequest;
            if (info_.text_generation or request.max_tokens != 0 or request.drafts or request.sampling != null or
                request.images.len != 0 or request.structure != null or request.logprobs != null or
                request.prompt_logprobs != null or request.decode_spans.len != 0) return error.InvalidRequest;
            batch.validate(cap, request.prompt, info_.context_window) catch return error.InvalidRequest;
        } else if (info_.embeddings != null or info_.readouts != null) return error.InvalidRequest;
        return e.vtable.submit(e.ctx, id, request, sink);
    }
    pub fn submitSpeech(e: Engine, id: Id, request: *const SpeechRequest, sink: Sink) SpeechSubmitError!void {
        const f = e.vtable.submit_speech orelse return error.Unsupported;
        return f(e.ctx, id, request, sink);
    }
    /// The image hook, or Unsupported when this engine serves no picture.
    pub fn submitImage(e: Engine, id: Id, request: *const ImageRequest, sink: Sink) ImageSubmitError!void {
        const f = e.vtable.submit_image orelse return error.Unsupported;
        return f(e.ctx, id, request, sink);
    }
    /// The video hook with the engine's stated bounds enforced, or Unsupported when it serves no usable video.
    pub fn submitVideo(e: Engine, id: Id, request: *const VideoRequest, sink: Sink) VideoSubmitError!void {
        const f = e.vtable.submit_video orelse return error.Unsupported;
        const bounds = e.info().video orelse return error.Unsupported;
        bounds.admit(request) catch return error.InvalidRequest;
        return f(e.ctx, id, request, sink);
    }
    pub fn cancel(e: Engine, id: Id) void {
        e.vtable.cancel(e.ctx, id);
    }
    pub fn status(e: Engine, out: *Status, stream_tokens: []u32) void {
        e.vtable.status(e.ctx, out, stream_tokens);
    }
    pub fn memory(e: Engine, reset_peak: bool) ?Memory {
        return e.vtable.memory(e.ctx, reset_peak);
    }
    /// The engine's queue as a keepalive target, or null when the backend is not Metal.
    pub fn keepaliveTarget(e: Engine) ?keepalive.Target {
        const f = e.vtable.keepalive orelse return null;
        return f(e.ctx);
    }

    /// Hands the engine Recall's record; false when it drafts from none (its own copies only).
    pub fn attachRecall(e: Engine, store: *lanes.recall_store.Store) bool {
        const f = e.vtable.recall orelse return false;
        f(e.ctx, store);
        return true;
    }

    /// Queues `ask` for the engine thread; false when the engine answers none (its `done` never comes).
    pub fn imprintAsk(e: Engine, ask: *ImprintAsk) bool {
        const f = e.vtable.imprint orelse return false;
        return f(e.ctx, ask);
    }

    /// Finishes the engine's disk writes before the process ends; a no-op where it keeps none.
    pub fn drain(e: Engine) void {
        if (e.vtable.drain) |f| f(e.ctx);
    }

    /// The decision hook, or Unsupported when this engine does not score.
    pub fn score(e: Engine, prompt: []const u32, labels: []const u32, logits: []f64, mass: bool) error{ Failed, Unsupported }!f64 {
        const f = e.vtable.score orelse return error.Unsupported;
        return f(e.ctx, prompt, labels, logits, mass);
    }

    pub fn decide(e: Engine, d: *Decision) error{ Failed, Refused, Unsupported }!void {
        const f = e.vtable.decide orelse return error.Unsupported;
        return f(e.ctx, d);
    }

    /// The Sliding Weights hook, or Unsupported when this engine does not learn.
    pub fn learn(e: Engine, request: *const LearnRequest, sink: LearnSink) LearnError!void {
        const f = e.vtable.learn orelse return error.Unsupported;
        return f(e.ctx, request, sink);
    }

    /// The engine's refusal of a whole `request`: the returned message, up to `refusal_bytes`; null: accepted.
    pub fn refusal(e: Engine, request: *const Request, out: []u8) ?[]const u8 {
        const f = e.vtable.refusal orelse return null;
        return f(e.ctx, request, out);
    }

    /// Folded Memory Weights v3 engine-thread op (init/teach_chunk/save/forget/clear/stats).
    pub fn memoryOp(e: Engine, op: *const MemoryOp) MemoryResult {
        const f = e.vtable.memory_op orelse return .{ .err = "folded memory weights are not supported by this engine" };
        return f(e.ctx, op);
    }

    /// TensorFold Myelin telemetry and live control interface when --myelin is active; null otherwise.
    pub fn myelinApi(e: Engine) ?MyelinApi {
        const f = e.vtable.myelin orelse return null;
        return f(e.ctx);
    }
};

/// A backend's own driver for a lone greedy stream (the GPU round), which LaneHost runs while the stream is alone.
pub const Lone = @import("engine_lone.zig").Lone;
/// What a lone driver tells the host between rounds: tokens landed; and asks: hand the stream over now?
pub const LoneHooks = @import("engine_lone.zig").LoneHooks;

/// The lane core served to the HTTP threads (lane_host.zig).
pub const LaneHost = @import("lane_host.zig").LaneHost;
/// Whether a server builds a folded-memory holder: only with --slide (lane_host_memory.zig).
pub const memoryWanted = @import("lane_host_memory.zig").wanted;
/// TENSORFOLD_PREFILL_* values the lane host would misread, refused at serve start (lane_host_env.zig).
pub const prefill_env = @import("lane_host_env.zig");
/// An opt-in family round planner for the lane host, in place of its `prefill_step` chunks (lane_rounds.zig).
pub const Rounds = @import("lane_host.zig").Rounds;
/// Exact prompt reuse between requests, for any family (prompt_cache.zig).
pub const prompt_cache = @import("prompt_cache.zig");
pub const cache_salt_key = @import("cache_salt_key.zig");
/// The same for a paged cache over the backend's own KV pages (prompt_radix.zig).
pub const prompt_radix = @import("prompt_radix.zig");
/// Decoded prompt rows as canonical spans, for a cache keyed by the arithmetic that made each row (cache_modes.zig).
pub const cache_modes = @import("cache_modes.zig");

/// Learned prompt-cache states on disk (prompt_imprint.zig), and when a shared cut goes there (prompt_learn.zig).
pub const prompt_imprint = @import("prompt_imprint.zig");
pub const prompt_learn = @import("prompt_learn.zig");
/// A question about a conversation's kept states, in RAM and on disk (rows_ask.zig).
pub const ImprintAsk = @import("rows_ask.zig").Ask;
/// #2349: a handover bundle's seal and check (the CUDA gate writes and reads one across processes).
pub const handover_bundle = @import("handover_bundle.zig");
pub const ImprintOp = @import("rows_ask.zig").Op;
pub const ImprintClaim = @import("rows_ask.zig").Claim;
pub const ImprintDisk = @import("rows_ask.zig").Disk;

/// Recall's record of the ids earlier requests read and wrote, for drafts (not the prompt cache's learned states).
pub const recall_store = lanes.recall_store;
/// The idle keepalive's ticker and target contract.
pub const keepalive = @import("keepalive.zig");

/// A model folder's original files kept before --slide first teaches it, its hold and its rollback (originals.zig).
pub const originals = @import("originals.zig");
pub const save_guard = @import("save_guard");

test {
    _ = @import("engine_api_test.zig");
    _ = vision_types;
    _ = @import("engine_capabilities.zig");
}
