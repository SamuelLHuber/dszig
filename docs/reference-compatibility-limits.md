# Compatibility limits

## Compatibility limits

The following prevent a claim that DSZig can do everything DSPy can:

DSPy's `on_interpreter_*` (code interpreter) callbacks are not emitted because
there is no Python interpreter. Adapters are an enum, so
`Adapter(callbacks=...)` instance callbacks do not exist; settings callbacks
see every format and parse.

The locked reference gate checks native counterparts for all 15 entries in
DSPy 3.5.0's `dspy.teleprompt.__all__` and all 12 in `dspy.predict.__all__`.
The explicit mappings are `bootstrap_trace_data` to `bootstrapTraceData`,
`majority` to `ensemble.majority`, and `RLM` to `CustomRLM`. The last is a
migration surface for a caller-supplied runtime, not a Python interpreter.
This declaration check is separate from behavior and artifact replays. It
does not establish option or provider parity, nor cover private exports.
Before deploying a native Zig rewrite, verify it with your own data, metrics,
saved state, and intended model and provider.
Run `dz-check` for the offline reference and regression gate, then
`dz-live-verify` for the bounded authenticated OpenAI gate. For a migrated
application, also compare held-out results and reloaded state against the
original program, and measure latency and failure behavior on the deployment
target. The bundled live smoke is not an application acceptance test.

- **RLM, Flex and interpreters:** the [bounded Python guest](howto-interpreters.md)
  executes a limited Python profile in Zig. It is not PythonInterpreter/Pyodide/Deno,
  LocalInterpreter, InterpreterPool, or a complete Python environment.
  DSPy's RLM/Flex can import real DSPy inside the guest; DSZig's bounded guest
  cannot import packages. For package imports use the optional
  [Python compatibility bundle](howto-interpreters.md), or supply
  a separate runtime through `CustomRLM`.
  The separate Linux generated-Zig executor above compiles native programs and
  capability RPC; it does not claim arbitrary Python execution or full RLM/Flex
  behavior. A `History` loaded from tagged DSPy REPL JSON can replay recorded
  action and observation turns through XML, Chat and JSON adapters without
  executing code. Observation truncation counts Unicode characters, and
  replayed code and observations cannot create provider media parts. This
  preserves DSPy's slicing for zero and negative signed 64-bit observation
  limits. Replay does not create or resume an interpreter session.
  `CustomRLM(Sig)` adds a synchronous action/observation loop for a trusted,
  caller-supplied runtime factory. Give it an action objective describing what
  the runtime supports. The constructor rejects input names reserved by the
  sandbox and output names reserved for result metadata. Each call opens one
  fresh session, passes model actions to it serially, and closes it on success
  or failure. Invalid typed submissions report missing fields or all
  field-validation failures in one observation; diagnostics use native
  validation errors rather than Pydantic's exact messages. Typed submissions
  and extraction at the iteration limit return outputs, tagged history, final
  reasoning, and the current trajectory. Action parsing unwraps nested bare
  fences, accepts `python`, `py`, `python3`, and `py3` labels, and feeds an
  unsupported-label error back without executing the action. Recoverable
  execution failures become observations; runtime failures propagate.
  `forwardWithHistory` continues the
  conversation, not the runtime state. Variable previews count Unicode code
  points, group the displayed count with commas, and show the first and last
  500 code points when the rendered value exceeds 1,000. List and dictionary
  previews use `list` and `dict` rather than their parameterized annotations.
  Optional inputs display `NoneType` or the present value's type; scalar
  literals display their scalar type rather than the `Literal` annotation.
  An optional `history_processor` runs before each action and can edit or trim a private
  draft, or supply a replacement history that DSZig copies. `forwardWithOptions`
  can override the processor or the `interpreter_factory` for a single call.
  The factory override
  does not change the configured action instructions. Callback errors in the
  history processor roll back edits, except allocation failure and cancellation,
  which propagate. Trimming prompt history does not
  change the returned trajectory or the trajectory supplied to extraction.
  A runtime callback receives a borrowed `Runtime.Execution`: read the input
  record through `variables` and call `query` to dispatch a text-only sub-LM
  request. It uses `sub_lm` when configured, otherwise the context LM.
  `max_llm_calls` is shared across that invocation's actions; empty prompts do
  not consume it, but failed dispatched calls do. `queryBatch` reserves all
  calls before dispatch, accepts empty text prompts, preserves input order,
  and converts native `LMFailure` to `[ERROR] LMFailure` per item. Other
  errors fail the batch. It runs serially by default; pass `BatchConcurrency`
  with a concurrency-capable `Io`, a thread-safe LM and a thread-safe arena
  to run up to eight requests at once. Workers are joined before return and
  their text is retained by that arena. `queryParts` accepts ordered canonical
  text, image, audio and document parts; `queryContentBatch` accepts a mix of
  text and part-list prompts with the same batch semantics. Parts are not
  interpreted as adapter markers, and local paths are rejected before any
  calls are charged. Actual media support depends on the sub-LM and its
  provider. The loop does not execute arbitrary Python, provide guest DSPy,
  or sandbox runtime callbacks. The caller must enforce runtime time and
  memory limits.
- **Other modules and optimizers:** bounded native Avatar/AvatarOptimizer follow
  Source methods, with broken Source constructors and the explicit native
  capacity, class-identity, callback-ownership and serial-execution boundaries
  described above. GRPO is not implemented. It is not in DSPy 3.5.0's public
  teleprompt exports, but is importable from `dspy.teleprompt.grpo` and
  requires a reinforcement job that accepts rewarded batches and activates
  updated policies. DSPy's bundled OpenAI provider does not implement that
  job; OpenAI supervised fine-tuning is not a substitute. Native BetterTogether
  composes implemented optimizers, with the typed argument, teacher, ownership
  and provider limits described above. Trace bootstrapping, Chat/XML fine-tuning
  data formatting, bounded OpenAI training jobs and BootstrapFinetune are implemented
  with the provider, capacity and ownership limits described above.
  Native Parallel uses explicit typed
  tasks and contexts, not Python callback objects or ambient thread-local settings.
  Its startup capacities and cooperative join contract are described above.
- **ReAnchor:** Compile with a cached LM or explicitly set `require_cache = false`.
  With cache checking enabled, concurrent scoring must use the same effective
  LM instance as serial evidence collection for each decision predictor, and
  neither path may bypass its cache.
  A custom evaluator must expose its attempt contexts to enable this check.
  The returned program and calibration report are retained in the compile
  allocator. Calibration observes decision evidence serially and can use a
  bound concurrent evaluator for scoring. Set `ReAnchor.log_dir` to a trusted
  directory path to atomically replace `report.json` after successful evaluation,
  or use `Report.writeJson` with a caller-owned writer. A late validation error
  leaves the training report available; a write error leaves the completed
  report in memory and propagates instead of returning a calibrated program.
  Decimal and arbitrary-precision evidence values are not implemented.
- **Optimizer execution and shared identity:** InferRules' signature-alias propagation does not update arbitrary external
  instances outside the reachable program graph. Canonical Zig signature/Code
  types and default CoT construction do not reproduce every fresh dynamic Python
  class identity; Refine shares this boundary.
- **Runtime model identity:** Code, File, Image, Audio, Reasoning, BoundingBox,
  Citations, Noul/Score/Choice and generated decision evidence have genuine boxed classes,
  not a complete Python object runtime. Other model
  families still use their existing representations. A clone scope preserves
  shared custom-box aliases, but generic arrays/maps do not preserve shared
  container identity or cycles through memoized deepcopy. Complete
  Python builtin identity/dispatch, NaN float-object identity across distinct or
  cloned boxes, Reasoning indexing/string-method delegation, arbitrary attribute
  mutation and Python frozen-assignment exceptions are not reproduced. The
  citation proof retains 150 unsupported Decimal/bytearray/dynamic-model rows;
  its finite passing observations do not establish complete Citations parity.
- **Providers and media:** `dszig.Anthropic` supports Messages generation
  with text turns, function calls and text tool results, and
  explicit JSON schemas (`supports_response_schema = true` for a compatible
  model). Canonical judgment schemas use the Messages `anyOf` dialect.
  A single JSON-object answer becomes a canonical data part. Data parts replay
  as compact JSON text in messages, system instructions, and tool results.
  Messages returns the selected value, not a probability distribution; `if_available` records
  that limitation and `required` refuses measurable judgments before sending.
  Supply an existing `std.http.Client` and an API key or a
  per-attempt `header_provider`; use a trusted `base_url` ending in `/v1`.
  Set `system_prefix` to prepend application instructions before the caller's
  system blocks, preserving any cache markers on those blocks.
  For a compatible endpoint, `model_prefixes` restricts model names before
  credentials or HTTP, avoiding silent substitution of out-of-prefix names.
  Set `sampling_params = .reject` for servers that ignore temperature, top-p,
  and top-k. These canonical settings are omitted with an adaptation, or
  refused before HTTP under the `.refuse` adaptation policy.
  Use `parallel_tool_calls = .reject` for servers that ignore the parallel-tool
  control. An explicit parallel preference is then omitted and reported, or
  refused in strict mode; the tool choice and declarations still apply.
  Use `structured_output = .reject` for endpoints that ignore response
  formats. Raw canonical requests then omit the format with an adaptation
  (or fail under `.refuse`), and typed predictors do not advertise native
  response schemas on those endpoints.
  Set `cache_control = .none` for endpoints with implicit caching. Explicit
  marks are omitted, unsupported long retention is reported, and references
  to stored cache resources still fail before HTTP.
  `Anthropic.bindPreset` selects the documented Messages wire policy and
  default endpoint for `.anthropic`, `.deepseek`, `.meta`, or `.moonshotai`.
  Pass a trusted URL override for a proxy. Binding does not discover or
  change credentials; supply credentials for the selected server.
  For compatible Claude models, set `supports_reasoning = true` to advertise
  native reasoning to typed predictors. Canonical requests support manual
  budgets and adaptive effort; `max_tokens` is the visible budget on manual
  models and the total budget on adaptive models. Select `thinking_format`
  `.deepseek`, `.adaptive`, or `.effort` for compatible endpoints whose dial
  is effort-only. Those dialects send an explicit disabled block for an off
  request and leave absent reasoning settings untouched. An optional
  `reasoning_efforts` list clamps unsupported levels to the nearest supported
  level (ties go lower); strict adaptation policy refuses the clamp.
  Canonical assistant
  messages preserve signed and redacted thinking for subsequent requests.
  The Messages implementation has been compared against DSPy over loopback,
  not against a hosted Claude model. `tool_result_media = .images` admits
  images but not documents in tool results; `.reject` admits neither.
  Both policies fail before HTTP for unsupported attachments, without
  changing normal user-message media. `Anthropic.streamRequest` emits
  callback-borrowed canonical SSE events with early cancellation, including
  tool fragments and reasoning continuation. Use `Anthropic.lm()` with the
  regular program streaming APIs to route typed fields and get a final
  prediction; cache hits return the prediction without replaying live fields.
  Messages accepts image and document blocks, including in tool results,
  from inline base64, URLs or existing provider file IDs. The transport does
  not read local paths implicitly. Canonical `CacheConfig` supports ephemeral
  system and message-block markers, including one-hour retention; stored cache
  resources are not supported. Canonical requests can declare hosted web
  search and code execution. Buffered responses expose citations in message
  order and retain hosted tool blocks in raw provider data rather than treating
  them as client tool calls. Unrecognized blocks are recorded by wire index
  under `provider_data._lm15_unmapped` without discarding usable parts. Set
  `thinking_replay = .unsigned` only on endpoints that accept unsigned thinking
  blocks. Signed and redacted
  continuation still takes precedence. Additional media kinds are not supported.
  `Gemini.lm()` and `Gemini.completeRequest` support nonstreaming text,
  JSON/schema-constrained generation, and function calls with text results
  on the Gemini Developer API, with `x-goog-api-key` authentication and
  canonical token accounting. `Gemini.initVertex` also supports project-scoped
  Vertex AI generation and SSE. Pass `.project`, `.model`, and either an API
  key or an OAuth header provider; `.location` defaults to `global`. The OAuth
  callback supplies `Authorization: Bearer …` on each attempt. Use
  `Gemini.initVertexExpress` for projectless, query-key authentication.
  Both constructors accept a trusted endpoint root or gateway prefix.
  Use HTTPS outside local tests, and redact Express query strings in proxy
  logs. Native credential discovery and hosted Vertex authentication have
  not been verified.
  Gemini converts judgment branches to enum
  constraints and folds labels into the schema description. A buffered answer
  with one JSON-object text part becomes a canonical data part. Gemini
  returns the pick, not a distribution over judgment keys: `if_available`
  records that limitation and `required` refuses measurable judgments.
  Canonical data parts can be sent back as compact JSON text, including in
  system instructions and developer turns. `extensions.output` can request
  image or audio output; other wire extensions override top-level request
  fields. Gemini has no end-user attribution field, so `user_id` is recorded
  as dropped or rejected under the refusal policy. The codec maps requested
  token logprobs in buffered and streamed responses when a model serves them. Buffered
  generation maps grounding sources to citations and preserves hosted code
  execution output in raw provider data. Unrecognized buffered parts are
  recorded by wire index under `provider_data._lm15_unmapped` without
  discarding usable parts. Nonstreaming reasoning supports
  Gemini 2.5 budgets and Gemini 3 effort levels, with thought-signature replay
  for reasoning, text, and function calls. Buffered replies preserve a signed
  thinking part even when `text` is null: the next turn sends an empty string
  with the original signature. Set `Gemini.supports_reasoning` when the
  configured model supports native reasoning for typed prediction. Gemini
  accepts inline bytes, URIs, and file IDs for media, including image and
  document attachments in function results. GenerateContent also accepts
  trusted local paths, reads at most 16 MiB per file, and sends the bytes as
  inline base64. This does not extend to Live WebSockets. Canonical function
  results also accept structured data and citations; Gemini replays citation
  text rather than provider citation metadata. It decodes returned image, audio,
  and document parts. Generation supports implicit caching and references to
  existing `cachedContents` resources; it does not create or manage those
  resources. `Gemini.streamRequest` delivers canonical SSE events
  with text, thought signatures, function calls, and inline image/audio deltas.
  On normal exhaustion, a GenerateContent stream with a terminal frame emits
  one end event, including usage that arrived after the finish reason. A callback
  can still stop reading without waiting for the response tail. Raw stream
  errors preserve Gemini diagnostics and distinguish model and context-length
  failures from generic provider errors. GenerateContent SSE also exposes
  `provider_error.request_id` when a recognized response header provides one.
  In-stream errors also expose `provider_error.retry_after` when a recognized
  numeric retry header supplies a hint in seconds.
  HTTP 400 context-length errors
  return `error.ContextWindowExceeded` in both buffered and SSE generation.
  Typed Gemini
  streaming supports `AsyncProgram` field listeners, final predictions, and
  cancellation. Canonical streaming can run a Gemini Live WebSocket turn
  (`config.extensions.transport = "live"`) with text or conversation history,
  inline audio/video input for audio-native models, function declarations, and
  text, audio, image, and function-call deltas. Non-audio conversation history
  can include earlier function calls and results. It uses the configured Gemini
  API key. `Gemini.live(&session, options)` opens a persistent `Gemini.LiveSession`
  for text, turns, inline base64 audio/image, and function results. Use `send`
  and `recv` serially, keep the session at a stable address, and call `close`
  when finished. Received events borrow storage until the next `recv` or
  `close`. Canonical Live requests and persistent `.turn` inputs support
  bounded local media reads. Vertex Live and file uploads are not supported.
  Native File construction, adapter/typed prediction
  handling, File tool-result markers and bounded Responses document translation
  are implemented as described above. There is still no complete lm15 provider
  catalog/routing/auth/error taxonomy, full provider SDK, embedding providers
  beyond OpenAI/Azure, general rich-media tool results, non-OpenAI training
  providers, or other providers' streaming protocols. Completed SDK responses
  can be projected to events,
  and bounded event sequences or synchronous sources can be assembled.
  Bounded Chat, JSON, and XML text field listeners are available separately.
  Native programs can receive raw OpenAI events or routed field fragments
  synchronously or through a bounded Zig `Io` iterator, with optional program
  status messages.
  Typed `Image` and `Audio` can produce canonical input parts from encoded media.
  `Image.fromEncodedBytes` and both `fromPath` helpers accept explicit byte
  limits. `Image.fromBorrowedEncodedBytes` retains caller-owned bytes for the
  caller's request/context lifetime and renders the same wire data while
  materializing owned data at clone/model-projection boundaries. Path helpers
  require caller-trusted paths. `Image.fromUrl` and
  `Audio.fromUrl` explicitly download caller-trusted HTTP(S) media with a
  required decompressed byte cap, configurable inactivity timeout and redirect
  limit, and the caller's TLS trust. These helpers do not enforce an SSRF
  allowlist; use only trusted URLs and redirects. The runtime never downloads
  media implicitly or transcodes encoded audio. `Audio.fromWavSamples` encodes
  typed interleaved `i16`, `i32`, `f32`, or `f64` slices as PCM16 WAV with a byte
  cap, without NumPy or libsndfile. Other sample container formats are not
  supported. Live public OpenAI
  Chat Completions and Responses checks identified the dominant color of an
  inline PNG through typed `Predict`. When a Chat backend requires text-only
  tool rows, the prediction path replaces each tool image with a placeholder
  and sends the images together in a labeled user message after the tool
  outputs. Public OpenAI Chat Completions identified a purple PNG sent this
  way. Responses prediction requests similarly move audio out of the tool
  result into a user attachment, leaving native image and document results
  in the tool row. Raw SDK tool rows are not rewritten. This does not verify
  hosted audio, media fine-tuning, or other rich-media tool results.
  Chat Completions does not accept document parts.
- **Document, File, and DocumentPart boundaries:** Use `dszig.Document` for
  DSPy's experimental title/context framing, for example
  `.{ .data = "Water boils at 100 °C at standard pressure.", .title = "Facts" }`
  in a typed signature field. Plain text becomes text parts. Set
  `.media_type = .@"application/pdf"` with base64 PDF data to send a canonical
  document part. PDF input needs a provider route that accepts document
  parts, such as OpenAI Responses. This does not enable provider-native
  citation marking or the Python `DocumentPart` object interface.
  The constructor smoke explicitly leaves
  606 successful source Python DocumentPart object/repr/bytes operations
  unimplemented; canonical document dictionaries do not replace those
  operations. The bytearray slice now exercises valid/invalid UTF-8 field
  coercion and immutable snapshots (also accepting immutable bytes fields).
  The older constructor receipt still excludes bytearray/memoryview/buffer
  and tuple dispatch, nonstring helper parameters,
  bytes-path/PathLike dispatch, duplicate arguments and positional arity.
  The nine File-instance construction/validation/copy cases are now exercised,
  but do not close those remaining dispatch gaps.
  Native errors do not reproduce Python exception classes/messages, and finite
  constructor/formatting cases do not establish full File parity.
- **ColBERT HTTP/cache boundaries:** no Python diskcache/key interoperability,
  requests cookie jar, proxy/netrc/IDNA/session behavior or complete Python
  exception type/message reconstruction. Native JSON rejects bare NaN/Infinity
  and unpaired surrogate escapes accepted by the Python JSON backend. HTTP
  response bytes are bounded explicitly; graph-to-JSON conversion rejects cycles
  and nesting beyond 1,000 levels, while cache graph cloning preserves aliases
  and cycles. Native cache zero-capacity rejection occurs on insertion rather
  than Python's constructor.
- **Logprob boundaries:** read provider token scores on a typed result with
  `prediction.completionLogprobs(0)` for the first completion, or pass the index
  of another completion. Null means neither a score sequence nor incomplete
  coverage is known (or the completion does not exist). A present empty
  `tokens` slice with `reported = true` means reported empty. If an edit
  leaves no whole scored tokens but coverage is known to be incomplete,
  the row has empty `tokens`, `reported = false`, and `complete = false`.
  `complete = true` does not promise the provider supplied scores.
  Score metadata survives `Prediction.clone` and the
  optimizer's record projection. With no declared `logprobs` field, a batch
  that mixes reported and unreported scores fails, matching DSPy's rejection
  of an uneven completion column.
  Read the same per-completion metadata with `step.completionLogprobs(index)`
  on `Trace.Step` and on steps returned by `bootstrapTraceData`. Scores are
  copied into the trace's storage, including when BestOfN or Refine transfers
  the winning trace. They do not enter parsed output records, demonstrations,
  or fine-tuning data. Raw `forward` still returns only typed output fields.
  DSPy 3.5.0 overwrites a declared `logprobs` output with provider scores,
  even when the declared field is a string and the score sequence is empty.
  DSZig preserves the field when all scores are absent. If any completion
  reports scores, typed prediction returns `error.ConflictingCompletionLogprobs`
  after parsing, before publishing a trace step and without retrying the LM.
  Rename the output field when requesting provider scores and read the scores
  through `completionLogprobs(index)`.
  An offline DSPy 3.5.0 `Predict` probe confirmed that its trace contains the
  returned prediction, with ordered scores and distinct empty and absent
  scores, and that it records no step on mixed-presence refusal. The native
  public `Predict.forward` smoke reproduced missing trace scores before the
  change and read them after scratch teardown afterward. The retained
  regression exercises adapter fallback, `bootstrapTraceData` after scratch
  teardown, and demo extraction without scores. The pinned Debug and
  ReleaseSafe gates each passed 847 tests and 40 build steps; strict replay
  consumed all 687 requests across eight adapter cases and nine pipelines.
  No local verification blocker remained. The full Python reference suite
  and new authenticated inference were not run.
  The collision regression reproduced silent success with a reported-empty
  sequence before the fix. The public `Predict.call` and `Predict.forward`
  smoke verified that absent scores preserve the declared string, while
  reported-empty scores and a mixed batch are refused without an extra LM
  request or a trace step. Debug passed 848 tests and all 40 build steps.
  ReleaseSafe passed all 40 steps after the combined command timed out;
  the rerun executed all 77 behavior tests and reused cached results for
  the other suites. Native replay matched all 687 requests, eight adapter
  cases and nine pipelines. No blocker remains for this collision. The full
  Python reference gate was not rerun, and no live inference was needed.
  Pinned DSPy 3.5.1 materialized three loopback Responses streams that
  stopped after the same text: a cut inside the first scored token left no
  scores and incomplete coverage; a token-boundary cut kept one whole score;
  an unscored cut did not mark coverage incomplete. The reference peer
  observed all three connections close before it sent any terminal frame.
  Before the fix, the first case lost its coverage flag in `Predict.call`.
  The retained native regression drives canonical `OpenAI.completeRequest`
  over HTTP into a typed prediction via the public custom LM interface and
  checks both the cloned result and trace after scratch teardown. A standalone
  native consumer returned `four` with zero tokens, `reported = false`, and
  `complete = false` in both the prediction and trace. Debug and ReleaseSafe
  each passed 858 tests and all 40 build steps, including examples. Native
  replay consumed all 687 requests and matched eight adapter cases and nine
  pipelines. The full Python reference gate was not rerun, and no live
  inference was needed. Native typed LM options still cannot configure stop
  sequences directly. Next,
  compare and expose stop configuration through the normal typed Responses
  streaming path, including cache and replay identity.
  These observations do not qualify all providers or streaming behavior.
  Native SDK records do not implement Python dataclass identity or
  arbitrary constructor behavior. Native nonfinite-score persistence uses an
  explicit bit tag, not Python cache/SDK JSON interchange. `LM.callResult`
  also exposes scores at the LM boundary.
- **Pricing/history boundaries:** canonical calls can record shared entries
  in explicitly supplied global, client and module owners. This does not
  implement automatic module discovery, legacy adapter-call history, or
  Python's mutable history dictionaries and dynamic keyword records.
  Custom engines lacking a canonical SDK response object cannot use
  `LM.callResult`; their existing completion APIs remain available.
  Catalogue loading is explicit and local; arbitrary
  regex rules and automatic remote refresh/shrink validation remain unsupported.
- **Dynamic Python APIs:** no general Python Module/BaseModule/Example/Prediction/
  Completions object model, dynamic signature syntax, arbitrary Pydantic custom
  models/validators, custom Type hierarchy, generic callbacks,
  settings singleton, or arbitrary Python asyncify/syncify/streamify behavior.
  Native Prediction handles, explicit UsageTracker scopes and automatic LM/Module-call
  accounting are available with the lifetime, synchronization and resource
  contracts above; they are not the full dynamic Python object model.
- **Type and parsing boundaries:** Unequal response-schema definitions with
  colliding names fail closed; equivalent definitions can share a name.
  Python's identity-dependent automatic renaming is not reproduced. Tagged
  unions beyond optional types and some
  Pydantic model defaults are not native signature types. `Literal` supports
  null/bool/int/float/string, genuine Enum-member and bytes arguments, not
  dynamic annotation construction. Non-UTF-8 bytes validate, but schema
  generation fails at compile time rather than Python's deferred
  `UnicodeDecodeError`. Enum factories are
  comptime class definitions, not arbitrary runtime class creation or Enum
  mixins. Python literal lexical nesting is bounded at 200; its separate native
  AST-depth ceiling is 3,000, not Python's caller-stack-dependent recursion
  budget. Explicit builtin float/Decimal/complex boxes now retain immutable NaN
  identity through owning copies, but unboxed floats and arbitrary mutable
  alias/cycle graphs do not. A historical builtin observation smoke matched
  405 checks but differed on two same-NaN cases; that old receipt was not rerun
  or relabeled as passing. The new scalar/mutable-model evidence is reported
  separately above. Native ownership clones preserve a
  set's stored iteration snapshot, not CPython deepcopy's reconstruction order.
  JSON repair covers the
  pinned default parser and correlated Chat/Responses tool arguments, not every
  upstream option or every adapter parsing path. Its nesting bound is 512 and
  Python exception classes/messages are not reconstructed (for example, some
  fenced nonstring-key assertion failures become `ParseValue`). Chat completion
  field headers and typed signature names use the pinned Python Unicode `\w`
  rule. Use Zig's `@"éclair"` identifier syntax for non-ASCII fields. JSON
  response schemas preserve those property names and use Pydantic-style Unicode
  titles (for example, `éclair` becomes `Éclair`). A Chat line with a symbol or
  combining mark in the header name stays in the current field's text.
  XML golden cases that
  use a schema-backed runtime view do not prove a native Zig union type exists.
  Python-style rendering recovers declared native type metadata and retained
  native custom classes, not arbitrary Python objects erased into ordinary
  `Value`/`Record` dictionaries; a nested dynamic model inside a History record
  therefore cannot retain its original Python class repr merely from its keys.
- **Optimizer options:** BootstrapFewShotWithRandomSearch uses the DSPy seed
  range `[-3, num_candidate_programs)`, so negative limits can exclude some
  or all of the fixed candidates. Native compilation reports `NoCandidates`
  for an empty range with no restriction.
  GEPA requires exactly one budget: `auto`,
  `max_full_evals`, or `max_metric_calls`. Zero counts as a supplied budget;
  GEPA still evaluates the seed program before checking whether to stop.
  The native full-evaluation budget rejects overflow instead of wrapping.
  GEPA returns `error.EmptyTrainset` for empty training data and
  `error.NoComponents` for programs with no native predictors, before calling
  the metric or model.
  GEPA returns the best candidate indices for each
  validation example, including ties. Set `track_best_outputs = true` to also
  retain their outputs in `best_outputs_valset`, in candidate discovery order.
  Read ordinary predictions through `entry.output.prediction` (formerly
  `entry.prediction`), or handle `entry.output.failed_parse` for the raw
  completion and format reward. A child with no output can still update the
  score frontier without replacing or appending to the retained outputs. A
  failed seed evaluated through `Evaluate` retains an empty prediction.
  The results live in the compilation allocator and do not require additional
  model calls. Set `instruction_proposer` to supply a native callback
  instead of the built-in reflection prompt. It receives the current named
  instructions, selected component names, and available examples grouped by
  component. Ordinary inputs and outputs are rendered as Python-style strings,
  declared DSPy-type inputs use native trace values, and direct `History` inputs
  become `Context` text. The callback can use the configured reflection `Context`;
  an empty update skips child evaluation. GEPA retries a callback error once
  (allocation errors propagate) and copies the returned instruction text.
  The callback sees native trace representations, not Python objects; original
  model identity erased from untyped fields cannot be recovered. Custom code
  proposers, Flex components, and logging integrations remain unsupported.
  A metric can return named `Feedback.objective_scores`, with unique names per
  row. GEPA averages each objective over the validation rows that supply it
  and returns the aggregates, best scores, and tied leaders. `frontier_type`
  selects `.instance` (default), `.objective` (named aggregates), `.hybrid`
  (instances and named aggregates), or `.cartesian` (per-row objectives).
  Non-instance frontiers require at least one objective per evaluated validation
  batch. The winning program is still chosen by mean validation score.
  `acceptance_criterion` defaults to `.strict_improvement`; set
  `.improvement_or_equal` to validate reflective mutations whose minibatch
  scores tie their parent's. `.custom` supplies a callback that sees both
  minibatch evaluations and the current search state before child validation.
  It runs once per evaluated reflective mutation; errors abort compilation.
  Merge acceptance is unchanged.
  `sampling_strategy` defaults to `.single`; use `.{ .same_parent = n }` for
  several minibatches from one parent, `.{ .independent = n }` to select a
  parent for each task, or `.{ .pxn = .{ .parents = p, .mutations = n } }`
  to sample `n` minibatches per parent. Built-in batches contain 1–32 tasks.
  A `.custom` proposal sampler can fill up to 32 ordered `(parent_idx,
  minibatch_ids)` tasks or return zero to skip the iteration. It can use the
  configured candidate selector and minibatch sampler or supply its own
  training row IDs, including repeats. Each task must use an existing parent
  and a nonempty minibatch of at most `max_minibatch_size` rows (default 4096).
  `selection_strategy` defaults to `.all`; `.best` and `.{ .top_k = k }`
  rank accepted proposals by their minibatch improvement, preserving task
  order on ties. Identical selected children are validated once per iteration.
  The validation policy sees the same search state for every selected child;
  the evaluated children are then added in selection order. The metric
  budget is checked between iterations, so a whole batch can cross it.
  Tasks run in order within each phase; the optional rollout runner can
  parallelize examples within a task, not across tasks. A `.custom`
  selection strategy receives the evaluated proposals and can return their
  indices in any order, even if they fail acceptance. `shouldAccept` lazily
  memoizes the criterion for each proposal in that batch. Unknown indices and
  repeated candidates are ignored.
  Set `batch_reflection` to pass eligible jobs in sampling order to a native
  reflection backend. Return one instruction-update slice per job; an empty
  slice skips that child. A callback failure or wrong result count falls back
  to individual built-in reflection attempts, skipping only failed jobs.
  Allocation failure and cancellation abort compilation. An explicit
  `instruction_proposer` takes precedence. This is the underlying GEPA batch
  extension, not an automatic provider batch API in `dspy.GEPA`.
  Set `cache_evaluation = true` to reuse a candidate's scored rows during
  validation and merge. As in DSPy, training and validation share numeric
  row IDs for these lookups even if the datasets differ. Traced reflection
  still runs fresh and updates the cache; only misses in validation and merge
  consume the metric budget. The cache is independent of the LM cache and is
  retained across compiles only with a GEPA checkpoint. Read `Result.val_ids`
  for score order when enabled.
  Candidate selection supports `pareto`, `current_best`,
  `epsilon_greedy` (epsilon 0.1), and `top_k_pareto` (top five). Top-five
  selection restricts the validation frontiers before removing dominated
  candidates and falls back to the best aggregate candidate if none remain.
  A custom `candidate_selection_strategy` receives a read-only snapshot of
  candidate instructions, validation subscores, ancestry, and active frontier
  leaders before each reflection minibatch. It returns a zero-based candidate
  index; invalid indices fail before evaluating the minibatch.
  Set `batch_sampler` to choose the ordered training indices for each
  reflection minibatch, and leave `reflection_minibatch_size` unset. Repeated
  indices are evaluated in order; empty, out-of-range, and over-capacity
  batches are rejected before rollout.
  The default epoch sampler uses size three if `reflection_minibatch_size`
  is unset or zero. It pads to whole minibatches and cycles through them on
  repeated proposals in an iteration.
  Set `val_evaluation_policy` to choose an ordered subset of validation rows
  for each accepted candidate. The seed still uses all rows unless the policy
  supplies `seed_batch`. With a custom policy, `result.val_ids` pairs each
  score with its original validation row. Rows that no candidate evaluated
  have no Pareto leaders or best outputs. Switching back to full validation on
  restart keeps `result.val_ids` populated if any archived candidate was
  evaluated on only a subset. Merge sampling with partial coverage uses
  only IDs scored by both parents, with `merge_val_overlap_floor`
  controlling the required overlap.
  The optional `get_best_program` and `get_valset_score` validation hooks run
  on accepted children and at optimization end, in DSPy 3.5's diagnostic
  order. Callback errors abort compilation, and invalid best indices fail
  explicitly. Diagnostic scores and picks do not replace the raw aggregates
  or change the returned program; external experiment loggers are not invoked.
  A custom `component_selector` can inspect borrowed candidate instructions,
  validation scores, and the current minibatch's traced rollouts before
  returning predictor names in reflection order. An empty selection skips
  reflection; unknown or repeated names raise `InvalidComponentSelection`.
  The selector is not called when a perfect minibatch is skipped.
  GEPA passes the captured trace to predictor feedback, not to the program
  scoring metric, even when scoring the same traced rollout.
  GEPA warns at most once per compile if the predictor feedback score differs
  from the program score. `warn_on_score_mismatch = false` suppresses that
  diagnostic without changing feedback or selection. The result records the seed.
  `stop_callbacks` can stop a compile after seed evaluation or between
  complete iterations. Native callbacks see a borrowed, read-only state and
  run in caller order until one returns true, before the metric-budget check.
  They do not interrupt an in-flight evaluation or replace the metric budget.
  If the student returns `error.Canceled` during a rollout, `GEPA.compile`
  now returns that error instead of recording a failed prediction and
  continuing. With the native rollout pool, cancellation stops queued work
  and joins callbacks already running; those callbacks are not forcibly
  interrupted. Ordinary rollout failures still use `failure_score`.
  Pinned DSPy 3.5.1 propagated `asyncio.CancelledError` from seed evaluation.
  The native regression previously returned a successful result with two
  zero scores; it now checks cancellation in both serial and pooled
  compilation. A standalone consumer also skipped the third of three
  rollouts and successfully reused the same pool for another compile.
  Debug and ReleaseSafe each passed 859 tests and 40 build steps, including
  examples. The offline reference gate and native replay passed, including
  all 687 mock requests, eight adapter cases, and nine pipelines. No live
  model was needed and no blocker remains for student rollouts.
  A custom reflection LM can return `error.Canceled` from generation.
  `GEPA.compile` propagates it without retrying the proposal or evaluating a
  child, including when a failed batch backend falls back to built-in
  reflection. Ordinary proposal failures retain their retry and skip behavior.
  Pinned DSPy 3.5.1 / GEPA 0.1.4 and a standalone native `GEPA.compile`
  consumer both stopped after two task calls and one reflection call.
  The retained regression returned a successful result before the fix;
  it now passes for both direct reflection and batch fallback. The focused
  Debug check and all 23 tests in the focused ReleaseSafe run passed.
  The full Debug build and native mock replay hit `NoSpaceLeft`; the full
  ReleaseSafe build and offline reference gate were not run. No live model
  was needed. After freeing build space, rerun those gates, then extend
  cancellation propagation to hosted OpenAI reflection over HTTP.
  With `GEPA.Options.log_dir` configured, creating `gepa.stop` in that
  directory also requests a stop at the next iteration boundary. GEPA checks
  the marker after caller callbacks and before the metric budget. It leaves the
  marker in place; remove it before restarting to continue optimization.
  `GEPA.Options.log_dir` also saves seed validation outputs
  under `generated_best_outputs_valset/task_<row>/iter_0_prog_0.json`, even
  without `track_best_outputs`. A failed seed row saves `{}`. When tracking is
  enabled, later strict per-row improvements save outputs with their iteration
  and candidate number. A reflective child's parse failure saves a JSON string
  with the `FailedPrediction` diagnostic, including the raw completion, even
  when validation reuses a cached reflection row. A child failure without
  a prediction or parse diagnostic does not write a file.
  Ties remain in memory without writing new files. These writes are atomic,
  observe `log_dir.max_file_bytes`, and do not add model calls. To direct
  predictions elsewhere or save them without run logs, set
  `GEPA.validation_output_dir = .{ .io = io, .path = path }` explicitly.
  Use a dedicated trusted directory for each run; prediction files may contain
  sensitive data.
  To resume a GEPA compile in a new process, set `GEPA.Options.checkpoint` to
  `.{ .io = io, .path = checkpoint_path, .revision = "experiment-1" }` and
  compile again with the same student, ordered datasets, and scoring options.
  Change the revision when other student or scoring configuration changes;
  use a new checkpoint path when starting over. Version 26 checks digests
  of the ordered training and effective validation rows (including input
  keys, labels and record order), each named predictor's ordered field names,
  input/output split, live descriptions and prefixes, field kinds, annotation
  names, schema bytes, nullability, literal choices, declared defaults and
  declared decision bindings (including criteria and answer spaces) by value,
  stored demos, `PredictState.config`, `PredictState.decision_fields`
  (including criteria overrides and decoding settings), its effective task LM's
  reasoning, function-calling, native decision, response-format, and
  response-schema capabilities and name (when reported by `LM.modelName()`),
  and the compile context's
  `demos_override`, `predict_config`, and base `lm_options`. Parallel runs check
  effective predictor LMs in attempt-slot order instead of checking the
  shadowed base LM. Serial and parallel task configurations are distinct.
  With `TwoStepAdapter`,
  it also checks `extraction_options` by value and checks the extraction LM's
  name and those capabilities. It records the compile context's
  `adapter`, `json_fallback`, and effective `use_native_function_calling`
  policy. An explicit setting equal to the adapter default is compatible.
  The checkpoint also requires the exact same `failure_score`.
  An empty demo override is distinct from null.
  At either config layer, an empty `PredictConfig` inherits all
  settings, just like no config; an explicit clear is distinct from
  inheriting that option. A mismatch
  returns `IncompatibleGepaCheckpoint` before rerunning the seed or
  rewriting the checkpoint. Versions 1–25 are not accepted by the version 26
  reader; use a fresh checkpoint path when upgrading.
  Update the revision for same-name or unnamed LM changes (including provider
  routing), rollout retriever changes, custom validator or model behavior changes
  not represented by field metadata and default values, and other unchecked
  configuration. Apart from the registered Code bindings below, the fingerprint
  does not identify nominal classes; it does not track object aliasing.
  Opaque or over-deep defaults that cannot be fingerprinted
  return `UnsupportedGepaFieldDefaultValue` with checkpointing enabled.
  With checkpointing
  enabled, boxed custom values or value nesting deeper than 128 return
  `UnsupportedGepaValidationValue` for validation rows,
  `UnsupportedGepaTrainingValue` for a separate training set,
  `UnsupportedGepaDemoValue` for stored or override demos,
  `UnsupportedGepaPredictConfigValue` for stored or override configs (including
  decision settings that cannot be fingerprinted), or
  `UnsupportedGepaLMOptionsValue` for base or TwoStep extraction LM options.
  The metric budget can increase. On a compatible restart, seed validation
  runs again, but its scores and calls do not replace the archived scores
  or count against the resumed budget.
  The bounded, versioned native JSON file is atomically replaced between
  iterations. Keep it private: it can contain instructions and predictions.
  Use one writer per path. The checkpoint preserves boxed `Reasoning`, base
  `Code`, valid `BoundingBox`, `Citations`, `Citations.Citation`, and validated
  base `Noul`, `Score`, and `Choice` values in stored prediction fields and
  completions, including cached evaluations. `Noul` preserves its boolean
  value, confidence, and optional provider probability. `Score` preserves its
  numeric value, confidence, optional level, and integer-keyed probabilities.
  `Choice` preserves the type of its selected option, confidence, and
  string-keyed provider probabilities.
  Tuples, including fixed-size Zig arrays converted to runtime values, are
  restored as tuples even inside ReAct tool results. Plain lists and
  dictionaries keep their types. Citation records preserve quoted text,
  source metadata, and exact integer offsets and document indexes within the
  checkpoint's JSON limits. For a specialized Code class, set
  `Checkpoint.code_classes` to `&.{GEPA.CheckpointCode.bind(MyCode, "my-code")}`.
  Register each concrete
  class separately, even if several use the same language. Keep the same
  ordered bindings and IDs on restart; a change in the registered IDs, type
  names, or languages is incompatible. Ordinary strings matching the code
  text remain strings. For a `NoulWithCriteria` class, set
  `Checkpoint.noul_classes` to `&.{GEPA.CheckpointNoul.bind(MyNoul, "my-noul")}`.
  For a `ScoreWithLevels` class, set `Checkpoint.score_classes` to
  `&.{GEPA.CheckpointScore.bind(MyScore, "my-rubric")}`. For a
  `ChoiceWithOptions` class, set `Checkpoint.choice_classes` to
  `&.{GEPA.CheckpointChoice.bind(MyChoice, "my-category")}`. Use the same
  ordered bindings, IDs, and criteria on restart. Base `Noul`, `Score`, and
  `Choice` do not need bindings. The file remains version 26.
  Existing files remain readable with
  the same registrations; older builds cannot resume files containing markers
  they do not recognize.
  Unregistered specialized Code and other unsupported boxed custom values in
  stored predictions return `UnsupportedGepaCheckpointValue`. Callback-owned
  state is not saved.
  The file does not import Python pickle.
  Set `GEPA.Options.log_dir = .{ .io = io, .path = path }` to write
  `candidates.json` and, after the first iteration, `run_log.json`. When the
  run finds a new candidate, it also writes `candidate_tree.html`: an offline
  lineage report with linked parents, validation scores, frontier roles, and
  escaped instructions. It does not load scripts, a CDN, or a graph renderer.
  Failure to write this optional report warns without aborting optimization.
  The records include selected parents, sampled row IDs, before/after scores,
  and accepted candidates. Each file is individually bounded and atomically
  replaced; the files are not a transactional bundle. Use a fresh, private
  output directory per run, with one writer and no checkpoint file named
  `candidates.json`, `run_log.json`, `candidate_tree.html`, or `gepa.stop`. Keep logging
  enabled across restarts to carry the earlier iterations forward from the
  checkpoint. These files do not add model calls or invoke external
  experiment loggers.
  Debug and ReleaseSafe matched the parsed candidate and run logs from DSPy
  3.5.0 for three two-process restart workloads and a four-proposal iteration
  with rejected proposals and reversed validation order.
  The validation-file regression reproduced a missing seed file before the
  fix. Pinned DSPy 3.5.1/GEPA 0.1.4 and a standalone native `GEPA.compile`
  consumer then agreed on the parsed seed and improved prediction files,
  with four metric calls. The regression also covers tracking disabled,
  the explicit directory override, and preservation of an existing file
  when a replacement exceeds the byte limit. Debug and ReleaseSafe each
  passed 845 tests and 40 build steps; native replay matched all 687 mock
  requests, eight adapter cases, and nine pipelines. The full reference
  gate stopped with `NoSpaceLeft` in the Zig cache before completing;
  the targeted DSPy artifact probe passed separately.
  A follow-up failure probe reproduced native `{}` in place of the expected
  child parse diagnostic. A standalone native `GEPA.compile` consumer then
  matched all five parsed validation files from the pinned DSPy/GEPA probe
  in each mode: ten metric calls with fresh validation and eight with cache
  reuse. The fixture also checks a failed seed row and no extra file for a tied
  failure. Both runtimes retain the regression. The focused Debug run passed
  all 20 tests, and the native replay matched 687 requests, eight adapter
  cases, and nine pipelines. The integrated Debug run and focused
  ReleaseSafe command ended with SIGTERM before reporting a final result;
  the full reference gate was not reached in this follow-up.
  The in-memory tracking follow-up reproduced an extra empty prediction for
  a failed child tied with the seed. The retained regression now checks the
  full distinction: an empty failed-seed prediction, a child parse diagnostic,
  and no output for a tied child whose metric failed. The pinned DSPy 3.5.1
  oracle and a standalone native `GEPA.compile` consumer agreed with fresh
  validation (ten calls) and cache reuse (eight). Focused Debug and ReleaseSafe
  each passed 20 tests; integrated Debug passed 846 tests and 40 build steps
  including examples. Native replay matched 687 requests, eight adapter cases,
  and nine pipelines. The full reference gate and live inference were not run
  for this change; the targeted oracle needed no external model.
  GEPA merge subsamples now use the last rollout's score for every occurrence
  of a repeated validation ID, even with caching disabled. Each actual rollout
  still counts against the budget. Before the fix, an earlier success masked
  a later parse failure in the uncached subsample score. Public `GEPA.compile`
  regressions in both runtimes also check the tracked output and artifact:
  cache reuse preserves the subsample's empty prediction (19 evaluations),
  while fresh full validation records its own parse diagnostic (25 evaluations).
  The pinned DSPy/GEPA checks regenerated both GEPA fixtures byte-for-byte.
  Focused Debug and ReleaseSafe each passed 21 tests; integrated Debug passed
  847 tests and 40 build steps including examples. Native replay matched 687
  requests, eight adapter cases, and nine pipelines. Integrated ReleaseSafe
  timed out before its summary, so the chained full reference gate was not
  reached. No live model was needed.
  On restart, `cache_evaluation = false` can now discard cached rollouts
  without discarding archived candidate scores or tracked outputs. Without a
  custom validation policy, archived candidates must cover the full valset;
  their rows are restored in valset order. Native checkpoint files remain
  separate from DSPy's pickle state.
  The retained cross-process `GEPA.compile` regression previously failed with
  `IncompatibleGepaCheckpoint` when caching was turned off. Pinned DSPy
  3.5.0/GEPA 0.1.4 and the native consumer now agree on candidate scores,
  selection, and tracked and saved parse diagnostics: keeping the cache
  retains the archived failure (six budgeted evaluations); disabling it
  observes the fresh failure (eight). Focused Debug and ReleaseSafe each
  passed 21 tests. Native replay matched all 687 requests, eight adapter
  cases, and nine pipelines. The full reference gate, integrated builds,
  and live inference were not run for this change.
  With standard full validation, restarting with `cache_evaluation = true`
  from an uncached checkpoint now preserves archived candidate scores and
  outputs and starts with an empty evaluation cache. Neither archived
  validation rows nor the rerun seed populate that cache.
  The retained two-process `GEPA.compile` regression reproduced
  `IncompatibleGepaCheckpoint` before the fix. Afterward, native Debug and
  ReleaseSafe matched pinned DSPy 3.5.1/GEPA 0.1.4: the fresh seed scores
  did not replace the archived scores, the newly cached reflection row was
  reused, and the previously uncached row produced a fresh parse diagnostic
  in memory and on disk. The resumed run used five model calls and ended at
  seven budgeted evaluations. The 21 focused tests passed in each mode, and
  native replay matched all 687 mock requests, eight adapter cases, and nine
  pipelines. Integrated builds, the full reference gate, and live inference
  were not run for this change.
  A child candidate's NaN score on a previously unseen validation row now
  stays in `Result.val_subscores` without creating a Pareto leader or a
  tracked best output for that row. The old behavior made that candidate
  the row's leader and prevented a later finite score from replacing it.
  The cross-process `GEPA.compile` regression keeps the same custom subset
  policy and checks ordered row IDs, leaders, tracked outputs, and saved
  parse diagnostics with caching retained, disabled, and newly enabled
  (seven, nine, and eight budgeted evaluations respectively). A further
  restart reconstructs the same frontier without charging the rerun seed.
  Debug and ReleaseSafe matched pinned DSPy 3.5.1/GEPA 0.1.4 in all 11
  restart-oracle phases. The integrated Debug build passed 847 tests and
  all 40 steps including examples; native replay matched all 687 requests,
  eight adapter cases, and nine pipelines. Integrated ReleaseSafe, the full
  reference gate, and live inference were not run. This does not qualify
  changing the validation policy itself across a restart.
  Sparse GEPA merges now sample shared validation rows in CPython 3.11 set
  intersection order, not numeric order. In the cross-process regression, one
  parent is restored from a checkpoint and the other is evaluated under the
  same subset policy. Their shared rows are 0 and 8. The old sort changed
  the five merge evaluations from the reference's `0, 8, 0, 0, 0` to
  `8, 0, 8, 8, 8`, even though lineage and final scores matched in this case.
  The public `GEPA.compile` regression now matches ordered requests, candidate
  scores, lineage, winner, and metric budget (7 before restart, 20 after) in
  Debug and ReleaseSafe. The Debug build passed all 847 tests and 40 steps.
  The full offline reference gate passed, including fixture regeneration,
  all 687 mock requests, and both existing DSPy 3.5.0 live transcripts in
  offline replay. The full ReleaseSafe build was interrupted by SIGTERM;
  the focused ReleaseSafe restart check passed separately. No new live
  inference was needed.
  The offline reference gate now includes a cache-enabled, two-process
  `GEPA.compile` merge. All five initially uncached sample occurrences
  (`0, 8, 0, 0, 0`) are evaluated; subsequent candidate validation reuses
  rows 8 and 0 and evaluates only rows 1 and 2. The repeated row 0 returns
  a different score on its last rollout, so the check distinguishes reusing
  that final score (0.75) from reusing the first score or deduplicating misses.
  Native and pinned DSPy 3.5.1/GEPA 0.1.4 agree on ordered calls, validation
  scores, lineage, winner, and budget (6 before restart, 17 after). All 15
  restart-oracle phases passed in Debug; both new phases passed in
  ReleaseSafe. No optimizer change was needed. The broader build and
  reference gates were not rerun, and live inference was not needed.
  The restart oracle now also covers a rejected merge. In a three-process
  `GEPA.compile` run, the first merge attempt evaluated five sample
  occurrences of rows 0 and 8 and was rejected. After the next restart, a
  successful reflection scheduled the same merge again. The retry reused
  both checkpointed rows, made no merge LM calls, spent no merge metric
  budget, and was rejected again. DSPy 3.5.0/GEPA 0.1.4 and native agreed
  on ordered calls, merge sample IDs and scores, candidate lineage, winner,
  and the cumulative metric budget (6, 15, then 19).
  All 17 restart-oracle phases passed in Debug; the four cache-enabled
  phases passed in ReleaseSafe. Removing just the two rejected-merge rows
  from a disposable checkpoint caused the retry to attempt acceptance,
  confirming the regression detects cache loss. No optimizer change was
  needed. The broader build and reference gates were not rerun, and live
  inference was not needed.
  GEPA can now resume an uncached full-validation checkpoint with a custom
  subset policy on the same ordered valset. The new policy controls the
  rerun seed and future validation batches, not the archived scores or
  outputs. The two-process `GEPA.compile` regression previously failed
  with `IncompatibleGepaCheckpoint`. It now matches pinned DSPy 3.5.1 /
  GEPA 0.1.4 on ordered calls, scores, frontier leaders, tracked outputs,
  and the winner. The new candidate evaluated rows `2, 1, 0`; the original
  candidate remained the leader on the omitted row. The cumulative budget
  went from 6 to 11, excluding the two rerun seed calls.
  All 19 restart-oracle phases passed in Debug and ReleaseSafe. The
  integrated Debug build passed 847 tests and 40 steps including examples.
  The offline reference gate passed, including unchanged fixture
  regeneration and replay of all 687 mock requests, eight adapter cases,
  and nine pipelines.
  The reverse switch, from a subset policy to uncached full validation,
  now resumes partial archives rather than returning `InvalidGepaCheckpoint`.
  In the two-process `GEPA.compile` regression, the checkpoint retained
  seed scores for rows `2, 0` in that order, even though all four seed
  predictions changed on the unbudgeted rerun. The new candidate evaluated
  all four rows in valset order and won. The cumulative budget rose from
  2 to 8. Ordered calls, row IDs, scores, Pareto leaders, and best outputs
  (including a parse failure) matched pinned DSPy 3.5.1 / GEPA 0.1.4.
  The offline reference gate passed all 21 restart phases in Debug, and
  both new phases passed in ReleaseSafe. Integrated Debug and ReleaseSafe
  each passed 847 tests and 40 steps including examples; native replay
  matched all 687 requests, eight adapter cases, and nine pipelines.
  No blocker remains for the verified uncached transition. Live inference
  was not needed.
  The restart oracle now also resumes a sparse checkpoint with full
  validation and merges a restored parent covering three rows with a new
  parent covering all nine. The subsample was `1, 0, 8, 1, 0`, drawn only
  from their shared rows. The accepted merge then evaluated all nine rows
  in order and won; the cumulative metric budget went from 7 to 32.
  Pinned DSPy 3.5.1 / GEPA 0.1.4 and native `GEPA.compile` agreed on
  ordered calls, archived and new scores, lineage, winner, and merge-log
  samples and scores. No optimizer change was needed. The full offline
  reference gate passed all 22 restart phases in Debug; the three uncached
  merge phases also passed in ReleaseSafe. No live inference was needed.
  The restart oracle also tests enabling `cache_evaluation` while resuming
  that same uncached sparse checkpoint with full validation. The archived
  scores and row order stay intact. Full validation reuses reflection row 2;
  the winning merge reuses subsample rows 0, 1, and 8. Both candidate score
  lists report cache hits before misses. The cumulative budget rises from
  7 to 28 rather than 32, with the nine rerun seed evaluations uncharged.
  Native `GEPA.compile` matched pinned DSPy 3.5.1 / GEPA 0.1.4 on ordered
  calls, scores, lineage, winner, and merge logs without an optimizer change.
  All 23 restart phases passed in Debug, and the four merge phases branching
  from the uncached checkpoint passed in ReleaseSafe. The broader build and
  full reference gate were not rerun; no external model was needed.
  The restart regression now branches from the same cached sparse checkpoint
  after a rejected merge. Keeping the cache reuses the rejected scores and
  issues no merge LM calls. Switching to full validation with
  `cache_evaluation = false` instead reevaluates all five sampled occurrences,
  accepts the merge on the new scores, then validates it on all nine rows.
  The archived scores and their row order stay intact. The cumulative budget
  rises from 15 to 40, excluding the nine rerun seed evaluations.
  Native `GEPA.compile` matched pinned DSPy 3.5.1 / GEPA 0.1.4 on ordered
  calls, scores, lineage, winner, and merge logs without an optimizer change.
  All 24 restart phases passed in Debug; the five cached-checkpoint merge
  phases passed in ReleaseSafe. The broader build and full reference gate
  were not rerun; no live model was needed. No blocker remains for this case.
  The restart regression now also covers turning evaluation caching off,
  saving a checkpoint, and turning it back on. Resuming `GEPA.compile`
  preserves the archived candidate scores but does not revive the rejected
  merge's cached scores. The retry makes five fresh merge calls and reuses
  those new scores for validation; the merge wins. The cumulative metric
  budget moves from 15 to 19 to 28, excluding rerun seed calls. Native and
  pinned DSPy 3.5.1 / GEPA 0.1.4 agree on ordered calls, scores, lineage,
  winner, and merge logs. Reinjecting just the two stale rows into a
  disposable native checkpoint suppressed all five merge calls and kept
  the old winner, confirming that the regression catches stale cache reuse.
  The full offline reference gate passed all 26 restart phases in Debug,
  unchanged fixture regeneration, and mock replay. No optimizer change
  was needed and no blocker remains for this case. The integrated build,
  ReleaseSafe variant, and live inference were not run for this iteration.
  GEPA now rejects reordered same-length validation sets on resume. In the
  retained cross-process `GEPA.compile` regression, pinned DSPy 3.5.1 /
  GEPA 0.1.4 ran the reordered seed and kept the archived scores and outputs
  at their old row IDs; the previous native build also accepted the restart.
  Native now refuses before any LM calls and leaves the checkpoint byte-for-byte
  unchanged. The same checkpoint still resumes with the original order.
  Debug passed 847 tests and all 40 build steps, including examples. The
  offline reference gate passed the restart oracle, unchanged fixture
  regeneration, all 687 mock requests, and both existing live transcripts
  in offline replay. The focused ReleaseSafe restart smoke passed; the full
  ReleaseSafe build and new live inference were not run.
  The cross-process `GEPA.compile` regression now also keeps validation fixed
  while reordering the training rows or changing only a training label.
  DSPy 3.5.0 / GEPA 0.1.4 accepted the reordered training set and reflected
  on a different row at the same index, changing the winning candidate.
  Native previously accepted the restart too. It now rejects both training
  changes before any model call, leaves the checkpoint byte-for-byte intact,
  and still resumes with the original training set.
  Debug and ReleaseSafe each passed 847 tests and 40 build steps, including
  examples. The restart regression passed in both modes. The full offline
  reference gate passed, including unchanged fixture regeneration, all 687
  mock requests, and both existing live transcripts in offline replay. No
  new live inference was needed.
  A cross-process `GEPA.compile` regression now changes only the answer in a
  stored predictor demo, keeping the revision and datasets fixed. Pinned DSPy
  3.5.0 / GEPA 0.1.4 used the changed demo in four model calls but kept the
  archived seed scores and outputs. Before the fix, native also accepted the
  restart and made four calls. Version 4 now refuses before any model call,
  leaves the checkpoint byte-for-byte unchanged, and resumes with freshly
  reconstructed demos of identical content.
  The Debug build passed 847 tests and 40 steps including examples. The full
  offline reference gate passed, including unchanged fixture regeneration,
  all 687 mock requests, and both existing live transcripts in offline replay.
  The focused demo restart regression passed in ReleaseSafe; the full
  ReleaseSafe build and new live inference were not run in that iteration.
  The next cross-process `GEPA.compile` regression changed only the answer in
  `Context.demos_override`, leaving the stored demos, datasets, and revision
  unchanged. Pinned DSPy 3.5.1 / GEPA 0.1.4, using the explicit `Predict`
  `demos` keyword, made four calls with the new override and retained the old
  scores and outputs. Before the fix, native also accepted the restart and
  made four calls. Version 5 now refuses before any model call or checkpoint
  write, distinguishes an empty override from no override, and resumes with
  a separately reconstructed override of identical content.
  Debug and ReleaseSafe each passed 847 tests and 40 steps including examples.
  The targeted restart regression passed in both modes. The full offline
  reference gate passed, including unchanged fixture regeneration, all 687
  mock requests, and both historical 3.5.0 live transcripts in offline replay.
  No new live inference was needed.
  The next cross-process `GEPA.compile` regression changed only the
  `Context.predict_config` temperature from 0.25 to 0.75. Pinned DSPy
  3.5.0 / GEPA 0.1.4, using the explicit `Predict` `config` keyword, made
  four calls at the new temperature but kept the archived seed scores and
  outputs. The previous native build also accepted the restart and made
  four calls. Version 6 now refuses before any model call and leaves the
  checkpoint byte-for-byte unchanged. A separately reconstructed config
  with the same settings resumes and matches the reference request
  temperatures, scores, outputs, leaders, and metric budget. Version 5
  checkpoints without the digest are refused; start a new run instead.
  The focused regression passed in Debug and ReleaseSafe; the integrated
  builds in both modes passed 847 tests and all 40 steps including examples.
  The full offline reference gate passed, with unchanged fixtures, 687 mock
  requests, and both historical live transcripts replayed offline. No new
  inference was needed.
  The next cross-process `GEPA.compile` regression changed only the stored
  `PredictState.config` temperature from 0.25 to 0.75, without a context
  override. Pinned DSPy 3.5.1 / GEPA 0.1.4 made four calls at the new
  temperature while retaining archived seed scores and outputs; the old
  native build also made four calls. Version 7 now refuses before any model
  call and leaves the checkpoint byte-for-byte unchanged. A separately
  reconstructed config with identical settings resumes and matches the
  reference temperatures, scores, outputs, leaders, and metric budget.
  The offline reference gate passed the cross-process regression and version
  6 refusal check, unchanged fixture regeneration, all 687 mock calls, and
  both historical live transcripts in offline replay. Debug and ReleaseSafe
  each passed 847 tests and all 40 steps including examples. No new inference
  was needed.
  The cross-process `GEPA.compile` regression now also changes only the
  base `Context.lm_options.temperature` from 0.25 to 0.75. Pinned DSPy
  3.5.0 / GEPA 0.1.4, with the temperature set on the settings LM, made
  four calls at 0.75 while retaining the archived seed scores and outputs.
  Before the fix, native accepted the restart and made four calls. Version
  8 fingerprints base task LM options by value and refuses the changed
  restart before any model call, leaving the checkpoint byte-for-byte
  unchanged. With the original options, restart matches the reference
  temperatures, scores, tracked outputs, frontier leaders, winner, and
  metric budget. The regression also verifies version 7 refusal.
  Debug and ReleaseSafe each passed 847 tests and 40 build steps including
  examples. The restart regression passed in both modes. The full offline
  reference gate passed, including unchanged fixtures, all 687 mock
  requests, and both historical live transcripts in offline replay. No
  new inference was needed.
  The cross-process `GEPA.compile` regression now changes only the task
  adapter from XML to Chat. Pinned DSPy 3.5.1 / GEPA 0.1.4 made four calls
  with Chat prompts but kept the archived XML seed scores and outputs.
  The previous native build also accepted the restart and made four calls.
  Version 9 now rejects the change before any model call and leaves the
  checkpoint byte-for-byte unchanged. With XML unchanged, the resumed
  prompts' adapter format, scores, tracked outputs, frontier, winner, and
  metric budget match the reference. The regression also verifies refusal
  of version 8 checkpoints.
  Debug and ReleaseSafe each passed 847 tests and 40 build steps including
  examples. The restart regression passed in both modes. The full offline
  reference gate passed, including unchanged fixtures, all 687 mock
  requests, and both historical live transcripts in offline replay. No
  new inference was needed.
  The next cross-process `GEPA.compile` regression replaced the predictor's
  bound task model while leaving the settings LM unchanged. Pinned DSPy
  3.5.0 / GEPA 0.1.4 and the previous native build each made four calls with
  the replacement but kept the original seed scores and outputs. Version 10
  rejects the changed name before any model call and preserves the checkpoint
  byte-for-byte. A separately constructed LM with the original name resumes
  and matches the reference scores, tracked outputs, frontier, winner, and
  metric budget. The regression also verifies version 9 refusal.
  Debug and ReleaseSafe each passed 847 tests and 40 build steps including
  examples, and the targeted restart regression passed in both modes. The
  full offline reference gate passed, including unchanged fixture regeneration,
  all 687 mock requests, and both existing live transcripts in offline replay.
  No new inference was needed.
  The cross-process `GEPA.compile` regression now enables JSON fallback
  without changing the XML adapter. Pinned DSPy 3.5.1 / GEPA 0.1.4 retried
  the malformed seed response with JSON and kept the archived scores and
  outputs. The previous native build also accepted the restart and made
  three model calls. Version 11 rejects the change before any model call
  and leaves the checkpoint byte-for-byte unchanged. With fallback still
  disabled, restart matches the reference prompt formats, scores, tracked
  outputs, frontier, winner, and metric budget. The regression also checks
  refusal of version 10 checkpoints.
  Debug and ReleaseSafe each passed 847 tests and all 40 build steps,
  including examples, and the restart regression passed in both modes.
  The full offline reference gate passed, including unchanged fixture
  regeneration, all 687 mock requests, and both existing live transcripts
  in offline replay. No new inference was needed.
  The cross-process `GEPA.compile` regression now disables native function
  calling for a task with `Tool` inputs and a `ToolCalls` output, keeping the
  XML adapter and LM fixed. Pinned DSPy 3.5.1 / GEPA 0.1.4 reran two seed
  requests without tool declarations but kept the archived scores and
  outputs. The previous native build also accepted the restart and made two
  model calls. Version 12 refuses before inference and leaves the checkpoint
  byte-for-byte unchanged. A checkpoint created with explicit `true` resumes
  under the equivalent XML default and matches the reference tool
  declarations, adapter format, scores, outputs, frontier, winner and budget.
  Version 11 checkpoints are rejected.
  Debug and ReleaseSafe each passed 847 tests and all 40 build steps,
  including examples. The restart regression passed in both modes. The
  full offline reference gate passed, including unchanged fixture
  regeneration, all 687 mock requests, and both existing live transcripts
  in offline replay. No new inference was needed.
  A cross-process `GEPA.compile` regression now changes the bound task LM's
  function-calling capability while keeping its name and the XML adapter's
  native tool policy fixed. Pinned DSPy 3.5.1 / GEPA 0.1.4 reran two seed
  requests without tool declarations and retained the archived scores and
  outputs. The previous native build also made two calls. Version 13 refuses
  before any model call and leaves the checkpoint byte-for-byte unchanged.
  A separately constructed bound LM with the original capability still
  resumes and matches the reference, even when the unused settings LM's
  capability changes. Version 12 checkpoints are refused.
  Debug and ReleaseSafe each passed 847 tests and all 40 build steps,
  including examples. The restart regression passed in both modes, and the
  full offline reference gate passed, including unchanged fixture regeneration
  and offline replay. No fresh live inference was needed.
  The cross-process `GEPA.compile` regression now disables native reasoning
  on the bound LM of a `ChainOfThought` task without changing its name.
  Pinned DSPy 3.5.1 / GEPA 0.1.4 reran two seed requests with an explicit
  `<plan>` output but retained the archived scores and outputs. The previous
  native build also made two calls. Version 14 rejects the change before
  any model call and preserves the checkpoint byte-for-byte. An unchanged
  bound LM resumes and matches the reference prompt format, tracked outputs,
  scores, frontier, winner, and metric budget even when the unused settings
  LM changes capability. Version 13 checkpoints are refused.
  Debug and ReleaseSafe each passed 847 tests and all 40 build steps, including
  examples. The restart regression passed in both modes, and the full offline
  reference gate passed with unchanged fixtures and replay. No new inference
  was needed. That regression uses native responses without reasoning summaries.
  A separate two-process `GEPA.compile` regression now uses nonempty native
  summaries. Before the fix, writing the first checkpoint failed with
  `UnsupportedGepaCheckpointValue`. Version 15 restores the archived summary
  as a `Reasoning` instance even when fresh seed calls return different text.
  Debug and ReleaseSafe matched pinned DSPy 3.5.1 / GEPA 0.1.4 on ordered
  calls, archived outputs, scores, frontier leaders, winner, and the
  four-evaluation budget. Integrated Debug passed 847 tests and all 40
  steps, including examples. The offline reference gate passed the restart
  oracle, unchanged fixture regeneration, artifact round-trip, and all
  687 mock requests. The combined command reached its timeout after mock
  replay; the two remaining historical transcripts passed separately in
  both runtimes. No new live inference or integrated ReleaseSafe build ran.
  A cross-process `GEPA.compile` regression now replaces only the
  `TwoStepAdapter` extraction LM. Pinned DSPy 3.5.1 / GEPA 0.1.4
  extracted `high` instead of `low` for both fresh seed rows but retained
  the archived scores and outputs. The previous native build accepted the
  change and made two main and two extraction calls. Version 16 rejects
  the replacement before either LM runs and leaves the checkpoint
  byte-for-byte unchanged. A separately constructed extractor with the
  original identity resumes and matches the reference's ordered main and
  extraction calls, archived outputs, scores, frontier, winner, and metric
  budget. The regression also verifies that version 15 is refused.
  Debug and ReleaseSafe each passed 847 tests and all 40 build steps,
  including examples. The full offline reference gate passed the new
  regression, unchanged fixture regeneration, all 687 mock requests, and
  replay of both existing live transcripts. No new inference was needed.
  A second cross-process regression changes only the extraction temperature
  from 0.25 to 0.75, with the same extractor name. DSPy 3.5.0 / GEPA 0.1.4
  used the new temperature and extracted `high` for both fresh seed rows,
  while keeping the archived scores and outputs. The old native build
  accepted the change and made two main and two extraction calls.
  Version 17 includes the active adapter's extraction options in the
  checkpoint digest, alongside the base LM options. The regression passed
  in Debug and ReleaseSafe: a changed temperature was refused before either
  LM ran, the checkpoint stayed byte-for-byte unchanged, and an unchanged
  temperature resumed with matching request order, extraction temperatures,
  scores, outputs, frontier, winner, and budget. Both integrated builds passed
  847 tests and all 40 steps. The offline reference gate passed fixture
  regeneration, artifact round-trip, all 687 mock requests, and both recorded
  live transcripts in both runtimes. No new live inference was needed.
  The parallel-rollout restart regression found that DSPy 3.5.0 / GEPA 0.1.4
  reran both seed rows with the replacement LM but kept archived results.
  The old native build likewise made two calls after only the rollout LM
  changed. Version 18 checks each attempt slot's effective predictor LM
  identity. The public `GEPA.compile` regression verifies refusal before any
  model calls, byte-for-byte preservation of the checkpoint, and refusal of
  version 17. An unchanged rollout LM resumes even if the shadowed base LM
  changes, matching the reference's seed calls, scores, outputs, frontier,
  winner, and metric budget. The regression passed in Debug and ReleaseSafe;
  both integrated builds passed 847 tests and 40 steps. The offline reference
  gate passed, including fixture regeneration and all 687 mock requests.
  No new live inference was needed. Same-name and unnamed LM changes,
  retrievers, and unchecked scoring settings still rely on the caller's
  revision.
  The next cross-process `GEPA.compile` regression changed `failure_score`
  from 0.25 to 0.75. Pinned DSPy 3.5.1 / GEPA 0.1.4 kept the seed
  candidate's archived 0.25 parse-failure score but scored a new candidate's
  parse failure at 0.75, changing the row's frontier leaders. The previous
  native build also accepted the restart and made six model calls. Version
  19 refuses the change before any model call and preserves the checkpoint
  byte-for-byte. The retained regression also verifies that an unchanged
  score resumes with the reference's calls, scores, outputs, frontier,
  winner, and metric budget, and that a version 18 checkpoint is refused.
  The regression passed in Debug and ReleaseSafe. Both integrated builds
  passed 847 tests and 40 steps, and the offline reference gate passed
  fixture regeneration and both runtimes' replay of all 687 mock requests
  and the saved 3.5.0 live transcripts. No new live inference was needed.
  Caller-owned metric and retriever changes still require a revision change.
  The cross-process `GEPA.compile` regression now changes only a predictor's
  answer-field description, keeping its name and instructions fixed. Pinned
  DSPy 3.5.0 / GEPA 0.1.4 sent four prompts with the revised description but
  kept the old validation scores and outputs. The previous native build also
  accepted the restart and made four calls. Version 20 rejects it before
  any model call, leaves the checkpoint byte-for-byte unchanged, and rejects
  version 19 checkpoints. With the original description reconstructed by
  value, the native resume matches the reference's ordered calls, scores,
  outputs, frontier, winner, and metric budget. The regression passed in Debug
  and ReleaseSafe. Both integrated builds passed 847 tests and 40 steps,
  including examples. The offline reference gate regenerated the fixtures and
  both runtimes matched all 687 mock requests and both saved 3.5.0 transcripts.
  No new live inference was needed.
  A cross-process `GEPA.compile` regression changed only the `answer`
  annotation from string to integer. Pinned DSPy 3.5.1 / GEPA 0.1.4 put an
  archived string and a newly evaluated integer on the same validation row's
  frontier. The previous native build also accepted the restart and made six
  model calls. Version 21 rejects the change before any model call and leaves
  the checkpoint byte-for-byte unchanged. The regression also checks version
  20 refusal and compares the unchanged restart's ordered calls, scores,
  outputs, frontier, winner, and metric budget against the reference.
  This passed in Debug and ReleaseSafe, as did all 847 tests and 40 build
  steps in each mode. The full offline reference gate regenerated unchanged
  fixtures, and both runtimes replayed all 687 mock requests and both saved
  DSPy 3.5.0 transcripts. No new live inference was needed.
  A cross-process `GEPA.compile` regression changed only the default answer
  from `low` to `high`. The scripted XML response omitted `answer` on one
  validation row. DSPy 3.5.0 / GEPA 0.1.4 retained the seed's archived score
  of 0 on that row but scored the new candidate 1. The old native build
  accepted the restart and made six model calls. Version 22 rejects it before
  any model call, preserves the checkpoint byte-for-byte, and refuses version
  21 checkpoints. With the original default, the native resume matches the
  reference's ordered calls, scores, outputs, frontier, winner and metric
  budget. The retained restart regression passed in Debug and ReleaseSafe.
  Both integrated builds passed 847 tests and 40 steps, including examples.
  The offline reference gate regenerated unchanged fixtures, round-tripped
  the program artifact, and both runtimes replayed all 687 mock requests
  and both saved DSPy 3.5.0 transcripts. No live inference was needed.
  A cross-process `GEPA.compile` regression then changed only a runtime
  decision criterion, from excluding to including broken cases. Pinned DSPy
  3.5.0 / GEPA 0.1.4 used the new rule in six prompts but compared the new
  candidate's score of 1 against the seed's archived 0 on the affected row.
  The previous native build accepted the restart and made six model calls.
  Version 23 fingerprints each predictor's stored decision configuration and
  refuses the changed criterion before any model call, leaving the checkpoint
  byte-for-byte unchanged. It also refuses version 22 checkpoints. With the
  original criterion reconstructed by value, the restart matches the
  reference's prompt criteria, ordered calls, scores, outputs, frontier,
  winner, and metric budget.
  The retained regression passed in Debug and ReleaseSafe. Both integrated
  builds passed 847 tests and 40 build steps, including examples. The offline
  reference gate regenerated unchanged fixtures, round-tripped the program
  artifact, and replayed all 687 mock requests and both saved DSPy 3.5.0
  transcripts in both runtimes. No new live inference was needed.
  A cross-process `GEPA.compile` regression changed only the criterion on a
  boolean output's `Annotated` Noul binding, without setting
  `PredictState.decision_fields`. DSPy 3.5.0 / GEPA 0.1.4 used the new criterion
  in six calls and compared new candidate scores with the archived seed scores.
  The previous native build also accepted the restart and made six calls.
  Version 24 rejects the change before any model call and preserves the
  checkpoint byte-for-byte. The regression also verifies version 23 refusal
  and matches the reference's ordered calls, criteria, scores, tracked
  outputs, frontier, winner, and metric budget when the criterion is unchanged.
  The regression passed in Debug and ReleaseSafe. The integrated Debug build
  passed 847 tests and all 40 steps, including examples. Native replay
  consumed all 687 requests and matched eight adapter cases and nine pipelines.
  The full reference gate and integrated ReleaseSafe build were not rerun;
  no live inference was needed. Caller-owned metrics, retrievers and custom
  validation behavior not represented in field metadata still require a
  revision change.
  A cross-process `GEPA.compile` regression changed only the bound task LM's
  `supports_decision_requests` flag, keeping the model name, criterion, and
  datasets fixed. Pinned DSPy 3.5.1 / GEPA 0.1.4 made six native judgment
  calls and scored the new candidate against archived generative seed scores.
  The old native build also accepted the restart and made six model calls.
  Version 25 includes the flag in the effective LM digest.
  The retained regression passed in Debug and ReleaseSafe: the changed run
  was refused before any model call, the checkpoint stayed byte-for-byte
  unchanged, version 24 was refused, and the unchanged resume matched
  ordered calls, criteria, scores, tracked outputs, frontier, winner, and
  metric budget. Debug passed 847 tests and all 40 build steps. ReleaseSafe
  initially failed the OpenAI non-200 buffered/streamed test; the rerun
  passed all 40 steps, with 721 tests rerun and the other test suites cached
  from the first run. The cause of that first failure remains undiagnosed.
  The full offline reference gate passed fixture regeneration, artifact
  round-trip, all 687 mock requests, and both saved 3.5.0 transcripts. No new
  live inference was needed.
  A cross-process `GEPA.compile` regression then changed either
  `supports_response_schema` or `supports_response_format` on the same-name
  bound task LM. Pinned DSPy 3.5.1 / GEPA 0.1.4 switched from JSON-object
  requests to strict schema requests or requests with no response format,
  respectively, and compared fresh candidate scores with the archived
  JSON-object seed scores. The old native build accepted both changes and
  made six model calls in each case. Version 26 fingerprints both flags and
  rejects either change, and version 25 checkpoints, before any model call
  or checkpoint write. With the capabilities unchanged, the native resume
  matched request order and formats, scores, tracked outputs, frontier,
  winner, and metric budget.
  The regression passed in Debug and ReleaseSafe. The integrated Debug
  build passed 847 tests and all 40 steps, including examples. The full
  offline reference gate passed fixture regeneration, artifact round-trip,
  all 687 mock requests, and both saved 3.5.0 transcripts. The integrated
  ReleaseSafe build was not rerun for that checkpoint change; no new live
  inference was needed. No blocker remains for that checkpoint case.
  GEPA checkpoints now retain integer predictions outside the `i64` range
  as exact JSON numbers, without converting them to floats. The checkpoint
  format remains version 26; the runtime's 4,300-digit serialization limit
  still applies, and arbitrary non-integer raw number strings remain unsupported.
  The old build failed to save the first checkpoint with
  `UnsupportedGepaCheckpointValue`. A two-process `GEPA.compile` regression
  matched pinned DSPy 3.5.1 / GEPA 0.1.4 on ordered calls, exact archived and
  new outputs, scores, frontier, winner, and metric budget. Native completion
  records also retained the exact integers. The regression passed in Debug
  and ReleaseSafe, the full GEPA restart oracle passed in Debug, and the
  integrated Debug build passed 859 tests and all 40 steps. Native mock
  replay matched all 687 requests, eight adapter cases, and nine pipelines.
  The full ReleaseSafe build, broader reference gate, and live inference
  were not run for that integer change.
  GEPA now saves and restores unparameterized `Code` outputs as typed values.
  The old build rejected the initial save with `UnsupportedGepaCheckpointValue`.
  The retained two-process `GEPA.compile` regression matched DSPy 3.5.0 /
  GEPA 0.1.4 on call order, archived and new outputs, scores, frontier, winner,
  and metric budget. Native checks confirmed the exact Code type in prediction
  fields and completions while identical plain text stayed a string. An
  existing version 26 checkpoint resumed successfully, and the same non-Code
  run still wrote byte-identical checkpoint data.
  The regression passed in Debug and ReleaseSafe. Both integrated builds
  passed 859 tests and all 40 steps, including examples. The offline reference
  gate passed fixture regeneration, artifact round-trip, and replay of all
  687 mock requests and both saved 3.5.0 transcripts in both runtimes. No new
  live inference was needed.
  GEPA can now checkpoint registered language-specialized Code classes.
  Before the change, a typed Java Code output blocked the first save with
  `UnsupportedGepaCheckpointValue`. The retained two-process `GEPA.compile`
  regression uses two distinct classes with the same language and model
  name. Pinned DSPy 3.5.1 / GEPA 0.1.4 preserved their distinction across
  restart, though its reconstructed archived classes were not identical to
  the new process's declarations. Native restore uses the exact registered
  Zig types in prediction fields and completions, leaving identical plain
  strings unboxed. The runs matched call order, archived and new outputs,
  scores, frontier, winner, and metric budget. Swapped bindings and an
  invalid class index were both refused before any model call, and neither
  refusal rewrote the checkpoint.
  The focused Debug regression and full offline reference gate passed,
  including the 687 mock requests and both recorded 3.5.0 transcripts.
  Integrated Debug and ReleaseSafe passed 859 tests and all 40 steps each.
  No new live inference was needed and there is no blocker for registered Code.
  GEPA now saves and restores typed `BoundingBox` predictions, including boxes
  nested in lists. Previously, the first checkpoint write failed with
  `UnsupportedGepaCheckpointValue`. The two-process `GEPA.compile` regression
  matched pinned DSPy 3.5.1 / GEPA 0.1.4 on ordered calls, archived and new
  geometry, scores, frontier, winner, and metric budget. Native checks
  confirmed the type in prediction fields and completions while an identical
  dictionary stayed plain. Invalid geometry and overlapping type markers were
  refused before any model call and did not rewrite the checkpoint. The
  focused restart regression passed in Debug and ReleaseSafe.
  Integrated Debug and ReleaseSafe passed 859 tests and all 40 build steps
  each. The offline reference gate passed, including unchanged fixture
  regeneration, artifact round-trip, and replay of the 687 mock requests and
  both saved 3.5.0 transcripts in both runtimes. No live inference was needed.
  GEPA now checkpoints `Citations` and individual `Citations.Citation` values.
  The old build failed on the first save with `UnsupportedGepaCheckpointValue`.
  The retained two-process `GEPA.compile` regression matched DSPy 3.5.0 /
  GEPA 0.1.4 on call order, archived and new citation records, scores,
  frontier, winner, and metric budget. It covers provider-supplied references,
  a nested text-parsed citation with an integer beyond `i64`, and a plain
  dictionary that remains unboxed. Native checks cover both prediction fields
  and completions. Corrupt integer fields and overlapping or out-of-range
  type markers were refused before model calls without rewriting the file.
  Integrated Debug and ReleaseSafe builds each passed 859 tests and all 40
  steps. The full offline reference gate passed, including the citation
  restart regression, unchanged fixture regeneration, artifact round-trip,
  all 687 mock requests, and both recorded 3.5.0 live transcripts in offline
  replay. No new live inference was needed.
  GEPA now checkpoints validated base `Noul` values with provider-derived
  evidence. Previously, `GEPA.compile` failed on its first checkpoint write
  with `UnsupportedGepaCheckpointValue`. The retained two-process regression
  matched DSPy 3.5.0 / GEPA 0.1.4 on ordered judgment calls, archived and new
  outputs, validation scores, frontier, winner, and metric budget. Native
  checks verified the exact type, boolean value, confidence, and probability
  in prediction fields and completions. Invalid probabilities and overlapping
  or out-of-range type markers were refused before any model call without
  rewriting the file. Integrated Debug and ReleaseSafe each passed 859 tests
  and all 40 build steps. The full offline reference gate passed, including
  fixture regeneration, artifact round-trip, and replay of all 687 mock
  requests and both recorded 3.5.0 transcripts. No live inference was needed.
  GEPA now also checkpoints registered `NoulWithCriteria` classes. The former
  build failed on the first save with `UnsupportedGepaCheckpointValue`.
  Native restart restores the exact registered type in prediction fields
  and completions; DSPy's cloudpickle restores an equivalent dynamic
  subclass with the same name and criteria, not the fresh process's class
  object. The two-process `GEPA.compile` regression passed in Debug and
  ReleaseSafe against pinned DSPy 3.5.1 / GEPA 0.1.4: ordered judgment calls,
  archived and new evidence, scores, frontier, winner, and metric budget matched.
  A changed binding and four corrupt checkpoint variants were refused before
  any model call without rewriting the file. Both integrated builds passed
  859 tests and 40 build steps each. The full offline reference gate passed
  unchanged fixture regeneration, artifact round-trip, and both runtimes'
  replays of the 687 mock requests and both saved 3.5.0 transcripts. Its first
  attempt ran out of disk space; the retry completed. No live inference was
  needed.
  GEPA now checkpoints validated base `Score` and registered
  `ScoreWithLevels` values, retaining integer probability keys and the exact
  registered Zig type in prediction fields and completions. The retained
  two-process `GEPA.compile` regression matched pinned DSPy 3.5.1 / GEPA
  0.1.4 on ordered judgment calls, evidence, scores, frontier, winner, and
  metric budget (4 before restart, 8 after). A changed binding and six corrupt
  checkpoints were rejected before any model call without rewriting the file.
  The base `Score` regression also round-trips keys and a level beyond 64 bits
  without boxing an identical plain dictionary.
  Debug and ReleaseSafe each passed 861 tests and all 40 build steps,
  including examples. The cross-process regression passed in both modes;
  the full offline reference gate passed unchanged fixture regeneration,
  artifact round-trip, and replay of the mock suite and both recorded 3.5.0
  transcripts. No new live inference was needed.
  GEPA now checkpoints validated base `Choice` and registered
  `ChoiceWithOptions` values. Before the fix, `GEPA.compile` failed at the
  first save with `UnsupportedGepaCheckpointValue`. In Debug and ReleaseSafe,
  the retained two-process regression matched pinned DSPy 3.5.1 / GEPA 0.1.4
  on ordered judgment calls, archived and new choices, scores, frontier,
  winner, and metric budget (4 before restart, 8 after). It checked that
  integer and boolean options and string probability labels survived in
  prediction fields and completions. A changed binding and six corrupt
  checkpoints were refused before any model call without rewriting the file.
  A native regression also preserved wide integers and null, and left an
  identical plain dictionary unboxed.
  Debug and ReleaseSafe each passed 862 tests and all 40 build steps,
  including examples. The offline gate passed the restart oracle, unchanged
  fixture regeneration, artifact round-trip, and both runtimes' 687-request
  mock replay. The combined command timed out before the saved transcript
  replays; both saved 3.5.0 transcripts passed separately in both runtimes.
  No new live inference was needed. Erased mutable decision boxes remain
  unsupported.
  GEPA now saves ReAct histories containing tuple-valued tool results.
  Previously the first checkpoint save failed with
  `UnsupportedGepaCheckpointValue`. The retained two-process `GEPA.compile`
  regression matched pinned DSPy 3.5.1 / GEPA 0.1.4 on ordered calls,
  archived and new histories (including tool IDs, arguments, results, and
  reasoning), validation scores, winner, and metric budget (2 before
  restart, 6 after). A tuple and a list with identical elements kept their
  distinct types. A malformed tuple was refused before any model call
  without rewriting the checkpoint. The file remains version 26.
  Debug and ReleaseSafe each passed 862 tests and all 40 build steps,
  including examples, and the focused regression passed in both modes.
  The full offline reference gate passed, including the 687-request mock
  replay and both saved 3.5.0 transcripts in both runtimes. No new live
  inference was needed.
  `History.format` now uses an empty object when a native tool continuation
  omits `data`, matching DSPy 3.5.0. Previously replay failed with
  `AdapterParse`. A two-process `GEPA.compile` regression now saves and
  restores ReAct's native tool turns and replays the archived history,
  comparing call/result IDs, arguments, results, and ordered continuation
  payloads against DSPy 3.5.0 / GEPA 0.1.4. It exercises the omitted-data
  case on a copy of the restored turn and does not change checkpoint
  version 26.
  The regression passed in Debug and ReleaseSafe. Both integrated builds
  passed 862 tests and all 40 steps, including examples. The full offline
  reference gate passed, including unchanged fixture regeneration, artifact
  round-trip, all 687 mock requests, and both saved 3.5.0 transcript replays
  in both runtimes.
  Restored ReAct histories now preserve tool-result names through request
  serialization and OpenAI Responses replay. A retained two-process
  `GEPA.compile` regression posts the archived history to a scripted
  localhost `/v1/responses` endpoint. The old build sent the correct IDs,
  arguments and outputs but dropped `lookup` and `submit` from the result
  rows even with `tool_result_name = .include`. The fixed build matched
  pinned DSPy 3.5.1 / GEPA 0.1.4 on the ordered function-call and result rows
  for both `.include` and `.omit`. Checkpoint version 26 is unchanged.
  The deterministic transcript now records those names and compares them
  strictly; the two older live recordings are unchanged and do not assert
  names in their flat request rows.
  Debug and ReleaseSafe each passed 863 tests and all 40 steps. The full
  offline reference gate passed the loopback restart regression, fixture
  regeneration, artifact round-trip, and both runtimes' replays of all 687
  mock requests and both saved 3.5.0 transcripts. No local blocker remains;
  no authenticated provider was called. Next, have the loopback provider
  produce the original calls before checkpointing, with different item IDs
  and call IDs, to test response decoding as well as restored request encoding.
  `proposal_options` configures the built-in reflection proposer: override its
  base instructions, supply additional guidance, select an adapter, or limit
  an instruction by Unicode character count. An oversized draft gets one
  compression call per proposal attempt; empty or still-oversized results
  fail rather than being truncated. `gepa.ConfiguredInstructionProposer`
  also runs standalone on reflection records. Pass already-loaded
  `gepa.ReflectionSkill` records as `proposal_options.skills` to include
  trusted reference material in caller order (up to 64 skills and 256 KiB
  of input text). The proposer does not read files or parse YAML; resolve
  those at application startup. Built-in reflection labels a declared History
  input `Context`. Set `proposal_options.truncate_history_outputs = true` to
  shorten recorded tool-result values after 500 Unicode characters, preserving
  the original History and leaving ordinary JSON fields alone. For standalone
  proposal records, call `prepareHistory` before inserting a typed History.
  Tagged REPL observations in a typed History retain their head and tail
  under the smaller of 500 Unicode characters and the entry's own limit.
  Compaction changes the stored observation but not the entry's replay limit.
  Standalone `REPLHistory` model values and History models erased inside
  arbitrary JSON containers are not compacted.
  `add_format_failure_as_feedback = true` includes captured predictor response
  parse failures in the reflection dataset, with the completion text and the
  active adapter's output structure. Such rollouts keep the configured failure
  score and do not call the application metric. Unattributed program errors are
  not treated as predictor parse failures.
  COPRO `track_stats` exposes per-predictor, per-depth score summaries in
  `Result.stats`. `best` summarizes up to ten retained instruction/prefix
  pairs; `latest` includes repeat evaluations and accumulates the newest
  batches across predictors within the same depth, as in DSPy 3.5.
  Summarizing NaN or infinite evaluation scores with tracking enabled returns
  `error.NonFiniteScoreStatistics` after the batch has been evaluated, matching
  the refusal by the pinned Python statistics code. Tracking disabled does not
  impose this restriction on candidate scores.
  Within one predictor, a repeat evaluation of an instruction/prefix pair keeps
  the earlier evaluation only if its score is greater than or equal to the new
  score. A NaN on either side makes that comparison false.
  `Result.candidate_programs` pairs each score-ordered candidate with its runnable
  program snapshot. Equal-scoring candidates with identical prompt text can
  remain separate, as in DSPy; native custom pointers retain Zig copy semantics.
  Invalid breadth and programs without predictors fail before model calls.
  With zero depth, COPRO generates initial proposals then returns
  `error.NoCandidates`. With an empty training set at positive depth it
  generates initial proposals, then the first evaluation returns `error.EmptyDevset`.
  Tracking does not add evaluations.
  Bootstrap retries refresh the settings LM with temperature `1.0` and the
  round's rollout ID. Predictors with an explicitly selected LM do not inherit
  that refresh. A teacher program returning `error.Canceled` aborts
  BootstrapFewShot immediately without charging the error budget.
  `BestOfN` and `Refine` use the wrapped program's unique LM
  binding for attempts, falling back to the settings LM. Mixed bindings return
  `error.MultipleLMs`; reward callbacks still receive the original context.
  Native programs with no discoverable predictors may run directly with the
  attempt options in `Context`; DSPy 3.5 rejects predictor-free programs here.
  In `BestOfN`, a nonnumeric threshold spends the same failure budget as
  a program or reward failure. The best prediction is selected before the
  threshold comparison, so a tolerated comparison error does not discard it.
  Use a numeric threshold; unlike `Refine`, `BestOfN` does not treat null as
  a disabled threshold.
  `BootstrapFewShotWithRandomSearch.Result.candidates` retains runnable
  programs and their per-validation-example scores in original example order.
  Candidates are sorted by aggregate score, with ties preserving seed order.
  With `stop_at_score`, candidate storage grows as seeds are evaluated instead
  of reserving space for the entire seed range. Early-stopped and restricted
  searches accept an `i128` upper bound even when it exceeds the `i64` range
  of individual candidate seeds. An exhaustive unrestricted search fails
  with `CandidateCapacityExceeded` if its seed range is not representable. An
  early-stopped search that reaches an unrepresentable seed fails likewise.
  The candidate programs and scores use the caller's output allocator and
  do not trigger extra evaluations.
  Serial and concurrent evaluation reject an empty validation set with
  `error.EmptyDevset` instead of invoking the program or scheduling work.
  MIPROv2 `track_stats` retains native program values in trial order with
  stable score-ranked full and minibatch indices in `Result.tracked_programs`.
  Trial logs expose cumulative evaluation counts and distinguish minibatch
  logging mode from a batch that covered the whole validation set. Tracking
  makes no extra evaluations. This is not Python object deepcopy or LM-call
  counter parity; opaque program state can still be borrowed.
  Set `MIPROv2.log_dir = .{ .io = io, .path = path }` to write state-only JSON
  for the baseline, each trial, and periodic full evaluations under
  `evaluated_programs/`. `TrialLog.program_path` identifies the file even
  when `track_stats` is disabled. Use a caller-trusted directory dedicated to
  the run; matching filenames are atomically replaced, and previous snapshots
  remain if a later evaluation or write fails.
  A standalone `Predict` saves its fields at the JSON root, like DSPy.
  Standalone DSZig snapshots from the older format can be converted by moving
  the fields from `self` to the root alongside `metadata`.
  MIPROv2 returns `InvalidOptions` if its trial schedule or evaluation count
  exceeds the native counter range.
  A NaN objective retains its trial number and log but does not enter TPE's
  completed-trial history. A NaN baseline or periodic full reevaluation
  returns `error.NaNStudyObservation`, since those scores are inserted as
  completed observations.
  `view_data_batch_size = 0` summarizes an empty initial view without
  refinement, matching DSPy rather than disabling the data-aware proposer.
  MIPROv2 compile options can override both demo limits without changing the
  optimizer defaults. A zero seed is explicit; only null inherits the default.
  For DSPy-style model defaults, construct `MIPROv2` with
  `try config.init(settings)`. Each omitted `prompt_model` or `task_model`
  independently captures `settings.lm` at construction. Keep the underlying
  LMs alive through compilation. Compile contexts still supply the adapter and
  other execution settings. Without `init`, unbound roles use the compile
  contexts, and an omitted proposal context defaults to the task context.
  An unset `MIPROv2.max_errors` inherits `Context.max_errors` for both
  demo bootstrapping and trial evaluation; an explicit limit overrides it.
  Exhausting the limit aborts demo bootstrapping, but scores the affected
  trial evaluation as zero.
  `MIPROv2.teacher_settings_ref` can borrow settings for the duration of
  compilation. Teacher attempts read the current settings; this does not
  change the task or proposal model.
  In manual mode (`auto = null`), `num_instruct_candidates` and
  `num_fewshot_candidates` independently override the `num_candidates` budget.
  Automatic presets keep their own budgets.
  A zero instruction-candidate count with a nonempty predictor graph returns
  `error.InvalidOptions` rather than starting trial evaluation.
  With zero demo candidates, the few-shot-aware proposer rejects the missing
  demo set. If it is disabled, a manual few-shot search rejects an empty
  categorical demo space before sampling a trial.
  Construct SIMBA with `config.init(construction_context, explicit_prompt_model)`
  to capture the rule-writing LM before compile. A null argument selects the
  construction context's LM; an unconfigured model leaves the choice to
  compile time. The model handle is borrowed and its backing object must
  outlive the optimizer. The compile context still supplies the adapter and
  inference settings, and the feedback request does not enter the task trace.
  Task rollouts and evaluations keep their normal model selection. To migrate
  from `SIMBA.Options.prompt`, pass its LM to the constructor and configure the
  adapter on the compile context rather than passing a separate feedback context.
  SIMBA `Result.candidate_programs` retains the final native program values
  alongside their full-trainset scores, descending and stable across ties.
  It reuses the final evaluations and does not deep-copy opaque program state.
  With `max_steps = 0`, SIMBA evaluates only the baseline, including when
  `num_candidates = 0`. An empty training set requires `bsize = 0` and gives
  that baseline a score of zero. Positive-step searches require nonzero
  `bsize` and `num_candidates`; invalid configurations return `InvalidOptions`.
  A zero `temperature_for_sampling` fails with `InvalidSamplingTemperature`
  before rollouts. A zero `temperature_for_candidates` fails at candidate
  sampling, after the first batch of rollouts. Nonfinite cumulative sampling
  weights fail at the corresponding draw, before consuming RNG state. Neither
  temperature is used for sampling when `max_steps = 0`.
  Set `feedback_metric` instead of `metric` to return a numeric score with
  additional fields for the rule writer. The metadata is masked and rendered
  in the better/worse reward inputs; it does not participate in ranking.
  Concurrent evaluation and SIMBA/GEPA rollouts use explicit startup-created
  native pools; Python ambient settings and general async execution are not
  implemented. SIMBA uses Zig `@exp`, not NumPy's implementation.
- **Integer TPE numerical portability:** the independent sampler uses a native
  extended-precision logarithm before binary64 rounding to reproduce the observed
  source acquisition/selection boundaries. A separate 10,009-value primitive
  diagnostic still differs from Darwin libm/NumPy at six inputs. Matching the
  observed trial sequences does not prove every possible history has identical
  floating-point decisions; no libc dependency or input-specific correction hides
  that limit.
- **Dense retrieval boundaries:** FAISS construction/indexed saves are unsupported;
  the default threshold of 20,000 corpus items therefore fails explicitly rather
  than silently changing index algorithms. Like DSPy, dense retrieval rejects
  retrieval-level caching. Background batching is explicit and bounded in Zig;
  it does not reproduce Python Unbatchify's idle polling or unbounded queue.
  Persistence accepts
  float32 arrays, not arbitrary NumPy dtypes/ranks. Scalar sorting and the observed
  NEON einsum arithmetic are not all-platform NumPy CPU-dispatch equivalence.
- **Embedding numerical portability:** KNN ports NumPy 2.4.6's scalar quicksort,
  including unstable ties and its heapsort fallback. Other NumPy SIMD dispatches
  can order ties differently. Native strict float32 dot accumulation is not
  bitwise identical to BLAS: the locked Apple Accelerate reference returns 2
  for `[1e8, 1, -1e8, 1]` dotted with ones, whereas the scalar kernel returns 1;
  reference accumulation also changes with matrix shape. Cancellation-sensitive
  neighbor rankings are therefore a known incompatibility, not a parity claim.
  Python string representations use the pinned CPython 3.11 Unicode 14 tables;
  classification can differ from other Python/Unicode releases.
- **Persistence and errors:** cache files/key hashing are not DSPy's diskcache
  format. Bound OpenAI, Anthropic and Gemini predictors support native
  configuration save/load with injected runtime resources. Python class
  reconstruction, other engine codecs, provider training state and complete
  DSPy LM save/load remain unsupported.
  Python exception tracebacks are not reconstructed from native Zig errors.
- **Upstream limits are not repaired silently:** stock DSPy 3.5.0 Retrieve still
  rejects the `json_mode` argument supplied by module state dumping. The RAG
  reference uses a small Retrieve subclass accepting that argument; this is an
  explicit upstream workaround, not evidence that stock DSPy can save that RAG.
  DSPy's strict JSON response-schema transformation can also close nested
  dictionary objects, excluding otherwise valid nonempty dictionaries. DSZig
  preserves that upstream behavior; schema-capable nested dictionary outputs
  are not claimed to be free of this source limitation.

The finite parity gate should grow with real capabilities. Missing APIs must not
be represented by stubs, ignored options, fabricated results, or a claim of full
compatibility based only on existing examples.