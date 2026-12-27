# Implemented surfaces reference

The complete API surface inventory: which DSPy 3.5.1 contracts DSZig implements and
the exact behavior of each native surface.

## DSPy 3.5 contracts

This migration is not a relabeling of the previous 3.4.1 implementation:

- **XML is the default adapter.** `Adapter.xml` uses typed field tags, literal
  string leaves, nested model/list/dictionary XML, nullable self-closing tags,
  and DSPy's formatting and parsing rules. Explicit `Adapter.chat` and
  `Adapter.json` remain available. Missing output defaults are applied in
  signature order; an absent value and an explicit null are distinct.
- **Typed integers retain their range.** Values outside signed 64-bit range
  remain unquoted JSON integers rather than being rounded through `f64` or
  narrowed to `i64`. The same representation is used by typed predictions,
  nested fields, ReAct tool arguments/results and numeric majority voting.
- **ChainOfThought uses native reasoning or a plan fallback.** Native reasoning
  fields are removed from the prompt for an advertised capable LM. Otherwise
  the default wire field is `plan`, with collision-safe names such as `plan_2`.
  On a capable LM, scalar `reasoning_effort = "none"` or an explicitly
  present null uses that fallback; `"off"` keeps the native field out of the
  prompt while turning off provider reasoning.
  Prior rationale in `History` uses that same wire name without mutating
  the caller's history.
  The typed result is `?Reasoning { content }`; DSPy's custom serialization emits
  the content string, not a `{content: ...}` object. Use
  `ChainOfThoughtWithOptions(Sig, .{ .rationale_field_type = []const u8 })` when
  explicitly requesting a normal string rationale, as DSPy permits.
  A user-declared `?Reasoning` output remains a nullable model field; it does not
  inherit ChainOfThought's native-reasoning routing. Required Reasoning values
  are validated even when the provider response schema describes them as strings.
- **ReAct uses structured History and typed `submit`.** There is no legacy
  `finish`/`extract` agent implementation. Calls include turn budgets, multiple
  tool calls/results, error observations, final-submit attempts and termination
  reasons. History retains tool-call IDs and per-call provider continuation.
  Zero and negative iteration limits skip ordinary tool turns and go straight
  to forced submission. Generated tool-call IDs retain the signed limit.
  The implicit XML adapter's native-History policy is distinct from whether a
  particular LM supports native function declarations. Set
  `Context.use_native_function_calling` to override the policy.
  If a response contains native tool calls, `Predict` restores them into the
  first declared `ToolCalls` output even when the request did not declare
  tools. Negotiating native tools removes only that first output from the
  text signature; any additional `ToolCalls` output stays a text field.
- **Multiple candidates are separate requests.** An `n > 1` generation emits
  individual `n = 1` LM calls with DSPy's tagged candidate rollout identity.
  Rollout IDs preserve JSON integer, string and array identities rather than
  collapsing them to an integer. Replay does not excuse a different candidate
  request identity.
- **Bootstrap trace selection is positional.** Repeated predictor traces are
  selected using `random.Random(f"{predictor_name}:{prior_trace_count}")`, not
  the obsolete pickle hash. The independent oracle exercises 144 cases,
  including Unicode and predictor names longer than 64 bytes. An explicit
  `metric_threshold = 0.0` accepts a zero score, unlike an unset threshold.
- **Native request metadata is retained.** Chat Completions and Responses
  transports support typed response formats, function declarations, tool
  choices, call IDs, actual summaries, provider continuation and raw response
  data. Capabilities are explicit; selecting JSONAdapter does not invent a
  provider capability. Cached, recorded and replayed responses retain native
  data, and cache keys include request metadata.

DSPy itself drops response-level thinking continuation when converting it to a
content-only `Reasoning` value inside ReAct. DSZig follows that high-level
boundary rather than inventing hidden History fields. The low-level LM API can
retain the actual continuation and raw provider response independently.

## Implemented surfaces

| DSPy surface | Native Zig surface and coverage |
|---|---|
| Class-style signatures and typed fields | `Signature`, `Dict`, `Code`, `CodeWithLanguage`, `BoundingBox`, `File`, `Citations` and `Citations.Citation`, scalar/string/list/fixed-array/optional/model fields, string literal enums and mixed scalar/Enum/bytes `Literal`, field descriptions/defaults, compile-time rejection of invalid signatures |
| Runtime values and documents | `Value`, `Array`, `ObjectMap`, boxed native Code/File/Document/Reasoning/BoundingBox/Citations/decision/evidence identity, recursive typed-class serialization, text/canonical-document content union and bounded Responses `input_file` translation |
| Chat, JSON, XML and two-stage adapters | `Adapter.chat`, `.json`, `.xml`, `.two_step`; `TwoStepAdapter` with a separate extraction LM; independent prompt/parse fixtures, strict response-schema construction, JSON fallback, typed XML, top-level XML output union retries and Unicode key handling |
| Prediction and reasoning | `Predict`, `ChainOfThought`, `BestOfN`, `Refine`, `MultiChainComparison`, explicit `Context`, per-predictor LM bindings and module LM aggregation, typed outputs, serialized `Trace`, named predictor/parameter discovery |
| Parallel composition | Startup-created `Parallel(Result, limits)` workers, typed program/Example/tuple bindings, ordered result slots, speculative straggler retries, bounded accumulated failure reports and joined cooperative cancellation |
| Typed decisions | `Noul`, configured `Score`/`Choice`, generative evidence classes, criteria/state snapshots, native Annotated metadata, owning evidence collectors and TypeSafe SystemOne prediction; finite coverage and unsupported rows below |
| Retrieval and embeddings | `Retrieve`, lexical `InMemoryRetriever`, HTTP `ColBERTv2` with shared mutable-graph memory caching, custom/OpenAI/Azure `Embedder`, float32 `KNN`, per-query `KNNFewShot`, and brute-force `Embeddings`/`EmbeddingsWithScores` with NumPy persistence |
| Evaluation and few-shot search | `optimize.evaluate`, concurrent `parallel.Evaluator`, `bootstrapTraceData` with real parse-failure capture and ordered native rollouts, `LabeledFewShot`, `BootstrapFewShot`, `BootstrapFewShotWithRandomSearch`, `BootstrapFewShotWithOptuna`, teacher context, zero thresholds and positional multi-use trace selection |
| Fine-tuning | Chat/XML `Adapter.formatFinetuneData`; native `BootstrapFinetune` over bounded OpenAI HTTP jobs, startup workers, retained model names and joined failure cleanup |
| Optimizer composition | Native `BetterTogether`, real default prompt/weight optimization, typed custom registries, retained candidate LM snapshots and joined lifecycle cleanup |
| Instruction optimization | `InferRules`; `MIPROv2`, its program-aware proposer and an Optuna 4.5.0 TPE port; `COPRO`; `SIMBA`; native `GEPA` with instance and named-objective frontiers |
| Decision calibration | `ReAnchor` fits Noul thresholds, Score cuts, and Choice weights against the metric; rejects gains that fail the fold check |
| Agents and tools | `ReAct` (also available under DSPy's deprecated `ReActV2` name), bounded native `Avatar` and `AvatarOptimizer`, comptime `Tool`, `History`, `ToolCalls`, tool results, native declarations and text tool calls, typed submit, retained history |
| Generated native execution | `generated_zig.Generator` (`Predict(Code[zig])`) and fixed-storage Linux `Executor`: restricted compiler, kernel-confined guest, exact native capability RPC, pending output and whole-tree join; not Python RLM/Flex |
| Voting | `Ensemble`, `EnsembleWithReducer`, `ensemble.majority`, `ensemble.majorityWithOptions` with inferred field and custom or disabled normalization; Python numeric equality and source-order fallback |
| Answer metrics | `metrics.emScore`, `f1Score`, `hotpotF1Score`, `precisionScore`, multi-reference `em`/`f1`/`hotpotF1`, thresholded and record-based answer matching, DPR-token passage matching, LLM-judged `SemanticF1` and `CompleteAndGrounded` |
| LM boundary | `LM`, native `lm.OpenAI` Chat Completions/Responses and `lm.TypeSafe` SystemOne, shared bounded `http.Transport`, scripted/keyword LMs, recording/replay wrappers and typed native protocol metadata |
| Cache | `CachedLM`, whole public candidate-group/request identity, binary SHA-256 keys, contiguous LRU entries with optional startup `reserve()`, and rich-response JSON dump/load; engine-group failures are not cached |
| State | `state.save`, `saveAlloc`, `load`/`loadState` with explicit load options, native OpenAI configuration reconstruction, DSPy 3.5.0 dependency metadata and program JSON artifact comparisons |

A named surface in this table is not a claim that every Python option or provider
route is implemented. The limits below are part of the compatibility contract.

`CachedLM.reserve()` and request-cache `Cache.reserve()` preallocate the full
configured entry-table capacity after the caller chooses `max_entries`; insertion
and eviction then reuse that contiguous table instead of growing it. Entry keys
are binary SHA-256 digests, with hexadecimal spelling only in persisted JSON.
Payload/completion bytes remain data-dependent allocations because cached Python
graphs and rich responses are variable-sized.

### Fixed-size native signature fields

A field `[N]T` is a homogeneous fixed-length Python tuple annotation, not a
variable-length list. For example, `[2]i64` renders as `tuple[int, int]` with
`prefixItems` and equal `minItems`/`maxItems`; `[0]T` is the empty tuple.
Arrays compose with optional, list, dictionary, model and other array fields.
Validation applies the element codec and rejects missing or extra elements.
Typed decoding writes into the fixed array, including its sentinel when present.

Erased values retain genuine runtime tuple metadata. Chat/JSON/XML formatting
and typed Predict work through the same field codecs; XML prompts use a JSON
tuple body, matching DSPy's tuple annotation behavior rather than its nested-list
prompt syntax. Owning clones copy tuple children; source-backed tuples and their
children retain the existing arena lifetime requirements. The nested conversion
still provisions runtime tuple storage: static Zig output arrays alone do **not**
make the full prediction path allocation-free. This does not add heterogeneous
tuple annotations or native union annotations.

A native probe matched six actual DSPy 3.5 schemas/annotation names, nine
validation cases and all 12 Chat/JSON/XML prompt messages, then executed all
three typed Predict paths. Additional empty-rich-tuple, sentinel, model-feedback
and clone-lifetime checks passed. A separate native Evaluate probe ran 8,192
fixed-array-input/scalar-output calls in each of Debug and ReleaseSafe with a
zero-byte general allocator backing, checksum 262,144 and no LM calls. That
narrow execution proof does not cover nested runtime output allocation.

### Retries for custom canonical engines

A synchronous custom SDK engine can opt in with
`LM.VTable.canonical_retry.max_retries` (additional attempts, default zero).
Return `error.RetryableLMFailure` only when replaying that attempt is safe.
The optional `backoff` callback runs before each retry, receives the same
candidate request and a one-based retry number, and can wait using the
engine's I/O or propagate cancellation. Without a callback, retries are
immediate.

Only the failing candidate is retried. Completed candidates are not replayed,
and a failed group is not cached. Other engine errors, adapter calls, streams,
and post-generation failures are not retried by this policy. Built-in HTTP
providers keep their existing transport retries; the custom policy does not
add another retry layer. This is an explicit native policy, not DSPy's default
retry count, error taxonomy, or delay selection.

### LM text and non-text results

`lm.Completion.text` is `?[]const u8`: `null` means that no text part was
returned, not an empty answer. Use `LM.completeResponses` to retain that
distinction together with reasoning, tool calls, continuation and raw provider
data. Recording/replay entries and completion JSON metadata retain nullable
text. The text-only `complete`, `completeMany` and `OpenAI.parseResponse`
helpers return `LMFailure` for an absent text result rather than inventing `""`.
Chat's no-tool empty/null/missing content fallback is separately normalized to
`""`, as in the source; a Chat tool-only result retains `null`.

### Response metadata and exact token usage

`lm.Completion.metadata` retains canonical `id`, `model`, `finish_reason` and
`usage` independently of raw `provider_data`. Legacy native engines can leave
these facts unknown. Chat Completions, Responses and TypeSafe read their real
response fields; model fallback uses the actual wire request, and TypeSafe's
response ID comes from `x-typesafe-request-id`, not its body. The five canonical
finish reasons are `stop`, `length`, `tool_call`, `content_filter` and `error`.

`lm.Usage` contains eight optional exact counters. Unknown is `.null`, not zero.
Use its checked constructor before passing hand-built counts to an engine:

```zig
const usage = try dszig.lm.Usage.init(arena, .{
    .input_tokens = .{ .integer = 13 },
    .output_tokens = .{ .integer = 7 },
});
// usage.total_tokens is the exact integer 20.
```

Counters retain integers beyond machine-word precision; finite integral builtin
floats become exact integers. Bool, strings, fractional/nonfinite floats,
ordinary Enum and Decimal counters refuse. Genuine IntEnum counters retain
their identity. Construction enforces nonnegative counts, part/whole relations
and explicit total consistency, inferring a total only when both addends are
known. Provider ingestion separately follows the SDK's settlement order:
inconsistent wire wholes may become unknown before constructing canonical
usage; raw provider counts remain unchanged in `provider_data`.

`Usage.fromValue` reads the eight SDK names and ignores unknown dictionary
keys. `toValue` produces the sparse SDK dictionary; `dspyValue` produces
prompt/completion totals and nested detail dictionaries, preserving reported
zero and unknown details. `init`/`fromValue` borrow input number text and boxes;
converted wide floats and computed wide totals use the supplied arena.
`clone`/`free` manage independent owned snapshots, and both projections own
their keys and values. A native object dictionary is required; arbitrary Python
dictionary objects and runtime-created numeric subclasses are not modeled.

Completion cloning, scripted responses, recording/replay, cache persistence and
native live transcripts retain this metadata. Scripted metadata is supplied
separately from `provider_data`, never inferred from fixture expectations.
Explicit SDK-style choice selection retains the response-wide usage on each
choice; the normal LM boundary refuses an unexpected multi-choice response.

Independent actual Source probes cover 276 Usage constructor/serde inputs and
30 Chat response inputs. Native Debug and ReleaseSafe each matched 1,595
targeted Usage observations and 165 Chat observations without mismatches.
The integrated checkpoint passed **551/551 tests and 38/38 build steps in each
mode**, its actual RAG/bootstrap/8,192-run Parallel examples, and all 687 existing
native replay requests. An isolated wrong-field metadata encoder produced 27
mismatches and a nonzero independent comparison exit with unchanged Source bytes.
One unknown-keyword constructor row remains unobserved at runtime because the
native constructor is statically typed; Python exception classes/messages and
the Usage probe's complete Response objects were not compared. The Chat
comparison exercised actual localhost HTTP; native live Chat/Responses CoT
smokes returned `4`, and a TypeSafe HTTP smoke retained its header, wire-model
fallback and exact counts through recording, replay and cache dump/load after
the original response arena was destroyed. This is finite protocol evidence,
not authenticated inference.

LM calls can account canonical response usage into an explicit native tracker;
Module calls can also create a scope and attach its totals to their returned
`Prediction`. The collector and automatic-call contracts below are separate
from costs/pricing, a complete Python Response/Prediction object model,
asynchronous execution and streaming.

For Chat servers such as xAI, set `OpenAI.chat_reasoning_usage = .separate`
when reasoning tokens are reported outside `completion_tokens`; the default
`.in_completion` keeps the inclusive counter unchanged. Separate accounting
adds exact integers before SDK settlement. If reasoning is absent, output stays
unknown unless the reported total equals prompt plus completion. Responses
continues to use its own inclusive output counter. The policy survives native
LM state save/restore and model copies.

A fresh 20-case actual Source HTTP corpus exposed nine native response
mismatches before this policy was integrated. Debug and ReleaseSafe now each
match all 16 complete SDK responses, four acceptance/refusal outcomes and all
20 ordered HTTP path/auth/body records through both `completeRequest` and the
native LM caller. Canonical SDK request snapshots and both routes' credential
call counts also match. Cases include sums beyond 64 bits, missing counters, inconsistent totals,
negative/integral-float counts and malformed reasoning counts. These are local
protocol proofs for the bound Chat usage policy, not authenticated homelab
inference. The current Debug and ReleaseSafe gates each pass all 38 build steps
and 652 tests, alongside the 687-request replay and actual examples.

`UsageTracker` records arbitrary provider fields in `usage_tracker.Graph`
values, separately from SDK `lm.Usage` validation. Initialize its fixed model
and entry capacities against shared, stable-address `usage_tracker.Storage`:

```zig
var storage: dszig.usage_tracker.Storage = .{ .arena = arena, .io = io };
var tracker: dszig.UsageTracker = undefined;
try tracker.init(&storage, .{ .models = 16, .entries = 1024 });
try tracker.addUsage("configured/model", try dszig.usage_tracker.Graph.parse(
    arena, "{\\\"prompt_tokens\\\":13,\\\"is_byok\\\":true}",
));
const totals = try tracker.getTotalTokens(arena);
```

Entries copy their root dictionary, flatten only direct genuine BaseModels
with default Python-mode `model_dump`, and borrow ordinary nested graph values.
Totals recompute in entry order: integer/float counts sum exactly as Python
does, booleans never sum, and first nonnumeric values remain unchanged. Nested
dictionary merging preserves Source's asymmetric iterable-pair conversion and
refusal ordering. Neither recorded entries nor totals are deep snapshots;
`Graph.clone` makes an owning arena copy when needed.

`UsageScope.init` takes the same storage and an explicit context-local
`?*UsageTracker` slot. Its `run(body, args)` rolls up on success and error,
restoring the prior slot even when rollup fails; `finish` supports explicit
lifetime management. Rollup copies entry references once, grouped by model,
so later child additions do not reach the parent. Related scopes share one
allocator/collector lock. Their graph inputs still require external
synchronization; serializer callbacks must not reenter collection. Storage,
input leaves and output arenas must remain alive for their borrowed users.
This is an explicit native context, not Python settings or garbage collection.

Model/entry capacities do not grow. Merge uses a fixed stack of at most 1,000
child merges and a 1,048,576-step budget shared across a totals snapshot.
Capacity refusal is explicit; child rollup preflights capacity without partial
publication. These are native safety/resource contracts, not Python limits or
Python MemoryError transition equivalence.

Both Debug and ReleaseSafe native CLIs consumed the unchanged **635-row**
actual Source tracker corpus with **zero mismatches or unconsumed rows**:
525 accepted results, 108 refusals and two scope-only rows. Comparisons include
ordered fields, genuine scalar/container kinds, direct model snapshots, alias
observations and scope restoration; Python exception classes/messages are not
compared. Four independently corrupted result/alias/scope outputs each failed
the comparator. A separate real four-thread smoke retained all 128 entries,
observed ten consistent snapshots and joined every worker. Those collector
proofs do not establish all Python models/protocols, authenticated inference or
whole-runtime static allocation.

### Canonical token logprobs

Set `lm.Options.logprobs` to a nonnegative integer `Value`: `.null` leaves
scoring off, `.{ .integer = 0 }` requests chosen-token scores, and positive
values request alternatives. Integral builtin floats normalize to integers;
booleans, negative counts and fractional counts refuse before engine execution.
Provider caps are not imposed locally. Chat sends `logprobs: true`, adding
`top_logprobs` only for positive counts; Responses sends `top_logprobs` and
`include: ["message.output_text.logprobs"]`.

`lm.Completion.logprobs` is an optional sequence of native `TokenLogprob`
records. Unknown and reported-empty sequences remain distinct. Records retain
the token, binary64 logprob, optional byte sequence, optional vocabulary ID and
ordered `top` alternatives. SDK byte entries are nonnegative integer `Value`s,
not narrowed to octets: the Source permits values greater than 255 and 64 bits.
Vocabulary IDs may be signed. The SDK permits nonfinite scores; the native
implementation does not clamp, sort or invent them. `logprobs_complete` retains
the provider/editor completeness fact separately from score presence.

Both OpenAI dialects use the shared Source-backed entry decoder. Responses
concatenates scores in text-block order; Chat refusal-token scores remain only
in raw provider data. Chosen and alternative tokens use Python string/float
coercion at the wire boundary, while canonical SDK record validation remains
strict. Shared Python float-text parsing handles Unicode decimal digits,
separators, signed zero and nonfinite spellings; ordinary ASCII decimal text
allocates no conversion scratch. JSON repair reuses that parser rather than
maintaining a second decimal grammar.

Owning cloning, `ScriptedLM`, recording/replay, both transcript writers and
in-memory/persisted `CachedLM` retain scores and completeness. Native JSON
persistence uses a reserved `$dszig_f64` bit tag **only for nonfinite scores**;
the canonical `lm.logprobs.toValue` view still returns float values. The native
persistence reader alone decodes that tag. This is not Python diskcache or
canonical SDK JSON-format interoperability.

The new independent Source corpus has 51 canonical observations; Debug and
ReleaseSafe compared **48** with zero mismatches, including genuine native
IntEnum/Enum inputs. Three Python constructor/child-alias observations remain
unconsumed, not passed. A separate **64-row** actual provider/configuration
corpus exposed 38 native mismatches before score integration, then matched all
42 response rows and 22 request rows in both modes. Actual cache dump/load
additionally exposed four nonfinite-score failures before the lossless native
encoding repaired them. A supplemental **24-row** actual Source probe covered
previously unobserved float-text boundaries, including signed NaN, enormous
exponents and a 5,000-digit string mantissa. Both modes matched all rows and
the 14 accepted scores' exact binary64 bits; 12 ASCII cases also converted
with a zero-byte allocator. Independently corrupted score and request-knob
expectations each produced real nonzero comparator exits in both modes.
These are finite observations, not full Python dataclass identity, arbitrary
iterable or streaming-materialization parity.

Actual localhost HTTP consumers in Debug and ReleaseSafe made eight
score-configured requests with Source-matching request knobs and returned
canonical scores. Both real `zig build live -- --smoke` dialects also returned
answer `4`; the fixture served ten total requests and its worker joined.
This is real HTTP/codec/CLI evidence, **not authenticated homelab inference**.
At the token-logprob checkpoint, native gates passed **596/596 tests and
38/38 build steps per mode**.

### Ordered SDK artifacts and public call results

`dszig.sdk_response` exposes a stable, reference-counted `Response` object,
its typed `ResponseFields`, `Message` and twelve-variant `Part` records.
`Response.fromFields(allocator, &fields)` copies immutable field storage,
retains already-owned JSON views and snapshots borrowed JSON views.
`fromValue`/`fromNativeValue` construct owning objects from wire projections.
The returned `*const Response` exposes its immutable header through `.fields`;
`retain` preserves object identity, `release` drops a reference, and `clone`
makes an independent deep copy. The object's allocator must outlive all its
references. Raw owning field records retain their `clone`/`free` methods.

Tool-result content has its own presentational union, so nested tool
calls/results, thinking and refusals cannot inhabit it. Owning readers validate
roles, nonempty identifiers, JSON payloads, media addresses, probability
distributions and adaptations. Partial constructors unwind on allocation
failure. `toValue` is an arena projection; graph-backed JSON payloads are
materialized into that arena. Native JSON persistence additionally retains
empty score presence and nonfinite score bits.

`DataPart.value`, `DataPart.probabilities`, `ResponseFields.provider_data` and
`Completion.provider_data` use `sdk_response.JsonValue`. Its `root` is the
existing `json_graph.Value`, not a flat container-header snapshot.
`JsonValue.borrowed(root)` explicitly borrows a graph until an enclosing SDK
clone; `fromValue(allocator, wire_value)` owns a converted wire value.
`fromBorrowedValue(arena, wire_value)` imports parsed wire containers into the
call arena and borrows their scalar leaves. Neither wire conversion can recover
identity already erased by flat JSON headers. Construct shared graph nodes
directly when aliases matter.

SDK response and completion clones share one graph identity memo across data,
probabilities and provider metadata. Their owned graph payloads use the same
reference-counted arena storage as request-cache payloads. Free owning SDK
records with their documented `free` method and response objects with `release`;
do not independently free their payload fields. Convenience data text streams
directly from graph nodes using
the existing Python-compatible JSON scalar formatter, without a flattened
temporary tree. Validation and both JSON writers use a fixed 64-frame traversal
with u32 container indexes; depth overflow and cycles refuse rather than recurse.
Null, bool, integer and float JSON round trips also passed with a zero-byte
allocator in both modes; that is not a whole-runtime static-memory guarantee.

`dszig.CallResult.native(allocator, response, options)` retains the supplied
response object rather than copying its header. It provides the public
string-or-dictionary output view, separate from the unchanged ordered artifact.
`outputs` is now an owning `sdk_response.PayloadValue` whose `root.array` is the
actual mutable list. Use `CallResult.init(allocator)` for an empty result, mutate
through `outputs.root.array`, and use `outputs.retain()` when that same list must
outlive the result while its allocator remains alive. `clone` instead owns an
independent, memoized graph copy in the supplied allocator.
`usage`, `cost`, and `cost_details` also use `sdk_response.PayloadValue`: inspect
their `root` graph or call `toValue(arena)` for a flat borrowed projection.
Each empty result has independent usage and detail dictionaries. These are
Python-capable payloads, not JSON-only fields; even a nonnumeric mutable `cost`
can be retained and cloned, although summing known costs still requires numbers.
Retain an individual payload when it must outlive its result. When replacing a
field, obtain the replacement lease first and free the previous lease.
LM call methods use their documented arena for execution storage; clone results
into longer-lived storage before destroying that arena. As with SDK objects,
a retained payload's backing allocator must outlive every reference, including
cache references. Releasing an original payload handle is safe; destroying its
backing arena while a cache retains that opaque graph is not. Keep shared SDK
payloads in startup-created or otherwise sufficiently long-lived storage.
Options select `chat`, `auto`, `responses` or `text` and requested logprobs.
Visible text concatenates text and JSON data parts; reasoning, tool calls and
citations remain independent. Text mode preserves provider text-score offsets
and unknown scores. `dump`/`load` preserve costs and SDK usage while a cache
load exposes empty public usage. `call_result.combine` retains the original
response objects in order, merges
usage, promotes mixed outputs, preserves first response-bearing model selection
and sums only fully known costs. Its new list retains the original dictionary
rows and mutable wrapped values, not deep copies of them. Appending to an input
list does not append to the combined list; mutating a shared row does remain
visible. Shallow payload dependencies keep these rows alive after input results
are freed, with allocation-free iterative final release rather than recursive
destruction. Combined cost-detail candidates likewise retain the original
metadata values, including repeated and empty dictionaries. Aggregate usage
gets fresh dictionary headers while ordinary nested values remain shallow.
Convenience outputs and native usage dictionaries are built directly into graph
storage. `CallResult.clone` uses one object/graph memo across SDK responses and
all four public payload fields: repeated objects remain repeated, and shared
containers and mutable scalar boxes stay shared inside an independent copy.
`CallResult.dump(allocator)` returns an owning canonical graph record
(`sdk_response.PayloadValue`); free that record with `record.free()`.
`CallResult.load(allocator, record)` retains an owning record's original cost
and cost-detail roots. Its output conversion copies each dictionary/list
occurrence independently, but leaves tuples and other objects unchanged; output
values are not restricted to lists. Missing details and loaded public usage get
fresh dictionaries. Explicitly borrowed records are snapshotted first, as at the
SDK ownership boundary. Convert flat parsed input with
`PayloadValue.fromPythonValue` before loading; that owning import cannot restore
dictionary/list identity already erased by JSON or by-value runtime headers.

Dump uses Source's distinct `plain` conversion: dictionary/list/tuple occurrences
get fresh containers, tuples become lists, and mutable noncontainer leaves stay
shared. Immutable text and dictionary-key bytes belong to the record; only
untouched noncontainer leaves and non-scalar cost roots retain public payload
owners. BaseModels follow dictionary construction through model iteration, not
`model_dump`: empty `Reasoning` becomes `{}`, nonempty `Reasoning` in projected
metadata refuses, and `Code` exposes its `code` field. Cost is deliberately not
projected. Canonical SDK response records retain opaque payload roots and copy
immutable headers, so a dump can outlive its result and SDK objects.
`Response.toPayload` and `Response.fromPayload` provide the corresponding owning
graph serde boundary; existing `toValue` projections still borrow their leaves.
Invalid numeric combinations return `InvalidCost`, not a fabricated zero
or unknown bill.

Debug and ReleaseSafe each compared all **57** frozen actual Source result
cases: 54 accepted and three refused combinations, without claiming Python
exception identity. The SDK projection consumed the corresponding **45** raw
response rows, not 45 additional independent cases. Before the response-object
cutover, allocation-failure sweeps
covered **331 SDK** and **2,741 result** sites per mode. Nine distinct shapes
also survived actual scripted generation, recording, cache hits after the
source arena was destroyed, cache dump/load and replay. The injected adaptation
in that carrier check is a native lifecycle invariant, not a Source observation.

`lm.Completion.message` and `.adaptations`, scripted/replay carriers and both
live transcript codecs retain supplied artifacts. OpenAI Chat and Responses
parsers construct ordered parts while reading the wire, retaining adjacent text,
refusals, generated media, citation adjacency and part-local reasoning replay
state. Nine newly observed actual Source messages matched in Debug and
ReleaseSafe, including the previously failing missing-message path, owning
clones and the completion codec. These are separate observations from the
57-case standalone result corpus.

Actual OpenAI HTTP calls additionally fold a single JSON-object text part into
a canonical data part when the request schema declares any judgment. Mixed
ordinary/judgment properties and scores above Jev's ceiling are allowed here;
this is not TypeSafe's stricter request validation. Multiple text parts,
non-object answers and malformed JSON remain text without repair. Other parts
and the replaced text's continuation stay unchanged. Nonfinite object values
fail SDK data construction rather than silently remaining text. Debug and
ReleaseSafe each exercised **26 new frozen Source cases over localhost HTTP**:
24 accepted responses and two refusals, comparing whole canonical SDK responses
without claiming identical exception classes. The original message path produced
12 mismatches; the request-aware path produced none. Extending comparison to
whole responses exposed a separate canonical-serde bug: unknown `Usage` must be
omitted, not serialized as `{}`. The fix preserves the actual nonnullable SDK
`Usage` object and retains reported zeros. Six additional frozen Source cases
(null, empty and zero-valued usage in both dialects) matched whole responses
over HTTP in both modes. All request schemas were checked and server threads
joined per mode.
This proves scripted transport/codec behavior, not authenticated model inference.

Responses also retain unknown output/content blocks in the ordered
`provider_data._lm15_unmapped` index, with their original wire positions and
Python-style type labels. The five recognized provider-executed tool item kinds
are deliberately excluded. Newly observed unknown blocks replace an existing
index; an existing index is retained when no unknown blocks occur. Reasoning
continuation state stringifies truthy values and omits falsy values, rather than
requiring the provider to send strings. **36 additional frozen Source cases**
matched complete canonical SDK responses over localhost HTTP in both Debug and
ReleaseSafe, including nested unknown blocks, index replacement/order, all five
tool exclusions and seven reasoning-state shapes. All 36 request schemas were
checked and server threads joined in each mode. These are value/codec
observations, not shared SDK-object lifetime or authenticated-inference proof.

After the graph-backed payload cutover, all those conserved provider
observations were re-compared without re-executing Source. Whole SDK values,
expected refusals and all request schemas still matched in both modes.

The actual `live -- --smoke` CLI additionally completed four localhost requests:
Chat Completions and Responses, each with and without native reasoning. Each
returned `4` and wrote a real transcript. The production `live_suite.parseCalls`
reader then replayed all four artifacts through both `LM.callResult` and typed
ChainOfThought in Debug and ReleaseSafe, preserving complete SDK messages,
provider data and canonical metadata and consuming every recorded request.
Responses artifacts included the unmapped-block index and non-string reasoning
continuation state. This is fixture-backed CLI/writer/reader proof, not a
live-model result.

TypeSafe also retains its canonical data part, including selected values,
per-field distributions and classification method; opaque box edges retain their
original numeric kinds. Both modes matched two accepted messages and one
refusal from the conserved original TypeSafe Source receipt, without rerunning
that oracle or counting these as additional independent Source cases.

`LM.callResult(arena, request)` executes once and retains the actual canonical
`Completion.response` object published by the engine. `LM.model_type` selects the client output
mode independently of the HTTP wire dialect. Physical groups finalize before
cache publication; invalid combined costs cannot publish through a fresh cache
or an enclosing cache over a preexisting legacy entry. A cache hit has empty
public usage but retains the original SDK usage and cost. Candidate groups combine their
responses, outputs, costs and provenance in order. Custom engines using this API
must supply their genuine canonical response object; joined text or an
unpublished parser message is not silently reconstructed by the LM.

Both modes compared the full results and dumps of **36 native and nine cached**
rows from the conserved 57-case Source receipt through this public LM/cache path.
These overlap the standalone corpus, not 45 new independent Source observations.
The cached rows inject the receipt's prepriced cost/provenance at the engine
boundary; actual catalogue pricing is exercised separately below. Public
global/client/module response history and arbitrary Python class/path identity
remain unfinished boundaries. The conserved Source history probe exposed a
mutable-payload alias gap in the public LM path; graph-backed data/provider
payloads now preserve that internal alias through actual `LM.callResult`.
A new native consumer in Debug and ReleaseSafe matched two assertions from that
saved Source mutation row: appending 100 values produced 101 items through both
references, after the engine's source arena was destroyed. An independently
owned result clone remained isolated. A permanent actual-LM/cache regression
also covers probability/provider aliases, cache destruction, independent empty
containers and the unchanged output-text snapshot; the allocation-failure
completion regression now includes shared data/provider roots.

Stable response objects now preserve identity through direct `CallResult.native`
and `combine`, including repeated references. Native consumers in Debug and
ReleaseSafe destroyed constructor storage, original response handles and input
results before checking retained objects; an independent clone then outlived
those objects while preserving cross-response payload aliases. Actual JSON
serialization emitted the canonical response, not allocator/refcount internals.
Permanent regressions cover these transitions and exhaustive clone-allocation
failure cleanup. Both modes passed 609 tests; the same conserved 68 HTTP cases
and four actual CLI artifacts were re-compared after this object cutover, not
counted as new Source observations.

OpenAI, TypeSafe, scripted and replay engines publish their canonical response
before returning. `lm.publishResponse` explicitly distinguishes borrowed parser
artifacts from owning clones: it snapshots borrowed artifacts without freeing
static provider leaves, while releasing replaced owning fields. Canonical
metadata, scores and provider data then belong to the class; the completion
retains borrowed views of those fields. Parser-only calls can still expose an
unpublished message without inventing a configured model.
Recording reads the published message, cache clones own independent response
objects, and native cache deserialization restores canonical objects from their
recorded fields. The LM no longer fabricates a response during finalization.

An earlier native-only Debug/ReleaseSafe consumer checked the engine object's
identity through direct calls and cache misses, cache persistence without another
engine call, shared payload mutation and independent clone lifetime. Its repeated
cached-response identity check was not Source equivalence and has since been
replaced by the canonical reconstruction behavior described below.
Its general-purpose allocator reported no ownership leaks. The actual
HTTP path re-compared the same conserved 68 Source cases per mode with no
mismatches; all request schemas validated and serving threads joined. Four actual
CLI runs and their production replay/typed-CoT readers also passed. These remain
localhost transport and native lifetime proofs, not new Source observations or
authenticated inference.

`sdk_response.Request` now provides a stable, retained SDK request object,
separate from `lm.Request`'s execution-adapter view. Its constructor owns message,
system and tool headers while retaining owned JSON payload aliases across message
data and configuration. An independent clone copies that whole graph together.
Typed generation configuration includes reasoning budgets, cache intents, tool
selection, exact integer knobs and opaque response schemas; contradictory options,
duplicate tool names and selections outside the request's tools are refused.

Actual Debug/ReleaseSafe consumers verified retained request identity, constructor
payload sharing, an independent clone surviving the originals, exact wide negative
seeds, budget grading, tool-schema preservation and serialization round trips with
no allocator leaks. The request projection also matched the corresponding field
of the conserved Source history case in both modes; this is **not** a match of
that complete history case. Three permanent regressions cover ownership,
contradictory options and exhaustive construction/clone allocation-failure cleanup.
The native gates passed 627 tests in each mode, all 687 replay requests and the
actual RAG, bootstrap and parallel examples.

`Request.snapshot(allocator, io, maximum_file_bytes)` freezes local media before
cache lookup or engine execution. With no paths it retains the **same** request;
otherwise it returns a new request with path-backed media replaced by base64,
including system parts and nested tool results. Existing owned JSON payloads
remain shared. Each call reads current file bytes, while a completed snapshot
remains unchanged if the file is overwritten or removed. The explicit per-file
byte cap is a native safety bound, not Source's unbounded `read_bytes` behavior.
Actual Debug/ReleaseSafe executables verified these transitions, retained payloads
after the original request and caller references were freed, independent cloning,
and oversized/missing/empty-file refusal with clean allocator shutdown. Three
permanent regressions also cover inclusive byte limits, every media kind and
exhaustive allocation-failure cleanup after partial replacement. These are native
controls informed by static Source inspection, not additional Source observations.

`Request.toPayload(allocator)` returns an owning canonical request record, using
the same record projection as SDK responses. Each invocation creates fresh typed
dictionary/list headers but retains the exact opaque roots stored in message
data, function parameters, builtin configuration, response schemas and extensions.
Mutations through those shared payloads remain visible. Call `record.free()` when
finished; the record can outlive the original request and input handles, subject
to the payload backing-allocator lifetime contract above. This is not a deep copy.

One actual Source observation checks all five payload paths, fresh typed headers,
shared nested mutation and the complete serialized record. Native Debug and
ReleaseSafe consumers match that complete observation with clean allocator
shutdown. A permanent exhaustive allocation-failure regression also releases both
the request and input before mutating the retained record.

`Request.fromPayload(allocator, record)` reconstructs an owning, validated SDK
request from a canonical graph record. Each import owns fresh typed headers but
retains the record's opaque payload roots, including aliases across messages,
tools and configuration and between separate imports of the same owning record.
Explicitly borrowed records are instead snapshotted once per import: aliases
within each import survive, but separate imports do not share mutable storage.
Release the returned request with `request.release()`; the payload backing
allocator must still outlive all retained references.

A separate actual Source `request_from_dict` observation checks all five opaque
paths, fresh headers, aliases across two imports, nested mutation and the complete
re-serialized record. Actual Debug and ReleaseSafe consumers match the whole
observation with clean allocator shutdown. An exhaustive allocation-failure
regression frees the input record and parse arena before mutating imported
requests, and checks both retained owning records and isolated borrowed snapshots.
These record operations do not by themselves integrate canonical requests into
public LM calls or history. The TypeSafe and OpenAI physical SDK boundaries are
described below; the public LM/history input-side cutover is still separate.

Tool-call inputs now use the same `sdk_response.JsonValue` graph as data and
provider payloads. Construct them with an owned payload or an explicit borrowed
graph; the SDK reader requires the input object rather than inventing a default.
Construction retains owned input identity, including sharing between multiple
tool calls, data parts and provider data. Independent clones preserve that sharing
within the clone without sharing mutable nodes with the original.
An actual native executable first reproduced lost tool-input sharing, then passed
in Debug and ReleaseSafe after the migration. It exercised mutation, independent
cloning, original-input destruction, the actual `LM.callResult` response identity
and Python-compatible ASCII tool-argument serialization, with clean allocator
shutdown. Two permanent regressions cover container growth, escaped clone lifetime
and exhaustive allocation-failure cleanup through public result construction.
Both modes also re-compared the same 36 conserved HTTP cases with no mismatches;
four current live-CLI localhost runs passed across Chat/Responses and plain/native
reasoning, with serving threads joined. These are not new Source observations or
authenticated inference.
Continuation data now uses that same owned `JsonValue` graph. Owned constructor
inputs remain shared across message/part continuations, tool inputs, data parts
and provider data; independent clones preserve sharing within the copy.
Standalone continuation cloning also uses one shared graph memo. Missing data
in SDK and metadata readers creates a fresh object per continuation; explicit
null or non-object data is refused at those decoding boundaries.
Canonical JSON equality compares graph nodes directly with a bounded, nonrecursive
stack rather than allocating flat projections. It keeps array order, ignores
object insertion order and distinguishes boolean/integer/float kinds.
An actual executable reproduced a lost continuation mutation before the repair.
The repaired Debug/ReleaseSafe consumers passed eight lifecycle controls, including
cache reuse, escaped result lifetime, shared list growth and independent defaults,
with clean allocator shutdown. Three additional permanent regressions cover
standalone clone lifetime, reader/allocation-failure cleanup and bounded equality.
Both modes re-compared the same 36 conserved HTTP cases without mismatches.
Four current localhost CLI runs passed; the existing transcript reader and typed
CoT replay also consumed all four artifacts in both modes, comparing canonical
message, provider-data and metadata values. These are native controls and frozen
Source comparisons, not new Source observations or authenticated inference.
Adaptation `asked` and `applied` now use `sdk_response.PayloadValue`, the same
graph/owner representation without the JSON-field restriction.
`PayloadValue.fromPythonValue` imports supported native Python values without
projecting custom objects to JSON. Owned inputs retain shared containers across
adaptations, data and provider fields; one clone memo preserves those aliases
inside an independent copy. Tuple, bytes, mutable bytearray, Decimal, nonfinite
float and cyclic-container payloads remain genuine graph values. Decoding these
two fields uses the full Python protocol; JSON-only SDK fields remain strict.
Cyclic payloads can be cloned but refuse flat wire projection. Neither this work
nor the earlier controls establishes full Python class or garbage-collection
equivalence.
Four newly observed Source adaptation scenarios matched the native executable in
Debug and ReleaseSafe: shared mutable data, genuine non-JSON kinds, cyclic copies
and absent defaults. The executable also exercised actual LM/cache calls and
escaped ownership. Its strict-data negative control exposed a missing nested
constructor check; `Response.fromFields` now validates owned part/continuation
headers and adaptation records before publication. Non-JSON data/provider inputs
are refused while those same values remain valid adaptation payloads.
Three new permanent regressions cover custom/mutable clones, owning readers with
exhaustive allocation failures, and cyclic copies versus projection refusal;
the existing public LM/cache alias regression also covers adaptation sharing.
The final native gates passed 627 tests per mode and all 687 replay requests.
Both modes re-compared the conserved 36-case HTTP subset without mismatches.
Four fresh localhost CLI runs and both-mode artifact-reader/typed replay passed.
Those HTTP/CLI runs are not new Source observations or authenticated inference.

Five new actual Source output scenarios matched a native executable in Debug
and ReleaseSafe: native/combined row identity and nested mutation, independent
deepcopy with repeated-row identity, mixed mutable bytearray promotion, cycles,
and independent default lists. The native before-proof failed on a lost combined
row mutation. Additional native controls cover retained lists after result
destruction, a 10,000-owner dependency chain, and actual LM/cache calls with
caller mutation and escaped output ownership. Those controls are not additional
Source observations. Permanent regressions cover shallow-row lifetime, cyclic
copies, exhaustive allocation failures, and iterative dependency release.
At the shared SDK/output memo checkpoint, native gates passed 627 tests per mode
and all 687 replay requests. Both modes re-compared the conserved 57-result
corpus with 2,184 exercised allocation-failure sites. The preceding output-list
checkpoint also re-compared the conserved 36-case HTTP subset without mismatches;
four localhost CLI runs and both-mode artifact replay passed there.
These are overlapping native re-comparisons, not new Source executions or
authenticated inference. Arbitrary class projection is outside this finite
output-list proof; usage/cost metadata is covered separately below.

Owning `CallResult.clone` now uses one graph memo across its SDK responses and
public outputs, rather than independently copying those two views. A dictionary
referenced by both an SDK provider field and repeated output rows remains one
independent dictionary in the copy. One additional actual Source deepcopy
scenario observed this cross-field alias and mutations in both directions.
The unchanged native driver first failed with `LostSDKOutputAlias`, then passed
in Debug and ReleaseSafe, including after the original owners were destroyed.
Existing lifetime and exhaustive allocation-failure regressions also exercise
that shared memo.

Public usage, cost, and cost-details fields now retain mutable Python-capable
graphs too. Three frozen actual Source metadata scenarios matched complete
native observation rows in Debug and ReleaseSafe: independent default
dictionaries, shallow combined candidates with repeated aliases and independent
usage sums, and one deepcopy spanning repeated output rows, usage, details and a
genuine mutable bytearray cost. The native before-proof failed on a lost
candidate metadata mutation. A separate native control retained metadata after
the source result and SDK response were destroyed. Existing SDK lifetime
regressions now cover SDK/public-metadata sharing; one additional regression
covers whole-result mutable-class copies and exhaustive allocation failures.
A native loader control caught independent imports splitting a shared bytearray;
one common import memo fixed that failure without changing the driver.
Both modes re-compared all 57 conserved result rows with 1,537 exercised
allocation-failure sites, the five conserved output rows, and the unchanged
cross-SDK/output alias driver. These are not additional Source executions.
That checkpoint passed 628 tests and all 687 replay requests per mode; the
actual RAG, bootstrap and parallel examples also ran successfully.

A subsequent actual Source SDK Adaptation/deepcopy probe observed repeated
tuples, arbitrary-key dictionaries, sets and frozensets. All four complete rows
matched native Debug and ReleaseSafe after the unchanged native driver first
failed on a lost imported tuple alias. Genuine runtime containers now use a
memoized graph importer. At that checkpoint the flat loader also shared its
import context across fields. A native loader control retained a shared tuple
across outputs, cost and details after the input storage was destroyed. These imports are owning snapshots, not
preservation of the original caller's Python objects. Expanded SDK allocation
fault coverage checks nested aliases, distinct equal containers and independent
mutable leaves; result loading has its own cross-field lifetime/fault regression.
Graph cloning looks up existing containers before reserving memo capacity, so
alias hits do not attempt unnecessary allocations.
The resulting Debug and ReleaseSafe gates each passed 629 tests, all 38 build
steps and all 687 replay requests; actual RAG, bootstrap and parallel examples
also ran successfully.

The canonical graph-record cutover then compared **seven** actual Source rows
in both native modes: original cost/details aliases, independently copied
output dictionaries/lists, tuple-to-list dump projections, non-list outputs,
BaseModel iteration and refusals, plus SDK owner escape and Code field
iteration. The native before-proof failed when mutation of the original cost
was invisible after loading. The owner-escape consumer now releases the
original result, response and input owners, loads the surviving record, releases
that record, and observes shared cost/tool-input and adaptation/bytearray
mutations through the loaded result. Permanent regressions include exhaustive
allocation-failure coverage for SDK serde ownership.
Both modes again matched all **57** frozen result rows, now exercising **1,686**
allocation-failure sites per mode with the new ownership paths. This count is
not additive to earlier sweeps. At that checkpoint, Debug and ReleaseSafe gates
each passed **632 tests**, all **38 build steps**, and all **687 replay requests**;
actual RAG, bootstrap and parallel examples also ran successfully.

Public `LM.callResult` calls through `CachedLM` now store the owning canonical record itself,
rather than deep-copying SDK payloads during insertion and reconstructing outputs
from them on a hit. Like Source's memory cache, lookup deep-copies the whole record
once, then loads each response occurrence separately. A repeated engine response
remains the same object on a miss but becomes distinct SDK headers on a hit;
shared opaque payloads remain shared within the hit's independent copy.
Mutations made to the original SDK payload between insertion and lookup remain
visible in that copy, while the already-dumped convenience outputs stay at their
insertion snapshot. Public usage is empty without clearing SDK usage.

A new actual Source cached-group observation exposed both the former premature
payload copy and the incorrect repeated SDK-header identity. The unchanged native
consumer failed before repair, then matched the complete observation in Debug and
ReleaseSafe with clean allocator shutdown. Both modes also re-compared the seven
canonical rows and unchanged 57-row corpus above; those are overlapping
re-comparisons, not additional Source executions. One new permanent regression
covers mutation timing, shared payloads with separate SDK headers, independent
successive hits, execution-arena teardown for private projected values, empty
public usage, JSON persistence and exhaustive allocation-failure cleanup.
Immutable projected strings/keys are now owned directly, so cache snapshots need
not retain their former execution arena merely for those bytes.

Native cache persistence now stores `{completions, record}` per key. Completion
records preserve the existing native SDK codecs, including nonfinite score tags;
the optional public record stores the output and metadata snapshots. Loading
reconstitutes SDK records from those completion artifacts. The old array-only
native cache shape is no longer accepted. This remains DSZig's JSON persistence,
not DSPy's disk-cache format, arbitrary Python-value persistence or preservation
of graph aliases through JSON. Native text-only calls without public results
continue to cache their native completion carriers.

Current Debug and ReleaseSafe qualification each passed **637 tests** and all
**38 build steps**; both actual replay CLI runs consumed all **687 requests**.
The eight new Source public-call observations also capture request/response
identity, candidate seeds, local-media snapshots, refusal ordering and
global/client/module history controls. They are research evidence for the next
integration step, not eight implemented native parity cases.

This does **not** implement response history. Passing the actual SDK Request
through public calls and the remaining engines, binding returned lists into
actual history entries, and module/global/client history ownership still require
integration. TypeSafe and OpenAI now accept canonical requests at their physical
boundaries; that alone is not the public LM/history cutover.
Arbitrary third-party Python models and mutable fields outside those listed
above—including constructor aliasing between owned and borrowed views—remain
unfinished. Canonical records preserve owned graph identities; explicitly
borrowed views and flat input still cross an owning snapshot boundary.
These finite comparisons do not establish full Python class/garbage-collection
equivalence or authenticated inference.

### Advisory model pricing

`model_prices.Catalogue.bundled(startup_arena)` loads the exact DSPy 3.5 bundled
LiteLLM 1.108.3 catalogue into caller-owned startup storage. It does not fetch
prices or read environment variables. The unmodified snapshot and its upstream
licence ship together. `Catalogue.init(arena, json, source_info)` accepts an
explicitly obtained catalogue; immutable lookups allocate no memory and keep
namespace order, provider-matched bare entries and ordered aliases distinct.
Capability-only rules affect whether a model is known, but never supply prices
or inherit another entry's rates.

`lm_cost.estimate(arena, &catalogue, &facts)` calculates advisory USD cost from
validated canonical `lm.Usage`, actual response model/provider data, the pricing
provider and any declared metadata namespaces. It preserves reported zero and
other provider-reported JSON amounts; unknown pricing is null, not zero.
Estimates separate seven token dimensions using exact integer subtraction,
per-dimension/tier strict long-context thresholds and Source's float operation
order. Served tiers override requested tiers. The direct facts API also carries
hosted-tool, generated-media and long-cache-retention facts. Responses
`output_image`/`output_audio` parts now supply the generated-media fact after
the SDK's truthy payload fallback and shared base64-shape validation. Malformed
payloads fail generation even if the response reports zero cost. Valid media
counts toward synthetic tool IDs and does not fabricate an empty text part.
The fact survives cloning, recording/replay and cache persistence; this is not
a full generated-media SDK object API or general multimodal transport support.

Enable pricing on the LM handle with **dedicated advisory storage**, disjoint
from generation and recording arenas:

```zig
const prices = try dszig.model_prices.Catalogue.bundled(startup_arena);
var priced_lm = model.lm();
priced_lm.pricing = .{
    .catalogue = &prices,
    .arena = billing_arena,
    .provider = "openai", // Explicit billing provider, not inferred from HTTP protocol.
};
var recording: dszig.lm.RecordingLM = .{
    .inner = priced_lm,
    .arena = recording_arena,
};
const measured_lm = recording.lm();
```

Each physical completion is priced once, before recording or cache publication.
The configured model comes from the actual engine getter, and response facts
come from the actual completion. Engine headers may be immutable: execution owns
its headers rather than writing through an engine's const slice. Recording
clones the already-known `cost` and `details` into `calls.items[i].billing`;
it does not run another estimator. Cache persistence and replay retain those
facts. A cache hit creates neither another physical recording nor another bill.
Missing configured identity or exhausted advisory storage leaves billing absent
without losing generation or required recording. Known billing, like other
required response evidence, still requires ordinary storage when cloned.

A native Debug/ReleaseSafe executable exercised single and grouped public
results, immutable engine headers, destruction of original generation storage,
cache hits after pricing storage exhaustion, dump/load, recorded replay and a
fresh successful generation with unavailable advisory storage. It checked the
previously Source-observed exact cost bits, preserved SDK usage and empty public
usage on hits, with no cache-owner leaks. This does not implement Python's
global/client/module response history or its mutable alias/lifetime semantics.

Independent pinned Source pricing observations covered **4,420 cases**:
3,469 estimates, 944 unknowns and seven reported bills. Debug and ReleaseSafe
matched all **8,840 cost/provenance observations**, including every non-reserved
bundled catalogue entry, namespace/alias precedence, zero/reporting, tier and
threshold boundaries, exact wide counts and float-conversion overflow.
Separate probes matched 55 model-rule truthiness/cost cases (165 observations),
660 actual regular-expression matches, and three oversized threshold captures
(six observations). The latter first exposed six native mismatches, then
matched after preserving CPython's default 4,300-digit conversion guard.
These probes overlap semantically; their counts are not a disjoint total.

Actual typed Predict → cache → RecordingLM execution preserved the bill across
a cache hit, and zero dedicated pricing capacity preserved the completed
generation. Isolated cost/provenance observation controls produced 3,476/4,420
real mismatches respectively in both modes. Ordinary Source-backed pricing
used 2,552 caller-arena bytes before fixed-stack rate keys and borrowed ASCII
thresholds, then 1,800 bytes with identical cost bits in both modes. That is one
allocation probe, not whole-runtime static-memory or throughput evidence.
A separate actual Responses parsing/pricing probe covered 21 new cases
(17 accepted responses and four media-validation refusals). Before repair it
exposed 37 native mismatches; afterward Debug and ReleaseSafe matched the
Source acceptance, text, tool IDs and cost/provenance, with media facts retained
through cloning, replay and cache dump/load. An earlier probe failed before
emitting its accumulated successful rows; its complete failure receipt is
retained, those lost observations are not counted, and it was not rerun.
At that media checkpoint, native gates passed **592/592 tests and 38/38 build
steps per mode**, actual examples and all **687 replay requests**; the later
token-logprob extension is documented separately above.

Only the bundled capability-pattern texts have bounded native matchers;
other patterns are explicitly refused, not interpreted by a general regex
engine. Remote refresh/shrink validation and full merged capability dictionaries
are not provided. Native catalogue JSON also refuses NaN, Infinity and BOM
accepted by Python's loader. Prices are pinned advisory metadata, not a promise
of current provider billing.

### LM accounting and per-call Predictions

Set `Context.track_usage = .{ .storage = &storage, .limits = limits }` to enable
automatic accounting on `dszig.call(&program, ctx, input)`, `Predict.call`,
`ChainOfThought.call` or `Retrieve.call`. Retrieval's canonical result has a
`passages` field; its low-level `forward` still returns the passage slice.
A reflected field struct becomes a native
`Prediction(Fields)`; an existing Prediction retains its instance identity.
An optional keeps null, a tuple transforms only its first element, and other
outputs remain bare. Read or mutate output fields through `fields()`, and use
`getLMUsage()` / `setLMUsage()` for that instance's optional usage graph.
Copying a Prediction handle shares its state; `clone(arena)` owns independent
fields, completions and usage while preserving shared genuine custom objects
across those projections.

With tracking enabled and no active tracker, a canonical Module call opens
one parentless scope, finishes it on success or failure, and attaches an owning
totals snapshot only after success. An empty field struct receives no usage.
Totals are still computed for unattachable outputs, so invalid merges and
resource failures are not hidden. Any active `Context.usage_tracker`
suppresses automatic scopes and attachment, regardless of how the caller
configured it. This matches Source for both context-local and globally
configured trackers; only explicit child `UsageScope`s roll up to a parent.
Direct typed `forward` remains a low-level operation without a per-instance
usage attachment.

Prediction construction without completions has `completions() == null`.
Predict's canonical call retains its parsed completion rows separately from
the first output header. Evaluation preserves completion rows when the program
provides `forwardPrediction`; a plain typed `forward` has no such metadata.
The prepared record's first header is separate from its completion headers,
and an owning clone retains both across scratch reset and prepared-state reuse.
This is a typed row view, **not** Python's mutable column-based Completions
class: dynamic extra columns, ragged column lists, empty-row indexing and
Python shallow-copy behavior are not implemented. Native trace-step field
projections do not carry per-step usage.

At the LM boundary, usage is keyed by the configured model, not the response's
wire-model name. Successful uncached public fanout combines candidate usage
before adding one entry to the active tracker; a failed group accounts each
retained successful candidate separately. The floating-point order matters.
Cache hits retain SDK metadata but perform no physical accounting.
`CachedLM` stores the whole public candidate group before successful final
accounting: a tracker refusal can therefore leave cached responses, and a
later hit returns without another charge. Physical recording/replay still
uses the actual tagged `n=1` requests. Transient tracker, accounting-error,
recording-chain and execution pointers never reach engines or persisted
request records. A direct `LM.completeResponses` caller supplies its tracker
through `Request.usage_tracker`.

`Parallel.Program(P)` uses the canonical call result; choose the pool type
with `parallel.ProgramResult(P)`. The utility itself creates no scope. Each
task/attempt deep-forks an active tracker, including its seeded entries,
without merging charges back into the original. `parallel.Evaluator` follows
the same policy. Forks have stable, distinct headers, inherited capacities and
independent mutable entry graphs, preserving aliases within each snapshot.
They share Storage's lifetime and allocator lock, and remain allocated until
that storage is reset. Without an active tracker, each tracking-enabled
Module task gets its own automatic scope. An enclosing automatically scoped
Module can consequently receive empty totals even while workers incur usage.
SIMBA/GEPA `Rollouts.context` also forks per task and can fail when snapshot
storage is exhausted. Raw Task callbacks receive no Context and do not
implicitly fork one. Automatic-scope tracker headers, like forks, remain
address-stable until their Storage is reset.

Current parent-owned Debug and ReleaseSafe gates each passed **572/572 tests
and 38/38 steps**, including actual RAG, bootstrap and joined Parallel
examples; deterministic replay consumed all **687 requests, eight adapter
cases and nine pipelines**. Both native modes consumed the frozen, disjoint
15-row LM/cache and 19-row Module corpora: 2,602 and 3,647 Source-backed
comparisons respectively, with zero mismatches. Their 30/22 native invariants
and 15 LM Source-integrity checks are separate, not additional Source matches.
The slices leave 630/668 observations unobserved, including client-only
options, public Python history fields, exception representations and
thread-local override-map details.

Both native modes also consumed the separate **53-case, 212-request**
threaded Source corpus with zero mismatches: **41,453 Source-backed checks**
and 212 separately counted native invariants per mode. This covers the
tracking/active-tracker/explicit-child matrix, direct and enclosing Module
calls, evaluation metrics and two deliberate engine failures. Actual tracker
alias relations include automatic scopes and retained per-task copies.
Thread checks compare task-local affinity, caller separation, worker count
and the barrier-forced first overlap; later worker assignments and request
arrival order are scheduler-dependent and are not compared. Python exception
representations and Source's `shutdown(wait=False)` followed by harness joins
differ from native error names and the pool's joined `deinit`. Seven
independently corrupted threaded outputs per mode were all refused.
The eight frozen Prediction-edge Source cases remain a separate, unconsumed
corpus; the row view above must not be reported as full column-class parity.
These are finite proofs, not full DSPy, authenticated inference, current CI
or whole-runtime static-memory qualification.

The Responses parser follows the observed lm15 behavior: root/item statuses
and message roles do not discard returned text, `output_text` and `text`
blocks concatenate, and an empty output can use the top-level text fallback.
Refusal-only, reasoning-only and tool-only responses have absent text;
provider error objects fail. Missing tool-call IDs fall back to the item ID
or a canonical-part-index ID. Arguments are normalized to an object and
serialized with Python JSON spacing and ASCII escaping; malformed argument
text can remain a `partial_json` object. Chat and Responses apply DSPy's
provenance-sensitive repair: only malformed original argument strings correlated
with a real provider ID can replace the fallback, and only dictionary repairs
are accepted. Legitimate `partial_json` parameters and synthesized-ID fallbacks
are retained. Nonfinite tool input numbers and CPython's oversized-integer
failure propagate as `LMFailure`, not silently repaired values.

The zero-dependency `json_repair` module exposes `parseJson` (CPython-style
whole-input parsing) and `loads` (the pinned `json_repair` 0.64.2 default repair
behavior). A native executable matched **390 comparisons over 195 actual Python
parser observations**, including ordered object pairs, exact integers, binary64
bits and lone-surrogate WTF-8 strings. Another matched **26 actual DSPy LM HTTP
observations**, including exact canonical argument JSON, nullable text, real and
synthesized IDs, legitimate `partial_json` objects and failure categories.
The development oracle is `tools/dspy_reference/tool_argument_repair_oracle.py`.
This does not prove every malformed input, optional upstream parser setting or
Python exception identity; the native parser has a 512-level nesting bound.
JSONAdapter also repairs the whole completion before trying DSPy's first
balanced-brace fallback for nonobject results, then filters and validates output
fields. A native consumer matched **141 actual DSPy JSONAdapter calls** across
string, required-pair and integer outputs, including malformed objects, comments,
multiple objects, nonobject roots, exact large integers, nonfinite numbers and
lone surrogates. Integer string fields use repair before conversion and accept
Pydantic's boolean-to-integer coercion.

A separate native consumer matched **5,166 actual DSPy `parse_value` calls**
across 21 annotations, preserving model/builtin kinds, ordered dictionaries,
exact integers and binary64 bits. Its original 4,920-case baseline improved from
4,012 matches, 624 differences and 284 missing inputs to 4,920 matches with none
missing. The additional 246 cases exercise `Any`. These finite observations do
not establish every annotation or input.

Plain Python Enum classes use `Enum` / `EnumWithIdentity`, not Zig enums (which
represent string Literals). Their members retain canonical alias and class
identity through runtime values and owning clones. A native consumer matched
**3,064 actual DSPy/Pydantic comparisons**, including separate same-name classes,
value-before-name resolution, scalar validation, schemas, serialization and
typed Predict outputs through Chat, JSON and XML. `Integer` is width-independent
storage for an int annotation's actual validated result: Pydantic's lax Enum
path can return a noninteger member value without revalidating it. Native
fixed-width integer types still impose their explicit representational limits.

Mixed scalar annotations use `Literal(&.{ .{ .integer = 1 }, .{ .bool = true },
.{ .string = "ready" }, .null })`; the typed result's `.value` retains its actual
runtime primitive. Direct DSPy membership preserves the input's type (for
example, `True` for `Literal[1]`), while Pydantic validation chooses exact
bool/int/string buckets before numeric equality fallbacks. Nested lists and
optionals use the Pydantic path. A native executable matched **1,164 Source
observations**: 1,140 validation/parse calls, 15 schemas, three actual typed
Predict outputs/call counts and all six exact Chat/JSON/XML prompt messages.
Genuine Enum members are also valid arguments, for example
`Literal(&.{ comptime Color.member("red") catch unreachable, .{ .string = "red" } })`.
Validation retains the member's class identity: a raw `"red"` cannot stand in
for an Enum-only literal, and a member from an independent same-name class is
rejected. When both the member and string are allowed, each retains its own
type. Schemas project Enum values recursively, but parsing does not erase their
identity. Another native smoke matched **753 Enum-literal observations**:
720 actual validation/parse calls, 12 schemas, 12 annotation names, three typed
Predict outputs/call counts and six exact adapter prompt messages. It also
replayed the scalar observations unchanged. General Enum schemas also classify
genuine bytes, mixed bytes/text values and recursively wrapped Enum members
after projection; all-string projected values retain `type: "string"`.

Bytes arguments use `Literal(&.{python_value.staticBytes("hi")})`. These
allocation-free immutable values retain bytes identity, not string identity;
`Literal[b"hi", "hi"]` keeps both alternatives even though its JSON schema
contains two `"hi"` entries. Owning clones copy the byte buffer and free normally.
Another actual native executable matched **503 bytes-literal observations**:
480 DSPy/Pydantic validation/parse calls, eight annotation names, six valid
schemas, three typed Predict outputs/call counts and six exact Chat/JSON/XML
prompt messages. It also replayed all previous scalar/Enum observations unchanged.
Non-UTF-8 bytes validate, but cannot generate a JSON schema: native schema
generation rejects them at compile time, whereas Python raises
`UnicodeDecodeError` when schema generation is requested. Both refusal paths
were exercised; their failure timing is not identical. Dynamic annotation
construction remains unsupported. Unboxed Literal floats do not carry object
identity; explicit runtime float boxes below preserve it.

The zero-dependency `python_literal` parser implements the supported CPython
3.11 literal grammar without execution, and `python_value` retains genuine
bytes, mutable bytearrays, identity-bearing floats, tuples, sets, frozensets, complex values, Ellipsis and arbitrary-key
dictionaries rather than replacing them with JSON lookalikes. Native comparison
against **175,826 actual `ast.literal_eval` calls** matched 175,820 and differed
on six near-recursion-limit cases. Python's cutoff depends on its caller frame
depth; the native AST-depth ceiling is deterministic. This is a real parity
limit, not a passing check. Generic Python execution is still unsupported.

`python_value.bytearray(allocator, data)` copies its input into a genuine,
unhashable mutable builtin box. `bytearraySet`, `bytearrayAppend`,
`bytearrayExtend`, `bytearrayPop`, `bytearrayClear` and `bytearrayReverse` operate
on that box: copied `Value` handles remain aliases, while an owning clone has
independent storage. Self-extension and subslices remain valid when growth
reallocates. Use the original allocator for mutation/deinitialization; do not
retain borrowed views or serialized leaves across mutation. Text validation
copies valid UTF-8 into an immutable snapshot, including File fields. Numeric,
bool and typed-list validation reject bytearrays rather than treating them as
bytes.

DSPy root serialization uses `str(bytearray)`, while nested valid UTF-8 becomes
text; invalid nested UTF-8 falls back to the whole original container's string.
An independent actual-source receipt covers 265 inputs, including all 256 octets,
plus mutable aliases, growth, copying, hashing refusal and metric iteration.
Four further source cases exercise immutable text/File snapshots. Native Debug
and ReleaseSafe each matched **7,893 observations with zero mismatches**.
The initial run exposed three apostrophe-representation mismatches, fixed by
matching CPython's bytearray-specific escaping rather than changing expectations.
Error comparisons cover acceptance/refusal, not Python exception identity or
identical `TypeAdapter(bytearray)` schema-error timing. This is not the complete
Python bytearray method/buffer/memoryview API. `python_value_oracle.py
--bytearray-only` regenerates the primary development receipt.

After these cutovers, including Literal and native citation integration, the
pinned Debug and ReleaseSafe gates each passed all 344 tests and 28 build steps,
including actual RAG/bootstrap executions. Native
687-request replay and the pinned Python fixture/artifact/replay gate also
passed. These gates do not erase the literal-recursion and NaN-identity
differences, or replace authenticated inference proof.

Pinned native parser consumers matched **42 Responses and 4 Chat actual DSPy
3.5 localhost HTTP observations**, comparing visible text, reasoning and tool
calls, including null versus empty text, summary coercion, Unicode argument
escaping, normalization and fallback IDs. The repeatable development oracle is
`tools/dspy_reference/lm_response_oracle.py`. This is protocol-fixture evidence,
not authenticated model inference, provider streaming or complete lm15
compatibility.

### Native runtime values and model identity

Public runtime records, tool results and JSON-shaped APIs use **`dszig.Value`**,
not `std.json.Value`. `dszig.Array` is the managed list of these values;
`dszig.ObjectMap` is their ordered string-keyed map. The familiar `.null`, `.bool`,
`.integer`, `.float`, `.number_string`, `.string`, `.array` and `.object` tags
are joined by `.custom`, which retains a boxed native class instead of erasing
it into a lookalike dictionary. `std.json` parsing and Stringify work directly
with `dszig.Value`; parsing JSON creates ordinary values, never class identity.
A custom value exposes its type through `custom.get(dszig.File)`,
`custom.get(dszig.Reasoning)`, `custom.get(dszig.BoundingBox)` or
`custom.get(dszig.Citations)` and retains class-specific validation, formatting,
equality, truthiness and cloning. Typed boxes use nominal per-type identity
tokens, not `@typeName` display strings, which can elide different generic
configurations. Custom vtables that support typed `get(T)` provide
`type_identity = runtime_value.typeIdentity(T)`; opaque callback objects do not
acquire a typed identity from their display name.

Equality is fallible: `value.pyEqual`, `value.recordEqual` and custom vtable
`eql`/`eql_value` callbacks return `ParseValue || OutOfMemory` error unions.
Callers must propagate comparison failures rather than convert them to `false`.
The same contract extends through class equality, content/request matching,
trace equality and replay; strict JSON matching still distinguishes booleans
from numbers. Container-element comparison uses `python_value.containerEqual`:
the same genuine boxed Decimal NaN is equal to itself as a list/dictionary/tuple
element without invoking Decimal equality or raising `InvalidOperation`. Direct
Decimal equality remains different: a quiet NaN is unequal to itself, while a
signaling NaN can fail. This does not add missing float-object identity.

### Native integer-subclass enums

`dszig.IntEnum(name, entries)` creates genuine immutable integer-subclass
members alongside the existing nominal `dszig.Enum` classes.
`IntEnumWithIdentity(name, entries, Identity)` supplies an explicit nominal class
identity. Aliases share a singleton. Numeric equality and hashing cross class
boundaries without making those classes identical: lax validation can resolve
an equal member of another class, while strict validation requires the actual
declared class. Reflection exposes a nominal identity token, not a type-name
string.

Exact borrowed integer payloads participate in bool/int/float/string and Decimal
validation, arithmetic, ordering and Python dictionary key equality. Numeric
operations retain integers above binary64's exact range and support genuine
complex operands; Decimal/float arithmetic remains refused. Member `str` is
numeric, while `repr` retains its class and canonical member name.

Declaration-time builtin floats truncate toward zero without routing large
integers through binary64 arithmetic. Base-ten strings accept signs, leading
zeros, digit separators and Unicode decimal digits, subject to CPython's default
4,300-digit string limit. Genuine builtin bytes use the same base-ten grammar
with ASCII digits and whitespace only, not Unicode text coercion. Conversion
precedes singleton alias resolution.

The following independent frozen-source observations matched in both native
Debug and ReleaseSafe, with byte-identical output between modes:

| Native consumer | Compared / Source rows | Outcome/value/identity/signal observations | Normalized exception identities unobserved |
| --- | ---: | ---: | ---: |
| IntEnum runtime operations | 2,324 / 2,324 | 24,901 | 663 |
| IntEnum scalar validation | 35 / 35 | 379 | 6 |
| Builtin IntEnum declarations | 19 / 19 | 134 | 0 |
| Builtin bytes IntEnum declarations | 7 / 7 | 50 | 0 |
| Configured Decimal policies | 368 / 368 | 3,950 | 233 |

The historical runtime consumer exited nonzero with 30 sequence-repetition rows
unsupported. `value.numericProduct` now repeats immutable text and genuine bytes
with integer/IntEnum multipliers in either order. After a focused comparison of
those 30 rows, the complete frozen runtime/scalar/Decimal-policy corpus was
recompared against the current native implementation in Debug and ReleaseSafe.
All rows are now consumed with zero mismatches and byte-identical mode output;
the table reports these current observations, not their sum with old runs.
No Source oracle was rerun. The restored historical driver was verified against
its original archive hash before removing its obsolete repetition skip and
adding genuine bytes-result encoding. One-fold results may borrow their input;
repeated bytes own their new buffer. Use caller-provided startup storage through a fixed allocator
when runtime heap allocation is prohibited. Index and output-size overflow are
refused before allocation, including out-of-range counts on empty sequences.
Unsafe unbounded repetitions were separately left unattempted by the Source
probe; normalized refusals do not establish identical Python exception classes.
The declaration probe includes fractional and maximum finite floats, signed zero, subnormals,
Unicode/separated strings, exact wide integers and the 4,300-digit boundary.
Seventeen independently compiled Debug programs also refused the source-observed
malformed strings, over-limit strings and nonfinite floats; compile-time
refusals do not establish Python exception identity. A separate new Source
probe observed seven builtin-bytes declarations and their complete schema;
native Debug and ReleaseSafe matched all 50 observations. Sixteen independent
native compilation probes refused the Source-observed invalid byte inputs,
including Unicode digits/whitespace, malformed separators and the 4,301-digit
boundary. Native compile-time refusal is not Python runtime exception parity.
Declaration-time Decimal, tuple/base arguments, arbitrary Python `int(value)` protocols, custom
mixins, configurable Python digit limits and dynamic Python class construction
are not implemented. Normalized native errors are not proof of identical Python
exception classes.

### Native Decimal values and arithmetic

`dszig.Decimal` stores a genuine runtime Decimal box; it is not a string or a
lookalike dictionary. `python_value.decimal(allocator, text)` constructs an exact
coefficient/exponent value, preserving signed zero, trailing-zero quantum and
NaN payloads. Default typed Decimal validation is finite-only and distinct from
the constructor. `DecimalWithOptions(.{ .allow_inf_nan = true })` admits genuine
nonfinite values without changing their runtime class. `Decimal.validate`
follows Python-input coercion; `validateStrict` requires a genuine Decimal
instance before applying the configured finite/nonfinite policy, retaining
accepted identity and rejecting other kinds before conversion or signaling.

`validateJson` follows JSON-input coercion, including its different shortest
plain float spelling and lax constructor-array path. `validateJsonStrict`
accepts JSON scalars but refuses constructor arrays before conversion. Quoted
JSON text retains its original quantum. Configured malformed-input coercion
preserves the actual `InvalidOperation` flag/trap transition: an untrapped
constructor can produce a quiet NaN, accepted only by the nonfinite policy.
`schemaSerialization()` provides the actual string-only serialization schema,
distinct from the validation schema. These policies, identities and all nine
signals are covered by the configured-policy observations above.

`dszig.decimal` exposes the explicitly managed context environment.
`LocalContext.enter` copies a context into the stable local guard; `deinit`
restores the previously borrowed context object. Contexts provide precision,
eight rounding modes, exponent bounds, capitals/clamp settings, and nine sticky
signals with independent traps. Native contextual add/subtract/multiply/divide
and absolute value return owned exact metadata; quiet `copyAbs` does not round
or signal. Runtime numeric helpers preserve Decimal/integer arithmetic and
refuse Decimal/float arithmetic rather than silently converting it to binary64.
DecisionState uses those same helpers before final model validation.

Generated decision evidence retains genuine nested probability models in its
raw fields. `toPythonValue(allocator, by_alias)` instead returns fresh
Python-mode dump dictionaries, recursively projecting those nested generated
models without revalidating their fields. Aliased backend projection remains a
separate API.

Native Debug and ReleaseSafe executables matched all **30,100** frozen independent
CPython/DSPy arithmetic, context and configured-decision rows: **1,462,558**
observations, including **9,465** independently executed model-dump views.
The receipt includes both successful and refused operations. Exact Decimal
signal exception classes were compared for 1,989 refusals; **9,665 normalized
exception classes remain unobserved**, not proven equivalent. A separate
genuine-Decimal container probe went from six mismatches to zero across
16 Source rows and 160 outcome/signal observations.

This is finite evidence, not complete Decimal or DSPy parity. Other Decimal
operators, general Python numeric protocols, arbitrary mutable alias graphs,
full Pydantic policies and Python exception reconstruction are not established
by those runs. The separate validation consumer matched **18,016 of 21,837
Source rows** and **24,752 actual dump calls**, with 1,521,288 observations and
zero mismatches in both native modes. This includes actual strict Enum and
Decimal boundaries, the declared numeric IntEnum class, configured nonfinite
validation and both Decimal schema modes, not synthetic consumer refusals.
It still exits nonzero for incomplete coverage:
3,120 rows are unsupported, 701 are unconsumed (including 699 preserved
invalid-baseline cases), and 35,392 Source dump frames are unobserved. Warning
emission, 1,196 identity frames and 11,331 normalized exception classes remain
unobserved. Those gaps are not passing observations.

A separate integer-division consumer matched 679 actual CPython rows through
both the direct exact-ratio helper and public `numericQuotient`, checking 1,358
outcome/binary64-bit observations. Its 53 refusal rows do not compare Python
exception identity. The public SIMBA smoke also exercised a failed program
whose metric received a genuine null prediction exactly once and returned the
Source fallback score 0.375 without any LM requests; this is not whole-SIMBA
or live-inference parity.

Typed conversion boxes the supported native model families; parsing ordinary JSON does
not. A raw lookalike dictionary remains a dictionary until explicit typed
validation. Native class validation preserves an existing box, subject to the
model's actual validators. Owning clones retain their class and copy borrowed
strings. One value/record/model clone memoizes custom boxes across its fields
and nested containers: repeated references share one independent cloned box.
Each owning alias retains a counted reference; releasing one does not invalidate
the others. Ordinary handle assignment is still a borrowed copy, not an implicit
retain. Use the allocator that created the clone when releasing owned handles.
Native array/object metadata remains copied by value, so this is not Python
container-graph or cyclic-deepcopy equivalence.

`runtime.CloneContext` exposes that same scope for multiple related values.
Custom vtable clone callbacks receive the context and must use
`context.cloneValue`/`cloneCustom` for children, preserving the common memo.
Source boxes must remain alive for the complete context lifetime. The memo is
temporary; returned owners do not retain a pointer to it. Non-singleton custom
copies provision a shared-control allocation and memo storage through the caller's
allocator; this is not whole-runtime startup-only memory proof.

An independent new DSPy 3.5 boundary probe observed shared bytearray preservation
through direct fields, lists, tuples and non-string-key dictionaries. Native
Debug and ReleaseSafe executables each matched the four distinct scenarios,
including mutation visibility and original isolation, with a leak-checking
allocator. Permanent regressions also exercise source-arena destruction,
independent second copies, early alias release and allocation-failure cleanup.
The integrated pinned gates passed **527/527 tests and 36/36 steps in each mode**,
actual RAG/bootstrap/Parallel examples and all 687 replay requests. These are new
finite clone observations, not a rerun or expansion of the frozen model corpus.

`python_value.float(allocator, number)` boxes an actual builtin float, distinct
from a model that merely implements `__float__`. `python_value.sameIdentity`
compares logical immutable identity: independently owned copies of one float,
Decimal, complex number or bytes object retain that identity after the source
arena is destroyed, while separately constructed same-bit NaNs stay distinct.
Direct NaN equality remains false (signaling Decimal NaN can raise); container
membership/equality applies the identity shortcut first. Hashing remains coherent
across those copies. Identity minting is bounded and allocation-free; exhaustion
refuses construction rather than degrading to address identity. Physical boxes
and their ownership remain independent. Unboxed `Value.float` and native `f64`
projections do not acquire identity, and mutable container graphs remain outside
this protocol.

A new independent Source probe observed 27 boolean results across float,
Decimal and complex NaNs. Native Debug and ReleaseSafe CLIs matched all 27 using
actual lists, dictionaries and decision models, then retained identity across
source-arena destruction and another copy. A separate actual-source class probe
exposed six incorrect cross-class matches among float, Decimal and complex;
per-kind nominal tokens now distinguish those classes without changing their
shared physical layout or numeric equality. Both modes matched all 12 class
observations, including copy preservation. The integrated scalar/mutable-field
checkpoint passed **538/538 tests and 36/36 steps in each mode**, the actual
RAG/bootstrap/Parallel examples and all 687 replay requests. The separate model
corpus re-consumption below remains incomplete; these finite results do not
establish full DSPy parity.

- `Reasoning{ .content = ... }` borrows its content. `toRuntime(arena)` boxes it;
  `toValue(arena)` returns the raw `{ "content": ... }` fields. Its ordinary
  serialization is the content string, `str` is bare content and `repr` is the
  quoted Python string. It compares equal to the same content string in either
  order, but not to a lookalike dictionary. Empty Reasoning is false; nonempty
  content is true. It remains unhashable, so `majority` rejects it.
- `BoundingBox` keeps structured geometry in both raw and ordinary serialization.
  Its Python `str`/`repr` are model displays, distinct from its JSON `format`.
  Raw dictionary validation checks finite edges and positive area; validation
  of an existing box reruns the source's ordering check, not field validators.
  JSON-mode serialization converts unvalidated nonfinite fields to null, while
  raw fields and `format` retain them. Frozen File and BoundingBox instances
  are admissible majority-vote keys.
- Refine's recursive mask preserves actual Reasoning content; SIMBA masks that
  same object as `<non-serializable: Reasoning>`. Both preserve ordinary strings
  and dictionaries. Class identity, not an annotation alone, controls this
  distinction.

`boxed.custom.modelDump(arena)` is the separate default **Python-mode**
BaseModel view. It uses an explicit class serializer rather than guessing from
raw fields or reusing JSON mode: Reasoning/Code become strings, Citation omits
null fields, evidence unwraps nested probability models, and unvalidated
BoundingBox nonfinite fields remain floats. Nested containers are fresh
snapshots; bytes, Enum, Decimal and other nonmodel leaves retain their native
identities. The result borrows leaf storage from its source; use
`value.cloneValue` for independent ownership. Ordinary objects, builtin boxes
and stream namespaces are not implicitly BaseModels.

Projection uses a fixed 64-frame stack, counts model serializers toward its
depth limit, and refuses after 1,048,576 work steps. Storage comes only from the
supplied arena, which can be backed by startup-provisioned memory. These native
limits are not Python's serialization limits. An independent actual-source
probe matched five complete outputs, including a nested tuple/list snapshot,
invalid-UTF8 bytes, genuine Decimal/Enum values and an unvalidated NaN box. This is
not by itself a proof of the automatic Module/Prediction integration above.

`json_graph` also retains genuine scalar boxes, tuples, sets, frozen sets and
arbitrary-key Python dictionaries without JSON coercion. Its pointer containers
preserve mutable aliases across appends; memoized `clone` retains shared/cyclic
containers while copying custom boxes and immutable dictionary keys into the
destination arena. `fromValue` snapshots runtime container headers but borrows
scalar leaves/keys: it is not a lease or a way to make later runtime-header
mutations visible. Build and mutate graph containers directly for that behavior.
`toValue` copies strings, borrows custom leaves/non-string keys, and refuses
cycles or unhashable keys. Both conversion directions use explicit fixed stacks,
at most 1,000 nested containers and 1,048,576 visited values; these are native
resource bounds, not Python limits. Cloning remains iterative and preserves
deeper graphs. Graphs are externally synchronized, arena-lifetime objects, not
garbage-collected Python objects; custom clone protocols must support that arena
lifetime. Low-level set/dictionary mutation must retain unique, hashable members
or keys. Set materialization preserves the observed iteration order and hash
seed rather than reinserting in iteration order, which can change collision
layout. The startup-backed roundtrip consumer additionally clones and restores
the five frozen Python-mode outputs described above; this is overlapping
evidence, not five additional independent Source cases.

#### File constructors

`File` has three nullable UTF-8 fields: `file_data`, `file_id` and `filename`.
Its constructors are explicit:

- `File.init(arena, source, keywords)` constructs a fresh typed File.
  `source` is an optional runtime value; `keywords` is an ordinary object.
  Strings are borrowed; actual Python bytes allocate a base64 data URI in the arena.
  Positional File instances omit null fields before keyword merging, unlike
  dictionaries, which retain explicit null keys. Overlapping fields are
  rejected. Copying an all-null instance with no keywords fails construction,
  whereas validating that same instance preserves it.
- `File.fromValue(arena, input)` accepts a data-URI string, an object with recognized
  File fields, an actual runtime File, or actual Python bytes. Bytes allocate a
  base64 data URI; other inputs borrow validated/stripped strings;
  it does not read paths or fetch URLs. Unknown object fields and invalid field
  types are rejected. Runtime class validation preserves an existing File box,
  whereas explicitly converting a raw object to a typed File constructs a File.
- `File.fromFileId(id, filename)` accepts nullable strings and borrows their
  validated/stripped contents.
- `File.fromBytes(arena, bytes, .{ .mime_type = ..., .filename = ... })` allocates
  an encoded data URI and optional filename in the arena. Its default MIME type
  is `application/octet-stream`.
- `File.fromBorrowedBytes(bytes, .{ .mime_type = ..., .filename = ... })` retains
  caller-owned bytes without allocating media-sized storage at construction.
  The bytes must outlive the request/context using the File. Formatting writes
  the same wire data as `fromBytes`; runtime clones and raw model projections
  materialize owned data so they cannot dangle.
- `File.fromPath(arena, io, path, options)` reads a regular file, following
  symlinks; it uses the basename and MIME guess unless overridden, with
  `application/octet-stream` as the unknown-type fallback. The resulting data URI
  and filename belong to the arena.

Construction validates fields, **not usable media**. Nullable/empty fields and
malformed inline data can construct successfully, then fail in `format`,
`serialize` or adapter rendering. Empty byte input likewise encodes successfully
but fails at formatting. A nonempty `file_id` takes precedence over inline data
and formats as an `application/pdf` document; otherwise formatting validates a
nonempty base64 data URI. The filename is not included in that canonical part.

`file.toRuntime(arena)` allocates a File box but **borrows its field strings**;
`value.toValue(arena, dszig.File, file)` uses this identity-preserving path too.
`file.toValue(arena)` instead returns the raw model dump: an ordinary object
containing all three nullable fields, with borrowed strings and no media marker.
Generic `std.json` Stringify also emits that raw File object. DSPy-style
`pyjson` serialization emits the custom-type marker. These are intentionally
different representations.

```zig
// arena and owner are caller-provided allocators with suitable lifetimes.
const file = try dszig.File.fromFileId("file-report", "report.pdf");
const runtime = try file.toRuntime(arena); // .custom; strings remain borrowed
const raw = try file.toValue(arena);       // .object; not an actual File
const owned = try dszig.inference.cloneJsonValue(owner, runtime);
defer dszig.inference.freeJsonValue(owner, owned);
// owned retains a File class and owns copies of all non-null field strings.
const serialized = try dszig.value.serializedValue(arena, runtime); // marker string
_ = raw;
_ = serialized;
```

Copying a `Value` is not a deep clone. Keep borrowed fields, containers and the
box allocator alive while using them. `inference.cloneJsonValue` makes an owning
recursive copy, including the File box and its fields; release it with
`inference.freeJsonValue` using the same allocator. `value.serializedValue`
recursively serializes actual custom classes inside arrays/objects, copying
containers only where changed. Unchanged subtrees remain borrowed. Ordinary
dictionaries with identical File keys stay dictionaries and are not Python-equal
to an actual File; they do not acquire class identity by serialization.

`adapter.Message.content` is `adapter.Content`, a union of `.text` and `.parts`
(canonical text/document dictionaries, not provider-specific blocks).
`File.format(arena)` returns a canonical document array; `serialize(arena)`
wraps it in `<<CUSTOM-TYPE-START-IDENTIFIER>>` / `<<CUSTOM-TYPE-END-IDENTIFIER>>`.
Rendered adapter messages expand these markers once, including JSON-escaped
payloads, into canonical content parts. This is a rendered-message boundary,
not a general JSON decoder: `Content.fromValue` does not expand markers in a
string. Literal marker text in a rendered message can trigger expansion even
without an actual File. Missing closing markers stay text; payloads that are
not lists remain text, while malformed canonical part dictionaries fail.
Canonical documents require a media type and exactly one of `data`, `url`,
`file_id` or `path`; this is not the full Python DocumentPart object API.

The native OpenAI Responses transport translates supported non-assistant
documents to `input_file` blocks using a file ID, URL, inline base64 data or a
local path read at request construction. Assistant documents are rejected.
Chat Completions accepts canonical text parts: a lone part stays a string,
multiple user parts stay ordered text blocks, assistant parts join with
newlines, and tool-result text joins with newlines. Visible reasoning retains the
default thinking-before-text policy. This generation policy is distinct from
the SDK training/display projection below. Chat Completions still rejects
document content before HTTP, following the pinned source preflight rather
than inventing an unsupported route. These implemented
paths do not establish full provider/media parity or a completed post-cutover
provider rerun.

### Other native API contracts

Chat parsing preserves DSPy's inline-header behavior: if a header is indented,
the parser slices the original line using the character count of the trimmed
header match. Unicode whitespace counts in characters, not UTF-8 bytes.

Typed JSON predictions with nested integer fields accept leading zero padding
and separators between whole-part digits, but reject fractional separators
such as `"1.0_0"`. The 4,300-digit limit applies to the integer after removing
padding and separators. Pinned DSPy 3.5.1 `Predict` confirmed the accepted and
rejected cases, and a retained native `Predict` regression failed before the
fix. A standalone native prediction also verified exact signed values at and
beyond the `i64` boundary. Formatting passed; Debug and ReleaseSafe each
passed all 874 tests and 40 build steps. The offline reference gate passed,
including the 687-request mock replay. No local blocker remains; no hosted
inference was needed. Next, verify the scalar-text path separately: DSPy
repairs those strings before validation, so a scalar can accept a spelling
that nested validation rejects.

`BoundingBox.init(top, bottom, left, right)` constructs normalized image
geometry with finite edges in `[0, 1]` and strictly positive width/height.
Invalid edges are rejected, never clamped or reordered. Strict JSON/model
decoding rejects string/bool edges, missing fields and extra properties;
integer JSON numbers become floats. Structured XML follows the source's
explicit lax override for decoded containers, while JSON literal leaves retain
strict validation. `format(&writer)` emits the source's JSON spacing and float
rendering without allocating an intermediate object; `toValue(arena)` returns
structured geometry rather than a media marker. A native executable matched
50 actual DSPy validation cases, the complete schema, all three exact adapter
prompts/parses, and typed Predict results. Native boxes are Zig values: use
`const` for immutable bindings; direct field mutation does not reproduce
Python's frozen-model assignment exception.

`TwoStepAdapter` uses a natural-language first-stage prompt and an independent
ChatAdapter extraction stage. Configure it with borrowed model handles:

```zig
const two_step: dszig.TwoStepAdapter = .{
    .extraction_model = extraction_client.lm(),
    .extraction_options = .{ .temperature = 0.125 },
};
const ctx = two_step.context(base_ctx);
```

Both clients and `two_step` must outlive `ctx`. Main predictor options do not
leak into extraction. Extraction retries with JSON on a parse failure, but
failure never retries the main LM. Input/demo formatting follows Python `str`,
including declared model, Code, Reasoning, History and Tool representations.
The upstream `text` output/input collision is preserved rather than repaired.
DSPy deprecated this adapter in 3.5; it remains part of the pinned 3.5 surface.
An actual native executable matched **10 actual DSPy cases and 24 LM requests**
exactly, including prompts, rollout/temperature settings, candidate outputs,
output field order and retained traces. It also matched a typed first-stage
prompt containing models, Code, Reasoning and History.

`BootstrapFewShot` accepts zero rounds: no teacher attempts run, but labeled
demos are still selected. A zero error budget propagates the first teacher
failure instead of rejecting the option or swallowing that failure.
Compile on a mutable optimizer instance. Its `error_count` accumulates teacher
and metric failures across calls; `report.errors` describes only the current
successful compile. Reaching the budget propagates the triggering error, but
does not prevent a later compile from succeeding without another failure.
Out-of-memory propagates immediately without consuming this budget.
When `BootstrapFewShot.max_errors` is null, the budget comes from the outer
`Context.max_errors` (default 10), not from `teacher_settings.max_errors`.
An explicit optimizer limit, including zero, takes precedence.
Set `teacher_settings.max_trace_size` to override trace retention for teacher
attempts without changing student inference. A nonpositive limit leaves the
teacher metric with an empty trace and produces no augmented demos; the metric
can still accept the example.
Set `teacher_settings_ref` to share a live settings object. Bootstrap reads it
at the start of each attempt, so an update in a teacher or metric callback
affects the next attempt, including a retry. Clearing an override restores the
outer context's setting on the next attempt. The object must remain alive
through compile and must not be mutated concurrently.
Teacher signature matching follows DSPy's named field roles, descriptions,
prefixes and instructions; annotation types and field order do not decide
signature equality.
`BootstrapFewShot` and `BootstrapFewShotWithRandomSearch` accept a distinct
typed teacher program if its named predictors match the student. The
bootstrap metric sees the teacher's own output and trace, and only the
student's type is returned. With `BootstrapFewShotWithOptuna`, call
`compileWithTeacher` for a distinct typed teacher; trials still score the
student. This does not change BetterTogether's erased teacher restrictions.

`optimize.evaluate` follows Python's exact `round(score, 2)`, including
ties-to-even, binary decimal boundaries such as `2.675 → 2.67`, signed zero
and nonfinite scores. It does not round an already-rounded `score * 100`.

Native optimizer execution decodes `P.Input` directly from the example's
borrowed record, without allocating a temporary input dictionary. Only fields
explicitly named by `input_keys` are eligible: an existing training label
cannot silently become an input. Role checks and typed conversions follow
declaration order, preserving which failure is reported first.

Evaluation and bootstrap provision their outer prediction dictionaries once
before their example/attempt loops, using inline storage sized from the native
output field count. They reuse that storage without charging it to each
example's scratch budget. The scratch reset and error-budget policies remain
unchanged. SIMBA and GEPA retain predictions, so those paths still materialize
separate outer dictionaries rather than aliasing reusable storage.

For explicit startup preparation, initialize `value.RecordStorage(field_count)`
**in place and do not move it**, and reserve a stable `P.Output` slot.
Adopt its record once into a stable
`optimize.RecordPrediction.State{ .output = storage.record }`, then call
`optimize.runProgramInto(P, ctx, program, example, &output, &state)`.
Use `state.output`, not the original record header, after adoption. The record
must have capacity for every declared output field; its backing must not alias
program inputs or outputs. The state, typed output slot and borrowed children
must remain alive and unmoved until the prediction is discarded or reused.
Evaluation and bootstrap reserve these slots before their loops.

Prepared output records also borrow runtime boxes retained by scalar wrappers
(including Decimal) and raw `Value` fields. Releasing those borrowed handles
cannot destroy the caller's scalar object; cloning still produces an
independently owned box and data. This does not change nested container
allocation or aliasing limits.

Direct Code, BoundingBox, Reasoning, File, Citation, Citations and decision
fields, including optional fields, borrow those typed slots instead of
allocating model boxes. Nominal class identity, projected specializations and
class-specific serializers remain intact. Borrowed runtime handles own neither
their boxes nor their children; releasing a handle cannot destroy the typed
slot. Cloning still invokes the original class's owning clone protocol.

Reuse invalidates the previous prediction. Any input, program or conversion
failure leaves the prepared record empty, including a conversion failure
after earlier fields were written. The returned `RecordPrediction` borrows
that state and exposes its ordinary record through `fields()`, including
mutation of existing values through `getPtr`. Its optional `getLMUsage()`
belongs to that invocation. Copies of the handle observe the next reuse;
`prediction.clone(arena)` retains independent fields and usage across both
state reuse and scratch reset.

`optimize.runProgram` materializes a separately retained `RecordPrediction`;
both execution paths share input decoding and field codecs. Copying only a
record header does not extend a borrowed model's lifetime. Use the
Prediction's owning clone when retaining the whole result, or
`value.cloneRecord` when deliberately retaining only its field projection.
Nested container conversions, retained predictions, program execution and
metrics can still allocate.
This is not a whole-runtime allocator-free proof.

`optimize.Metric` and GEPA feedback callbacks can return `ParseValue` or
`OutOfMemory`. Evaluate and bootstrap apply their existing error budgets to
metric failures as well as program failures. Bootstrap restores temporary
teacher demos before scoring a successful teacher call. A demo comparison
failure counts against the same budget as a teacher call failure. If the budget
permits continuing, the compile-local teacher keeps each completed filter for
the next attempt, but not a partially filtered list. The caller's teacher is
unchanged. Bootstrap and SIMBA apply `Example` keyword binding when
turning a trace into a demo: explicit fields override inherited `base` fields,
but duplicate explicit keywords fail. Bootstrap propagates a binding failure
outside the teacher error budget; SIMBA skips that strategy candidate before
scoring it. SIMBA resolves a unique predictor-bound student LM for trajectory
sampling. Nonempty `teacher_settings` reserves the first sampler and may
select its LM; it does not override the adapter or trace limit. The other samplers use
temperature `1.0`. Trajectory-specific bindings do not modify the student or
the returned program. If the first sampler uses the baseline LM, its rollout
ID applies to later evaluations in that compile; native LM handles do not
mutate a caller's model-wide defaults. SIMBA retains a successful prediction and trace
when scoring fails, with a zero score. GEPA uses its configured failure score,
with an empty prediction when trace capture is disabled versus no prediction
or trajectory when capture is enabled. Reflective feedback failures propagate.
Allocation failures remain fatal. `optimize.Metric` receives a nullable
`?*const optimize.RecordPrediction`: SIMBA calls it with null after a program
failure, rather than skipping scoring or supplying an empty record. A callback may
assign its own fallback score; callbacks that require an actual prediction
must explicitly reject null.

`BootstrapFewShotWithOptuna.compile` takes explicit `std.Io` and a required
`max_demos` bootstrap limit. Each candidate selects exactly one demo per
predictor. The optimizer retains every trial and uses Optuna 4.5's independent
integer TPE, distinct from MIPROv2's categorical/multivariate sampler. An
explicit seed reproduces the source-backed NumPy RandomState and integer TPE
sequence probes; an unset seed obtains system entropy. The numerical portability
limit below still applies. An actual native sampler executable matched all
134 independent source suggestions, including stable objective ties, 300-row
history, missing/failed observations, queued values and changing bounds.
A native optimizer executable exercised bootstrap,
20 candidate evaluations and the optimized typed predictor through 128 LM
calls, selecting the same first best trial, score and demos as real DSPy.

`InferRules.init(arena, options)` constructs a persistent rules-induction program.
Keep that arena alive for the optimizer's lifetime. `compile` bootstraps once,
evaluates rule candidates and returns an optional winning program; all-NaN or
negative-infinity scores can leave it null. Its induction RNG, instruction
metadata and teacher-settings binding persist across calls. An explicit borrowed
`teacher_settings_ref` models shared settings mutation; value settings are
captured by value. Bootstrap reads the current binding each attempt; the
induction program reads the object it captured at initialization each time it
generates rules. Candidate evaluation snapshots are independent, while
instruction mutations propagate across matching native signature-class identities
in the reachable caller/teacher/candidate graph, including an earlier winning
program. Class identity survives program copies and remains distinct from
structural signature equality. Instruction-replacement optimizers and state
restoration create fresh class identities.
An actual native executable exercised rule induction, selection and the returned
typed predictor against the independently observed DSPy behavior.

`BestOfN(P).init(program, options)` takes a typed reward callback, an attempt
count and a required numeric `dszig.Value` threshold. Use `.{ .float = 0.8 }`
for a floating threshold, `.{ .integer = 100 }` for an exact integer, or
`.{ .number_string = "90071992547409931234" }` for integers beyond `i64`.
Comparisons do not round integer thresholds to binary64.
Its output is optional: DSPy returns no prediction when
no reward exceeds negative infinity, including all-NaN rewards or no attempts.
Each attempt has its own program value and gives its predictors a rollout ID
and a default temperature of 1.0. Unrelated predictors keep their ambient
settings even when they use the same LM handle. Stored and per-call predictor
config can override sampling defaults. A per-call LM override selects the
model for prediction, not the retry's starting rollout. Only the winning
program trace is retained, excluding reward-function calls.
Cancellation and an explicit streaming stop propagate immediately without
consuming the failure budget or publishing a partial winner.
The signed failure budget persists across calls, including DSPy's unusual
index-versus-remaining-budget failure boundary. Program values follow the same
immutable-slice ownership convention as the existing optimizers.

`Refine(P).init(program, options)` additionally takes `module_code` and
`reward_code`: the actual source text that Python obtains through introspection
must be supplied explicitly in Zig. It generates real `OfferFeedback` predictions
between attempts, applies per-signature hints through the adapter, and selects
the first strictly best result. Shared signature classes use the last matching
predictor name; empty advice installs no wrapper. Feedback calls use the outer
LM/options, without the task predictor's overrides, and remain in the outer
trace; reward calls do not enter the selected program trace. Cancellation and
streaming stop bypass the failure budget here too. A native executable matched
**14 actual DSPy cases and all 66 recorded prompts and rollout/temperature
settings exactly**, together with outputs, outer traces and persistent failure
budgets. Coverage includes distinct versus shared
signature classes, missing/empty advice, null thresholds, NaN/infinite rewards,
and small-decimal feedback serialization.
Thresholds are nullable `dszig.Value` scalars; for example,
`const threshold: ?dszig.Value = .{ .integer = 100 };`.
`.integer = 100` and `.float = 100` intentionally generate different feedback
strings. Exact integer
thresholds beyond machine widths use `.number_string`; reward comparisons do
not round them to a floating-point threshold. Feedback retains DSPy's
`<non-serializable: int>` masking beyond orjson's integer range.

Construct agents with `ReAct(Sig, tools).init(arena)` or
`react.ReActIters(...).init(arena)`. Each agent gets a fresh derived signature
class; program copies retain its identity. The arena must outlive the agent and
its copies. This prevents separate agents from receiving each other's Refine
advice. A two-agent native run matched DSPy's complete prediction and feedback,
including all five exact prompts and independently assigned hints.

Typed `ReAct.forward` returns the signature's outputs plus `History` and
`termination_reason`, including forced-submit results. If OpenAI generation
returns HTTP 400 with `error.code` set to `context_length_exceeded`, ReAct
keeps its history and tries one forced submit. If that call also exceeds the
window, `error.ContextWindowExceeded` is returned. An ordinary HTTP 400 does
not trigger recovery. This is not a general provider error taxonomy.

A reproduced Refine/ReAct
regression verifies that feedback masks History, Tool and ToolCalls objects
while retaining the original structured traces. An actual native executable
matched DSPy's complete final prediction, all nine feedback inputs and all three
prompts, rollout IDs and temperatures exactly.
The same executable also matched actual DSPy selections for positive and negative
`2**200 + 1` thresholds and the resulting large-integer feedback mask.

`Code` defaults to Python; `CodeWithLanguage("JAVA")` keeps the supplied language
in its description and lowercases only the Markdown fence. Validation extracts
the first multiline fenced match before considering inline fences; unfenced
source remains untrimmed. Native typed predictions, nested collections, adapters,
provider schemas, state demos and ReAct submit preserve Code's raw-string wire
representation while retaining its model validation.
Erased records retain genuine boxed Code classes rather than ordinary strings
or annotation-based reconstructions. `CodeWithLanguageIdentity("JAVA", Tag)`
permits distinct same-language classes using separate explicit type tags;
`CodeWithLanguage` alone remains canonical for the same language. Validating a
specialized box as base Code preserves the box and concrete class; validating
it as a different specialized class fails. Ordinary and round-trip dumps remain
strings, while Python-style `str` is `code='…'` and nested repr includes the
concrete model name. Owning clones copy the code and retain its class.
A native consumer matched **281 actual DSPy validations, 210 class/rendering/
serialization/hashability comparisons and 75 symmetric equality cases** from
`code_identity_oracle.py`.
Automatic fresh runtime class creation, Python constructor calling conventions
and cyclic or shared container-identity graphs are not provided by these explicit
Zig APIs; custom boxes within a native tree do share the clone context above.
A native executable also exercised a typed Code prediction, fenced output,
language-specialized instance preservation through the base validator,
raw-string traces and saved-demo restoration.
Further native checks matched 12 actual XML predictions across direct, optional,
dictionary and nested-list Code annotations, including exact input/output
structure formatting. Five composed/decomposed Unicode and control-character
schema prompts also matched exactly. Provider schemas reject unequal colliding
definitions rather than silently aliasing them; equivalent definitions share
the same source-matching schema.

Schema field titles share Pydantic's Unicode-aware
`name.title().replace("_", " ").strip()` behavior, including expanding title
mappings, Greek final sigma and lone surrogates. An independent native executable
matched the actual pinned Pydantic helper across all 1,114,112 Python code points
(SHA-256 `df75e4398df1eecf9e9a9a6e091e1cfb7074d205448e0b4624cf6bca52e2dbe5`)
and 22 runtime/compile-time context cases. This is finite single-code-point and
context evidence, not proof for every possible string.

`Embeddings` and `EmbeddingsWithScores` embed the corpus once, normalize float32
vectors when requested and expose explicit batched queries. Their signed `k`
follows `[:k]`, including empty results for zero, rather than KNN's reverse
slice. Scores widen the float32 calculation to float64 like NumPy `tolist()`,
preserving comparisons such as `0.800000011920929 > 0.8`. `save`, `load` and
`fromSaved` use DSPy's `config.json`/`corpus_embeddings.npy` layout; supported
float32 arrays include NPY versions 1–3, both byte orders and C/Fortran storage.
The embedder and initial corpus are borrowed; initialized retrievers own their
vectors and loaded configuration and require `deinit`.

For concurrent single-query retrieval, initialize an `Embeddings.Batcher` or
`EmbeddingsWithScores.Batcher` in place and call its `forward` from client
threads. One worker batches up to 32 queries, waiting up to 100 ms from the
start of collection by default. Pending work is bounded to one additional
batch; full queues return `BatchQueueFull`. `close` finishes active work,
rejects queued requests and joins the worker. Join client threads before
reclaiming the batcher, and do not use the borrowed retriever or embedder
directly while the batcher owns access. Output allocations use each caller's
own allocator; returned passages still borrow the corpus.

An actual native executable loaded six independently generated Python saves
without recomputing the corpus and matched their retrieval results. Real DSPy
then loaded both normalized and raw native saves and reproduced the same indices,
passages, float64 scores and query-only embedding calls.
Eight further load/save round trips matched actual NumPy output bytes, including
scalar, vector, empty and degenerate Fortran headers. Saves canonicalize arrays
that are also C-contiguous to `fortran_order: False`, preserving nondegenerate
Fortran storage.

`MultiChainComparison(Sig, M)` accepts exactly `M` ordered completion records
and the original typed inputs. It constructs the student-attempt fields and
returns typed `rationale` plus the original outputs. Default temperature is
0.7; explicit context options override it. Signature collisions, first-line
formatting, ignored input tracing and predictor state roundtrips have
source-backed coverage. These modules were also exercised through an actual
native executable, independently of the existing nine-pipeline replay fixture.

`ColBERTv2.init(arena, &client, &cache, options)` supports GET and POST retrieval.
The caller owns the `std.http.Client` and `request_cache.Cache`; both must outlive
the retriever. `forward(query, k)` accepts signed `i64` counts and returns a
leased result: call `result.deinit()` when finished. GET preserves DSPy's double
negative slicing and synthesized `long_text`; POST slices once and preserves
the server's `long_text`, including missing or non-string values.
`result.simplify(arena)` returns graph values borrowing that lease, while
`retriever()` adapts to the string-only `Context.retriever` interface and copies
returned strings into the context arena. Retrieval failures propagate through
`Retrieve`, RAG and Ensemble before generation.

The two ColBERT cache layers retain the same first raw payload. Returned rows
are shallow copies: initial top-level edits are private, but nested edits reach
cached data, including list appends that reallocate. Cache hits are memoized
deep copies, isolating their later mutations. Result leases survive replacement,
eviction and cache destruction. The cache mutex protects entries, not mutable
graphs; callers must serialize graph mutations against concurrent readers.
Memory caching can be disabled or bounded with a positive `max_entries`;
zero capacity fails on insertion. GET's `k > 100` guard follows cache lookup,
so preseeded inner or outer hits bypass it, as upstream does.

`Embedder.initCustom` accepts a native callback returning float32, float64 or
rectangular JSON vectors; `initHosted` supports `openai/` and `azure/` models
through the existing `std.http` transport. Hosted environment values are explicit,
not read implicitly from the process. `embed(arena, texts, options)` returns a
contiguous float32 matrix owned by the caller. Batch-size/caching overrides,
merged request options, SDK response-index sorting and base64 vectors are
supported. Its bounded per-instance cache retains successful raw batches before
final float32 conversion, including the reference's conversion-error behavior.
If the options cannot be encoded as a cache key, the batch runs without cache
lookup or storage. This does not suppress backend or allocation errors.
It is not DSPy's shared Python disk cache, and key-encoding limits can differ.

Hosted timeouts preserve per-operation inactivity rather than imposing a total
request deadline: the SDK defaults are 600 seconds for reads/writes and 5 seconds
for connection setup; explicit null disables both. Azure token callbacks refresh
before every attempt, including retries, and callback failures retain their
native error identity. Request-local clients keep timed connections from escaping
their I/O adapter's lifetime and preserve independently owned copies of the
caller's initialized TLS trust store. Deadline tasks remain concurrent even when
the async worker budget is exhausted. External transport cancellation is not
retried; the low-level JSON transport preserves `Canceled`. The shared transport
still bounds response bytes.

`KNN.init(arena, k, trainset, &embedder)` embeds training inputs once;
`call(arena, ordered_kwargs)` uses raw float32 dot products without normalization.
`KNNFewShot(P)` retrieves and bootstraps again on each forward. Its compiled
program borrows the optimizer, original student and optional teacher, so their
addresses must remain stable and their lifetimes must cover every forward.
For a teacher with a different Zig program type, call
`optimizer.compileWithTeacher(Teacher, arena, gpa, ctx, &student, &teacher)`.
The result still uses the student's input and output types.
Predictor discovery exposes the visible student's namespace, not hidden captures.
Bootstrap mapping checks the live student/teacher instructions, descriptions and
prefixes before reporting an empty training neighborhood.
Both optimizers and embedding output arenas must outlive the values borrowing
them. NumPy sorting/BLAS portability limits are explicit below.

### Ensemble voting and reduction

`Ensemble(P, n).forward` votes on the last output field. Use `forwardAll` for
the unreduced outputs, or `EnsembleWithReducer(P, n, reduce)` to return a
caller-defined result. The reducer gets the context and every output in
execution order, including an empty slice for an empty ensemble. Null or zero
`size` runs every member in order without using the RNG; a positive size
samples without replacement and requires a caller-owned RNG. Negative and
oversized samples fail before running members. Ensemble members share one Zig
program type.

### Answer metrics and passage boundaries

`dszig.metrics` shares DSPy's NFD/lowercase, ASCII punctuation, English article
and whitespace normalization with `ensemble.majority`. `emScore` treats two
empty normalized answers as equal; token F1 and precision return zero instead.
Repeated tokens use multiset intersection, not set intersection. `hotpotF1Score`
preserves the special `yes`, `no` and `noanswer` mismatch rule.

Each metric takes an arena allocator first. `em`, `f1` and `hotpotF1` accept a
prediction and a reference slice and return `error.EmptyAnswers` for an empty
reference list. `answerMatch(arena, prediction, answers, frac)` uses exact match
when `frac >= 1`, including thresholds above one; lower thresholds compare the
best token F1. NaN thresholds compare false after normal reference validation.

`passageMatch(arena, passages, answers)` accepts string slices and searches
contiguous DPR token sequences, not byte substrings. Thus `Paris` does not match
`Parisian`. `passageMatchValue` is the runtime-value counterpart: both arguments
follow Python iteration, so a direct answer string is iterated as characters and
a dictionary as keys. An answer normalized
to no tokens matches any passage, including an empty one, but an empty passage
list never matches. `dszig.dpr.normalize` exposes the underlying DPR tokenization:
NFD followed by runs of Unicode letters/numbers/marks or individual nonseparator,
noncontrol characters, then lowercase **per token**. The character classes come
from the locked `regex` package, not CPython's older Unicode category tables;
both still use CPython's NFD and lowercase data.

`answerExactMatch(arena, &example, &prediction, frac)` and
`answerPassageMatch(arena, &example, &prediction)` accept native `Example` and
`Record` values. The latter retains Python's context iteration and laziness:
a string context is iterated as characters, a dictionary as keys, and an empty
context does not inspect individual elements of an answer list. Unicode helpers
preserve Python lone-surrogate code points using WTF-8 rather than replacing
each encoded byte.

These are native typed APIs, not Python's dynamic argument/exception model.
F1/precision return numeric results without DSPy's ambient timestamped stdout
diagnostic for two empty token lists. Python exception classes/messages, implicit
printing and arbitrary Python iterators are not claimed identical.

### LLM-judged auto-evaluation metrics

`dszig.SemanticF1` and `dszig.CompleteAndGrounded` are typed native modules for
DSPy's LLM-as-judge metrics. They use the same ChainOfThought judge signatures,
XML prompts and JSON-adapter retry fallback as DSPy. The example record must
contain `question` and `response`; predictions must contain `response`, and
`CompleteAndGrounded` also reads prediction `context` (a string or a string
array rendered with DSPy's numbered `«...»` passage format).

```zig
const metric: dszig.SemanticF1 = .{ .threshold = 0.66 };
const result = try metric.forward(ctx, &example, &prediction, null);
const score = switch (result) {
    .score => |value| value,
    .pass => unreachable, // pass booleans are returned only when trace != null
};
```

Passing a non-null trace returns `.pass` with `score >= threshold`, matching
DSPy's optimization-time boolean behavior; `null` returns the numeric `.score`.
`dszig.DecompositionalSemanticF1` is the static form of DSPy's
`SemanticF1(decompositional=True)`; Zig cannot change the statically typed
judge signature from a runtime constructor flag. `CompleteAndGrounded` runs its
completeness judge first and groundedness judge second.

DSPy returns a one-field dynamic `Prediction`; DSZig returns the discriminated
`auto_evaluation.Score` union directly. Missing or wrongly typed record fields
are native errors rather than Python exception objects. The independent
`auto_evaluation_oracle.py` executes DSPy 3.5.0 and DSZig over the same 14
scripted judge streams and requires exact request fingerprints, consumed calls,
score/pass results, precision/recall clamping, empty/single/multiline/marker
context formatting, and the XML-to-JSON adapter retry fallback to match; a
mutated-score negative control must fail.

The independent `answer_metrics_oracle.py` observed **2,832 actual DSPy calls**
across all 13 metric/tokenization functions. Native executables in both Debug
and ReleaseSafe matched every accepted value and error acceptance result,
including 391 source errors. The source records 73 diagnostic stdout messages;
these were not compared or counted as reproduced side effects. An initial
31 passage-iteration mismatches were fixed in the production runtime-value API
without filtering cases or changing source expectations.

A separate exhaustive sweep over all **1,114,112 Python code points**, including
lone surrogates, matched both actual-source hashes. Each normalized output is
encoded as a u32 little-endian byte length plus UTF-8/WTF-8 bytes; each DPR output
starts with its u32 token count and then the same length/byte encoding per token:

- `normalize_text`: `104e026eca607a2e5ec6d9e3980220d8afbd36f42a89b15f8a128e085c50aa1d`
- `DPR_normalize`: `94bb69feba0d503671fda76e3b43b3c99345c295f69e2ed9fb2dd65a72eb256d`

This is exhaustive single-code-point evidence, not proof for every string or
every DSPy capability. The shared WTF-8 repair first failed three actual-source
surrogate comparisons and then passed the same unchanged expectations.
Pinned Debug/ReleaseSafe each passed **334/334 tests and 28/28 build steps**,
actual RAG/bootstrap, native **687-request replay** and the Python
fixture/artifact/reference gate, including regeneration of the DPR tables.

### Typed decisions, evidence and SystemOne

`Noul`, `Score` and `Choice` are genuine native model classes. Configure graded
and categorical decisions with `ScoreWithLevels` and `ChoiceWithOptions`;
`NoulWithCriteria` configures boolean criteria. Descriptions are JSON values,
not a text-only approximation of DSPy's criteria:

```zig
const Quality = dszig.ScoreWithLevels("[\"poor\",\"fair\",\"excellent\"]");
const Category = dszig.ChoiceWithOptions(&.{
    .{ .value = .{ .string = "billing" }, .description_json = "\"Payment issue\"" },
    .{ .value = .{ .string = "technical" }, .description_json = "\"Product bug\"" },
});
const Judge = dszig.Signature(struct {
    pub const Input = struct { text: []const u8 };
    pub const Output = struct {
        flag: dszig.Noul,
        rating: Quality,
        category: Category,
    };
    pub const instructions = "Judge the supplied input.";
});
```

Declare a nominal native subclass with
`dszig.decision.Subclass(Base, name, Identity)`, for example:

```zig
const Risk = dszig.decision.Subclass(dszig.Noul, "Risk", struct {});
```

Use a distinct identity tag for independent declarations, even if their names
match. Subclasses inherit criteria, values and native-adaptation eligibility.
A parent accepts its descendants without erasing their concrete boxed class;
children reject parent and sibling instances. Owning clones preserve the
concrete class after the source arena is destroyed. Ancestry is compile-time
metadata, bounded to 64 ancestors, not a runtime allocation or class registry.
Consumer-declared subclasses also retain their non-DSPy ownership for XML:
their structured fields use nested XML rather than the literal JSON leaves
used by DSPy-owned decision models. This is a static native declaration API,
not Python's mutable runtime class construction.

`Model.modelConstruct(arena, fields)` preserves unvalidated keyword fields in
a genuine erased instance of that model class. Required fields may be absent,
and wrong-typed fields retain their actual values, including Decimal and
bytearray boxes. Optional evidence fields default to null. Raw iteration and
Python-mode dumps retain those values; JSON-mode serialization applies the
declared field projections without revalidating the instance.
Value-level validation preserves accepted instance identity, while typed
`Model.fromValue` refuses fields that cannot safely inhabit the typed layout.
`custom.get(Model)` never reinterprets erased raw storage as a typed pointer.
Owning runtime clones retain the concrete class and deep-copy present fields.

For dynamic attributes, `Model.mutable(arena, fields, mode)` validates constructor
fields once and returns a genuine erased mutable instance.
`Model.setField(instance, name, value)` then stores the actual unvalidated value;
`Model.deleteField(instance, name)` removes an existing field. Unknown assignment
and absent deletion refuse. Existing aliases of the instance see the mutation.
Assigned values borrow caller storage, which must outlive their use by the model.
A mutated owning clone retains displaced owned fields until model destruction,
so earlier borrowed field aliases remain valid. This retirement ledger has at
most one slot per declared field and allocates nothing during assignment or
deletion. Copies include current fields, not retired ownership bookkeeping.
Use these APIs for dynamic model behavior rather than erasing a boxed scalar
into a strongly typed `f64` field and expecting Python object identity.

The erased object boolean protocol is fallible:
`try object.custom.truthy()` propagates a refusal, such as an unvalidated Noul
whose `value` is not a bool. Strongly typed model `.truthy()` methods remain
ordinary bool-returning methods.

`Predict(Judge)` selects decision adaptation automatically. Its typed outputs
retain boolean/score/typed-choice values, confidence and model-specific
probability/level fields. Generative decisions work through the ordinary
Chat/JSON/XML LM path. Labeled task examples are incorporated into decision
instructions rather than passed to the evidence signature as ordinary demos.
Completion extras and their insertion order survive decoding.

Plain `bool` and scalar `Literal` outputs are not automatically decisions.
Explicit compatible metadata uses the existing description declaration:
`.flag = .{ .text = "Evaluate flag.", .metadata = &.{ConfiguredNoul} }`.
A matching configured Choice can similarly annotate a Literal output. These
native Annotated forms produce the primitive output while retaining the
configured decision model for evidence and criteria. Choice criteria must match
the Literal's members **including their Python types**, independently of order;
integer `1` is not boolean `True` for this check. Native string-enum fields use
the same metadata constraints and configured evidence binding. Float/Score
metadata is rejected, matching Source's refusal rather than silently accepting
it. Invalid static signature metadata is a compile-time error, whereas Source
raises during runtime TypeAdapter construction.

`dszig.types.validateAnnotated(T, metadata, arena, input)` and
`dszig.types.schemaAnnotated(T, metadata)` expose standalone validation and
schema generation with that same metadata slice. They return `error.ParseValue`
for invalid combinations before validating the input. Valid values retain the
underlying primitive or model; there is no Annotated wrapper box. Noul/Choice
metadata replaces the schema description without losing the base schema's
constraints or definitions. Score metadata has no description hook. Arbitrary
runtime Python annotations and Python's Annotated descriptor-cache identity are
not implemented.

Explicit Noul/Score/Choice class metadata activates evidence for supported
boolean and Literal outputs, including bare metadata classes. Routing still
follows the base field: a boolean uses Noul; a Literal uses a compatible
configured Choice or its own declared members. The metadata class need not be
that selected class. Fields without decision metadata remain ordinary outputs.
An independent nine-case actual Source state probe exposed 18 incorrect
selection/configuration/criteria observations before repair; native Debug and
ReleaseSafe CLIs then matched all 36 recorded fields. This is finite state
routing evidence, not Python descriptor-cache or complete pipeline equivalence.
The Annotated checkpoint passed **540/540 tests in both Debug and ReleaseSafe**;
the integrated build now passes **38/38 steps**, including two permanent
compile-refusal regressions for invalid typed Choice and float/Score signatures.
Actual RAG/bootstrap/8,192-run Parallel examples and all 687 replay requests
passed. An isolated schema-comparator mutation produced ten mismatches and
`ProofMismatch`; incomplete ordinary consumers still fail with
`UnsupportedSourceRows`, not success.

`Predict.state.decision_fields` is the mutable decision configuration, separate
from signature-field metadata. `getCriteria(arena, name)` returns an owning
copy; `setCriteria(arena, name, value)` validates before committing an owning
copy. State dump/load retains decision settings and DSPy's partial-commit
behavior when a later legacy signature restore fails. Direct
`decision_state.State.decode` consumes integer-keyed Python dictionaries for
Score distributions; the generative Predict path validates string aliases and
converts them before recording and decoding.

`decision_evidence.evidenceType(Model)` and `probabilitiesType(Model)` expose
the genuine generated evidence classes. They provide strict/lax/JSON
validation, nominal class identity, field metadata, raw attributes,
`toAliasedValue(arena)` wire projection, schemas, iteration and owning clones.
Raw probability attributes are named `option_0`, `option_1`, etc.; wire aliases
retain the actual labels. `Context.decision_evidence` can point to an initialized
`DecisionEvidence` collector (`.arena` and `.io` required). Recording takes
locked owning snapshots before model decoding. Native SystemOne validates all
BoundingBoxes first and records boxes before decisions; invalid geometry
records neither.

#### Canonical OpenAI physical requests

`lm.OpenAI.requestBody(arena, request)` accepts an owning `sdk.Request` and
returns wire bytes and adaptation records.
`completeRequest(arena, request)` executes that same request and returns an
owning `sdk.Response`; release it when finished. The SDK request's model and
configuration take precedence over the provider's native prediction defaults.
The native prediction entry point constructs a canonical request before entering
the same codec and HTTP transport.

Wire preparation selects fields before refreshing credentials, but retains
references to the selected nested schemas, tool parameters and extension values.
Serialization follows credential refresh: in-place mutations reach the wire,
while replacing a selected top-level entry does not reselect it. Parsing reads
the same current request again. This ordering is observable when credential
callbacks mutate JSON payloads.

Canonical Chat responses refuse multiple returned choices instead of silently
discarding all but the first. An empty choice list becomes an empty text part;
unknown content/tool blocks and finish reasons remain in `_lm15_unmapped`
provider metadata. The explicit all-choice `parseCompletions` helper remains
available separately.

Responses client-side stops use an SSE consumer, not buffered text truncation.
The `completeRequest` path authenticates and serializes the discarded nonstreaming
request before preparing the streaming request. A matched stop closes the unread
connection without waiting for terminal usage; absent usage remains unknown.
Text across part indexes forms one stop stream, while materialized parts retain
canonical index ordering. Final item copies complete fragments without repeating
them, and conflicting copies refuse rather than choosing a version. Complete
streams retain terminal usage and provider data; incomplete transport streams
without a terminal event refuse. The existing response-byte limit also bounds
SSE consumption and synthesized reasoning-summary separators.

Frozen Source comparisons cover 116 whole request-body/refusal cases, actual
HTTP execution, schema mutation and replacement clocks, canonical Chat choice
boundaries, and Responses stop timing, final copies, scores, generated media,
continuations and large part indexes. These are finite localhost protocol
proofs, not authenticated inference.

`OpenAI.streamRequest(backing, request, sink)` delivers typed SSE events for
Responses and Chat Completions synchronously through `OpenAI.StreamSink`.
The callback may return
`.stop` to close the connection without another event. Event data is borrowed
only for that invocation; copy anything that must outlive it. Delta part
indexes are decimal strings so large provider indexes remain exact; a null
index attaches continuation state to the message rather than a part.
Provider error frames are events; an opening, transport, or decoding failure
returns a Zig error. `.exhausted` means delivery finished, not necessarily
that a terminal event arrived. Bare terminators carry neither usage nor a
finish reason. Responses handles stops locally and emits one `.end` with
`.stop` and no usage when cut; Chat forwards stop sequences to the server.
Chat keeps the latest usage-bearing frame as end provider data, ahead of
finish-only frames. Required vLLM candidate scoring is refused before
credentials are fetched; `if_available` streams an unmeasured pick.

This direct provider call prepares a streaming request without the discarded
nonstreaming preflight used by `completeRequest`. It does not assemble a
response, cache results, or publish history. It does not add streaming to
other providers or the general LM interface. Localhost comparisons in Debug
and ReleaseSafe matched eight frozen DSPy Responses and ten Chat event
sequences, exact request bodies, paths, and authorization, plus one Chat
pre-request refusal. Both modes delivered deltas with the tail withheld and
closed the connection before the terminal frame on callback stops and
Responses client-side stop matches.

`lm.responseToEvents(backing, response, sink)` visits a completed SDK
response through the same callback, without HTTP. It emits scores and
their completeness on the first text delta, preserves image addresses and
continuation scopes, and serializes tool arguments with Python JSON
spelling. Unsupported parts and incomplete scores without a text carrier
return explicit errors after the events already delivered; a callback stop
does not inspect later parts.

`lm.materializeStream(backing, request, events)` folds up to 65,536 typed
events already supplied by the caller. It distinguishes a complete response,
a missing end, an event after the end, an unnamed tool, and a provider error.
Missing-end and unnamed-tool results can carry a partial response; an event
after the end preserves the response at the first end. Release the result
with `.release()`. Diagnostic strings borrow the input; the response is owned.
This API does not read from a transport, manage a source iterator, or run a
DSPy program.

`lm.materializeStreamSource` applies the same rules to a synchronous source.
It closes the source exactly once, even when reading, folding, or copying
diagnostics fails. An optional observer can stop before the end without
another read, returning the partial result with `stopped = true`. After an
end, one more read distinguishes a trailing event from source exhaustion.
Read failures after completion and close failures are reported separately
from the primary outcome. Keep event payloads valid until close; the returned
response and diagnostic strings no longer depend on source storage. Release
the report with `.release(backing)`. This API does not turn an HTTP push
stream into a pull iterator or run a DSPy program.

`lm.ChatStreamListener` projects interim text for one ChatAdapter wire field
from a sequence of text chunks. It uses three disjoint caller-provided buffers
and reports `BufferTooSmall` instead of allocating. Feed text deltas to
`.receive()`, then call `.finalize()` when the source ends. The result is
borrowed until the next call. A chunk containing both field markers suppresses
interim output, as in DSPy; it does not prove a cache lookup occurred. This
listener does not parse the final prediction or route chunks to predictors.

`lm.JsonStreamListener` and `lm.XmlStreamListener` also accept text chunks
and write fragments into caller-provided storage. JSON emits raw value text,
without unescaping it. It bounds nesting to 64 levels and top-level keys
to 256 bytes and does not support escaped secondary keys or JSON repair.
XML uses the declared output fields to locate literal boundaries; pass a
provider terminal chunk to `.finishChunk()` (or call `.finish()` for a
terminal without text). Nested targets emit raw text rather than parsed
children. A literal XML listener cannot skip a non-self-closing structured
predecessor. Both listeners leave final prediction parsing to the adapter.

Set `Context.stream_sink` to receive raw events during a normal native
program call. Despite the `OpenAI.StreamSink` type name, Anthropic Messages
and Gemini GenerateContent also use this event interface. The same HTTP
request emits events and assembles the completion for adapter parsing, so the
call still returns its ordinary prediction.
Cache hits return their stored completion without emitting events. On a miss,
each physical generation has its own event sequence. Returning `.stop` aborts
the active generation with `error.StreamStopped` and does not cache a partial
completion. Event payloads are borrowed only during the callback. This is
synchronous raw delivery; use `dszig.callStream` for named field routing.

Bind `dszig.stream.Listener` descriptors with `dszig.stream.Session.init`
before invoking `dszig.callStream`. An implicit binding must identify one
predictor by its declared output field; to disambiguate, provide the
predictor's state pointer. Only selected predictors request streaming.
Listeners use the adapter's prepared output names, including text fallbacks
for reasoning. A declared `Citations` listener emits native citation deltas
as JSON-list fragments and can still receive the rendered text field.
If Chat or XML parsing fails after publishing a field fragment, the call
returns the parse error instead of issuing a JSON fallback request. A parse
failure before publication can still trigger fallback.
Each listener needs disjoint fragment buffers, and XML also
needs storage for the prepared output field table. Keep the program, binding
arena and buffers alive throughout the session.

Fragments are delivered synchronously and borrowed only during the callback.
Returning `.stop` aborts the call. `allow_reuse` resets a listener for
another invocation of its predictor in the same program call. Each new
`callStream` starts with clean listener state. The returned typed prediction
is always available; `emit_prediction` reports whether the streaming caller
should also publish it, after all final fragments. A cache hit can therefore
return a prediction without any fragments. A session cannot be shared across
concurrent calls, and selected predictor generations cannot overlap. This
does not implement arbitrary custom streamable types or routed
TwoStep/native decision streaming.

Set `Context.status_sink` to observe synchronous module, adapter LM, and
tool calls. Its default provider emits DSPy's tool progress messages and
omits `finish` starts and `Completed.` results. A custom provider can inspect
borrowed inputs, outputs, and failures, or suppress any event by returning
an empty message. Status messages can coexist with routed field fragments.
They do not change the underlying result or error. `stream_status_oracle.py`
executes DSPy's `StatusStreamingCallback` and the native sink over default
and custom providers for tool, module and LM start/end events; exact message
bytes and the `finish`/`Completed.` suppressions match.

The root exports the compatibility spellings `StreamListener`,
`StreamResponse`, `StatusMessage` and `StatusMessageProvider` for these
native types. A `StatusMessage` is three borrowed segments rather than one
owned Python dataclass string; write it with `.write(writer)` to obtain the
oracle-identical bytes without a hidden allocation.

`dszig.AsyncProgram(Program)` runs a native program in a concurrent Zig
`Io` task. Start it with `.start()`, pull events with `.next()`, and call
`.cancel()` if you stop before exhaustion. With field listeners it emits
routed fragments; without them it emits raw OpenAI events. It can also emit
status messages and the typed prediction. Each event is borrowed until the
next pull or cancellation; the producer waits for that acknowledgement
instead of copying or buffering an entire transcript. Exhaustion or
cancellation joins the task. Keep the program, input backing, client,
allocator, and listener storage alive until then. The iterator has one
consumer and requires an `Io` backend that supports concurrency. It does
not run Python coroutines or expose their cancellation API.

Responses requests honor `config.extensions.openai_responses_compat`, its
`openai_compat` alias and the nested `compat` forms. Null inherits; `"auto"`
selects the dialect default. Direct empty objects win over aliases, whereas
empty nested Responses policies fall back to the generic OpenAI policy.
Invalid recognized policies refuse before credential refresh or HTTP; unknown
fields are ignored as in Source. Fifteen fresh actual Source observations match
in Debug and ReleaseSafe: eight complete SDK responses and ordered HTTP requests,
seven refusals, and all request snapshots and credential counts.

`lm.OpenAI.responses_compat` accepts a typed `lm.OpenAI.ResponsesCompat`, built
with `.init(.{ ... })`. Its twelve optional fields preserve partial policy:
null inherits, while `auto` explicitly resets to the Responses default. Bound
policy is applied before request overrides, so a null routing override retains
the bound object but an empty object replaces it. Routing and compatibility
extensions borrow graph roots; owning LM clones copy both roots together and
retain shared aliases. Native state save/restore owns its ordinary record
projection. Compatibility `extensions` remain metadata, not request-body
overrides, and the image-edit knob does not affect generation requests.

Seventeen fresh actual Source cases matched thirteen complete SDK responses,
four refusal outcomes, all thirteen ordered HTTP path/auth/body byte records,
actual request snapshots and credential counts in Debug and ReleaseSafe.
Ten of those frozen cases were also consumed through the native LM caller:
seven whole SDK responses and HTTP records plus three refusal outcomes matched.
Its unused input SDK record is not an executed SDK-request mutation clock.
The corpus includes inherited/reset/replaced controls, empty routing, constructor
versus request-policy errors, Source's nonfinite bound-routing serialization,
genuine dictionaries with non-string keys, UTF-8 tuple values and a set that
refuses during serialization after credential refresh. The allocation-free graph
writer shares Python dictionary-key encoding without loosening finite-JSON
admission. Permanent regressions check that distinction and build real request
bodies after the source arena is destroyed, preserving independent state
snapshots and shared aliases within an owning clone.

`try provider.bindResponsesPreset("LM Studio", null)` selects the Responses
dialect, binds the Ollama-compatible policy and uses LM Studio's separate root
(`http://localhost:1234/v1`). Pass a non-default URL as the second argument to
target a different deployment. Qwen, DeepSeek and Z.AI have no default Responses
root: binding them without an override refuses without changing the provider.
The exact OpenAI cloud default selects the preset's own default, as in DSPy;
it is not a fallback for missing roots. `lm.OpenAI.ResponsesCompat.preset(name)`
returns the shared partial policy without changing any endpoint.

Both Debug and ReleaseSafe matched 19 frozen DSPy metadata cases for partial
policies, available generation controls and default/explicit address handling.
A separate actual localhost run matched 20 complete SDK responses and ordered
HTTP path/auth/body byte records, two unknown-name refusals, and all request
snapshots and credential counts. It covered every canonical Responses preset,
aliases, Unicode case normalization and a request override of a bound preset.
It did not contact the default server addresses or exercise endpoint profiles.

`try provider.bindChatPreset("xai", null)` selects Chat Completions, its
default root and xAI's separate reasoning-token accounting. Qwen, Bedrock and
Bedrock Mantle require an explicit non-default root; a failed bind leaves the
previous client settings intact. To bind a custom policy, set
`lm.OpenAI.chat_compat` to a partial `lm.OpenAI.ChatCompat`. A matching
case-sensitive model prefix applies only the first matching override, using
the request's model rather than the client's fallback model. `auto` resets a
knob to the Chat default. A bound Chat policy also replaces the standalone
`chat_reasoning_usage` override. Native LM clones and state restore own the
policy's borrowed inputs. Chat does not treat request compatibility extension
keys as policy overrides.

For Azure OpenAI **v1** generation, use `lm.OpenAI.initAzure(arena, &client,
options)` with `.endpoint`, `.deployment`, and `.credential`. The endpoint
can be the Azure resource root, a gateway prefix, or the full `/openai/v1`
base. It defaults to Responses, like DSPy's Azure `model_type="auto"`.
Set `.api = .chat_completions` for Chat Completions.
The deployment name goes in the request's `model`; no legacy `api-version`
parameter or `/deployments/` path is added. Use `.credential =
.{ .api_key = key }` for a static credential: opaque subscription keys use
`api-key`, while JWT-shaped and `ya29.` token strings use `Authorization: Bearer …`.
Use `.credential = .{ .entra = provider }` to supply or refresh a bearer
token on each attempt. Keep the startup arena and borrowed
credentials alive while the LM is in use. Do not rebind a credential-bearing
LM to another host. Entra credential discovery and Azure management endpoints
are not included.

`completeRequest` uses MAP-14 candidate scoring on Chat policies that declare
`logprob_token_ids` (including vLLM) when `probabilities` is `required` or
`if_available` and a JSON schema declares measurable judgments. It tokenizes
the conversation and candidate answers with the server’s chat template, then
scores their shared prefixes in one Completions request. Ordinary properties
and box judgments still come from structured generation. If the server omits
requested token scores, `required` fails; `if_available` can fall back to
strict structured generation when the adaptation policy permits it. Tool
execution, stored-cache resources and unsupported privacy or billing controls
are refused before credentials or HTTP are used. The explicit score-prompt
array is capped at 16 MiB.

A localhost comparison against 14 frozen DSPy scoring cases matched all three
complete SDK responses, 11 refusal outcomes, 64 ordered HTTP path/auth/body
records, and all 68 credential calls in both Debug and ReleaseSafe.

Debug and ReleaseSafe matched 27 frozen DSPy preset cases, including 20
model-specific resolutions. A separate localhost comparison matched 46
complete SDK responses and byte-exact HTTP path/auth/body records, one
unknown-name refusal, and all request snapshots and credential counts.
This did not contact hosted servers or authenticate to the homelab.

The canonical Chat wire builder also implements client-side tool exclusion and
allowlists for servers that ignore forced choices, recorded JSON-schema
dropping, whole-reasoning-dial dropping before subfield adaptations, nearest
effort clamping with lower-level tie breaking, first-declared-level substitution
for reasoning off, and Groq reasoning visibility. A separate 29-row actual
Source corpus matched 20 complete wire bodies and ordered published adaptation
lists, nine acceptance/refusal outcomes, and request-state outcomes in both
native modes. This is a direct wire-builder comparison, not a whole-response or
native HTTP execution proof for bound presets; those presets are not exposed
yet. Canonical SDK request record import separately preserves legacy reasoning
defaults, budget aliases and off normalization without weakening genuine typed
constructor validation.

The flattened native caller now replays multiple no-summary reasoning states
as separate canonical thinking parts instead of silently sending only the first
opaque state. A nonempty flattened summary with multiple states still refuses:
the flattened representation cannot identify which state owns that summary.
Three fresh two-turn Source comparisons matched both complete SDK responses and
all six ordered HTTP requests in Debug and ReleaseSafe, including absent
summaries, empty summaries and a single summarized state.

`lm.TypeSafe` / `TypeSafe` uses the existing bounded native HTTP transport for
`POST /v1/systemone`. Both physical entry points now take an actual canonical
SDK request: `requestBody(arena, request)` returns wire bytes, header selection
and adaptation records;
`completeRequest(arena, request)` returns the actual owning SDK response.
Release that response when finished; its allocator and any retained payload
backing allocators must outlive it. The native prediction LM constructs its SDK
request **before** entering the same codec/transport/parser, rather than
reconstructing a request after legacy execution. Native decision state,
questions and schema still survive recording/replay/cache wrappers, and decision
calls forward the same explicit tracker and accounting-error capture. OpenAI
still refuses direct native decision requests rather than silently dropping them.

For a public call, `LM.callCanonicalResult(arena, io, request, options)` sends
one SDK request through `CachedLM` and the normal usage and pricing finalizer.
The configured model must match `request.fields.model`. Local media is frozen
before cache lookup with an explicit file-size limit, and the engine uses the
request's own config without applying prediction defaults. `use_cache = false`
bypasses `CachedLM`; `rollout_id` separates otherwise identical calls. The
existing backing-allocator rule applies to response payloads retained by the
cache. OpenAI and TypeSafe support this entry point; custom engines can provide
`LM.VTable.complete_canonical`. The legacy `RecordingLM` transcript does not
encode SDK requests and rejects these calls before generation.

Set `CanonicalCall.history` to a `lm.public_history.Capture` to record successful
canonical calls, including cache hits, after usage accounting. Initialize the
global owner with 10,000 pointer slots and supply client and module owners
with enough slots for `owner_limit`. Each owner retains the same entry, with
the base request, the ordered `Entry.responses`, and shared output and usage
graphs. A zero owner limit skips the client and
modules; a null capture disables recording altogether. Lowering a limit
evicts one old entry per insertion, and repeated module owners are processed
in order. Retain an entry before eviction if you need to use it afterward.
Keep all backing allocators alive for as long as references survive and
synchronize owner access and graph mutations externally. Timestamps use the
injected real clock and display in UTC without a zone suffix; UUIDs use its
secure randomness API. This option does not record legacy adapter calls.
Use `Entry.setAnnotation`, `annotation`, and `removeAnnotation` to share
caller-added fields across the same history entry. An entry supports up to
64 annotation keys of at most 256 bytes each. Keys are copied; values with
owned payloads are retained, and borrowed values are cloned. An annotation
lookup borrows the value until replacement, removal, or entry release.
Annotations do not replace typed history fields or populate Python `kwargs`.

`LM.callPromptResult(arena, io, prompt, options)` takes UTF-8 text and a
normalized SDK `Config`. It sends one user message per candidate, up to
`LM.PromptCall.max_candidates`, adding the zero-based candidate index to a
non-null seed. Cache entries distinguish candidate counts, and one history
entry retains the original prompt and all ordered responses. The returned
`CallResult.outputs` and the history entry share the same mutable output list.
Supply the resolved generation config explicitly, or use
`LM.callPromptOptionsResult(arena, io, prompt, &options, execution)` to merge
`LM.PromptOptions.defaults` and `.overrides` JSON objects. This second API uses
generic Chat generation spellings (and integer `logprobs` for `.text`), replaces
aliases as a group, and treats null overrides as removing defaults. Connection
settings belong on the LM; caching and rollout identity belong in `execution`.
Provider-specific ingress dialects, Python model classes as schemas, and dynamic
`kwargs` history are not supported by this API. For provider-specific options,
pass a normalized SDK `Config` or `Request` instead.

The canonical TypeSafe codec derives questions from judgment schemas, preserving
instructions, choice descriptions and ordered-level fallback labels. State is
one user text/data part, or an ordered mixture containing images. Inline/local
PNG and JPEG images become named `assets`; image and box requests send the
experimental header. Local reads have an inclusive, configurable `max_media_bytes`
bound (16 MiB by default), unlike Source's unbounded reads. System prompts,
conversation, unsupported media, tools and multiple-response extensions refuse.
Extensions overwrite derived payload fields in order, and header selection uses
the final payload, including Source's assets/box short-circuit behavior.

Dropped configuration knobs and defaulted question descriptions produce canonical
adaptation records. `adaptations = .note` exposes them, `.silent` preserves wire
behavior while hiding them on responses, and `.refuse` rejects dropped controls
before HTTP but allows defaults. Model fallback uses the canonical request model,
not the native prediction binding; response usage, raw answers and the actual
request-ID header are retained.

Both native modes matched **32 frozen Source wire observations**: 15 complete
successful bodies/header decisions/adaptation lists and 17 accept/refuse outcomes.
Errors remain native `LMFailure`, not identical Python exception classes. Actual
localhost HTTP also exercised both SDK and native prediction paths: five requests
per mode matched the corresponding conserved/new Source bodies. Fresh Source
image calls verify note/silent behavior and unchanged caller records; a separate
complete call matches the full SDK record, including raw provider data and all
15 adaptation records (14 dropped controls and one defaulted description).
A further actual Source credential callback changes a boolean schema to a choice
after the old questions have been serialized. Native execution first failed on
the stale schema, then matched the complete Source response, mutated caller
record, credential-call count and original wire bytes in both modes. Response
parsing now rereads the actual SDK request rather than retaining a build-time
schema snapshot; it recognizes the current judgments without repeating admission
rules. Permanent regressions cover that parser/admission distinction and the
inclusive local-image byte cap without changing the caller's request.
These are finite protocol proofs, not authenticated
TypeSafe inference or the complete provider SDK. Public LM/history integration,
asynchronous execution and streaming remain unfinished.

The frozen independent DSPy 3.5 source receipt contains **15,218 actual rows
and 17 model definitions**. Both consumers were re-run in native Debug and
ReleaseSafe after SDK metadata and canonical Prediction integration, without
rerunning Source. The model consumer now observes singleton and genuine boxed
builtin identity where the runtime exposes it. The pipeline consumer supplies
metadata from the actual recorded SDK responses, not expected prediction usage.
These separate consumers report finite coverage; their entries/observations
must not be added together:

| Independent consumer | Fully supported entries | Unsupported entries | Unconsumed entries | Compared observations | Mismatches |
|---|---:|---:|---:|---:|---:|
| Decision models and views | 9,114 | 0 | 6,121 | 95,462 | 0 |
| Evidence/state/Predict pipeline | 2,095 | 285 | 12,838 | 18,154 | 0 |

Both consumers deliberately **exit nonzero for incomplete coverage**.
Partially compared unsupported rows contribute observations, not a claim that
their entire operation is supported. Six candidate-client rollout observations
are unobserved: the source engine receipt does not capture those client-only
options. The native catalogue now includes all 17 declarations, including the
three simple subclasses, and consumers reconstruct genuine Decimal and
bytearray inputs rather than JSON lookalikes. Unvalidated model construction
now preserves raw state without unsafe typed casts. The current model ledger
has zero unsupported observations and 8,087 unconsumed observations. Native
identity checks include `None`/bool singletons, genuine Decimal/bytes/bytearray
boxes, and independently observable copied evidence; erased int/string object
identity is still not inferred from equality. The source oracle explicitly
guards dictionary inputs before its value-identity check: parsing a raw JSON
string does not turn that original input into a dictionary. All 304
Annotated validation rows were exercised (322 acceptance/result observations),
as were all 16 schema rows (26 comparisons). Six schema-error exception-identity
observations remain unconsumed; native errors are not Python exception objects.
The actual Source descriptor for the reordered Choice case already has the
original member order because of Python's Annotated cache; the native regression
separately verifies order-independent typed-set compatibility. The earlier
unconsumed-row counter did not separately budget 17 newly compared
acceptance/result observations, so historical observation totals are not a
conservation ledger. The current model ledger retains all 103,549 budgeted
observations, compared or explicitly unconsumed.

The pipeline separately checks 42 native invariants; first-row value/class
equality is **not** counted as Source's stronger object-identity observation.
Canonical usage is read from the real Prediction, and SDK response ID, model,
finish reason and sparse usage are checked through actual recording. Source
history usage/model values can be compared to those retained SDK facts and the
configured LM getter. `lm.sdk.Request.historyMessages(allocator)` provides the
canonical display projection: text-only messages join with newlines, structured
parts retain their mutable graph payloads, and local file paths are not read.
The returned payload owns its display headers and must be freed by the caller.
In Debug and ReleaseSafe it matched three frozen DSPy display records, including
a mutation of a shared data part after the display was created.
This does not implement Python's public history publication, owner retention, or
cost/pricing/model-type entries. The separate advisory physical-request billing
API does not turn those incomplete pipeline rows into matches.
Dynamic Completions, Python Prediction class
identity, private adapter entrypoints, warnings and async/streaming remain gaps.
Isolated observation-corruption controls were compiled and executed in both
modes: boxed identity, singleton identity, SDK usage loss and Prediction usage
loss each produced actual mismatches and a nonzero mismatch exit, not merely
the normal incomplete-coverage exit. Source bytes were unchanged.

`adapter.formatFieldContent(arena, field, input)` implements the canonical
`format_field_value(..., assume_text=False)` text block. It uses the existing
field serializer, with both the returned dictionary and rendered text owned by
the supplied arena. Pass the result directly to `adapter.Content.parts`; no
second custom-value representation is introduced. All six frozen formatting
rows now consume all 36 observations, including the text-block view and the
distinction between a genuine model and a lookalike dictionary. Erasing the
observed block text in an isolated consumer produced six real mismatches in
each native mode. These replace six previously unconsumed observations, not
additional Source execution or a larger observation budget.

A separate Debug/ReleaseSafe native CLI exercised owned text after input
mutation, content cloning, SDK projection, actual Chat/Responses request-body
serialization for user and assistant roles, and rendering/container allocation
refusal with fixed-capacity caller storage. It made no network requests.
The role-policy regression and complete native gates passed: 574/574 tests
and 38/38 build steps per mode, plus all 687 replay requests. Fixed-capacity
smoke storage does not establish whole-runtime startup-only allocation.

Scalar-only genuine decisions now stream through the existing JSON writer
without allocating a temporary model dictionary. Eligibility inspects the
actual decision fields; nested containers and custom values keep the
materialized serializer, preserving whole-object string fallback rather than
emitting partial JSON. Two newly observed Source formatting boundaries used
genuine invalid-UTF-8 bytearrays directly and inside a list. Both native modes
matched both results; bypassing materialization produced two actual mismatches
in each mode. These are separate observations, not a rerun of the frozen
15,218-row corpus.

A ReleaseSafe native microbenchmark used runtime input `0.5`, seven alternating
samples of 100,000 Score renders per path, fixed caller scratch storage and
matching output checksums. The table reports median elapsed time and the
scratch high-water mark **per render**, not total process memory:

| Scalar Score rendering path | Scratch bytes per render | Time for 100,000 renders (ms) |
|---|---:|---:|
| Materialized projection | 608 | 29.72 |
| Scalar streaming | 0 | 22.86 |

This is one rendering boundary, not general DSPy throughput or whole-runtime
allocation freedom. The independent frozen model and pipeline consumers were
recompiled and executed in both modes after this change; their counters above
were unchanged, including explicit nonzero incomplete-coverage exits.

All five frozen assignment/deletion scenarios exercised
real native mutable operations:
110 observations matched, with five missing-argument views still unconsumed.
Python type-object reflection, mutable runtime class construction, broader scalar
identity/reflection operations and other unconsumed operations remain explicit
gaps. An independent focused Source probe and native
Debug/ReleaseSafe consumers additionally matched all 24 XML prompt structures
and routing decisions across direct, optional, list and optional-list-item
annotations of the three roots and three subclasses. A separate eight-case
Source probe matched 40 exact raw str/repr/Python-dump/JSON observations in each
mode. It exposed and verified the repair for Score's Python-string key fallback
versus Choice's JSON-key spelling; Python serialization warnings remain
unobserved. ScriptedLM now refuses non-JSON provider data at response
construction, before adapter decoding or evidence recording; this is not a
complete SDK response-object API. Bare Score/Choice evidence refusal also
differs in failure timing:
native compile-time rejection versus Python runtime rejection. These results
do not establish complete decision-model or DSPy equivalence.

A focused actual-source/native smoke reproduced seven mismatches in 15 Choice
weight cases before repair and zero afterward, including adjacent integers above
`2^53`/`2^100` and integer `0 * 10^400` versus float `0.0 * 10^400` overflow.
Another 13 actual Python products and 14 numeric comparisons exercise the shared
exact-integer arithmetic. A real localhost TypeSafe HTTP/Predict smoke matched
all three request bodies **byte-for-byte** against the actual SDK provider,
including route, fixture authorization, JSON and experimental box headers.
Typed valid output, geometry refusal before evidence recording and boolean
probability refusal were exercised. This is HTTP/codec/prediction evidence,
**not authenticated homelab inference**.

Both current decision consumers produced the same counts in Debug and
ReleaseSafe, including the deliberate incomplete-coverage failures. The raw
model and fallible-boolean changes passed pinned **525/525 tests and 36/36 build
steps in each mode**, actual RAG/bootstrap and 8,192-run Parallel examples,
plus the complete 687-request native replay. A separate opaque-layout smoke
reproduced incorrect equality before repair and safe bidirectional equality
afterward, without permitting typed extraction. An isolated old-XML-routing control failed on the
actual `SubNoul` prompt instead of passing the new surface comparison.
The older bytearray checkpoint additionally ran the independent Python
fixture/artifact/reference gate and unchanged Unicode/DPR regeneration;
those Python gates were not rerun for these native class changes.

### Citations and provider references

`Citations.Citation` and `Citations` are genuine native model types, not aliases
for dictionaries. They retain typed validation, raw/model serialization,
Python-style display, equality, truthiness, iteration and owning clones.
`Citations` supports negative indexing and slicing; slices borrow their Citation
elements. `fromDictList` is a separate iterable constructor, not the annotation
validator. An owning clone copies nested fields and survives the original arena;
borrowed iterator values do not recreate Python garbage-collector lifetimes.

LM completions carry canonical `inference.CitationPart` references independently
of their text, tools and reasoning. Recording, replay and caching retain them.
Responses annotation extraction follows the actual SDK's text/title/URL
fallbacks and Unicode-code-point spans, including Python integer conversion.
The pinned Chat Completions reader ignores message annotations; it does not
share Responses extraction. Chat text blocks and reasoning/refusal parts retain
their actual nullable-text behavior and canonical tool-ID indices.

After normal adapter parsing, nonempty canonical references replace an exact
direct `Citations` output. They do not repair invalid text, bypass parsing or
override optional/container annotations. Citation fields remain in prompts.
Generated JSON response schemas undergo the separate DSPy request-builder
closure step; caller-supplied raw response-format dictionaries remain untouched.

Independent installed-source oracles and native executables matched:

- **10,484 observations across 1,572 citation model/protocol/schema/adapter/Predict
  rows**, including exact prompts and complete generated request bodies;
- **143 provider cases**, comparing acceptance, nullable text, reasoning,
  citation fields and decoded tool calls;
- **175 generated-request schema cases**, including nonmutation, nullable
  defaults, nested unions and source-specific reference resolution.

The model consumer deliberately exits nonzero for **150 unsupported input rows**
requiring genuine Decimal, bytearray or dynamic subclass/lookalike-model types.
Provider stream readers/events, LiteLLM-specific SDK views, listener scheduling
and streamify cases are also unconsumed by this model proof. Those rows are
retained, not converted to fake dictionaries or counted as matches. Python
exception classes/messages, arbitrary mutable aliases and all Python class
operations are not identical.

Actual `zig build live -- --smoke` runs through localhost Responses and Chat
HTTP returned answer `4`. The recording retained canonical Responses references
and omitted Chat annotations exactly as the pinned reader does. This is real
HTTP/codec/CLI evidence, **not authenticated homelab inference**.

All three differential consumers produced the same comparison results in Debug
and ReleaseSafe, including the explicit unsupported-row failure. The pinned
344-test/28-step Debug and ReleaseSafe gates, actual RAG/bootstrap, 687-request
replay and independent Python fixture/artifact/reference gate also passed.

