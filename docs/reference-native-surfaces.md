# Native surface behavior reference

Detailed behavior contracts for the native LM bindings, training jobs, optimizers,
callbacks, parallel composition and evaluation campaigns.

## Native LM bindings and program state

`Predict.state.lm` is an optional borrowed LM handle. A predictor selects an
explicit `Context.lm_override`, then its own binding, then `Context.lm`.
Set `lm_override_present = true` with a null override to bypass the binding
and select the context fallback, matching DSPy's explicit `lm=None`.
A bound predictor does not require a context fallback; an entirely unconfigured
call returns `error.NoLM`. Capability selection, JSON fallback, native decisions
and candidate fanout all use the selected handle.

`predict.setLM(arena, &program, model)` binds every discovered predictor;
passing null clears the bindings. `predict.getLM` returns the unique borrowed
handle, or null if every predictor is unbound. Mixed bound/unbound predictors,
distinct LM identities, and modules without predictors return `error.MultipleLMs`.
Program value copies retain model identity without owning the model.
`PredictState.reset` and `predict.resetPredictors` clear both demos and bindings.
When calling `PredictState.call` or `callMany` with a record, omitted input
fields use their declared signature defaults in the prompt and trace. An
explicit `null` stays `null`; the caller's record is not modified.
Typed programs run from an `Example` also use declared input defaults for
omitted arguments. Fields not marked as inputs are not passed to the program,
even if a label has the same name as an input.

When `Context.trace` is set, `Context.max_trace_size` (default 10,000)
controls predictor appends. A successful call at or above the limit removes
one oldest entry before recording the new entry. A nonpositive limit leaves
the trace unchanged. This applies to predictor calls inside optimizers as
well, but not to explicit appends or winner-trace merges. It limits retained
step headers, not the memory already allocated in the trace arena.
A per-call `_trace` entry in a dynamic predictor input record is evaluated after
successful inference. A falsey value skips the append; a truthy value allows it
but is omitted from the stored inputs. The caller's input record is unchanged.

Set `Context.demos_override` on an individual predictor call to replace its
stored demonstrations without changing the program. Use `&.{}` for a zero-shot
call or `null` to use the stored demonstrations. In a composed program, pass
the override only to the child calls that should receive it.

For DSPy-style predictor configuration, set `predictor.state.config` to a
borrowed, immutable `PredictConfig`. Its supplied fields override
`Context.lm_options`. Set `Context.predict_config` on an individual call to
override selected fields again, without modifying the predictor. An omitted
field inherits; for nullable fields use a typed null (e.g.
`@as(?dszig.Value, null)` for `rollout_id`) to clear an inherited setting.
Configuration lives in the program definition and is not included in
state-only snapshots.

Set `PredictConfig.cache = false` to bypass both lookup and storage in an
installed `CachedLM`, for a stored predictor or a single call. Set it to `true`
to use that cache, or to `@as(?bool, null)` to clear an inherited override.
The bypass does not replace an existing entry or change request identity.
This controls the native response cache, not the provider's prompt cache, and
does not install caching on an uncached LM.

Verification: pinned DSPy 3.5.1 `Predict` with a local counting engine
confirmed that bypass skips lookup and storage, and that a per-call `true`
or explicit null can supersede a stored `false`. The native public
`Predict.call` smoke returned `original`, `fresh`, `original` from two
physical calls. The retained regressions cover precedence, cache preservation,
and ReAnchor's refusal when caching is required. Debug and ReleaseSafe each
passed 864 tests and 40 build steps; strict replay consumed all 687 requests
across eight adapter cases and nine pipelines. Formatting passed. No local
blocker remained; the full Python reference gate and authenticated inference
were not rerun for this client-side change.

Set `PredictConfig.max_tokens` to cap generated output for a stored predictor
or a single call. The per-call setting overrides the stored predictor, then
`Context.lm_options.max_tokens`, then the provider default. Omit the setting to
inherit; use `@as(?u32, null)` to remove the configured cap for that request.
OpenAI sends the effective cap as `max_completion_tokens` for Chat Completions
and `max_output_tokens` for Responses under the default wire policies. The
override participates in cache and replay identity. It is not a total context
limit, and TypeSafe decision calls reject it.

Verification: pinned DSPy 3.5.1 `Predict` sent caps of 24, 48, no cap, and
96 on each OpenAI endpoint over loopback. The retained native regression
checks the same cases plus a context cap, cache hits for each distinct
setting, and out-of-order replay after option metadata round-trip. A standalone
native `Predict` sent 24 on its overridden call and 96 on the next call.
`zig build live -- --smoke` also passed over loopback without an override.
Formatting passed. Debug passed all 40 build steps, with all 89 behavior
tests rerun and 776 other passing results reused; ReleaseSafe passed all 865
tests and 40 steps. Strict replay matched all 687 requests across eight adapter
cases and nine pipelines. No local blocker remains. The full Python reference
gate, other providers' token-cap wire behavior, and authenticated inference
were not checked for this change.

Set `PredictConfig.stop = &.{"STOP"}` to stop generation for a stored predictor
or a single call. A per-call list replaces the stored list, which otherwise
overrides `Context.lm_options.stop`. Omit the setting to inherit or use
`.stop = &.{}` to disable inherited stops. The effective list participates in
cache and replay identity, including its order. TypeSafe decision calls reject
nonempty stop lists.

OpenAI Chat sends the list as `stop`. OpenAI Responses instead streams and
closes the connection at the first match, including a match split across
deltas. A cut does not report terminal usage, and closing the connection does
not guarantee that the provider stops generating or billing.

Verification: pinned DSPy 3.5.1 `Predict` confirmed per-call, stored, cleared
and LM-default stop lists with a local engine; its vendored OpenAI codecs
establish the wire behavior. A standalone native typed `Predict` passed over
loopback in Debug and ReleaseSafe: Chat received both sequences in order,
and Responses returned the typed answer and closed the connection before the
peer sent any terminal frame. Retained regressions cover precedence, cleared
stops, cache separation, out-of-order replay, and token-score coverage on a
Responses cut. Formatting passed. Debug and ReleaseSafe each passed all 866
tests and 40 build steps; strict replay consumed all 687 requests across eight
adapter cases and nine pipelines. No local blocker remains. The full Python
reference gate, other providers' wire behavior, and authenticated inference
were not run for this change.

Set `PredictConfig.top_p` for nucleus sampling. A per-call setting overrides
the stored predictor setting, which overrides `Context.lm_options.top_p`.
Omit it to inherit or use `.top_p = @as(?f64, null)` to leave sampling
unspecified on that request. OpenAI Chat Completions and Responses send
`top_p` when set, including `0`; the canonical generation config accepts
the inclusive range `[0, 1]`. The effective value participates in response
cache and replay matching. Typed TypeSafe decision calls reject it.

Verification: pinned DSPy 3.5.1 `Predict` sent `0`, `0.5`, no field, `0.75`,
and `1` on each OpenAI endpoint over loopback and rejected `1.1` and NaN
before HTTP. A standalone native typed `Predict.call` confirmed call
override, stored value, explicit clearing, and pre-HTTP refusal of both
invalid values on both endpoints. The retained loopback regression also
checks context inheritance, the upper endpoint, cache separation, and
out-of-order replay after metadata round-trip. Formatting passed. Debug and
ReleaseSafe each passed 866 tests and all 40 steps; native and pinned Python
replay each consumed all 687 deterministic requests. No local blocker remains.
Other providers' wire behavior, authenticated inference, and the full
Python reference gate were not checked for this change.

Set `PredictConfig.seed = .{ .integer = 42 }` for best-effort seeded sampling.
A per-call seed overrides the stored predictor seed, which overrides
`Context.lm_options.seed`. Omit the setting to inherit, or set
`.seed = @as(dszig.Value, .null)` to clear it. Integral floats normalize to
integers; booleans and fractional floats are rejected. Candidate fanout uses
`seed + candidate index` without narrowing to `i64`; the effective seed is
part of the cache and replay identity. Native TypeSafe decision calls reject
a non-null seed.

OpenAI Chat Completions sends the seed, including zero. OpenAI Responses has
no seed field: it drops the seed under the normal adaptation policy, and
refuses the request under `.refuse`. Even where supported, a seed does not
guarantee repeatable hosted outputs.

Verification: pinned DSPy 3.5.1 `Predict` and the retained native typed
`Predict.call` regression exercised eight physical loopback requests per
endpoint. They covered override precedence, clearing, zero, a negative seed,
candidate fanout across the `i64` boundary, Responses drop records, and
rejection of boolean and fractional seeds. The native regression also checks
cache separation and out-of-order replay after JSON metadata round-trip. A
standalone typed consumer confirmed candidate order, clearing, and strict
Responses refusal without an HTTP request. Formatting passed; Debug and
ReleaseSafe each passed all 867 tests and 40 build steps. Native and pinned
Python replay each consumed all 687 deterministic requests. No local blocker
remains. Other providers' seed behavior, authenticated inference, and the
full Python fixture-regeneration gate were not checked.

Set `PredictConfig.frequency_penalty` and `PredictConfig.presence_penalty`
independently to control repetition. Values must be finite and in `[-2, 2]`.
For each penalty, the per-call setting overrides the stored predictor setting,
which overrides `Context.lm_options`. Omit a setting to inherit it, or pass
`@as(?f64, null)` to clear it. Zero is an explicit setting. Both penalties
participate in cache and replay identity.

OpenAI Chat Completions forwards both penalties. OpenAI Responses omits them
and records a drop for each supplied penalty by default; `.refuse` rejects
such a request. Native TypeSafe decision predictions reject non-null penalties.

Verification: pinned DSPy 3.5.1 and a standalone native typed consumer matched
eight loopback requests across both OpenAI dialects. The retained typed
`Predict.call` regression additionally checks each penalty independently for
cache separation, out-of-order replay after JSON metadata round-trip, drop
records, strict Responses refusal, and rejection of invalid numbers.
Debug and ReleaseSafe each passed all 868 tests and 40 build steps. Native
and pinned Python replay each consumed all 687 deterministic requests.
No local blockers remain. This change was not checked against authenticated
providers or non-OpenAI wire endpoints; the full fixture-regeneration gate
was not run.

Set `PredictConfig.top_k = .{ .integer = 40 }` to limit sampling to the top
40 candidates. The per-call setting overrides the stored predictor setting,
which overrides `Context.lm_options.top_k`. Omit it to inherit, or set
`.top_k = @as(dszig.Value, .null)` to clear it. The cutoff must be a positive
integer; integral floats normalize to integers and booleans are rejected.
The effective cutoff participates in cache and replay identity.

Native Anthropic Messages sends `top_k`; Gemini GenerateContent sends
`generationConfig.topK`. Both OpenAI dialects omit it and record a drop
by default, or reject the request under `.refuse`. Native TypeSafe decision
predictions reject a non-null cutoff.

Verification: pinned DSPy 3.5.1 and the retained native typed `Predict.call`
regression exercised five loopback requests per dialect, covering precedence,
clearing, integral floats, integers beyond `i64`, invalid values, and OpenAI
drop/refuse behavior. The native regression also verifies cache separation
and reverse-order replay after a JSON metadata round trip. A standalone typed
consumer that previously failed to compile sent `top_k: 7` to `/v1/messages`
and parsed the answer. Formatting passed; Debug and ReleaseSafe each passed
869 tests and 40 build steps. Native and pinned Python replay each consumed
all 687 deterministic requests. No local blockers remain. Authenticated
inference and the full fixture-regeneration gate were not run.

Set `PredictConfig.store = false` to request that the provider not store a
retrievable response. The per-call setting overrides the stored predictor
setting, which overrides `Context.lm_options.store`. Omit it to inherit, or
set `.store = @as(?bool, null)` to clear it and leave the provider default.
OpenAI Chat Completions, OpenAI Responses, and Gemini GenerateContent send
explicit `false` and `true` as JSON booleans and omit an unset value.
Anthropic Messages has no retrievable response object, so it omits the wire
field. Its default `.note` policy reports `false` as `satisfied` and `true`
as `dropped`; `.refuse` rejects `true` before transport and accepts `false`.
Native TypeSafe decision predictions reject an explicit `store` setting.

This setting is not a guarantee about provider logging or data retention.
It does not disable the local `cache` or recording; the effective `store`
value participates in cache and replay identity.

Verification: pinned DSPy 3.5.1 and a standalone typed Zig consumer matched
eight loopback requests across both OpenAI dialects, covering context and
predictor defaults, explicit clearing, and a per-call `false` overriding a
stored `true`. The retained typed regression also checks cache separation
and reverse-order replay after a JSON metadata round trip. Formatting passed;
Debug and ReleaseSafe each passed 870 tests and 40 build steps. Native and
pinned Python replay each consumed all 687 deterministic requests. No local
blockers remained in that OpenAI slice. Provider-side retention,
authenticated inference, and full fixture regeneration were not checked.

Set `PredictConfig.user_id` to a nonempty, opaque identifier for end-user
attribution. The per-call value overrides the stored predictor value, which
overrides `Context.lm_options.user_id`. Omit the setting to inherit it, or
pass `@as(?[]const u8, null)` to clear it. The effective identifier separates
local cache entries and is retained in recorded request metadata, so use a
pseudonymous identifier rather than an email address or other personal data.

OpenAI Chat Completions sends `user` by default (or the field selected by
Chat compatibility policy), OpenAI Responses sends `safety_identifier`, and
Anthropic Messages sends `metadata.user_id`. Gemini GenerateContent omits
the identifier and records a drop by default; `.refuse` rejects the request.
Native TypeSafe decision predictions reject a non-null identifier.

Verification: pinned DSPy 3.5.1 provider calls established the wire mapping,
omission and Gemini adaptation behavior over loopback HTTP. The retained
native typed `Predict.call` regression covers five provider configurations,
override precedence, explicit clearing, empty-identifier rejection, Gemini
drop/refusal, cache separation, and reverse-order replay after a JSON metadata
round trip. A standalone typed consumer sent `safety_identifier` to a
loopback Responses endpoint and parsed its answer. Formatting passed; Debug
and ReleaseSafe each passed all 871 tests and 40 build steps. Native and pinned
Python replay each consumed all 687 deterministic requests. No local blocker
remains; authenticated provider behavior and full fixture regeneration were
not checked.

Set `PredictConfig.service_tier = "priority"` to request a provider service
tier. The per-call setting overrides the stored predictor setting, which
overrides `Context.lm_options.service_tier`. Omit it to inherit, or pass
`@as(?[]const u8, null)` to clear it. Tier names are nonempty,
provider-defined strings, not a native enum. The effective tier separates
cache entries and is retained in replay metadata. When pricing is enabled,
the requested tier is a fallback if the response does not report the served tier.

Both OpenAI dialects and Anthropic Messages send `service_tier`; Gemini
GenerateContent sends top-level `serviceTier`. TypeSafe System One omits it
and records a drop by default, or refuses it before transport under `.refuse`.

Verification: pinned DSPy 3.5.1 and the retained native typed regression each
exercised 20 loopback requests across those five paths. The native regression
also verifies override precedence, explicit clearing, empty-string rejection,
cache separation, reverse-order replay after a JSON metadata round trip, and
served-versus-requested pricing precedence. A standalone typed executable sent
`service_tier: "priority"` to a loopback Responses endpoint and parsed the
answer. Formatting passed; Debug and ReleaseSafe each passed all 872 tests and
40 build steps. Native and pinned Python replay each consumed all 687
deterministic requests. No local blocker remains. Hosted tier availability
and billing were not checked, and the full fixture-regeneration gate was not run.

The buffered Anthropic/Gemini `PredictConfig.store` check matched pinned
DSPy 3.5.0 across seven loopback POSTs and a pre-transport Anthropic refusal.
The retained typed `Predict.call` regression covers Gemini's explicit
`false`, `true`, and omission, Anthropic's `satisfied` and `dropped` records,
and a per-call `false` overriding stored `true` under Anthropic `.refuse`.
It also checks distinct cache and replay entries even when Anthropic sends
the same wire body. No provider behavior change was needed. The focused test
and formatting check passed. Debug and ReleaseSafe each passed all 40 build
steps, with 96 behavior tests rerun in each mode and other test targets reused
from cache. No local blocker remains; hosted retention was not tested, and
the offline fixture-regeneration gate was not rerun.

Anthropic SSE verification: pinned DSPy 3.5.1 and the retained native typed
`Predict.call` regression each exercised five loopback POSTs and one refusal
before transport. All successful POSTs set `stream: true` and omit `store`.
The stream start publishes `satisfied` for `false` and `dropped` for `true`
under `.note`; explicit clearing and `.silent` leave the adaptation list
empty. Under `.refuse`, `true` emits no events and does not reach header
preparation; a per-call `false` overrides stored `true`, publishes `satisfied`,
and returns the typed answer. A standalone native consumer confirmed the
strict-policy pair with exactly one POST. No runtime change was needed.

Formatting passed. Debug and ReleaseSafe each passed all 40 build steps and
97 behavior tests, with the other test targets reused from cache. The first
ReleaseSafe run failed the existing output-cap/nucleus-sampling test without
diagnostic output; it passed on rerun, and the cause is unresolved. No local
blocker remains for this slice. Hosted retention and fixture regeneration were
not checked. Next, verify that typed streaming sends `false`, `true`, and
omission on OpenAI and Gemini; this slice covers only Anthropic SSE.

For OpenAI inference, set `Context.lm_options.prediction` to the predicted-output
object. A record-based `Predict` call also moves a `prediction` argument with
`type: "content"` and a `content` key into the LM options, overriding an
explicit hint. The argument is removed before signature defaults are applied and
is not recorded as a trace input. Other values named `prediction` remain
ordinary inputs. The hint participates in cache and replay identity; whether
the hosted model accepts it depends on the endpoint and model.

Program save/dump now stores a bound LM's configuration rather than silently
writing null. `lm.OpenAI` supports native configuration persistence, including
its API, model, capability flags, generation token limit, response bound, retries
and timeouts, plus `finetuning_model`, `train_kwargs` and `launch_kwargs`.
Nested training/launch options are JSON objects owned by the startup load arena.
The native class discriminator and transport settings are **not
Python LM-state interchange**. API keys, HTTP clients, trust stores and header
providers are never serialized. Custom engines must provide `LM.VTable.dump_state`
and an application-owned `LM.StateLoader`; inference-only scripted, replay, cache
and recording handles do not automatically gain persistence.

The public handle's `model_type` is persisted separately from the provider's
wire `api`: restoring text/chat output semantics must not switch a Responses
endpoint. Four new frozen Source dump/reconstruction observations (`auto`,
`chat`, `text`, `responses`) matched native program save/load in Debug and
ReleaseSafe, with Responses request generation unchanged in every case. The
Source BaseLM reconstruction used explicit custom-class trust; native loading
does not import Source classes. The existing native lifetime regression also
checks that a text-mode handle survives both trusted and sanitized restoration
after the source arena is destroyed.

Custom `LM.StateLoader` implementations provide `ptr` and `restore_engine`;
call `loader.restore(arena, saved_state)` to restore the engine and apply the
saved public mode. Program loading uses that same entry point.

Loading has an explicit fourth argument:

```zig
var loader: dszig.lm.OpenAI.StateLoader = .{
    .client = &http_client,
    .base_url = trusted_base_url,
    .api_key = credential,
};
try dszig.state.load(startup_arena, &program, saved_json, .{
    .lm_loader = loader.loader(),
});
```

`dszig.Anthropic.StateLoader` and `dszig.Gemini.StateLoader` use the same
pattern. They save model settings but never save or restore the endpoint,
credentials, HTTP client, or credential callback. The loader supplies those
resources, even when `allow_unsafe_lm_state` is enabled. For Gemini Vertex or
Express, supply the corresponding `door` and fully constructed `base_url`
together. The runtime resources must outlive the loaded program. These are
native provider records, not Python provider records or saved Live sessions.

For a program with bound predictors from several native providers, pass
`dszig.state.ProviderLoaders.loader()` instead. Set `openai`, `anthropic`, or
`gemini` to pointers to the application-configured loaders for the providers you
allow. An unknown or unconfigured provider fails with `UnsupportedLMState`.
Each binding is restored with its own provider's runtime endpoint and credentials.
The provider loaders need to exist during loading; the resources they inject
must outlive the loaded program.

Use `.{}` when loading programs without bound models. A nonempty LM state
without a loader fails with `error.MissingLMLoader`, never a fake restored model.
By default, loading removes the top-level `api_base`, `base_url` and `model_list`
routing keys and uses the explicitly injected endpoint. Loaders that support
saved routing, such as OpenAI's, can preserve it only with
`.allow_unsafe_lm_state = true` for trusted files. Credentials always
come from the loader. Native loaders use static class dispatch, not serialized
function pointers or dynamic Python imports.

The startup arena owns reconstructed models and copied configuration strings;
the injected client, trust and authentication resources must outlive the loaded
program and every joined call using it. Restore constructs each predictor's LM
separately, just as the source does: shared identity before saving need not remain
shared after loading. A failed LM restore retains the source's earlier signature,
demo and decision-state commits, while leaving the previous LM binding intact.

An independent native executable matched **24 complete normalized observations**
from actual DSPy 3.5: binding/override/null precedence, fanout, copy/reset behavior,
module identity errors, secret redaction, trusted/untrusted routing, reconstruction
and failure transitions. Native error enums are mapped to corresponding source
refusals for that comparison, not claimed to be identical Python exceptions.
Debug and ReleaseSafe also exercised a restored model through actual localhost
HTTP and typed Predict, returning `42`; the fixture verified model, token limit
and injected authentication. This is not live-model inference, training-job,
whole-runtime static-memory, or complete LM/provider save/load parity evidence.

## Native OpenAI training jobs

`LM.finetune(&job, request)` starts genuine OpenAI-compatible HTTP training in a
caller-owned `training.Job`. Unsupported engines return `error.UnsupportedFinetuning`.
Initialize the immovable job with `Job.init(io, buffers, limits, thread_config)` at
startup: it creates one persistent worker. Supply disjoint bounded body/scratch
buffers and explicit row, poll, whole-job, whole-request, cleanup and poll-interval
limits. The client, authentication provider, dataset and model configuration are
borrowed until completion; do not mutate them concurrently.

Requests accept `.chat` or `.completion` data. Like the source provider, this
checks the format tag, not training-row schema. The worker uploads JSONL with
purpose `fine-tune`, creates `/fine_tuning/jobs`, polls status and the latest
event, and obtains the succeeded job's trained model. A configured nonempty
`finetuning_model` overrides the inference model. Empty/absent per-job
`train_kwargs` fall back to the LM's defaults. OpenAI's provider prefix is removed
from the wire training model; the returned trained name is not prefixed again.
`launch_kwargs` persist as configuration; this OpenAI provider does not launch a
local training engine.

`Job.wait()` joins the submitted operation and returns its actual model or error.
The returned OpenAI borrows the job's inline model-name storage until reuse.
`OpenAI.copyWithModel(&target, model_name)` copies configuration without allocation,
retaining inference clients/authentication/options and borrowing the supplied name.
Copy that name into caller-owned stable storage before retaining a result across
job reuse. `Job.status(arena)` queries fresh remote status with separate caller
scratch; do not read mutable job fields while work is running.

`cancelAndWait()` requests cancellation, cleans up known remote resources and
waits for the local completion barrier. Every request races a whole-request timer;
both sides are canceled and joined before scratch reuse. The supplied Io backend
and authentication callbacks must cooperate with cancellation; a non-cooperating
caller callback can delay the barrier. `release()` cancels any remaining
nonterminal remote job and deletes the training file. A 404 when looking up the
job means it is already absent, so `release()` skips cancellation and still
deletes the file. A 404 on file deletion likewise clears the file ID. Other
cleanup failures retain the remaining IDs and refuse another `start`.
`deinit()` cancels, joins the startup worker, and reports remaining cleanup errors.
Report those errors rather than silently dropping them. A response lost after a
remote commit can leave an unknown remote object: no automatic create retry or
claim of guaranteed remote rollback is made.

This intentionally does not reproduce the source's unbounded polling or its
cancel-during-poll hang. Native failure results are errors, not Python exception
objects returned as successful Future values. Polling avoids redundant SDK
existence/estimate retrieves; event IDs are deduplicated against the immediately
preceding ID. Native limits include 1,024-byte retained identifiers/model names
and the supplied response/body capacities. Before submission, an iterative
fixed-depth traversal bounds JSON input bytes/nodes by body capacity, including
hyperparameters; huge inputs cannot evade work bounds by producing tiny output.
Non-JSON custom runtime values and invalid UTF-8 refuse rather than executing a
user serializer on the worker. HTTP-client and Io internals may allocate:
bounded job buffers are not whole-runtime static-memory proof.

The actual DSPy provider was exercised with an in-process scripted SDK; the
OpenAI SDK itself is absent from the pinned reference environment. Native
localhost HTTP exercised upload/create/poll/events, trained-model typed Predict,
failure, remote cancellation, poll/request bounds, cancellation and slot reuse.
These are finite protocol/lifecycle checks, not paid training, authenticated
model inference, SDK/error identity, all providers, training-job persistence,
`BetterTogether`, DST/PBT or full DSPy parity.

## Native BootstrapFinetune

`BootstrapFinetune.compile(P, out, io, ctx, &student, trainset, teachers, slots,
trace_options)` collects actual native traces, formats training rows and starts
real `LM.finetune` jobs. It mutates the supplied student; it neither resets nor
copies it, and an already compiled root is accepted. Predictor bindings are
required even if `ctx.lm` supplies inference: like Source, that validation occurs
**after** teacher trace collection.

Initialize every `slots[i].job` at startup using the training API above. Supply
explicit limits for teachers, examples, predictors, emitted training rows and
visited trace steps. `out` holds discovery, retained traces and training JSON;
use distinct bounded startup backing for it and attempt scratch. The optimizer
does not own a heap or create worker threads. Without `trace_options.rollouts`,
collection is serial; with it, collection uses that startup pool and its private
attempt contexts. `num_threads` (default eight; zero selects eight) bounds job
count and refuses a trace pool whose exposed worker count exceeds it.
`parallel.Runner` exposes that startup `workers` count as well as task/attempt
capacities.

`teachers = null` uses the actual student. Explicit lists accept heterogeneous
native programs through `bootstrap_finetune.Teacher.init(T, &teacher)`, including
different signatures with the same predictor names and count. Explicit shared
predictor identities are refused, including an explicit student alias.
A `.student` list element represents Source's `None`; an empty list collects
nothing and still prepares empty datasets for the bound student models.

Groups use LM identity and, unless `multitask` is true, predictor index. Selection
uses the **trace position**, not the traced predictor identity; formatting uses
that step's own signature and demonstrations. With a metric, nonzero numeric
scores survive, including negative values and NaN. Each group uses a fresh
Python-compatible `Random(0)` shuffle. `exclude_demos` removes formatter demos
and, after success, student demos.

`adapters` and `train_kwargs` accept a `.global` value or explicit `.per_lm`
identity entries. Missing keys in nonempty maps refuse. A null adapter uses
`ctx.adapter`, not an LM property. As in Source, an empty adapter dictionary
cannot infer a format; empty training kwargs use the provider's defaults.
Chat/XML prepare chat data. JSON accepts an empty selection but its formatter
refuses selected rows; TwoStep cannot infer a training format even when empty.
A selected failed prediction is not an answer dictionary: Chat/XML refuse its
missing mapping protocol when outputs are declared, rather than inventing
answers from its diagnostic attributes.

All starts precede waits. On failure, every started job is canceled and joined,
including jobs Source abandons on its first failure. All releases are attempted;
cleanup errors take precedence and retain IDs so those jobs cannot be reused
unsafely. The student is rebound only after every job and cleanup succeeds.
Each source LM is killed immediately before its training job starts, as in
Source. A native lifecycle hook must join its workers before returning and
support repeated kills, including shared-LM groups and error cleanup.
OpenAI-compatible remote API LMs need no local lifecycle hook; this does not
implement a separate local inference engine.

A slot owns its retained trained-model name and copied OpenAI configuration.
Slots must remain unmoved and alive while compiled bindings use them; reusing a
slot explicitly invalidates its previous compiled model. Original clients,
authentication and nested model configuration remain borrowed. Result storage
is written only after **all** workers and cleanup have stopped reading inputs,
so a reused slot cannot overwrite another running job's borrowed model name.
Formatting/tracing scratch can be reclaimed after compile joins.

This is native-program orchestration over the implemented OpenAI provider,
not arbitrary Python module execution, every provider's training API, paid
training, every BetterTogether optimizer option, or whole-runtime
allocation-freedom. The bounded training/HTTP limitations above still apply.

The native HTTP consumer exercised 23 scenarios in both Debug and ReleaseSafe,
including parallel traces, heterogeneous and mixed student/teacher lists,
separate/shared LM groups, negative/NaN scores, late missing-LM validation,
adapter/config errors, thread/slot limits and joined job/start failure cleanup.
Each mode made 183 localhost requests with 14 uploads/job creations. Complete
training rows matched actual DSPy compile/trace output for six selected
comparisons per mode, including all fields and shuffle order; remote group
arrival order was not compared. Compiled typed predictions returned `42` after
the 1 MiB compile backing was overwritten. Actual Source had 106 finite oracle
cases; its training jobs were scripted real futures, not provider/SDK/network
work, and those 106 cases were not all matched to native execution.

## Few-shot compile options

`LabeledFewShot.compile(P, out, student, trainset, options)` accepts
`.{ .sample = true }` for CPython-compatible sampling or
`.{ .sample = false }` for prefix selection. Its signed `i128` count preserves
Python negative slicing in prefix mode. A negative sampled count fails only
when a nonempty dataset has a predictor; empty data returns a reset copy first.
Both modes own deep-copied demos in `out`. DSPy aliases the original Examples,
so native ownership is an intentional difference, not alias-identity parity.

Random search inherits `Context.max_errors` unless its own `max_errors` is
set. The same limit governs each candidate's bootstrap and validation runs,
with a fresh failure count for each run.

`BootstrapFewShotWithRandomSearch.compile(..., valset, options)` accepts
`restrict: ?[]const i64` and `labeled_sample: bool`. Restrictions are a borrowed
seed set: duplicates and out-of-range entries are ignored, candidates retain
ascending seed order, and no matching seed returns `RestrictMatchesNoSeed`
before candidate work. Restricted runs visit only matching seeds; a large gap
between seeds does not add iterations. `labeled_sample` changes only the
labeled seed `-2`.
`BootstrapFewShot` and random search accept signed `i128` demo limits. A
nonpositive bootstrap limit produces no traces for the fixed bootstrap seed;
a shuffled seed instead returns `InvalidBootstrapRange` when reached. A
negative labeled limit slices the training prefix at seed `-2` when
`labeled_sample = false`, and otherwise fails if sampled on a nonempty
predictor dataset. Bootstrap also samples labels when preparing an uncompiled
teacher; a compiled teacher skips that step, and a negative limit adds no raw
demos to the student. Early stopping can avoid a later seed's failure.
Teacher-list refusal is likewise deferred until a bootstrap candidate
actually consumes the teacher. Limits beyond `i128` are not supported.
Like `BootstrapFewShot`, random search and `BootstrapFewShotWithOptuna`
accept a borrowed `teacher_settings_ref`. Each bootstrap attempt reads it,
so updates carry across attempts and across random-search candidates.

BetterTogether's `optimizers.LabeledFewShot` and `optimizers.RandomSearch`
expose `compile_options`; `Defaults.prompt_compile_options` configures the
default `"p"` step. These are typed native options, not arbitrary Python kwargs.
Random search returns each runnable candidate with its seed, score, and
per-example subscores, in stable descending score order.

The offline reference gate runs the locked DSPy few-shot option oracle and a
native public-API consumer. They compare candidate seeds and scores, selected
demos, evaluation and metric call counts, and refusal categories. The corpus
includes negative limits, wide positive limits, and defaults exercised through
BetterTogether. These comparisons run the real optimizer methods without
hosted model inference; the refusal categories do not stand in for Python
exception identities or messages.

## Bounded native Avatar

`Avatar(Sig)` and `AvatarWithOptions(Sig, .{ .actions_max = 8,
.tools_max = 32 })` build native actors with statically generated signature
layouts. Initialize with `Program.init(arena, tools)`. Tools use
`avatar.Tool`/`avatar.Runner`, distinct from ReAct's root-level `Tool`.
`forward(ctx, input)` runs on a copy; mutable `call(ctx, input, options)`
preserves actor evolution after failures. Successful calls restore the actor
and return the task outputs plus ordered `actions`. After an evolved failure,
another mutable call refuses before LM use until `reset()`.

The action capacity is a real safety bound: the next decision may finish, but
cannot execute another tool. Exhaustion returns `AvatarActionsExhausted`,
never a fabricated final answer. Source's `max_iters` loop does not provide
that bound; native call options preserve its observed behavior within the
explicit capacity. Native tool callbacks are borrowed, and evolved signature
class identities are static per layout rather than freshly generated Python
classes. Typed inputs require all declared fields.

`AvatarOptimizer.compile(P, out, gpa, ctx, rng, student, trainset)` evaluates
native actors serially, partitions examples by score, samples positives before
negatives from the explicit CPython-compatible generator, then runs comparator
and feedback-instruction Predicts. It applies instructions only on a strict
improvement and returns the newly proposed instruction without evaluating that
proposal again. Reports use raw mean scores, not Evaluate percentages.
Failed examples score zero except allocation failure, which propagates.
A zero-iteration compile preserves the actor as-is, even after a failed call.
For positive iterations, an evolved actor returns `error.AvatarActorEvolved`;
call `reset()` before training it again.
Returned metadata/instructions live in `out`; tool callbacks remain borrowed.

DSPy 3.5's original Avatar and AvatarOptimizer constructors fail because they
refer to removed `dspy.TypedPredictor`. This port follows saved observations
of unchanged Source methods on explicitly initialized real `dspy.Predict`
instances, not working original constructors or unmodified end-to-end Source
execution. Debug and ReleaseSafe native HTTP smokes each completed 22 actual
requests, including tool execution, two optimizer iterations and execution of
the optimized actor; both modes closed and joined the fixture. This is
localhost transport evidence, not authenticated model inference or
whole-runtime static-memory proof.

Final Debug and ReleaseSafe gates each passed 496 tests and 34 build steps,
including examples. The saved actor-method receipt covers 39 rows: each mode
passed 7,674 Source-backed value/metadata/message comparisons and 19
refusal-category comparisons, separately reporting 226 native invariants, nine
deliberate differences and 65 unsupported-category reports. Two requests
belonging to missing typed input remain explicitly unconsumed; three requests
are unconsumed only in the supplemental capacity-limited replay. These are not
parity matches. The unchanged expectations first exposed 136 prompt mismatches,
fixed by propagating DSPy model-module metadata into shared XML annotation
routing: DSPy-owned BaseModels use JSON leaves while ordinary models retain
nested XML.

The optimizer-method consumer accounts for all 25 saved rows: 20 matches,
four refusal categories and one deliberate serial-context difference. All 13
ordered sampling rows match. Its 2,677 checks include exact feedback inputs and
prompts, but are checks, not 2,677 independent Source observations. Actor prompt
bytes absent from that optimizer receipt, Python exception identity, dynamic
class/object identity and Source thread scheduling are not established by it.

## Native BetterTogether

`BetterTogether.compile(P, out, gpa, io, ctx, &student, trainset, options,
defaults)` runs real native prompt and weight optimizers. Its default strategy
is exactly `"p -> w -> p"`: `BootstrapFewShotWithRandomSearch`,
`BootstrapFinetune`, then prompt search again. `defaults` supplies the weight
limits and fresh slot sets; optional typed `prompt` and `weight` configurations
replace the corresponding defaults. `options.seed` accepts signed 64-bit
integers and follows CPython's shuffle order, including for negative seeds.
Python integers outside the signed 64-bit range are not supported here.

Set every student predictor's LM explicitly before compiling; `ctx.lm` alone
does not satisfy that requirement. Already compiled students refuse. Explicit
teachers use `bootstrap_finetune.Teacher.init(T, &teacher)`. Top-level
`options.teachers` is normalized as a list, including the Source distinction
between an implicit student and an explicit `.student` (`None`) list element.
Teacher paths/counts, not native signature equality, determine compatibility.

`compileWith(..., options, .{ .p = &prompt, .w = &weight, ... })` accepts an
anonymous registry of borrowed native adapters. Exact field names are strategy
keys, separated by `" -> "`. Builtin adapters cover RandomSearch, LabeledFewShot,
BootstrapFewShot, MIPROv2, COPRO, GEPA, InferRules, SIMBA, Optuna and
BootstrapFinetune. Custom entries implement
`compile(self, comptime P, better_together.optimizers.Request(P)) !P`.
In-place entries declare `returns_in_place = true` and mutate `student_ref`;
others return a value that is published only after restoration and launch
succeed. InferRules borrows its initialized optimizer to retain induction state.

`options.optimizer_compile_args` supplies per-key dataset and teacher
overrides. `valset = .{ .value = null }` explicitly removes validation for that
optimizer call; omission preserves the standard value. The singular `teacher`
override is `.none`, `.program` or `.list`. For example, a single typed teacher
is `.{ .program = bootstrap_finetune.Teacher.init(P, &teacher).program }`.
Unlike a top-level singleton list, that value works with prompt optimizers
expecting one program. Explicit arguments unsupported by a builtin optimizer
refuse before launch; optimizer-specific settings remain typed on the adapter,
not a Python keyword dictionary. Prompt adapters currently require a single
teacher of the same nominal `P`; heterogeneous erased teachers remain supported
by BootstrapFinetune. Lists are not silently coerced to single programs.

The result contains `program`, `candidate_programs` (program, optional score
and strategy prefix), and `flag_compilation_error_occurred`. Validation ties
retain the earliest candidate; absent or empty validation selects the latest
successful candidate. Evaluation failures score zero. A failed optimizer,
snapshot or replacement launch stops composition and retains earlier
candidates. If any predictor loses its LM, all previous bindings are restored
positionally. Named LMs relaunch when the model-name list changes, not merely
when handle identities change.

Candidate snapshots clone LMs, preserving shared LM identity within each
candidate and distinct clones across candidates. A custom LM must implement
the real `clone` hook or compilation refuses. OpenAI snapshots own model/URL
strings and nested training/launch configuration, but borrow the initialized
HTTP client, authentication and callback resources. They have no Python
engine store to copy. Signature-class instruction mutations propagate through
the reachable current/original programs, candidates and explicit teachers,
not arbitrary global objects. Const teachers remain readable, but an operation
requiring instruction writes refuses rather than casting away their constness.

Supply explicit limits for strategy bytes/steps, examples, predictors and
teachers. `out` is caller-owned arena or fixed startup backing retaining the
result graph; release it as a unit only after all candidates are finished.
Every weight attempt needs distinct, unused slot/name storage while any
current/original/teacher binding borrows it. Startup jobs may be shared across
sequential slot sets because training and cleanup join before reuse.
Lifecycle cleanup attempts every unique handle even after a hook error.
The composition seed is an optional native `u32`; omitted seeds use secure
randomness. Attempt/provider allocators and HTTP resources retain their existing
contracts: bounded metadata backing does **not** prove whole-runtime
post-initialization allocation freedom or generated-code process isolation.

The HTTP consumer exercised 23 scenarios in both Debug and ReleaseSafe,
including unmodified default prompt search, repeated weight steps, teacher
overrides and alias propagation, GEPA's empty sampled holdout, slot refusal,
failed training and a provider requiring shutdown before training.
It made 637 localhost requests and created
13 training jobs per mode. Eighteen matched actual DSPy scenarios passed
122 comparisons per mode of selection, candidate metadata, failure boundaries
and complete SDK training rows. Error categories and model-name equality
relations were compared, not
identical exception types or fixture-specific generated model strings.
Candidate clone invariants were checked separately. Eight additional lifecycle
control cases exercised failure cleanup with synchronous resource tokens; those
are not inference, actual worker-join or subprocess-isolation evidence.


## Callbacks

`dszig.callback` mirrors DSPy 3.5's `BaseCallback`. One handler receives a
start and an end event for every module, adapter format, adapter parse, LM
and tool call:

```zig
const Spans = struct {
    fn onEvent(context: *anyopaque, event: *const dszig.callback.Event) void {
        const spans: *Spans = @ptrCast(@alignCast(context));
        switch (event.phase) {
            .start => |start| spans.open(event.call_id, event.parent_call_id, @tagName(start)),
            .end => |end| spans.close(event.call_id, end),
        }
    }
    // open/close copy what they keep into storage the host owns.
};
var spans: Spans = .{};
const settings = [_]dszig.Callback{.{ .context = &spans, .on_event = Spans.onEvent }};
const ctx: dszig.Context = .{ .arena = arena, .lm = model, .callbacks = &settings };
const prediction = try dszig.call(&program, ctx, input);
```

- `Context.callbacks` is `dspy.configure(callbacks=...)`. Instance lists follow
  it: `ChainOfThought.callbacks`, a predictor's `state.callbacks`,
  `LM.callbacks` and `Tool.callbacks`. A module's instance callbacks do not see
  its inner calls. Any program struct with a `callbacks: []const Callback`
  field gets instance callbacks for `dszig.call`.
- A start fires before the call becomes active, so `parent_call_id` is the
  enclosing call (null at the top). Per predictor call the order is: module
  start, adapter format start/end, LM start/end, adapter parse start/end for
  each completion, module end. A ChatAdapter or XMLAdapter parse failure is
  followed by a second format/LM/parse sequence for the JSON fallback under the
  same module. TwoStepAdapter extraction calls are children of the parse call.
  ReAct's tool calls are children of the ReAct module.
- `optimize.evaluate`, `evaluateDetailed`, serial `evaluateWith`,
  `parallel.Evaluator` and `bootstrapTraceData` wrap the whole devset in one
  `evaluate` call (DSPy `Evaluate.__call__`), the parent of every example's
  calls on every attempt thread. Its output is the `optimize.Evaluation`, or a
  `bootstrap_trace.EvaluateResult` for `bootstrapTraceData`, whose
  `callback_metadata` is the start event's `metadata`. Settings callbacks only:
  DSPy's `Evaluate` has no instance callbacks. `parallel.Evaluator` takes them
  from its first attempt context.
- Every start has exactly one end, also on errors (including
  `OutOfMemory`); the failure is the end event's `failure`.
- Events and their views are borrowed: valid only while `on_event` runs.
  Handlers cannot fail and must not allocate from `ctx.arena`.
- Without callbacks a call costs one length check: no identifier, no context
  copy, no dispatch. Dispatch itself never allocates.
- `Predict.forward` is not a Module call and emits no module events, as in
  DSPy. `status.Sink` messages are unchanged; LM and tool callbacks run inside
  them.

`tests/callback.zig` replays `tests/fixtures/callbacks.json`, recorded from
DSPy 3.5.0 by `tools/dspy_reference/gen_callbacks.py`.

## Native parallel composition

`Parallel(Result, limits)` runs native programs or callbacks on a persistent worker
pool. Initialize it **in place and do not move it**. The compile-time limits specify
`workers`, `tasks`, total `attempts` (including speculative duplicates), and retained
`failures`. Threads are created only by `init(io, spawn_config)` and joined by
`deinit()`. Queues, scheduling metadata and typed output slots are inline; dispatch
does not use an allocator. A pool permits one forward at a time; use distinct
startup-created pools for nested or concurrent batches.

`Pool.Program(P)` binds a borrowed `*const P`, `arguments` and per-attempt `contexts`.
Its `task()` is a native task descriptor:

- `.arguments = .{ .input = typed_input }` passes `P.Input` directly. Named structs,
  tuple structs and a whole borrowed `*const Example` are ordinary native inputs.
- `.arguments = .{ .example = &example }` decodes a struct input from
  `Example.input_keys`, using the same declaration-order role checks and codecs as
  evaluation, without materializing an input or output dictionary.
- Custom `Pool.Task` callbacks receive attempt/task/worker indices, a cancellation
  token and stable `*Result` storage. `Result` may be optional or a tagged union;
  a successful null is distinct from a failed slot.

Provide at least `limits.attempts` contexts. **Copying Context does not isolate its
pointees.** Scratch, mutable LM state, traces and mutable retrievers must be private
to each simultaneously running attempt or explicitly synchronized. Predictor-bound
LMs are shared through program value copies and override `Context.lm`: supplying
a private fallback per attempt does not isolate a bound model. Use an explicit
per-attempt `lm_override`, private program bindings, or a synchronized model.
Do not mutate shared program configuration while calls run. In particular, do not freeze or
globally roll back live InferRules instruction identities to make concurrency
appear safe. Scratch-backed children must survive until the returned results are
discarded; resetting a worker arena between tasks would invalidate earlier outputs.

`forward(tasks, options)` returns input-ordered `.results`: each slot is `.failed`
or `.value = *const Result`. Output slots are valid until the next forward or
deinitialization, and borrowed children retain their own lifetime requirements.
Failures below `max_errors` leave a slot available for a later successful duplicate.
The first accepted success wins; raised errors from losing attempts still count
toward the budget while the run is active. Zero errors allowed means the first
actual error cancels execution. With `return_failed_tasks = true`, `.failures` is
a borrowed handle whose `items()` observes accumulated failed descriptors across
calls. Repeated failures of an unresolved task retain the last accepted error for
each occurrence, as in DSPy's failed-index/exception-map pairing. Its frame pointers
must stay alive until `clearFailures()` or deinitialization. A full failure buffer
returns `FailureCapacity` without partially appending that call's failures.

`straggler_timeout_ns` is a speculative retry threshold, **not a task deadline**;
zero disables retries. As in DSPy, a duplicate future can itself be retried while
few attempts remain pending. Unlike the source's unbounded chain, exhausting the
startup attempt capacity returns `AttemptCapacity`. Terminal success/error/cancel
decisions are fixed before joining late callbacks; losing callbacks cannot rewrite
accepted output slots or retroactively change a terminal decision.

Every return, including cancellation and capacity/error-budget failures, waits for
all running callbacks. `cancel()` can be called from another thread; custom
callbacks must check their cancellation token and bound their work/I/O.
`Program(P)` checks cancellation before entering `P.forward`; the program itself
must finish or cooperate through its own inputs/I/O policy. This is trusted native
execution, not a sandbox for generated code, and a non-cooperating callback delays
return. DSPy's executor can return while abandoned originals still run; that
lifetime hazard is deliberately not copied.

Run the actual native program example:

```sh
devenv shell -- zig build parallel
```

It compares every one of 8,192 parallel typed arithmetic outputs to serial native
execution, using zero-byte per-attempt scratch and no LM calls, and reports both
elapsed times. This is a CPU dispatch example, not authenticated inference or a
whole-runtime allocation/performance proof. The ordinary test suite also exercises
actual concurrent typed Predict with separate scripted LMs and scratch, joined
stragglers/cancellation, and seeded scheduling properties.

With speculative retries disabled (`straggler_timeout_ns = 0`), workers avoid
per-task clock reads and notify the owner only on a terminal decision or a late
completion needed by the join barrier. Timed runs retain start/completion
notifications so retry deadlines are recalculated.

A local ReleaseSafe A/B of `examples/parallel.zig` used 20 interleaved runs per
binary, each checking 8,192 results against serial execution. Median pool time
fell from 20.54 ms to 15.19 ms; serial medians were 43.63 ms and 43.49 ms.
Both versions retained the same checksum, zero scratch bytes and zero LM calls.
This is a short CPU-workload observation, not a general throughput or tail-latency
guarantee: the candidate's slowest sample was 54.84 ms versus 24.70 ms for the
baseline, on a non-isolated workstation.

`parallel.Evaluator(P, limits)` is the native counterpart of
`dspy.Evaluate(num_threads=...)`. After initialization, set `failure_score`
(default zero) to score recoverable program or metric failures; error-budget
cancellation and out-of-memory still abort. Configure it only between joined
evaluations. `init(io, spawn_config, backing)` creates the
workers, one prediction record and typed output slot per attempt, and a
fixed-buffer scratch allocator over each borrowed `backing[attempt]`.
`evaluate(contexts, &program, devset, metric, options)` runs program plus metric per
example with the same `Options` as `Parallel` (`return_failed_tasks` must be false).
Each attempt's context supplies its own LM/retriever pointees; its arena is
replaced by the reset attempt scratch and its trace by null. The program and metric
must be thread-safe. Scores are summed after the join in devset order, not
completion order, with failed slots scoring `failure_score`, as in DSPy.
At the default zero failure score the sum also matches serial `optimize.evaluate`.
`errors` counts failed examples, not losing
duplicate attempts. As with `Parallel`, reaching `max_errors` returns
`error.ExecutionCanceled` (DSPy's executor raises "Execution cancelled"), while
serial `optimize.evaluate` returns the triggering error. Out-of-memory, including
exhausted attempt scratch, cancels the run and returns `error.OutOfMemory`, as
serially.

Use `optimize.evaluateDetailed` for serial evaluation with a configurable
`failure_score` and ordered per-example results. It retains successful
predictions in the output arena; a recoverable program or metric error
produces a row with no prediction and the configured score. Rows borrow the
original examples. The aggregate-only evaluator does not retain predictions.
`parallel.Evaluator.evaluateDetailed` has the same result shape. It clones
only the winning predictions after all attempts join, so rows survive
subsequent evaluations and evaluator teardown.

`DetailedEvaluation.writeJson` and `.writeCsv` write the evaluation table to a
caller-owned writer. Supply the metric column name explicitly. Both preserve
example order and prefix overlapping fields with `example_` and `pred_`; CSV
orders columns by first appearance. JSON accepts plain JSON-serializable
values; it does not dispatch Python model serialization methods.

### Trace bootstrapping

`bootstrapTraceData(P, out, ctx, &program, dataset, options)` is the native
counterpart of DSPy 3.5's `bootstrap_trace_data`. It runs the original program
without patching or mutating it. Rows retain their dataset index, borrowed
example, successful prediction or `FailedPrediction`, ordered trace and nullable
score. The score is absent (`null`) when no metric was supplied.

```zig
const rows = try dszig.bootstrapTraceData(
    Program, out, ctx, &program, dataset,
    .{ .metric = metric, .failure_score = 0.5 },
);
```

Adapter failures retain the actual completion and partial result from the
production parser, including JSON fallback's **final** failed response.
Missing-field payloads include all present fields and defaults, even after an
earlier missing field. Chat/XML invalid values carry no partial result; JSON
retains converted predecessors and raw invalid/following values. Empty
completions fail before output defaults can turn them into a success.
TwoStep extraction failures retain the original main response and signature,
not the extraction response. Invalid native decision boxes retain the source's
ASCII-escaped JSON answer text.

Failed-format rewards are
`format_failure_score + (failure_score - format_failure_score) * present / expected`,
or `format_failure_score` with no present fields. Failed predictions bypass the
metric. Successful predictions call it with a null trace, as under DSPy's
Evaluate. The appended failed trace selects the **first predictor with the same
signature class** and records top-level program inputs, not that predictor's
inputs. A newly derived evidence signature with no matching program predictor
follows the source's unhandled-failure policy rather than inventing a match.

`capture_crashes` captures non-LM program errors, retaining preceding successful
trace steps; its completion text is the native error name, not a fabricated
Python exception class/message. `LMFailure` and `ScriptExhausted` are never
captured as crashes. Unhandled program/metric rows are skipped with
`raise_on_error = false`; otherwise all evaluation work finishes before
`error.UnpackPredictionAndTrace` is returned. `unhandled` can retain the first
cause, stage and dataset index. Out-of-memory and cancellation abort instead.

For DSPy's `num_threads`, supply `rollouts` with a startup-created
`Parallel(bootstrap_trace.Run, limits).runner()` and exclusive per-attempt
contexts. Results are collected in dataset order only after every callback
joins. Each context supplies its own scratch arena, LM and retriever; the
program and metric must be thread-safe. `out` is used only by the calling
thread, never concurrently. It owns retained predictions, completion text and
successful trace children; rows and failed-step input values borrow the dataset,
and predictor pointers borrow the program. Neither may expire while rows live.
An optional `scratch_reset` callback reclaims attempt storage after joined
results have been retained; do not reset or alias that storage with `out`.

`Context.callbacks` receive one `evaluate` call around the helper (see
Callbacks). Its end carries the aggregate evaluation, including configured
failure scores for unhandled rows; a later unpack failure does not retroactively
turn a successful evaluation event into an error. An empty dataset, memory
failure or cancellation reaches end as a failure. `log_format_failures` enables
format-failure warnings. There is no no-op `capture_failed_parses` option:
upstream leaves that argument unused and always captures actual parse errors.

Low-level callers can opt into `Context.parse_failure` or
`Adapter.parseWithFailure` without using trace bootstrapping. Captures borrow
the completion and parse arena; use one per concurrent context. If a program
handles a predictor error and later raises its own `error.AdapterParse` without
another predictor call, explicitly `reset()` its capture: Zig error values do
not preserve Python exception-instance identity.

An independent actual DSPy 3.5 comparison covered 15 direct parser cases,
24 trace-bootstrap cases and 17 policy cases, including serial/parallel ordered
results, duplicate signature classes, fallback, metric failure and crash policy.
A separate comparison covered five evaluation callback lifecycles, TwoStep
wrapping and two native decision-box failures. Four configured evidence-signature
lookup-failure policies also matched. These finite checks do not supply
fine-tuning, BetterTogether or whole-library static-memory parity.

### Fine-tuning training records

`Adapter.formatFinetuneData(arena, io, view, demos, &inputs, &outputs)` formats
one successful call as OpenAI-shaped `{"messages": [...]}` training data.
Chat and XML reuse their existing system, demo, history and request rendering,
then append the assistant answer. Missing declared answer fields become Python
`None` in Chat and self-closing tags in XML, including incomplete ordinary
history events. Explicitly filtered native-tool history retains its filtered
field set. Native-tool history keeps assistant `tool_calls`, paired
`tool_call_id` values, error-result text and null content for calls without
assistant text. Formatting does not validate the answer as a prediction or
submit a training job.

This mirrors the actual DSPy adapter boundary: JSON reports
`error.FinetuneNotImplemented`, and TwoStep reports
`error.MissingFinetuneFormatter` because its source class has no such method.
Both refuse before formatting inputs or accessing media. These are source
limitations, not fallbacks to another adapter.

Training/display serialization is deliberately separate from canonical lm15
serialization and the live OpenAI Chat HTTP policy. Native documents become
OpenAI `file` blocks, with `file_id` or inline `file_data`; generated filenames
use the pinned CPython MIME-extension ordering, not the caller's filename.
Raw canonical local-path documents are read through the explicit `std.Io`,
and file errors propagate; URL documents report `error.UnsupportedFeature`.
`Content.toOpenAIChatValue(arena, io)` exposes this training/display projection.
It does **not** enable document requests on the live Chat transport.

Containers, encoded data and generated names use the supplied arena. Other
string leaves borrow input, demo or history storage; clone before retaining
the record beyond those lifetimes. A fixed-capacity arena bounds formatter
memory, not all allocations inside the caller's I/O implementation.

An independent DSPy 3.5 comparison matched 60 cases: 26 complete training
records and 34 source refusals or file errors. It includes missing/null answers,
incomplete demos/history, Code, Reasoning, fixed tuples, optional fields and
in-memory/local-file documents. A separate comparison matched 1,086 actual
source document blocks across MIME types. Sixteen additional complete tool
dialogues matched native/text policies, result errors, null assistant text and
mismatched call IDs. These are finite formatter proofs,
not provider training, `BootstrapFinetune`, full DSPy parity or whole-library
static-memory proof.

### Concurrent optimizer evaluation

Optimizers take DSPy's `num_threads` as `concurrent_evaluation`:
`evaluator.concurrent(&contexts, options)` binds an initialized evaluator to its
nominal program type, per-attempt contexts and options. A different program type
is rejected before invocation, even when generic type display names collide.
`BootstrapFewShotWithRandomSearch`,
`BootstrapFewShotWithOptuna`, `MIPROv2`, `COPRO` and `InferRules` then evaluate
candidates through it, each call using the optimizer's effective `max_errors`; a
program-type mismatch returns `error.ProgramTypeMismatch`, and null keeps serial
`optimize.evaluate`. MIPROv2 rejects a mismatched evaluator before demo
bootstrapping or instruction proposal. As in DSPy, candidates are evaluated
sequentially; only examples within one evaluation run concurrently. `BootstrapFewShot`
has no DSPy thread option and stays serial.
`InferRules` inherits the outer `Context.max_errors` for bootstrapping and
candidate evaluation unless its own `max_errors` is set. Teacher settings do
not replace that limit.
`BetterTogether` uses the outer limit for baseline and candidate validation
unless its `max_errors` option is set; this option does not override each
nested optimizer's own limit.
`COPRO` inherits the caller context's limit for candidate evaluation. Setting
`COPRO.max_errors` is a native override, not a translation of DSPy's
`eval_kwargs["max_errors"]`, which DSPy 3.5 rejects during evaluation.
`BootstrapFewShotWithOptuna` inherits the same caller setting for both
bootstrap and trial evaluation; its explicit `max_errors` is a native override.
For standalone serial `optimize.evaluateDetailed`, a null
`EvaluationOptions.max_errors` also inherits the caller context.

SIMBA's `num_threads` is `rollouts`: a `Parallel(SIMBA.Run, limits).runner()` and
per-attempt contexts supplying LM and retriever pointees. Trajectory sampling,
candidate scoring and final trainset scoring then run on the pool in submission
order, with every random draw made beforehand, as DSPy does. Because SIMBA
retains predictions and traces, they are allocated from `out`, which must then be
thread-safe (an `ArenaAllocator` over a thread-safe child is); a configured
teacher LM is shared and must be thread-safe. GEPA's `rollouts` field
(`Parallel(GEPA.Run, limits)`) runs each minibatch and valset evaluation the
same way, under the same `out` requirement. Golden tests check that concurrent
SIMBA and GEPA (including merge) issue DSPy's exact multiset of requests and
select DSPy's programs and scores.

## Native seeded evaluation campaigns

The native simulation harness executes real `dszig.optimize.evaluate` calls with
a typed arithmetic program and metric, without Python, a network or an API key.
Generated cases vary row values, scores, program/metric failures and error
budgets. An independent oracle checks the outcome, program-call count,
ties-to-even percentage rounding, unchanged dataset/input roles, scratch
reclamation and absence of unexpected LM calls.

Run these commands from the repository root with the pinned development tools:

```sh
# Four fixed seeds, 512 cases each, plus rounding/error boundaries,
# wrong-answer detection and shrinking regression tests:
devenv shell -- zig build simulation-test

# A reproducible generated campaign (default: 10,000 cases):
devenv shell -- zig build simulate -- --seed 0x1234 --cases 512

# Enter the shell BEFORE redirecting: its startup banner is not replay JSON.
devenv shell

# Deliberately corrupt actual program answers to prove detection and shrinking.
# EXPECTED NONZERO EXIT: stdout contains only the concrete failing Replay JSON;
# stderr contains the negative-control label, violation and seed/index details.
zig build simulate -- --wrong-answer --seed 0x1234 --cases 512 > replay.json

# Reexecute that concrete counterexample, in the same negative-control mode.
# EXPECTED NONZERO EXIT again, reporting the score violation:
zig build simulate -- --replay replay.json --wrong-answer
```

Normal campaigns report seed, replay version and case count when no violation
is found. `--seed` accepts a `u64` with base prefixes; `--cases` is bounded to
1–1,000,000. On the first violation, the driver shrinks the case while retaining
the same violation, with at most 4,096 shrink attempts, and emits a versioned
concrete replay rather than seed-only evidence. Preserve that JSON for failures
in normal mode too, and replay it without `--wrong-answer`. Replay inputs are
limited to 16 KiB and must have a supported version and valid scenario.
`--replay` cannot be combined with explicit `--seed` or `--cases`.

This is a **seeded sequential evaluation campaign**, not full optimizer
coverage, concurrent deterministic simulation testing, a static-allocation
proof or additional DSPy parity evidence. The harness initializes fixed
execution backing and reuses example storage, but the current evaluation core
still makes allocator calls against that backing. The wrong-answer switch is
an explicit test-only negative control, not a production-runtime modification.

