# Verification evidence log

This is the retained engineering evidence for DSZig's correctness claims: how each
provider behavior, edge case and regression was reproduced and proven against real
DSPy 3.5.1. It is reference material for auditors and contributors, not reading for
users. The verification culture this evidence implements is described in
[AGENTS.md](../AGENTS.md).

### Darwin HTTP transport verification

The intermittent ReleaseSafe OpenAI loopback failure was reproduced before
request transmission: Darwin returned `EINTR`, then `EISCONN` on the same
socket and thread. The pinned Zig stdlib treated the second result as an
unexpected failure. The Darwin toolchain patch accepts it only after an
interrupted connect and checks for cancellation before accepting it.

The retained loopback regression reads the full POST and tests HTTP 201 and
400 in both buffered and SSE calls, including context overflow and no events
on streamed refusals. Pinned DSPy 3.5.1 confirmed those status-handling
outcomes over loopback. A disposable fault injection turned a real successful
connect into `EINTR`; the real retry returned `EISCONN`. The unpatched binary
failed, the patched binary passed, and a first-call `EISCONN` still failed.
The patched regression passed 500 uninstrumented ReleaseSafe runs; the full
ReleaseSafe build passed 847 tests and all 40 steps. The real `live --smoke`
and `live --stream-smoke` commands passed over loopback HTTP 201. No paid
inference was needed; the full Debug and offline reference suites were not
rerun. No local blocker remains. At the next Zig upgrade, run the interrupted
connect control against upstream before deciding whether to carry the patch.

### Gemini buffered continuation verification

A locked DSPy 3.5.1 `GeminiLM.complete` loopback returned an empty thinking part
for a signed `text: null` response and sent the signature back on the next
turn. The native `Gemini.completeRequest` regression reproduced the missing
signature on the second HTTP request before the fix and passed afterward.
All 465 tests rooted at `src/gemini.zig` passed, as did the format check.
The full Debug test and examples build passed (875 tests, 40 steps), and
deterministic replay consumed all 687 requests across eight adapter cases
and nine pipelines. The broader verification run was interrupted during
ReleaseSafe (exit 143), so neither that build nor the final reference
script is confirmed. No local blocker remains for the buffered regression;
hosted Gemini inference was not exercised.

### Gemini streamed continuation verification

The locked DSPy 3.5.1 `GeminiLM.stream` emitted an empty thinking delta and a
continuation delta at the same index for a signed `text: null` part. Its
assembled response replayed that signature on the next HTTP request. DSZig
now distinguishes a present null `text` field from a missing field in
GenerateContent SSE. Before the fix, the retained two-turn regression saw
only the answer in the second POST; after the fix, it matched the reference
body byte for byte, including the empty signed thinking part.

A separate public `Gemini.streamRequest` loopback smoke observed start,
empty thinking, continuation, answer, and stop in order, and matched the
reference request. Formatting and all 466 tests rooted at `src/gemini.zig`
passed in Debug. The targeted ReleaseSafe run did not finish before the
command deadline; full ReleaseSafe and the offline reference suite remain
unconfirmed. No hosted inference was needed for this codec regression.
Next, run the full ReleaseSafe test and examples gate with a separate
deadline, then finish the offline reference gate.

### Gemini streamed part correlation verification

Pinned DSPy 3.5.1 `GeminiLM.stream` reserved a part index for inline PDF
without emitting a media delta. DSZig now preserves that slot: text on
either side stays in separate parts and subsequent function calls keep
their correct correlation IDs. The retained HTTP regression saw delta
indexes `0, 0, 1` before the fix and `0, 2, 3` afterward, with the assembled
call identified as `tool_call_3`.

Formatting and all 467 Debug tests rooted at `src/gemini.zig` passed.
A standalone `Gemini.streamRequest` consumer also passed over loopback,
matching the request body and preserving the same indexes after inline
video. PDF and video still produce no GenerateContent SSE media delta.
There is no local blocker for this fix; hosted inference was not needed.
The full ReleaseSafe test and examples build and the offline reference
gate remain unconfirmed. Run ReleaseSafe next, then the offline gate.

### Gemini streamed tool-argument verification

GenerateContent SSE now sends compact, ASCII-escaped JSON in
`ToolCallDelta.input`, matching the locked DSPy 3.5.1 `GeminiLM.stream`.
The retained HTTP regression failed on the raw argument bytes before the
fix and passed afterward. It also checks that the assembled call retains
the Unicode key and value and the exact integer `9007199254740993`.

Formatting and all 467 Debug tests rooted at `src/gemini.zig` passed.
A standalone public `Gemini.streamRequest` loopback smoke matched the
reference POST body and argument bytes and observed start, tool delta, and
end in order. No local blocker remains for this change; hosted inference
was not needed. The next recommended check is the full ReleaseSafe test
and examples build, followed by the offline reference gate; neither was
rerun here.

### Gemini generation HTTP status verification

Gemini buffered and SSE generation now pass sub-400 HTTP responses to their
response decoders, matching pinned DSPy 3.5.1 instead of rejecting every
status other than 200. DSPy accepted 201 in both modes over loopback and
refused 400. The retained native regression failed on 201 before the fix
and passed afterward; it also verifies that 400 produces no streaming
events even when the body would otherwise decode successfully.

Formatting and all 468 Debug tests rooted at `src/gemini.zig` passed.
A standalone consumer exercised `Gemini.completeRequest` and
`Gemini.streamRequest` over loopback, matching both reference POST bodies
and the buffered answer and SSE start/text/end sequence on 201. No local
blocker remains for this fix; hosted inference was not needed. The full
ReleaseSafe test and examples build and the offline reference gate were
not rerun; run ReleaseSafe next, then the offline gate.

### Gemini context-window failure verification

Gemini buffered generation and GenerateContent SSE now return
`error.ContextWindowExceeded` for HTTP 400 responses whose JSON error message
reports a context-length failure. Callers can distinguish this case from
`error.LMFailure` and shorten the prompt or history. Ordinary HTTP 400
responses and explicit Google `API_KEY_INVALID` errors still return
`error.LMFailure`; a failed streaming request emits no events.

Pinned DSPy 3.5.1 classified the same loopback token-limit response as
`ContextLengthError` in both modes, and classified an ordinary HTTP 400 as
`InvalidRequestError`. The retained native HTTP regression reproduced the
generic error before the fix and passed afterward in both modes. Formatting
and all 468 Debug tests rooted at `src/gemini.zig` passed. An independent
ReleaseSafe consumer exercised `Gemini.completeRequest` and
`Gemini.streamRequest` over loopback, checked both POSTs for the overflow and
invalid-key cases, and observed no retries or stream events.

### Gemini context-window failures beyond HTTP 400

Gemini now checks rejected GenerateContent responses for context overflow
before retrying, regardless of HTTP status. Callers receive
`error.ContextWindowExceeded` without resending the same oversized prompt.
An explicit Google `API_KEY_INVALID` error takes precedence and returns
`error.LMFailure` without retrying. Ordinary transient failures still retry.

Pinned DSPy 3.5.1 returned `ContextLengthError` on HTTP 413, 429, and 503 in
both buffered and SSE loopback calls, and `AuthError` for the explicit
invalid-key case. The retained native regression failed on HTTP 413 before
the fix and passed afterward. It also checks that an ordinary 503 retries
and succeeds, and that rejected streams emit no events. Formatting and all
468 Debug tests rooted at `src/gemini.zig` passed. A standalone ReleaseSafe
consumer exercised `Gemini.completeRequest` and `Gemini.streamRequest` for
the three overflow statuses and the invalid-key case, verifying all eight
POSTs byte for byte with no retries or stream events.

No local blocker remains for this change. The full Gemini error taxonomy
and hosted inference were not verified. Next, run the full ReleaseSafe test
and examples build, then the offline DSPy reference gate; neither was rerun
in this iteration.

### Gemini terminal RPC failures on retryable HTTP statuses

GenerateContent now stops retrying when a rejected response reports a
terminal Google RPC status, even if the HTTP status alone would retry.
`INVALID_ARGUMENT`, `FAILED_PRECONDITION`, `PERMISSION_DENIED`,
`UNAUTHENTICATED`, and `NOT_FOUND` return `error.LMFailure` in buffered and
SSE requests. Context-window detection and explicit invalid-key precedence
are unchanged, and a transient `UNAVAILABLE` HTTP 503 still retries.

Pinned DSPy 3.5.1 classified all five HTTP 503 envelopes as terminal over
loopback in buffered and SSE calls. Its public LM sent one request for each
terminal case and two for the transient control. The retained native HTTP
regression observed an unexpected retry before the fix. Afterward, the
Debug test and examples build passed (878 tests, 40 steps), as did formatting.
A standalone ReleaseSafe consumer exercised `Gemini.completeRequest` and
`Gemini.streamRequest` and verified four exact POSTs, no retries, and no
events for permission denial and context overflow.

No local blocker remains. Hosted Gemini inference and the full error
taxonomy were not verified. Next, run the full ReleaseSafe test and
examples gate, then the offline reference gate; neither was rerun here.

### Gemini retries for timeouts and transient RPC failures

Buffered and streaming GenerateContent now retry HTTP 408 and recognized
transient Google RPC errors (`RESOURCE_EXHAUSTED`, `INTERNAL`, `UNAVAILABLE`,
and `DEADLINE_EXCEEDED`) even when the HTTP status alone would not retry.
Terminal RPC errors still take precedence, and the configured retry budget
still applies. Rejected attempts do not emit stream events.

Pinned DSPy 3.5.1 recovered on a second loopback POST in both modes for HTTP
408 and for all four transient RPC errors carried in HTTP 400. It did not
retry a plain HTTP 400 or a permission-denied HTTP 408. The retained native
HTTP regression failed on 408 before the fix and passed afterward. A standalone
ReleaseSafe consumer verified both public Gemini methods, exact POST bodies,
stream event order, and zero and exhausted retry budgets across 18 cases.

Formatting passed. The full ReleaseSafe test and examples build passed all
878 tests and 40 steps. No local blocker remains for this change. Hosted
inference and the complete error taxonomy were not verified. The next
recommended item is the offline DSPy reference gate
(`devenv shell -- tools/dspy_reference/check.sh`), which was not run here.

### Gemini error envelope verification

Buffered and streaming GenerateContent now recognize context-limit messages
when the HTTP error's `error` field is a string or an array, not just when
it is an object. An explicitly non-string object `message` falls back to
the HTTP status instead of using the RPC status to decide whether to retry.
A missing message still defaults to an empty string.

Pinned DSPy 3.5.1 returned `ContextLengthError` for the string and array
envelopes on HTTP 413, and `InvalidRequestError` for an HTTP 400 envelope
with `status: "UNAVAILABLE"` and `message: null`. Each buffered and streaming
call made one loopback request. The retained native HTTP regression failed
before the fix and passed afterward. Formatting and the Debug test and
examples build passed (878 tests, 40 steps). A standalone ReleaseSafe
consumer exercised both public Gemini methods and verified six exact POSTs,
no retries, and no stream events.

No local blocker remains for this fix. Hosted inference was not needed.
The next recommended item is the offline DSPy reference gate
(`devenv shell -- tools/dspy_reference/check.sh`), which was not run here.

### Gemini context-window failures inside a stream

When Gemini accepts the POST but reports a context-limit error in a later
SSE frame, `LM.completeResponses` now returns `error.ContextWindowExceeded`
instead of `error.LMFailure`. Callers can shorten the prompt and try again.
The stream sink still receives the structured provider error after any
partial text. There is no automatic retry, end event, or completed response.
Ordinary in-stream invalid requests still return `error.LMFailure`.

Pinned DSPy 3.5.1's public Gemini stream and response collector confirmed
both cases over loopback. The retained native HTTP regression failed on
the generic error before the fix and passed afterward. Formatting and the
full Debug test and examples build passed (878 tests, 40 steps). The focused
regression also passed in ReleaseSafe, and a separate ReleaseSafe consumer
verified both cases, including the exact POSTs and event order. No local
blocker remains; hosted inference was not needed.
The full ReleaseSafe build and offline DSPy reference gate were not rerun
for that change.

### Gemini request IDs on streamed errors

GenerateContent SSE error events now expose `provider_error.request_id` so
callers can correlate a failed stream with provider or gateway logs. Header
names are case-insensitive, and the first value for each recognized name
is considered in DSPy order (`x-request-id` before `request-id`). If no
recognized header supplies an ID, the field is null.

Locked DSPy 3.5.1 confirmed the header precedence on a real loopback POST.
The native loopback regression failed before the fix and passed in Debug
and ReleaseSafe. It covers the raw stream and collected completion, including
a no-header control. A standalone ReleaseSafe consumer verified one exact
POST, partial text followed by a context-length error with the request ID,
and `error.ContextWindowExceeded` from the collector. Formatting and the full
Debug test and examples build passed (878 tests, 40 steps). Hosted inference
was not needed; the full ReleaseSafe build was not run.

The offline reference gate, started before this fix, regenerated the fixtures,
round-tripped the native artifact, and matched the 687-call mock suite in
both runtimes. It also matched a 679-call recording in Zig, but its
240-second deadline expired during the later replay checks. The gate has
not passed end to end. Next, run the remaining recording checks separately
with a longer deadline, reusing the completed fixture and mock comparisons.

### Gemini retry hints on streamed errors

GenerateContent SSE now exposes `provider_error.retry_after` in seconds.
Callers can use the hint to decide when to retry; DSZig does not replay a
stream after delivering an in-stream error. Header names are case-insensitive,
and the first value for each name is used. A valid numeric `Retry-After`
takes precedence over `Retry-After-Ms`, then `X-MS-Retry-After-MS`. Invalid
and nonfinite values fall through; zero is retained. HTTP-date hints and
other rate-limit headers are not exposed.

Pinned DSPy 3.5.1 and standalone Debug and ReleaseSafe consumers agreed
on five loopback cases: `2.5`, `0.1255`, `0`, and two absent hints. Each native
consumer verified five exact POSTs and one rate-limit event per stream.
The retained HTTP regression failed before the fix and passed in both
build modes. Formatting and the full Debug test and examples build passed
(878 tests, 40 steps). No hosted inference was needed. The full ReleaseSafe
build and the remaining offline recording comparisons were not run here.
Next, finish the offline recording comparisons noted above without rerunning
the completed fixture and mock checks.

### Gemini non-string thought signatures

Buffered and streamed GenerateContent now convert non-null thinking and
answer signatures to strings instead of rejecting the response. The retained
two-turn HTTP regression failed on the buffered call before the fix and
passed in both Debug and ReleaseSafe afterward. Pinned DSPy 3.5.1 and a
standalone ReleaseSafe consumer matched all four POSTs byte for byte:
both modes replayed `9007199254740993` without rounding and `false` as
`"False"`, then returned the second-turn answer.

Formatting and the full Debug test and examples build passed (879 tests,
40 steps). No local blocker remains, and no hosted inference was needed.
The full ReleaseSafe build and the outstanding offline recording comparisons
were not run here. Next, finish those recording comparisons with a separate
deadline, reusing the completed fixture and mock checks.

### Gemini function-call continuation verification

Buffered and streamed GenerateContent now preserve truthy non-string
function-call IDs and names by converting them to strings. Falsy IDs still
use the generated correlator. A truthy part-level thought signature takes
precedence over the function-call signature; a falsy outer value falls back
to the inner value, which is retained even when it is zero.

The two-turn HTTP regression failed before the fix and passed afterward in
Debug and ReleaseSafe. A standalone ReleaseSafe consumer matched pinned
DSPy 3.5.1's request bodies byte for byte across four loopback POSTs and
replayed both tool calls on the next turn, including the exact ID
`9007199254740993` and the fallback signature `"0"`. Formatting and the full
Debug test and examples build passed (880 tests, 40 steps).

No local blocker remains for this fix. Hosted inference was not needed.
The full ReleaseSafe build and the outstanding offline recording comparisons
were not run. Next, finish those recording comparisons with a separate
deadline, reusing the completed fixture and mock checks.

### Gemini content-filter finish reasons

Buffered and streamed GenerateContent now report `content_filter` rather
than `stop` for case variants of Gemini's content-filter finish reasons.
Exact uppercase refusal codes such as `SAFETY` still take the existing
error path without publishing the rejected text.

Pinned DSPy 3.5.1 and a standalone ReleaseSafe consumer agreed over
loopback on `safety`, `Recitation`, `SAFETY`, and `MAX_TOKENS` in both
modes. The consumer verified all eight POST bodies and the SSE event
sequence. The retained native HTTP regression failed before the fix and
passed in the full Debug test and examples build (880 tests, 40 steps).
Formatting passed.

No local blocker remains for the fix; hosted inference was not needed.
The full ReleaseSafe build and remaining offline recording comparisons
were not run. Next, finish those recording comparisons with a separate
deadline, reusing the completed fixture and mock checks.

### Gemini buffered response identifiers

`Gemini.completeRequest` now exposes truthy GenerateContent `responseId`
values as strings in the canonical response, so callers can correlate
responses even when a gateway returns a numeric ID. Falsy values still
produce no ID. This does not change streamed response IDs.

Locked DSPy 3.5.1 and a standalone ReleaseSafe consumer agreed on seven
loopback responses and their exact POST bodies. The retained HTTP regression
failed before the fix because `9007199254740993` was dropped; it now checks
that all digits survive. Formatting passed. Debug and ReleaseSafe test and
example builds each passed 880 tests and all 40 steps. Native deterministic
replay consumed all 687 requests across eight adapter cases and nine pipelines.

No local blocker remains for this fix. Hosted inference was not needed, and
the full offline reference gate was not run. Next, replay the two existing
DSPy 3.5.1 live recordings in both runtimes offline, reusing the completed
fixture and mock checks.

### Gemini streamed finish markers

GenerateContent SSE now emits an end event for truthy `finishReason` values
even when a gateway sends a non-string marker. An unknown marker falls back
to `stop` unless the frame contains a tool call. Falsy markers such as `0`
and `false` do not end the stream on their own.

Pinned DSPy 3.5.1 and a standalone ReleaseSafe `Gemini.streamRequest`
consumer agreed on event order and finish reasons across six loopback
responses and sent identical POST bodies. The retained regression reproduced
the missing end event before the fix. Formatting and the full Debug test
and examples build passed (880 tests, 40 steps).

No local blocker remains for this fix. Hosted inference was not needed.
The full ReleaseSafe build was not rerun at that checkpoint. Both saved
3.5.0 recordings have since replayed offline in both runtimes: each matched
eight adapter cases and nine pipelines, consuming all 679 DSPy-recorded
and 680 DSZig-recorded requests, respectively.

### Gemini prompt-block verification

Buffered GenerateContent now rejects truthy `promptFeedback.blockReason`
values, including numeric markers, instead of returning a successful
candidate from the same response. Buffered and SSE generation share the
block check: zero and `BLOCK_REASON_UNSPECIFIED` do not block a response.

Pinned DSPy 3.5.1 rejected numeric `1` over loopback in both modes. The
retained native HTTP regression reproduced a successful buffered response
before the fix and now checks that it returns `error.LMFailure`, that SSE
emits only an invalid-request event, and that both nonblocking controls
still return the candidate. Formatting and the full Debug test and examples
build passed (880 tests, 40 steps). A standalone ReleaseSafe consumer
exercised `Gemini.completeRequest` and `Gemini.streamRequest` and matched
the six reference POST bodies byte for byte.

No local blocker remains for this fix; hosted inference was not needed.
The full ReleaseSafe test and examples build and the full offline reference
gate were not rerun. Run the ReleaseSafe build next; the saved recording
comparisons above need not be repeated for this change.

### Gemini generated media from gateways

GenerateContent now preserves inline media when a gateway returns truthy
non-string data, converting it to text rather than dropping it from a
buffered response or emitting an empty SSE delta. Buffered media also
uses the same conversion for file URIs and MIME types, with
`application/octet-stream` as the default for a falsy MIME type. Falsy data
still produces no buffered part; streamed images and audio still emit an
empty delta for falsy data. SSE does not add document or file-URI deltas.

Pinned DSPy 3.5.1 and a standalone ReleaseSafe consumer agreed over loopback
on five buffered parts and four SSE deltas, including numeric image data
`1234`, ordinary audio, and the empty-image control. Both native POSTs
matched the reference byte for byte. The retained HTTP regression found
two buffered parts instead of three before the fix and passed afterward.
Formatting and the full Debug test and examples build passed (881 tests,
40 steps).

No local blocker remains; hosted inference was not needed. Next, run the
full ReleaseSafe test and examples build. The full offline reference gate
was not rerun.

### Gemini replay of opaque thought signatures

GenerateContent now preserves truthy `thought_signature` values from a
canonical request's continuation records, rather than silently dropping
non-string values. The value keeps its JSON type, and an unsigned or falsy
thinking signature still leaves out both `thoughtSignature` and `thought`.
This changes request encoding only; response signatures are still decoded
as strings.

Pinned DSPy 3.5.1's `GeminiLM.complete` sent the exact integer
`9007199254740993` on a thinking part, omitted a false signature on a text
part, and retained an object signature on a tool call. The native loopback
regression reproduced both dropped values before the fix and matched the
reference POST byte for byte afterward in Debug and ReleaseSafe. A separate
ReleaseSafe SDK consumer verified exact POSTs from `Gemini.completeRequest`
and `Gemini.streamRequest`, including the buffered answer and SSE event
order. Formatting and the full Debug test and examples build passed
(881 tests, 40 steps).

No local blocker remains. Hosted Gemini acceptance of non-string signatures
was not tested. Next, run the full ReleaseSafe test and examples build; the
full offline reference gate was also not rerun for this change.

### Gemini malformed candidate envelopes

GenerateContent now returns `error.LMFailure` for a nonempty candidate
object where Gemini should send a candidate array. Previously, a buffered
call could report a successful empty answer, and SSE could emit a successful
end event if the frame also carried usage. Both paths still accept an empty
candidate object as an empty result, matching pinned DSPy 3.5.1.

The reference rejected the malformed envelope over loopback in both modes.
The retained native regression failed before the fix and now covers both
public APIs, including the empty-object control. A standalone ReleaseSafe
consumer verified all six loopback POST paths and bodies, rejection without
SSE events, and normal results for the empty-object and valid-array controls.
Formatting and the full Debug and ReleaseSafe test and examples builds
passed (881 tests and 40 steps in each mode).

No local blocker remains. Hosted Gemini was not exercised; loopback was
sufficient for this decoding fix. The next verification item is the full
offline DSPy reference gate, which was not rerun here.

### Gemini non-iterable content parts

Buffered and streamed GenerateContent now return `error.LMFailure` when
`candidates[0].content.parts` is a truthy number or boolean. Previously an
HTTP 200 carrying such a value could look like a successful empty answer.
The malformed SSE frame emits no events. `0`, `false`, and `null` still
behave like an empty list.

Pinned DSPy 3.5.1 rejected `1` and `true` over loopback in both modes and
accepted the three empty controls and a valid parts array. The retained
native HTTP regression reproduced the false success before the fix and
passed afterward. A standalone ReleaseSafe consumer exercised
`Gemini.completeRequest` and `Gemini.streamRequest`, verifying all 12
POST paths and bodies, the response and event outcomes, and no retries.
Formatting, the focused ReleaseSafe regression, and the full Debug test
and examples build passed (881 tests, 40 steps).

No local blocker remains. Hosted inference was not needed. The full
ReleaseSafe build and offline reference gate were not rerun for this
change. Next, run `devenv shell -- tools/dspy_reference/check.sh`.

### Gemini terminal stream usage verification

GenerateContent now validates terminal-frame usage before invoking stream
callbacks for that frame. A malformed token count returns `error.LMFailure`
without publishing the frame's text or an end event. Text from earlier valid
frames remains delivered, and a valid terminal frame still delivers its
text and reports usage at stream exhaustion.

Pinned DSPy 3.5.1 and a standalone ReleaseSafe `Gemini.streamRequest`
consumer agreed on three loopback cases: a malformed first frame, malformed
usage after valid text, and a valid terminal frame. Their POST paths and
bodies matched byte for byte. The retained regression reproduced premature
start and text callbacks before the fix. Formatting, the focused ReleaseSafe
HTTP regression, and the full Debug test and examples build passed (881
tests, 40 steps).

No local blocker remains. Hosted inference was not needed. The full
ReleaseSafe build and offline reference gate were not run in this iteration.
Next, run `devenv shell -- tools/dspy_reference/check.sh`.

### Gemini output audio token accounting

Buffered and streamed GenerateContent now select the audio usage breakdown
before validating its shape. A nonempty but malformed `candidatesTokensDetails`
leaves output audio tokens unknown rather than reporting a count from
`responseTokensDetails`. An empty primary list still falls back to the alternate
field; a nonempty primary list is authoritative, even when it has no audio rows.

Locked DSPy 3.5.1 and a standalone ReleaseSafe consumer agreed on four
loopback cases in both modes. The native consumer verified eight exact POST
bodies, unchanged output token totals, the buffered answer, and SSE event order.
The retained HTTP regression reported an integer instead of null before the
fix and passed afterward in Debug and ReleaseSafe. Formatting passed, and the
full Debug test and examples build passed (882 tests, 40 steps).

No local blocker remains for this fix. Hosted inference was not needed.
The full ReleaseSafe build and offline reference gate were not rerun.
Next, run `devenv shell -- tools/dspy_reference/check.sh`.

### Gemini malformed audio token counts

Buffered and streamed GenerateContent now reject explicit null or string
`tokenCount` values in `AUDIO` breakdown rows instead of treating them as
reported zero or parsing them as integers. Omitted counts still contribute
zero, valid counts still sum across rows, and non-audio rows are ignored.
Malformed terminal SSE frames publish no events from that frame.

Locked DSPy 3.5.1 rejected both malformed counts over loopback. A standalone
ReleaseSafe consumer matched all eight reference POST paths and bodies and
verified the buffered and streamed results for both malformed cases and both
valid controls. The retained HTTP regression failed before the fix on an
explicit null and passed afterward. Formatting and the full Debug test and
examples build passed (882 tests, 40 steps).

No local blocker remains. Hosted inference was not needed. The full
ReleaseSafe build and offline reference gate were not rerun. Next, finish
the offline DSPy reference gate (`devenv shell -- tools/dspy_reference/check.sh`).

### Gemini audio token aggregation

Buffered and streamed GenerateContent now sum audio breakdown rows before
validating the final usage counters, matching locked DSPy 3.5.1. Fractional
rows can add up to a valid integer count, including across prompt and
tool-use breakdowns, and boolean rows contribute zero or one. A final
fractional count, explicit null row count, or string row count still fails.

The retained HTTP regression reproduced the fractional-row failure before
the fix and passed after it in Debug and ReleaseSafe. A standalone ReleaseSafe
consumer exercised the public Gemini SDK over loopback and verified exact
POST paths and bodies, buffered results, and SSE results against locked DSPy.
The full Debug test and examples build passed (882 tests, 40 steps). The
offline reference gate also completed, including unchanged fixture regeneration
and the 687-request mock replay in both runtimes.

No local blocker remains. Hosted inference was not needed or exercised.
Next, run the full ReleaseSafe test and examples build; only the targeted
ReleaseSafe checks ran in this iteration.

### Gemini text inside tool results

Buffered and streaming GenerateContent now accept text inside a canonical
tool result even when that text carries continuation metadata. Gemini's
`functionResponse` receives the text, including empty lines, but not the
nested metadata. Assistant thought signatures still go back on the wire.

The retained HTTP regression failed with `error.LMFailure` before the fix
and passed afterward. A standalone ReleaseSafe consumer exercised
`Gemini.completeRequest` and `Gemini.streamRequest` over loopback:
both POST targets and bodies matched locked DSPy 3.5.1 byte for byte,
and the consumer received the expected answer and SSE start/text/end
sequence. Formatting and the full ReleaseSafe test and examples build
passed (882 tests, 40 steps), completing the previous checkpoint's
outstanding ReleaseSafe check.

No local blocker remained. Hosted inference was not needed, and the full
offline reference gate was not rerun.

### Gemini continuation on tool results

Buffered and streaming GenerateContent now accept canonical tool results
that carry their own continuation metadata. As in locked DSPy 3.5.1, the
metadata stays off the `functionResponse` wire object, while assistant
thought signatures and the tool result's content are still sent.

The retained HTTP regression returned `error.LMFailure` before the fix and
passed afterward in Debug and ReleaseSafe. A standalone ReleaseSafe consumer
exercised `Gemini.completeRequest` and `Gemini.streamRequest` over loopback:
both POST targets and bodies matched DSPy byte for byte, and the consumer
received the buffered answer and the SSE start/text/end sequence. Formatting
and the full Debug test and examples build passed (882 tests, 40 steps).

No local blocker remains. Hosted inference was not needed; the full
ReleaseSafe build and offline reference gate were not rerun for this change.
Next, verify whether GenerateContent should also omit continuation metadata
on image and document parts rather than rejecting those parts.

### Gemini continuation on media

Buffered and streaming GenerateContent no longer reject media solely because
it carries SDK continuation metadata. The metadata stays off `inlineData` and
`fileData`, matching locked DSPy 3.5.1. Assistant thought signatures still go
back on the wire. Local media paths were not part of that change.

The retained HTTP regression failed with `error.LMFailure` before the fix
and passed afterward with an inline image and a PDF attached to a tool
result. A standalone ReleaseSafe consumer exercised `Gemini.completeRequest`
and `Gemini.streamRequest` over loopback. Both POST targets and bodies
matched DSPy byte for byte, and the consumer received the buffered answer
and SSE start/text/end sequence. Formatting and the full Debug test and
examples build passed (882 tests, 40 steps).

No local blocker remains. Hosted inference was not needed. The full
ReleaseSafe build and offline reference gate were not rerun for that iteration.

### Gemini local media in GenerateContent

`Gemini.completeRequest` and GenerateContent SSE via `Gemini.streamRequest`
now accept caller-provided local media paths, including image and document
attachments in function results. The file is read when the request is encoded
and sent as base64 `inlineData`. Supply only trusted paths: the file contents
are sent to the configured endpoint. Native reads are capped at 16 MiB per
file. Gemini Live WebSocket paths are covered separately below.

Locked DSPy 3.5.1 and a standalone ReleaseSafe Zig consumer sent identical
POST targets and bodies over loopback, including a PDF tool attachment and
an image whose bytes changed between the buffered and streaming calls. The
retained regression failed with `error.LMFailure` before the fix and now
passes. It also checks that a missing file fails before credentials are
requested or any stream events are emitted. Formatting passed, and the full
test and examples builds passed in both Debug and ReleaseSafe (883 tests
and 40 steps in each mode).

The full offline reference gate (`devenv shell -- tools/dspy_reference/check.sh`)
passed after this change. DSPy regenerated the fixtures unchanged and
round-tripped the native RAG artifact byte for byte. Both runtimes matched
eight adapter cases and nine pipelines per recording, consuming all 687
mock requests and all 679 DSPy-recorded and 680 DSZig-recorded requests.
No local blocker remains. These checks did not call a hosted model or
revalidate provider credentials.

### Gemini Live local media

Gemini Live now reads local SDK media paths when encoding a streamed request
or a persistent `Gemini.LiveSession.send(.turn)` call. Each read uses the same
16 MiB per-file cap as GenerateContent. Audio-native requests also accept
local WAV and video files as realtime input; WAV sample data is sent as PCM
with its sample rate. Only supply trusted paths, because the file contents
are sent to the configured endpoint. This does not add file uploads or
change the inline-only `.audio` and `.image` session shortcuts.

The retained loopback WebSocket regression matched seven input frames
byte for byte against the locked DSPy 3.5.1 encoder, including WAV-to-PCM
conversion and a file changed between calls. It also received a streamed
reply and verified that a deleted file fails on the next session turn.
Formatting and the full Debug and ReleaseSafe test and examples builds
passed (884 tests and 40 steps in each mode). No local blocker remains.
The WebSocket proof used loopback; hosted Gemini inference was not tested.
The full offline gate (`devenv shell -- tools/dspy_reference/check.sh`)
also passed after this change. DSPy regenerated the fixtures unchanged
and round-tripped the native RAG artifact byte for byte. Both runtimes
matched eight adapter cases and nine pipelines per recording, consuming
all 687 mock requests and all 679 DSPy-recorded and 680 DSZig-recorded
requests.
+
+Audio-native streamed turns now match DSPy 3.5.0 when the conversation
+includes earlier tool calls/results or URL-only audio/video. The encoder
+omits those parts without fetching the URLs. URL-only media still disables
+automatic activity detection in setup, but only actual audio/video frames
+trigger activity markers. If no input remains, the turn sends empty
+realtime text. Persistent session turns and non-audio-native history
+encoding are unchanged.
+
+The loopback regression failed with `LMFailure` before the fix and now
+matches the pinned encoder's input frames for mixed history and URL-only
+turns. Both turns receive a reply and close without an extra input frame.
+Formatting and the full Debug build passed (884 tests across 40 steps).
+Hosted Gemini inference remains unverified.

### Gemini Live inline WAV

Audio-native `Gemini.streamRequest` now accepts inline WAV data URIs and
base64 with whitespace accepted by DSPy 3.5.0. It decodes the WAV and sends
PCM with the file's sample rate. It also accepts nonzero unused base64 pad
bits, as DSPy does, without relaxing the alphabet or padding shape.

The retained WebSocket regression failed with `LMFailure` before the fix
and passed afterward. A standalone ReleaseSafe consumer matched all three
input frames from the pinned DSPy encoder byte for byte, received a reply,
and closed the WebSocket. Formatting and the full Debug test and examples
build passed (884 tests, 40 steps).

The ReleaseSafe test and examples build passed all 40 steps on rerun.
The first run passed 883 of 884 tests; the Gemini HTTP/RPC retry test failed
without diagnostics. The same binary passed with the original seed, and the
isolated retry test passed 200 consecutive runs. The cause remains unknown.
If it recurs, capture the failing case, HTTP status and transport error
before changing retry behavior.

The locked DSPy 3.5.1 reference gate passed, including all 687 deterministic
requests, eight adapter cases and nine pipelines. Both current-version
OpenAI recordings also replayed offline. No new hosted inference was run;
Gemini Live remains verified over loopback only.

### Gemini Live explicit audio output

When a streamed Live request explicitly selects audio output and includes
an audio or video part, DSZig now disables automatic activity detection
even on models without native audio input framing. Other detection settings
are preserved, and those models still send media in `clientContent` turns.

The retained loopback WebSocket regression failed before the fix. It now
matches the pinned DSPy 3.5.1 setup and input frames byte for byte, receives
a reply, and closes the stream. Formatting passed, and the Debug and
ReleaseSafe test and examples builds each passed 884 tests across 40 steps.
The broader offline reference gate was not rerun for this change. Hosted
Gemini inference remains unverified.
The next recommended Live parity check is structured system prompts.

### Gemini Live structured system prompts

Streamed Live requests and persistent sessions now preserve an explicitly
supplied sequence of system prompt parts even when it renders as empty text.
An omitted system prompt still omits `systemInstruction`, and blank lines
between text parts are preserved.

The pinned DSPy 3.5.1 encoders produced the expected setup frames for both
Live paths. The retained regression failed before the fix and passed after it
over loopback WebSocket, checking exact setup frames, a streamed reply, and
a persistent session turn. Formatting and the full Debug and ReleaseSafe
test and examples builds passed (884 tests and 40 steps in each mode).

The full offline reference gate subsequently passed: DSPy regenerated the
fixtures unchanged, round-tripped the DSZig artifact byte for byte, and replay
matched all eight adapter cases and nine pipelines across 687 mock requests.
Hosted Gemini inference was not exercised.

### Gemini Live default output modality

`Gemini.streamRequest` defaults a missing `generationConfig.responseModalities`
to `["TEXT"]` on non-audio-native Live requests. It keeps other generation
settings and preserves an existing modality key (even `null`) unless audio
or image output takes precedence. Persistent `Gemini.live` sessions do not
acquire this default. The earlier omission matched the reference setup
builder, but not DSPy 3.5.0's public `GeminiLM.stream`, which adds `TEXT`
before sending the frame.

### Gemini Live model-name escaping

Streamed requests and persistent Gemini Live sessions now percent-encode the
model resource name in the WebSocket setup frame. They preserve `/`, `:`, and
`@`, encode spaces and non-ASCII characters, and add `models/` only when it
is missing. Ordinary model names are unchanged.

The loopback regression reproduced the unescaped setup frame before the fix.
Afterward, `Gemini.streamRequest` and `Gemini.live` each sent all three setup
frames byte for byte against the pinned DSPy 3.5.1 encoders. The stream
received a reply, and the persistent session sent its first turn.
Formatting, the focused ReleaseSafe regression,
and the full Debug test and examples build passed (884 tests, 40 steps).
Hosted Gemini and the broader offline gate were not rerun for this change.

### Gemini Live setup rejection precedes turn preparation

`Gemini.streamRequest` now waits for the WebSocket setup acknowledgement
before encoding the turn or reading local media. Previously, a missing
local file could make the request fail before the server saw the setup.
If the server rejects setup, both `Gemini.streamRequest` and `Gemini.live`
return `error.LMFailure` without sending a turn or publishing stream events.

Pinned DSPy 3.5.1 raised `InvalidRequestError` on the same loopback refusal
in both public paths. The retained Zig regression failed before the fix
because the missing file prevented the connection. After the fix, a separate
ReleaseSafe consumer checked three exact setup frames, no turn after either
refusal, and a successful streamed turn using a file created just before
the acknowledgement. Formatting, the focused ReleaseSafe regression, and
all 884 Debug tests and 40 test and example build steps passed.

The full ReleaseSafe test and examples build passed with the pinned Zig
toolchain and `-j1`: 884 tests and 40 build steps. The initial build ran
out of disk space while compiling `tests/behavior.zig`; the successful
retry started with an empty local Zig cache.

The offline DSPy 3.5.0 reference gate also passed. Fixture regeneration
produced no differences, and DSPy loaded and re-saved the 1,571-byte
native RAG artifact byte for byte. Both runtimes matched eight adapter
cases and nine pipelines per recording, replaying all 687 deterministic
mock requests and all 679 and 680 requests from the two saved model
transcripts. No fresh hosted inference was exercised.

### Gemini Live output transcription indexes

`Gemini.streamRequest` now reports output transcription at part index `0`,
matching DSPy 3.5.0. Before the fix it omitted the index, leaving consumers
without the correlator used by other text deltas for that part.

The retained WebSocket regression failed before the fix and passed afterward.
Pinned DSPy and a standalone ReleaseSafe Zig consumer both observed text at
indexes `1, 0, 0` in arrival order on the same loopback scenario. Formatting
and all 474 Debug tests rooted at `src/gemini.zig` passed. No local blocker
remains for this fix. Hosted Gemini and the full build and reference gates
were not rerun.

### Gemini Live mixed audio and transcription

A retained WebSocket regression now checks the response assembled by
`gemini.lm().completeResponses` with a stream sink. Two PCM chunks at part
index `0`, one without base64 padding, become a single WAV part. Transcription
and subsequent text at index `0` join ahead of that audio part; text at
index `1` follows it in the assembled response.

Pinned DSPy 3.5.1 and standalone Zig consumers in Debug and ReleaseSafe
matched the five deltas in arrival order, the stop reason, and all three
assembled parts, including the exact WAV bytes. The focused regression
passed in both modes without a production code change. Hosted Gemini and
the full repository gates were not rerun.

### Gemini Live cumulative usage

The mixed audio and transcription regression now checks that the assembled
response uses the latest nonempty usage snapshot, not a sum or field-by-field
merge. It covers usage nested under `serverContent`, precedence for top-level
usage and Live's `responseTokenCount`, and an empty update followed by a
terminal frame without usage.

Pinned DSPy 3.5.1 and DSZig agreed over loopback WebSocket: 5 input tokens,
6 output tokens, and 11 total, with cache-read, reasoning, and output-audio
counts preserved and the earlier input-audio count absent. Formatting and
the focused Zig regression passed in Debug and ReleaseSafe. No runtime
change was needed. Hosted Gemini and the full repository gates were not rerun.

### Gemini Live terminal-frame usage

Gemini Live now validates a frame's usage before delivering its tool-call
deltas. A terminal frame with invalid usage returns `error.LMFailure`
without exposing its tool call or emitting an end event. With valid usage,
the terminal snapshot replaces the previous one, and top-level metadata
takes precedence over metadata nested under `serverContent`.

The native WebSocket regression exercised `gemini.lm().completeResponses`
with a stream sink. Reinstating the old ordering in an isolated copy made
the malformed case expose one tool call instead of zero. The public DSPy
3.5.0 stream with scripted transport agreed on event delivery and on the
valid case's 5 input, 2 output, and 7 total tokens. All 474 tests rooted at
`src/gemini.zig` passed in Debug, and the focused regression passed in
ReleaseSafe. Hosted Gemini and the full repository gates were not rerun.

### Gemini Live interruption usage

A retained loopback WebSocket regression exercises `Gemini.live` and the
public session interrupt and receive methods. It verifies that partial
transcription and its usage arrive before the interruption event, that
top-level usage wins over nested usage, and that a frame marked both
interrupted and complete reports its usage only on `turn_end`.

Pinned DSPy 3.5.1's public Live session agreed over scripted transport.
Formatting and the focused Zig regression passed in Debug and ReleaseSafe
without a runtime change. Hosted Gemini and the full repository gates were
not rerun.

### Gemini Live usage across a tool exchange

The loopback regression now sends a tool result using the received call ID
before reading the queued usage event. It verifies that the tool-call frame's
9 tokens remain a separate `usage` event and that `turn_end` reports only the
15 tokens from the terminal frame, not their sum.

Pinned DSPy 3.5.1 agreed on the event sequence and client payloads over
scripted transport. The focused Zig regression passed in Debug and ReleaseSafe
without a runtime change. Hosted Gemini and the full repository gates were
not rerun for that regression.

### Repository verification after the Gemini changes

The full ReleaseSafe test and examples build passed all 884 tests and 40
build steps. The locked DSPy 3.5.1 offline gate also passed: fixtures
regenerated unchanged, DSPy round-tripped the DSZig artifact byte for byte,
and both runtimes replayed all 687 mock requests and both saved OpenAI
transcripts. The mock replay matched eight adapter cases and nine pipelines.

No runtime change was needed for this verification step. No fresh hosted
inference was run. Next, verify authenticated Gemini Live text and tool
round-tripping when Gemini credentials are available; loopback coverage
does not qualify the hosted service.

### Gemini Live inline audio from gateways

Streamed completions and persistent Gemini Live sessions now convert truthy
non-string inline audio data to text instead of silently emitting an empty
chunk. This matches the public DSPy 3.5.0 Live APIs over scripted transport.
The native loopback regression failed before the fix and passed in Debug
and ReleaseSafe afterward. It checks the streamed audio delta, exact WAV
assembly, and audio delivery through `LiveSession.recv`.

The full ReleaseSafe test and examples build passed all 884 tests and 40
build steps after this change. The locked DSPy 3.5.1 offline gate also
passed: fixtures regenerated unchanged, DSPy round-tripped the DSZig
artifact byte for byte, and both runtimes replayed all 687 mock requests
and both saved OpenAI transcripts.

Hosted Gemini Live text and tool round-tripping remains unverified until
`GEMINI_API_KEY` or `GOOGLE_API_KEY` is available in the launch environment.

### Gemini Live developer turns

Non-audio-native `Gemini.streamRequest` now preserves developer messages
as one `[developer]`-prefixed text part per turn, matching locked DSPy 3.5.1.
Previously the WebSocket transcript silently sent those instructions as
ordinary user parts. Live transcript turns and GenerateContent now share
the same message encoder. Audio-native framing and persistent session sends
are unchanged.

The retained loopback regression failed on the transcript before the fix
and passed afterward. A standalone ReleaseSafe SDK consumer matched the
reference setup and transcript frames byte for byte, received start/text/end,
and closed the socket. Formatting and the full Debug tests and examples
passed (884 tests, 40 build steps). The full ReleaseSafe and offline reference
gates were not rerun for this change.

### Gemini Live default modality verification

The locked DSPy 3.5.1 public `GeminiLM.stream` and `GeminiLM.live` methods
confirmed their different defaults over a scripted socket. The retained
native WebSocket regression failed before the fix on the missing `TEXT`
setting. It now checks the setup frames through `Gemini.streamRequest` and
`Gemini.live`, including preserved generation options, a present null
modality, and explicit image output, and receives a streamed reply.

Formatting and the full Debug and ReleaseSafe test and examples builds
passed (884 tests and 40 build steps per mode). The native replay consumed
all 687 mock requests and matched eight adapter cases and nine pipelines.
The broader offline reference gate was not rerun. Hosted inference remains blocked: neither
`GEMINI_API_KEY` nor `GOOGLE_API_KEY` was available. The next recommended
step is an authenticated Gemini Live text and tool round-trip once a key
is available.

### SDK inline media base64 validation

The canonical SDK now rejects inline base64 with only interior non-ASCII
whitespace, matching DSPy 3.5.0. Leading or trailing Python whitespace, or
an ASCII whitespace separator anywhere in the payload, still enables
whitespace removal for validation. Accepted data is not rewritten.

The retained `Request.fromFields` regression reproduced the false acceptance
before the fix. Afterward it matched seven locked DSPy `AudioPart` cases.
A standalone ReleaseSafe consumer exercised `Gemini.completeRequest` over
loopback: malformed audio was rejected before a POST, while a valid control
received the expected answer and matched DSPy's POST target and JSON body.

Formatting, the focused regression, and the full Debug test and examples
build passed (885 tests, 40 steps). The full ReleaseSafe build and offline
reference gate were not rerun. No local blocker remains for this fix.
Next, verify an authenticated Gemini Live text and tool round-trip when
`GEMINI_API_KEY` or `GOOGLE_API_KEY` is available.

### Gemini Live context-window failures

When Gemini Live reports a context-limit error after partial output,
`gemini.lm().completeResponses` now returns `error.ContextWindowExceeded`
instead of `error.LMFailure`, so callers can shorten the prompt or history
and try again. The stream sink still receives the partial text and provider
error, with no end event or completed response. Ordinary invalid requests
still return `error.LMFailure`.

Pinned DSPy 3.5.1's public Live stream and response collector confirmed
both cases over a scripted socket. The retained Zig WebSocket regression
failed before the fix and passed afterward, exercising both the raw stream
and the collector. A standalone ReleaseSafe consumer verified the exact
loopback setup and input frames, the error event sequence, the typed error,
and connection closure. The focused regression passed in Debug and
ReleaseSafe. Formatting and the full Debug test and examples build passed
(885 tests, 40 steps). The full ReleaseSafe and offline reference gates
were not rerun.

Hosted Gemini Live remains unverified because neither `GEMINI_API_KEY` nor
`GOOGLE_API_KEY` was available. The next recommended step is an authenticated
Live text and tool round-trip when a key is available.

### Gemini Live malformed model-turn parts

`Gemini.streamRequest` and `Gemini.LiveSession.recv` now return
`error.LMFailure` when `modelTurn.parts` is a truthy number or boolean.
Previously, a malformed terminal frame could look like a successfully
completed empty turn. `0`, `false`, and `null` still mean no parts.

Locked DSPy 3.5.1's public Live APIs confirmed these cases over a scripted
socket. The retained loopback WebSocket regression reproduced the false
success before the fix, then passed in Debug and ReleaseSafe. It tests
both Zig APIs, including the empty controls and a valid text reply. All
475 Debug tests rooted at `src/gemini.zig` passed. A standalone ReleaseSafe
consumer also verified rejection through `gemini.lm().completeResponses`
and `Gemini.LiveSession.recv`, with both setup and input frames checked
byte for byte.

The full repository and offline reference gates were not rerun. No hosted
inference was needed for this fix. The next recommended step remains an
authenticated Gemini Live text and tool round-trip once `GEMINI_API_KEY`
or `GOOGLE_API_KEY` is available.

### Gemini Live malformed tool-call lists

`Gemini.streamRequest` and `Gemini.LiveSession.recv` now return
`error.LMFailure` when `toolCall.functionCalls` is a truthy number or
boolean. Previously a malformed terminal frame could silently complete
without delivering the tool call. `0`, `false`, and `null` still mean no
calls; a valid list still delivers its tool call before the end event.

Locked DSPy 3.5.1 confirmed the same acceptance and event ordering through
its public Live APIs over a scripted socket. The retained loopback
regression reproduced the false success before the fix and passed after
it. A standalone ReleaseSafe consumer also verified that
`gemini.lm().completeResponses` returns `error.LMFailure` without publishing
a completed turn; the loopback peer checked the setup and input frames and
observed the connection close.

Formatting, the focused Debug regression, and the full ReleaseSafe tests
and examples passed (885 tests, 40 build steps). The offline reference gate
was not rerun. No hosted inference was needed for this fix. The next
recommended step is an authenticated Gemini Live text and tool round-trip
when `GEMINI_API_KEY` or `GOOGLE_API_KEY` is available.

### Gemini Live malformed model-turn entries

`Gemini.streamRequest` and `Gemini.LiveSession.recv` now return
`error.LMFailure` if a `modelTurn.parts` array contains a null, boolean,
or number. A malformed terminal frame no longer delivers its earlier text
as if the turn succeeded. This does not change how a missing or falsy
`parts` field is handled, and valid text followed by an empty object still
completes normally.

Locked DSPy 3.5.1 confirmed the rejection and event ordering through its
public Live APIs over a scripted socket. The retained loopback regression
reproduced the false success before the fix and passed in Debug after it.
A standalone Debug consumer confirmed that `gemini.lm().completeResponses`
returns `error.LMFailure` without publishing a delta or end event; the
loopback peer verified setup, input, and connection close.

Formatting passed. The full ReleaseSafe test and examples run timed out
before reporting a verdict, as did the standalone ReleaseSafe build; the
offline reference gate was not rerun. No hosted inference was needed for
this fix. Next, run an authenticated Gemini Live text and tool round-trip
to verify compatibility with the hosted service.

### Gemini Live malformed part keys

`Gemini.streamRequest` and `Gemini.LiveSession.recv` now return
`error.LMFailure` when a string or array inside `modelTurn.parts` matches a
recognized part key (`text`, `functionCall`, or `inlineData`) but cannot
supply the corresponding field. Previously, the decoder could skip that
entry, publish earlier deltas from the same frame, and report a
successful turn. Unrecognized string and array entries are still ignored.

Locked DSPy 3.5.1 confirmed rejection and accepted controls through its
public Live APIs over a scripted socket. The retained Zig WebSocket
regression reproduced the false success before the fix and passed after
it in Debug and ReleaseSafe. Formatting passed. An independent
ReleaseSafe consumer calling `gemini.lm().completeResponses` received
`error.LMFailure` with no delta or end event; the peer verified the exact
setup and input frames and observed the client disconnect.

The full repository and offline reference gates were not rerun. Hosted
inference remains unverified because neither `GEMINI_API_KEY` nor
`GOOGLE_API_KEY` was available. The next recommended step is an
authenticated Gemini Live text and tool round-trip once a key is available.

### Gemini refusal history replay

Buffered and SSE GenerateContent now replay an assistant refusal as plain
text, without forwarding refusal continuation metadata. Previously a
canonical request containing the refusal failed locally with
`error.LMFailure`, blocking the next turn.

Locked DSPy 3.5.1 confirmed the wire projection through `GeminiLM.complete`
and `GeminiLM.stream` over loopback HTTP. The retained Zig regression
reproduced the buffered failure and now checks the exact request body and
successful reply for both generation modes. Formatting and the focused
Debug and ReleaseSafe tests passed. A standalone public SDK consumer also
sent a refusal in the transcript over loopback and received the next reply.

The full repository and offline reference gates were not rerun. Hosted
Gemini Live verification still requires `GEMINI_API_KEY` or `GOOGLE_API_KEY`;
the next recommended step is an authenticated text and tool round-trip.

### SDK empty system part lists

Canonical requests now reject an explicitly empty system part list with
`error.InvalidResponse` in `Request.fromFields`, `Request.fromValue`, and
`Request.fromPayload`, matching locked DSPy 3.5.1. Use `null` (or omit `system`
in a record) when there is no system prompt. A nonempty list containing a
blank text part remains valid.

The retained regression reproduced acceptance before the fix and passed
afterward across all three entry points. A standalone ReleaseSafe consumer
rejected the empty list before contacting the provider, then used
`Gemini.completeRequest` for the blank-part control. It received the same
answer as DSPy over loopback, with identical POST targets and bodies and
one request per client. Formatting and the full Debug test and examples
build passed (886 tests, 40 steps).

No local blocker remains for this fix. The full ReleaseSafe build and
offline reference gate were not rerun. The next recommended step is an
authenticated Gemini Live text and tool round-trip when `GEMINI_API_KEY`
or `GOOGLE_API_KEY` is available; neither was present in the launch
environment.

### Gemini Live tools with no declared parameters

`Gemini.live` now sends `{"type":"object","properties":{}}` as the parameter
schema when a function tool omits `parameters`. An explicitly supplied `{}`
is still sent verbatim. Canonical GenerateContent requests already apply
the default; persistent Live sessions bypass that request constructor.

Locked DSPy 3.5.1 `GeminiLM.live` confirmed both declarations in a scripted
tool exchange. The retained native loopback regression failed on the setup
frame before the fix; afterward it matched the setup and completed the
tool-call/result exchange over WebSocket, then received the answer and turn
usage. Zig formatting, the focused WebSocket regression, and the full Debug
test and examples build passed (886 tests, 40 steps). ReleaseSafe and the
offline reference gate were not rerun for this change.

The next recommended step is an authenticated Gemini Live text and tool
round-trip. Hosted verification remains blocked: neither `GEMINI_API_KEY`
nor `GOOGLE_API_KEY` was available in the project shell.

### Gemini provider-prefixed model names

Gemini generation now strips one leading `gemini:` binding prefix when it
has a nonempty model suffix. Buffered requests, GenerateContent SSE, and
request-based Live streams use the resulting model for routing and response
metadata without rewriting the caller's request. Foreign prefixes, later
colons, and `gemini:` with no suffix remain unchanged. The persistent
`Gemini.live` session now follows the same rule; see the verification below.

Locked DSPy 3.5.1 confirmed four model spellings through buffered and SSE
loopback POSTs and confirmed the Live setup model through a scripted
socket. The retained native HTTP regression failed before the fix on
`/v1beta/models/gemini:models/gemini-3-flash:generateContent`. Afterward it
matched all eight POST targets and bodies. The retained Live WebSocket test
also passed with a prefixed request. A standalone ReleaseSafe consumer
matched all three POSTs and verified the model and answer in buffered, raw
stream, and collected stream calls.

Formatting, the focused HTTP and WebSocket regressions in Debug and
ReleaseSafe, and the full Debug tests and examples passed (887 tests, 40
build steps). The full ReleaseSafe and offline reference gates were not
rerun. Hosted Gemini Live remains blocked by unavailable credentials.
Next, verify an authenticated Live text and tool round-trip when
`GEMINI_API_KEY` or `GOOGLE_API_KEY` is available.

### Gemini malformed token score telemetry

Buffered and SSE GenerateContent now return `error.LMFailure` when a
token-score collection is a truthy non-iterable scalar, or when a
`topCandidates` object is indexed as a list. Previously, those responses
could look successful while silently dropping score data. Malformed SSE
frames publish no events from that frame. Falsy collections still mean no
scores, and valid scores still reach callers.

Locked DSPy 3.5.1 confirmed six cases in both modes over loopback HTTP,
including unused malformed alternatives and a valid `-0.5` score. The
retained regression reproduced silent success before the fix and passed
in Debug and ReleaseSafe afterward. A standalone ReleaseSafe SDK consumer
verified both public APIs and four exact POST targets and bodies. Formatting
and the full Debug tests and examples passed (887 tests, 40 build steps).
The full ReleaseSafe build and broader offline reference gate were not
rerun.

No local blocker remains for this fix. No hosted inference was needed.
The next recommended step is an authenticated Gemini Live text and tool
round-trip; neither `GEMINI_API_KEY` nor `GOOGLE_API_KEY` was available in
the project shell.

### Gemini Live peer-initiated shutdown

When the server closes a persistent `Gemini.LiveSession`, DSZig echoes
the WebSocket Close once. Further reads and text sends report
`error.PeerClosed`, and `session.close()` releases resources without
sending a second frame. This follows
[RFC 6455 §5.5.1](https://www.rfc-editor.org/rfc/rfc6455#section-5.5.1).

The retained loopback regression reads a partial transcript, then checks
the masked Close echo and expects TCP EOF. Before the fix, it saw a second
Close instead. Formatting and the full Debug test and examples build passed
(887 tests, 40 steps). A standalone ReleaseSafe consumer using the public
`Gemini.live` API also passed against an independent loopback server, which
observed one exact Close echo with code 1001 and its reason, then EOF.

No hosted inference was needed. The full ReleaseSafe and offline reference
gates were not rerun; a direct DSPy Live shutdown comparison was unavailable
because the local reference environment lacks the optional `websockets`
package. The next recommended step is still an authenticated Gemini Live
text and tool round-trip once `GEMINI_API_KEY` or `GOOGLE_API_KEY` is available.

### Gemini Live caller-initiated stream stop

When a `Gemini.streamRequest` sink returns `.stop` on a Live connection,
DSZig sends a masked WebSocket Close with normal status (1000) before
disconnecting. The call still returns `.stopped` without reading more
events or waiting for the peer to reply.

Locked DSPy 3.5.1's public `GeminiLM.stream` called the scripted socket's
`close()` exactly once when the caller closed the iterator after either
the start or the first text delta, without reading any further frames.
The retained Zig loopback regression previously saw TCP EOF before a
Close frame. It now checks both stop points for one masked Close followed
by EOF, with no terminal frame from the peer. Formatting and the focused
Debug regression passed. A standalone ReleaseSafe consumer using the public
`Gemini.streamRequest` API also passed against an independent loopback
peer that checked the setup and input frames and observed the same Close
and EOF.

The full repository and offline reference gates were not rerun. No hosted
inference was needed. The next recommended step is an authenticated Gemini
Live text and tool round-trip; neither `GEMINI_API_KEY` nor `GOOGLE_API_KEY`
was available in the project shell.

### Gemini Live rejects malformed WebSocket Close payloads

`Gemini.LiveSession.recv()` now reports `error.InvalidFrame` for a Close
payload with an invalid status or a non-UTF-8 reason. Following
[RFC 6455 §§5.5.1, 7.1.7, and 8.1](https://www.rfc-editor.org/rfc/rfc6455#section-5.5.1),
the client sends a best-effort Close with status 1002 (protocol error) or
1007 (invalid UTF-8) and disconnects without waiting for a reply. Valid
Close payloads are still echoed once and reported as `error.PeerClosed`.

Before the fix, the retained loopback regression saw the malformed UTF-8
payload echoed and received `error.PeerClosed`. It now checks malformed
UTF-8, a reserved status, a one-byte payload, and normal and empty Close
payloads. Formatting and the full Debug test and examples build passed
(887 tests, 40 steps). An independent ReleaseSafe consumer used the public
`Gemini.live` API and confirmed the two failure replies and TCP EOF before
session cleanup, plus a normal echo of a private-use status.

No local blocker remains. The full ReleaseSafe build and offline DSPy gate
were not rerun for this transport change. The next recommended step is an
authenticated Gemini Live text and tool round-trip; the project shell had
neither `GEMINI_API_KEY` nor `GOOGLE_API_KEY`.

### Gemini Live closes rejected streamed setups

When Gemini rejects setup on a request-based Live stream, `Gemini.streamRequest`
now sends a best-effort masked WebSocket Close (1000) before disconnecting.
It still returns `error.LMFailure` without preparing the turn, publishing
events, or waiting for a Close reply. The persistent `Gemini.live` API is
unchanged.

Locked DSPy 3.5.1's public `GeminiLM.stream` closed its scripted socket once
on setup rejection without sending a turn. The retained native loopback
regression saw TCP EOF instead of a Close before the fix. Afterward it
observed one masked Close followed by EOF. Formatting, the focused Debug
regression, and the full Debug test and examples build passed (887 tests,
40 steps). An independent ReleaseSafe SDK consumer also verified the
Close, EOF, `error.LMFailure`, and zero stream events over loopback.

The full ReleaseSafe and offline reference gates were not rerun. No hosted
inference was needed for this fix. The next recommended step is an
authenticated Gemini Live text and tool round-trip once `GEMINI_API_KEY`
or `GOOGLE_API_KEY` is available; neither was present in the project shell.

### Gemini Live closes streams after provider errors

Request-based Gemini Live streams now send a best-effort masked WebSocket
Close (1000) after an in-band provider error, even when response assembly
returns `error.LMFailure` or `error.ContextWindowExceeded`. They still expose
the error event after any partial output and do not wait for a Close reply.
Persistent `Gemini.LiveSession` behavior is unchanged.

Locked DSPy 3.5.1 `GeminiLM.stream` emitted start, partial text, and an error,
then closed its scripted socket once for both invalid-request and context-limit
errors. Before the fix, the retained Zig loopback regression saw TCP EOF
without a Close when collecting an invalid-request stream. It now checks both
error kinds through `Gemini.streamRequest` and `gemini.lm().completeResponses`,
including exactly one masked Close followed by EOF.

Formatting and the full Debug test and examples build passed (887 tests,
40 steps). A separate ReleaseSafe SDK consumer verified both error returns,
event order, and the Close followed by EOF against an independent loopback
peer. The full ReleaseSafe build and offline reference gate were not rerun.
No hosted inference was needed for this fix. The next recommended step is
an authenticated Gemini Live text and tool round-trip once `GEMINI_API_KEY`
or `GOOGLE_API_KEY` is available; neither was present in the project shell.

### Gemini Live disconnects on invalid WebSocket frames

`Gemini.LiveSession.recv()` now fails the connection on malformed WebSocket
framing or non-UTF-8 text. Following
[RFC 6455 §§7.1.7, 8.1, and 10.7](https://www.rfc-editor.org/rfc/rfc6455#section-7.1.7),
the client sends a best-effort masked Close with status 1002 for framing
errors or 1007 for invalid UTF-8, disconnects, and returns `error.InvalidFrame`.
Subsequent reads and sends report `error.PeerClosed`.

Before the fix, a session that rejected invalid UTF-8 still sent the next
application message. The retained public `Gemini.live` loopback regression
now checks invalid text, a reserved header bit, and an unexpected continuation
after partial output. The peer verifies the matching Close and TCP EOF before
explicit session cleanup. Existing valid and invalid Close cases remain covered.

Formatting, the WebSocket unit test, and the dedicated loopback test passed
in the pinned toolchain; the loopback passed in Debug and ReleaseSafe.
The full ReleaseSafe test and examples build timed out, and the broader Live
media test separately returned `error.LMFailure` in ReleaseSafe before the
protocol regression was split out. The offline DSPy gate was not run.
Next, isolate that broader ReleaseSafe Live failure. Authenticated Live text
and tool verification still requires `GEMINI_API_KEY` or `GOOGLE_API_KEY`.

### Gemini Live closes when turn preparation fails

After a successful WebSocket upgrade, request-based `Gemini.streamRequest`
now attempts a Close on every exit, including when an acknowledged setup is
followed by an unreadable local media file or a malformed provider payload.
Cleanup preserves the original result, does not wait for a peer reply, and
does not send a second Close if the WebSocket layer already sent one.
Persistent `Gemini.LiveSession` behavior is unchanged.

Pinned DSPy 3.5.1's `GeminiLM.stream` closed its scripted socket once when an
acknowledged setup was followed by a missing image, without sending a turn
or yielding an event. The retained native loopback regression saw TCP EOF
before any Close on the old code. It now observes a single masked Close
(1000) followed by EOF and verifies `error.LMFailure` with zero stream
events. Existing malformed-response cases verify the same close behavior.

Formatting and the full Debug test and examples build passed (889 tests,
40 steps). An independent ReleaseSafe consumer exercised the public SDK
against a loopback peer and confirmed the Close and EOF without a peer
reply. The previously failing broader Live media test also passed a focused
ReleaseSafe run before this change; the earlier failure did not recur in that
run. The full ReleaseSafe build and offline DSPy gate were not rerun.
Next, run the full ReleaseSafe gate, then the offline DSPy gate.
Authenticated Live text and tool verification remains blocked: neither
`GEMINI_API_KEY` nor `GOOGLE_API_KEY` was present in the project shell.

### Gemini Live disconnects when a message exceeds the receive budget

`Gemini.LiveSession.recv()` still returns `error.MessageTooLarge` when a
WebSocket message exceeds the receive budget, but now sends a best-effort
masked Close with status 1009
([RFC 6455 §7.4.1](https://www.rfc-editor.org/rfc/rfc6455#section-7.4.1))
and disconnects without draining the payload. Subsequent sends and receives
report `error.PeerClosed`; callers still call `close()` to release storage.

Before the fix, the retained loopback regression showed that the session
could send another application message after reporting the size error.
The regression now checks both a single oversized frame and a fragmented
message that crosses the budget on continuation. Formatting and the focused
regression passed in Debug and ReleaseSafe. A standalone ReleaseSafe consumer
using `Gemini.live` confirmed the SDK errors and, through an independent
loopback peer, one masked Close and TCP EOF while the remaining payload
was withheld.

No local blocker remains for this fix. The full ReleaseSafe test and examples
gate is the next recommended check, followed by the offline DSPy gate;
neither was rerun in that iteration. Authenticated Gemini Live text and tool
verification still requires `GEMINI_API_KEY` or `GOOGLE_API_KEY`.

### Gemini Live closes rejected persistent setups

When Gemini rejects setup after a successful WebSocket upgrade, `Gemini.live`
now attempts a masked Close with status 1000 before disconnecting, just as
the request-based streaming path does. It still returns `error.LMFailure`
without opening a session or waiting for a Close reply. Locked DSPy 3.5.1
confirmed the setup refusal through `GeminiLM.live` with a scripted socket;
the Close behavior is a native transport guarantee, guided by
[RFC 6455 §7.1.7](https://www.rfc-editor.org/rfc/rfc6455#section-7.1.7).

The retained loopback regression failed before the fix: it saw TCP EOF
instead of a Close frame. It now passes in Debug and ReleaseSafe. A
standalone ReleaseSafe consumer and independent loopback peer also observed
`error.LMFailure`, exactly one masked Close (1000), and then EOF without
sending a Close reply. Formatting passed, and the full ReleaseSafe test and
examples gate passed all 889 tests and 40 build steps.

The next recommended local check is the locked offline DSPy reference gate,
which was not rerun. Authenticated Gemini Live text and tool verification
is still blocked: neither `GEMINI_API_KEY` nor `GOOGLE_API_KEY` was available
in the project shell.

### Gemini Live releases the connection on peer Close

`Gemini.LiveSession.recv()` now echoes a valid peer Close in a masked frame
and disconnects before returning `error.PeerClosed`, as permitted by
[RFC 6455 §5.5.1](https://www.rfc-editor.org/rfc/rfc6455#section-5.5.1).
It also disconnects if writing the reply fails. Callers still call
`close()` to release session storage.

The retained `Gemini.live` loopback regression now waits for TCP EOF
before calling `close()`. Previously that wait timed out even though
the peer had received the Close reply. Both an empty Close and a Close
with a status and reason now pass in Debug and ReleaseSafe. Formatting
and all 479 Debug tests rooted at `src/gemini.zig` passed.

No local blocker remains for this fix. The full repository build and
locked offline DSPy reference gate were not rerun; the offline gate is
the next recommended local check. Authenticated Live text and tool
verification still requires `GEMINI_API_KEY` or `GOOGLE_API_KEY`;
neither was available in the project shell.

### Gemini Live releases the connection on transport EOF

If the peer disconnects without a WebSocket Close frame,
`Gemini.LiveSession.recv()` preserves the initial `error.EndOfStream`
and immediately releases the connection. Further receives and text sends
return `error.PeerClosed`; callers still call `close()` to free session
storage. This follows [RFC 6455 §7.2.1](https://www.rfc-editor.org/rfc/rfc6455#section-7.2.1)
for abnormal transport closure.

The retained loopback regression reproduced a successful text send after
EOF before the fix. It now passes in Debug and ReleaseSafe for EOF both
between frames and inside a frame payload. An independent public
`Gemini.live` consumer received partial text and then the expected errors
in both cases. The peer saw TCP EOF with no intervening WebSocket bytes
before the consumer called `close()`. Formatting and all 479 Debug tests
rooted at `src/gemini.zig` passed.

No local blocker remains for the native fix. The locked DSPy Live probe
could not run because its reference environment lacks `websockets`.
Hosted Gemini Live was not exercised; it requires Gemini credentials.
Next local check: `devenv shell -- tools/dspy_reference/check.sh`.
The full repository build and offline reference gate were not rerun.

### Gemini Live disconnects after a WebSocket read timeout

`Gemini.LiveSession.recv()` preserves the original WebSocket receive error
and disconnects rather than trying to resume a partially consumed frame.
A read timeout still surfaces as `error.ReadFailed`; subsequent sends and
receives return `error.PeerClosed`. Call `close()` to release session storage.
This is native transport behavior, following the fail-connection guidance in
[RFC 6455 §7.1.7](https://www.rfc-editor.org/rfc/rfc6455#section-7.1.7).

The retained public API regression withholds the rest of a frame without
closing the peer socket. Before the fix, a text send succeeded after the
timeout and the peer received a new frame. After the fix, the peer saw TCP
EOF before application cleanup, with no additional WebSocket bytes.
Formatting, all 479 Debug tests rooted at `src/gemini.zig`, the targeted
ReleaseSafe regression, and an independent ReleaseSafe `Gemini.live` smoke
against a loopback peer passed.

No local blocker remains for this transport fix. The full repository and
offline reference gates were not rerun. Authenticated Gemini Live still
requires provider credentials and was not exercised. Next local check:
`devenv shell -- tools/dspy_reference/check.sh`.

### Gemini Live disconnects after a WebSocket write failure

`Gemini.LiveSession.send()` preserves the original transport write error and
disconnects. A failed write may already have sent part of a frame, so the
client sends neither another message nor a Close frame on that connection
([RFC 6455 §§7.1.7 and 7.2.1](https://www.rfc-editor.org/rfc/rfc6455#section-7.1.7)).
Subsequent text sends and receives report `error.PeerClosed`, even if there
was a queued event. Call `close()` to release session storage. Errors while
preparing local input do not close the connection.

The retained public API regression forces a write deadline after setup.
Before the fix, the next send succeeded and the peer received the first
byte of a WebSocket frame. Afterward, the peer saw TCP EOF before application
cleanup, with no additional frame bytes. Formatting, the focused ReleaseSafe
regression, and the full Debug test and examples build (890 tests, 40 steps)
passed. An independent ReleaseSafe consumer also observed `error.WriteFailed`
followed by `error.PeerClosed` on receive and send after a real loopback TCP
reset.

### Offline replay of saved DSPy 3.5.0 recordings

Both saved OpenAI recordings passed through the native `zig build replay`
CLI and locked DSPy 3.5.1's `check_live.py`. Each runtime consumed all 679
DSPy-recorded requests and all 680 DSZig-recorded requests. For each
recording, eight adapter cases and nine pipelines matched, including
scores, optimizer trials, and saved artifacts. No runtime code or
recordings needed to change.

This closes the pending recording comparison without repeating the
completed fixture and deterministic mock checks. The full ReleaseSafe
build and offline reference gate were not rerun, and no new hosted
inference was performed. Next, verify an authenticated Gemini Live text
and tool round-trip once `GEMINI_API_KEY` or `GOOGLE_API_KEY` is available;
neither was configured in the project shell.

### Gemini Live rejects ambiguous WebSocket upgrades

Both Gemini Live APIs now require a single `Upgrade` response header whose
value is `websocket`, ignoring case, as specified by
[RFC 6455 §4.1](https://www.rfc-editor.org/rfc/rfc6455#section-4.1).
The `Connection` header still accepts a list containing the `Upgrade`
token. Invalid upgrades disconnect before the client sends Gemini setup.

Before the fix, the loopback peer saw the first setup-frame byte after
returning `Upgrade: h2c, websocket`. The retained regression now checks that
both `Gemini.live` and `Gemini.streamRequest` send no frame for a protocol
list or duplicate `Upgrade` headers. A standalone ReleaseSafe consumer
confirmed both rejections and completed a text turn using a valid mixed-case
`Upgrade` and a multi-token `Connection` header. Formatting and the full
Debug test and examples build passed (891 tests, 40 steps).

The full ReleaseSafe build and offline DSPy gate were not rerun. Hosted
Gemini Live remains unverified: neither Gemini key was configured in the
project shell. Next, verify an authenticated Live text and tool round-trip
when a key is available.

### Gemini Live accepts informational responses before the upgrade

Both `Gemini.live` and `Gemini.streamRequest` now skip up to 16 interim HTTP
1xx responses before validating the WebSocket upgrade. An interim response
such as `103 Early Hints` no longer prevents a valid `101 Switching Protocols`
from opening the connection. A non-101 final response still fails the
handshake. This follows [RFC 9110 §15.2](https://www.rfc-editor.org/rfc/rfc9110#section-15.2)
and preserves the upgrade checks in [RFC 6455 §4.1](https://www.rfc-editor.org/rfc/rfc6455#section-4.1).

The retained loopback regression failed with `error.InvalidUpgrade` before
the fix. It now completes a text turn through both public APIs after a 103
and a 100. A standalone ReleaseSafe consumer and independent loopback peer
confirmed a successful turn after 16 interim responses, plus rejection
without sending setup after 17 or after a final 403. Formatting and the
full Debug test and examples build passed (892 tests, 40 steps).

No local blocker remains. The full ReleaseSafe build and the offline DSPy
gate were not rerun. The next recommended local check is the full
ReleaseSafe test and examples build. An authenticated Gemini Live text and
tool round-trip remains blocked until `GEMINI_API_KEY` or `GOOGLE_API_KEY`
is available.

### Gemini Live requires HTTP/1.1 for WebSocket upgrades

`Gemini.live` and `Gemini.streamRequest` now reject an `HTTP/1.0 101`
response before sending Gemini setup, even when the upgrade headers and
accept key are valid. WebSocket Upgrade uses HTTP/1.1
([RFC 9110 §7.8](https://www.rfc-editor.org/rfc/rfc9110#section-7.8),
[RFC 6455 §4.2.2](https://www.rfc-editor.org/rfc/rfc6455#section-4.2.2)).

The retained loopback regression observed the first setup byte before the
fix and now verifies disconnect without a frame through both public APIs.
A standalone ReleaseSafe client independently confirmed rejection with
peer EOF and completed a text turn over HTTP/1.1. Formatting, the
focused Debug regression, and the full ReleaseSafe test and examples
build passed (892 tests, 40 steps).

No local blocker remains. The locked offline DSPy gate was not rerun and
is the next recommended local check. Authenticated Gemini Live text and
tool verification still requires `GEMINI_API_KEY` or `GOOGLE_API_KEY`;
neither was available in the project shell.

### Gemini Live closes upgraded connections on local setup failure

If `Gemini.live` cannot prepare setup after a successful WebSocket upgrade,
it now attempts one masked Close with status 1000 before disconnecting. It
preserves the original error and does not wait for a Close reply. This
uses the Close frame defined in [RFC 6455 §7.1.2](https://www.rfc-editor.org/rfc/rfc6455#section-7.1.2),
consistent with the cleanup already used by `Gemini.streamRequest`.

The retained loopback regression calls the public API with invalid setup
extensions. Before the fix the peer saw EOF without a Close; afterward it
saw a masked Close followed by EOF, with no setup frame, while the caller
still received `error.LMFailure`. Formatting, the focused Debug regression
and all nine tests in the focused ReleaseSafe run passed.

The locked offline DSPy gate passed before the fix: fixture regeneration
was unchanged, DSPy round-tripped the native artifact, and both runtimes
replayed the 687-request mock transcript and the 679- and 680-request saved
recordings. The full post-fix ReleaseSafe test and examples build passed
892 of 893 tests; the `typed Predict store follows provider policy over HTTP
and distinguishes cache and replay requests` test failed without output.
Isolate that failure next before treating the full gate as green.
Authenticated Gemini Live text and tool verification remains blocked:
neither `GEMINI_API_KEY` nor `GOOGLE_API_KEY` was available.

### Gemini Live rejects HTTP body framing during WebSocket upgrade

`Gemini.live` and `Gemini.streamRequest` now reject `Content-Length` and
`Transfer-Encoding` on informational HTTP responses, including the `101`
upgrade. [RFC 9110 §8.6](https://www.rfc-editor.org/rfc/rfc9110#section-8.6)
and [RFC 9112 §6.1](https://www.rfc-editor.org/rfc/rfc9112#section-6.1)
forbid these headers on all 1xx responses. Valid interim responses can
still precede an upgrade.

Before the fix, the retained loopback regression saw the client start
sending its setup frame after a `101` with `Content-Length: 0`. The
regression now checks both headers on interim and final responses and
verifies that the peer receives EOF before any setup frame. Formatting
and the focused Debug and ReleaseSafe tests passed, including the valid
interim-response control. A standalone ReleaseSafe consumer confirmed
`InvalidUpgrade` for sessions and `LMFailure` with no events for streams.

No local blocker remains for this fix. The full build and offline reference
gate were not rerun in that iteration. Hosted Gemini Live verification still
needs credentials.

### ReleaseSafe predictor-store verification

The previously failing typed `Predict.call` store regression passed 200
isolated ReleaseSafe runs. The full ReleaseSafe test and examples build
also passed (893 tests, 40 steps). The historical failure did not recur,
so its cause remains unknown and provider behavior was not changed. The
expected store wire fields and Anthropic adaptations were checked against
the locked DSPy 3.5.1 provider source.

The retained regression now identifies the provider, store setting, and
whether a failure occurred during loopback, cache lookup, or replay. A
disposable wrong-wire assertion failed as expected and printed
`store loopback failed (chat, disabled)`. After the diagnostic change,
formatting passed and the ReleaseSafe gate succeeded again, rerunning all
98 behavior tests and reusing the other successful test results.

Next, run the locked offline DSPy gate against the current tree; it was not
rerun here. Authenticated Gemini Live text and tool verification remains
blocked until `GEMINI_API_KEY` or `GOOGLE_API_KEY` is available.

### Persistent Gemini Live model bindings

`Gemini.live` now strips one leading `gemini:` binding prefix before
encoding its WebSocket setup, just like request-based Gemini calls. An
application can reuse `gemini:models/gemini-2.5-flash` without sending the
invalid resource `models/gemini:models/gemini-2.5-flash` to the provider.

The retained WebSocket regression reproduced that exact setup mismatch
before the fix and passed afterward in Debug and ReleaseSafe. A standalone
ReleaseSafe consumer used the public session API over loopback. Its setup
and text turn matched locked DSPy 3.5.1 on a scripted socket using the bare
model resource. The native session received text and `turn_end`, then
sent a normal Close. Formatting and the full Debug test and examples
build passed (893 tests, 40 steps).

The locked offline DSPy gate passed on the starting tree, including
unchanged fixture regeneration and replay of the mock suite and both
saved DSPy 3.5.0 recordings. It was not rerun after this session-only
change. The full ReleaseSafe build was not rerun either; the focused
regression and standalone smoke passed in that mode. Next, verify an
authenticated Gemini Live text and tool round-trip when `GEMINI_API_KEY`
or `GOOGLE_API_KEY` is available. No hosted inference was run here.

### Gemini Live rejects sends before preparing input after disconnect

`Gemini.LiveSession.send()` now returns `error.PeerClosed` as soon as it
detects a disconnected transport, before encoding the turn or reading a
local media file. On a connected session, a local input error still leaves
the connection usable. After the application calls `close()`, sends
continue to return `error.SessionClosed`. The locked DSPy 3.5.1 session
also rejects sends on an explicitly closed session before encoding input;
DSZig separately reports a transport disconnect, consistent with
[RFC 6455 §7.1.4](https://www.rfc-editor.org/rfc/rfc6455#section-7.1.4).

The retained loopback regression reproduced `error.LMFailure` instead of
`error.PeerClosed` for a media turn after disconnect. It now checks both
outcomes and confirms that the peer receives no extra frame. Formatting,
the focused ReleaseSafe regression, and the full Debug test and examples
build passed (893 tests, 40 steps). A standalone ReleaseSafe consumer
also completed a text exchange between a missing-file error and a peer
Close, then confirmed `PeerClosed` before cleanup and `SessionClosed`
afterward. Its peer observed one masked Close followed by EOF.

No local blocker remains for this fix. The full ReleaseSafe build and
offline DSPy gate were not rerun. Next, verify an authenticated Gemini
Live text and tool round-trip when `GEMINI_API_KEY` or `GOOGLE_API_KEY`
is available; neither was configured in the project shell.

### Gemini Live Unicode text frames

`Gemini.streamRequest` and `Gemini.live` now ASCII-escape Unicode in their
WebSocket JSON, matching locked DSPy 3.5.1. Ordinary text decodes unchanged,
including supplementary characters. Python-style lone surrogates are
preserved as JSON escapes rather than emitted as invalid UTF-8 bytes.

The retained loopback regression reproduced the setup-frame mismatch
before the fix. It now verifies the setup and turn frames and completes
a text exchange through both public APIs. Formatting, the full Debug test
and examples build (894 tests, 40 steps), and the focused ReleaseSafe run
passed. An independent ReleaseSafe session smoke also verified that the
peer decoded both frames as UTF-8, recovered the original strings, and
observed a normal Close and EOF.

No local blocker remains. The full ReleaseSafe build and offline DSPy gate
were not rerun. Next, verify an authenticated Gemini Live text and tool
round-trip when `GEMINI_API_KEY` or `GOOGLE_API_KEY` is available; neither
was configured in the project shell. No hosted inference was used here.

### Gemini Live ignores binary messages that are not UTF-8

`Gemini.live` and `Gemini.streamRequest` now skip binary WebSocket messages
that are not valid UTF-8 before interpreting them as JSON. Previously, a
raw surrogate encoded in a binary message could reach the caller as text
or be treated as a setup error. Valid binary JSON still works, including a
Unicode character split across WebSocket fragments. The WebSocket protocol
handling for invalid text messages is unchanged.

Locked DSPy 3.5.1 skipped the malformed messages during setup and the turn
through both public APIs on a scripted socket. The retained native
loopback regression reproduced the stray text before the fix and now
checks that both APIs complete the turn with only the valid reply.
Formatting, the focused ReleaseSafe run (11 tests), and the full Debug
test and examples build (895 tests, 40 steps) passed. A standalone
ReleaseSafe session also completed a loopback turn; the peer observed a
normal Close and TCP EOF.

No local blocker remains. The full ReleaseSafe build and offline DSPy gate
were not rerun. The next recommended step is an authenticated Gemini Live
text and tool round-trip once `GEMINI_API_KEY` or `GOOGLE_API_KEY` is
available; neither was configured in the project shell.

### Gemini streamed provider error classification

Gemini Live and GenerateContent SSE now classify in-band errors using the
provider's actual message. If the message is missing, the provider code is
still displayed, but text such as `Token limit exceeded` in that code alone
no longer causes `LM.completeResponses` to return
`error.ContextWindowExceeded`.

Locked DSPy 3.5.1's public `GeminiLM.stream` confirmed the distinction on a
scripted socket. The retained WebSocket regression failed before the fix
and now checks both `Gemini.streamRequest` and `LM.completeResponses`,
including a real context-limit message as a positive control. Formatting
and the full ReleaseSafe test and examples build passed (895 tests, 40
steps). A standalone ReleaseSafe consumer also verified the corrected
error event over loopback GenerateContent SSE.

No local blocker remains for this fix. The full offline DSPy gate was not
rerun. The next recommended step is an authenticated Gemini Live text and
tool round-trip; neither `GEMINI_API_KEY` nor `GOOGLE_API_KEY` was available
in the project shell.

### Gemini Live object-shaped output parts

When a gateway sends `modelTurn.parts` as an object such as `{"text":"lost"}`
instead of a parts array, Gemini Live now returns `error.LMFailure` rather than
silently discarding the text and reporting a successful empty turn. Objects
with only unrecognized keys are still ignored, matching locked DSPy 3.5.1.

The locked reference confirmed both cases through public `GeminiLM.stream`
and `GeminiLM.live` calls on a scripted socket. The native loopback regression
reproduced the false success before the fix and passed afterward through
`Gemini.streamRequest`, `LM.completeResponses`, and `Gemini.LiveSession.recv`.
Formatting, the focused ReleaseSafe test, and the full Debug test and examples
build (895 tests, 40 steps) passed. The full ReleaseSafe build and offline DSPy
gate were not rerun.

No local blocker remains. The next recommended step is an authenticated Gemini
Live text and tool round-trip; neither `GEMINI_API_KEY` nor `GOOGLE_API_KEY`
was available in the project shell.

### Gemini streamed judgment answers

`gemini.lm().completeResponses` now exposes a single JSON-object answer as
a canonical data part when the response schema contains a judgment, matching
buffered Gemini responses. Text callbacks still receive the original deltas,
and a schema without judgments leaves the assembled answer as text.

Locked DSPy 3.5.1 confirmed both cases by materializing a public
`GeminiLM.stream` over a scripted Live socket. The retained native regression
uses a loopback WebSocket and splits the answer across two frames. It failed
before the fix because the judgment came back as text, then passed in
ReleaseSafe. Formatting and the full ReleaseSafe test and examples build
passed (896 tests, 40 steps). The offline DSPy gate was not rerun.

No hosted calls were needed. The next recommended step remains an
authenticated Gemini Live text and tool round-trip; neither `GEMINI_API_KEY`
nor `GOOGLE_API_KEY` was available in the project shell.

### Gemini Live duplicate tool names

Persistent `Gemini.live` now returns `error.InvalidResponse` for duplicate
tool names before opening a connection, matching DSPy 3.5.0 `LiveConfig`.
The loopback regression saw duplicate declarations reach the peer before the
fix. It now verifies that the peer's first connection carries distinct
declarations and completes a text and tool round-trip.

The focused ReleaseSafe checks passed (12 tests), as did the full ReleaseSafe
test and examples build (896 tests, 40 steps) and the locked offline DSPy gate.
A fresh Zig project also fetched the versioned package from a local release
archive and ran an exact-match metric through the exported `dszig` module.
No hosted requests were made. Authenticated Gemini Live remains unverified
and is not a release requirement. GitHub-hosted jobs did not start because
of an account billing or spending-limit issue. Clear that issue and run the
Linux and macOS matrix before merging; the local pass does not replace it.

