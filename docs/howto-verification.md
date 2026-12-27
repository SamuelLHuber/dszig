# Running the verification suite

How to reproduce the differential fuzzing, cross-runtime verification and
authenticated live inference gates yourself.

## Trace-seeded adapter differential fuzzing

`tools/dspy_reference/adapter_fuzz.py` turns committed executable transcripts
into a deterministic adapter fuzz corpus. It extracts the typed and indented
assistant completions from the 687-request mock recording and the two
DSPy-recorded gpt-5.6/6-luna live transcripts, then applies seeded mutations:
truncation, prose/code-fence wrapping, Unicode insertion, malformed chat
markers, malformed or repaired JSON, type confusions, duplicate/missing/extra
fields, malformed XML tags, Unicode whitespace in opening/closing tag syntax and cross-adapter inputs.

The default gate is 1,000 cases for each fixed seed 0, 1 and 2 (3,000 cases).
DSPy 3.5.0 executes every case through the real `ChatAdapter.parse`,
`JSONAdapter.parse` or `XMLAdapter.parse`; `tools/adapter_fuzz_consumer.zig`
executes the same input through DSZig's public adapter API. Successful output
values compare losslessly, including integer width, binary64 bits, container
order and Unicode. Failures compare broad categories (`adapter_parse` versus
success); Python exception classes/messages are not reproduced as Zig error
types. Every mismatch report includes the seed, transcript source case,
mutation and complete mutated completion needed to replay it.

```sh
# Normally run as part of tools/dspy_reference/check.sh. Direct local run:
uv run --project tools/dspy_reference --locked \
  tools/dspy_reference/adapter_fuzz.py generate /tmp/adapter_fuzz.json
zig build-exe -fllvm --dep dszig -Mroot=tools/adapter_fuzz_consumer.zig \
  -Mdszig=src/root.zig -femit-bin=/tmp/adapter_fuzz_consumer
/tmp/adapter_fuzz_consumer /tmp/adapter_fuzz.json /tmp/adapter_fuzz_native.json
uv run --project tools/dspy_reference --locked \
  tools/dspy_reference/adapter_fuzz.py compare /tmp/adapter_fuzz.json /tmp/adapter_fuzz_native.json
```

This is parser/adapter evidence only. It does not replace the end-to-end
module/optimizer stream, provider-wire or concurrent-evaluation evidence below,
or full-suite transcript replay. Generation is byte-reproducible for the same
commits and pinned Python environment; a corrupted native-output negative
control exits nonzero and writes `zig-out/adapter_fuzz_mismatches.json`.

## Scripted-stream module and optimizer differential fuzzing

`tools/dspy_reference/module_fuzz.py` is the next layer above adapter parsing.
It generates deterministic completion streams, executes them through real DSPy
3.5.0 modules, and records DSPy's actual outcome. `tools/module_fuzz_consumer.zig`
then executes the same streams through DSZig's public APIs. The default gate is
100 cases per kind for each fixed seed 0 and 1: 2,400 total cases across
`Predict`, `ChainOfThought`, `ReAct`, `BestOfN`, `Refine`,
`MultiChainComparison`, `BootstrapFewShot`, restricted-seed
`BootstrapFewShotWithRandomSearch`, `COPRO`, restricted-manual `MIPROv2`,
`SIMBA` and `GEPA`.

```sh
# Normally run as part of tools/dspy_reference/check.sh. Direct local run:
uv run --project tools/dspy_reference --locked \
  tools/dspy_reference/module_fuzz.py generate /tmp/module_fuzz.json
zig build-exe -fllvm --dep dszig -Mroot=tools/module_fuzz_consumer.zig \
  -Mdszig=src/root.zig -femit-bin=/tmp/module_fuzz_consumer
/tmp/module_fuzz_consumer /tmp/module_fuzz.json /tmp/module_fuzz_native.json
uv run --project tools/dspy_reference --locked \
  tools/dspy_reference/module_fuzz.py compare /tmp/module_fuzz.json /tmp/module_fuzz_native.json
```

The comparison is stronger than parse-only equality:

- every LM request compares by an exact length-delimited SHA-256 digest of role,
  text content, tool-call IDs/names/arguments and tool-result row identity;
- successful typed outputs compare losslessly;
- ReAct output fields, structured trajectory/history events, termination
  reasons and consumed-call counts compare;
- BestOfN/Refine attempt budgets, thresholds, optional no-selection results and
  consumed-call counts compare;
- Predict cases systematically vary dynamic instruction whitespace, including
  leading blank/indentation, eight-column tabs, Unicode and uniform indentation;
  a deterministic subset round-trips program state before inference, exercising
  DSPy's clean-on-save/clean-on-read instruction behavior;
- ReAct streams include deliberate arbitrary tool execution failures in addition
  to submit validation failures; Python traceback text canonicalizes to the same
  broad execution-error marker as native `ToolFailed` while request digests,
  structured history, termination and final outputs remain exact;
- MultiChainComparison completion formatting and exact M validation compare;
- BootstrapFewShot compiled artifacts and cumulative error counts compare;
- generated optimizer cases vary the error budget (0, 1 or 10 failures), so
  compile-time failure propagation is part of the gate;
- random-search candidate seeds, binary64 scores/subscores, best-program
  artifacts and consumed-call counts compare;
- COPRO candidate instructions/prefixes, depths, scores and compiled artifacts
  compare;
- restricted-manual MIPROv2 instruction candidates, TPE trial parameters,
  binary64 scores, evaluation counts and compiled artifacts compare;
- SIMBA candidate scores, train scores, feedback-driven instruction edits and
  compiled artifacts compare;
- GEPA reflection-driven instruction candidates, validation scores, best-index
  selection, metric-call counts and compiled artifacts compare;
- XML/Chat-to-JSON fallback is visible because fallback consumes another
  scripted completion; `adapter_parse`, ReAct no-submit/submit-failed,
  MultiChainComparison attempt-count, missing-answer, evaluation-cancellation
  and COPRO no-candidate failure categories compare exactly;
- the native consumer asserts that fixed workspace memory returns to zero after
  every case, so cases cannot leak scratch state into each other;
- unclassified Python exception classes would still compare only broad
  success-versus-failure, because they are not Zig's public error interface;
  the deterministic corpus's failure cases currently all land in exact categories.

Random-search evaluation is pinned to serial DSPy execution (`num_threads=1`)
because a shared scripted response stream is order-sensitive; concurrent
provider workers would legitimately consume different completions depending on
thread scheduling. DSPy may retain boolean metric results in per-example
subscores while DSZig's static metric interface returns binary64 scores, so the
comparator normalizes boolean subscores to `0.0`/`1.0` only there.

COPRO, MIPROv2, SIMBA and GEPA use directed-stream generation: a Python LM
adapts role-appropriate completions to DSPy's prompts, records the exact stream,
and DSZig then replays that fixed stream. The exact request digests close the
prompt-construction gap for this corpus, while the directed generator reaches
deep optimizer behavior that fixed transcripts would not. Refine/SIMBA feedback
prompts inspect Python source; the receipt carries pinned DSPy `Predict` and
harness reward source once, and DSZig supplies those explicit strings through
the existing source-code options.

Python tool execution observations include Python traceback frames. File paths
and frame text cannot be a cross-language public interface, but ReAct's
missing-final-output validation is semantic: request digests and structured
history compare its exact `InvalidArguments` category. Arbitrary Python tool
tracebacks compare as one canonical execution-error marker; successful tool
values and unknown-tool observations still compare exactly. Dynamic instructions follow
CPython `inspect.cleandoc` semantics, including eight-column tab expansion and
uniform indentation removal, because that is how DSPy's `signature.instructions`
property exposes them. MIPROv2 is restricted to manual two-candidate/no-demo/no-minibatch
mode with aware proposers disabled. The slice still does not fuzz finetuning or
arbitrary user module graphs. A corrupted native-output negative control exits
nonzero and writes `zig-out/module_fuzz_mismatches.json`.

## Provider-wire JSON and SSE differential fuzzing

`tools/dspy_reference/wire_fuzz.py` generates exact OpenAI Responses and Chat
Completions HTTP bodies, executes them against real DSPy 3.5.0 over loopback,
and records either high-level `dspy.LM` convenience output or lm15 canonical
stream events. `tools/wire_fuzz_consumer.zig` serves the same bytes to DSZig's
public OpenAI LM implementation. The default gate is 50 cases for each fixed
seed 0 and 1 (100 cases).

JSON cases vary status/error bodies, output shapes and wrong container types,
missing content/text/tool fields, empty choices, refusals, split and Unicode
text, scalar/list type confusion, reasoning items, tool calls, partial/list/Unicode
arguments and ignored entries. A minority also corrupt the otherwise valid JSON
bytes by truncation, appended garbage, quote damage or duplicate closers. Chat SSE cases vary role omission, usage presence,
finish reasons, tool-call fragments, Unicode, unknown fields, split data lines,
comments, malformed chunks, missing/late terminal events and stream error events.
Request shapes vary single-message and multi-turn user/assistant history,
short/Unicode/indented/long prompt text, and safe generation options
(`temperature`, `top_p` and `max_tokens`). Every loopback request body compares
by exact byte count and SHA-256, closing the outgoing request-serialization gap
for these cases. Successful values compare losslessly. JSON failures compare
success-versus-failure agreement only: Python concrete exception classes and
messages are retained in the corpus as audit evidence, but DSZig's public
provider boundary exposes broad `error.LMFailure`, so Python exception taxonomy
is not a cross-language oracle. SSE failures additionally preserve and compare
the canonical event prefix consumed before the failure. Stream events compare event kind, payload
text/tool fields, finish reason and normalized usage counters. DSZig's sink is
the lower-level provider stream and observes a terminal provider-error event;
DSPy exposes the checked lm15 engine stream, whose guard raises before yielding
that event, so failure comparisons use the public prefix both engines yield.

```sh
# Normally run as part of tools/dspy_reference/check.sh. Direct local run:
uv run --project tools/dspy_reference --locked \
  tools/dspy_reference/wire_fuzz.py generate /tmp/wire_fuzz.json
zig build-exe -fllvm --dep dszig -Mroot=tools/wire_fuzz_consumer.zig \
  -Mdszig=src/root.zig -femit-bin=/tmp/wire_fuzz_consumer
/tmp/wire_fuzz_consumer /tmp/wire_fuzz.json /tmp/wire_fuzz_native.json
uv run --project tools/dspy_reference --locked \
  tools/dspy_reference/wire_fuzz.py compare /tmp/wire_fuzz.json /tmp/wire_fuzz_native.json
```

This is loopback OpenAI wire evidence only. It proves exact request bytes for
the generated profile matrix, not serialization of every possible lm15 request.
It does not cover Responses SSE,
provider retries/timeouts, authentication behavior, non-OpenAI providers or a
live network. A corrupted native-output negative control exits nonzero and
writes `zig-out/wire_fuzz_mismatches.json`.

## Concurrent-evaluation differential fuzzing

`tools/dspy_reference/concurrency_fuzz.py` generates deterministic arithmetic
evaluation rows and executes them with real DSPy `Evaluate(num_threads=1, 2 or
4)`. `tools/concurrency_fuzz_consumer.zig` executes the same rows through
DSZig's bounded `parallel.Evaluator`. The default gate is 50 cases for each
fixed seed 0 and 1 (100 cases), varying row count, wrong answers, program and
metric failures, failure_score, worker count and serial error budgets.

The gate compares input-order detailed rows, retained/failed predictions,
failure_score substitution, binary64 row scores, aggregate score and outcome.
Both sides also record distinct worker use in the arithmetic program after a
small scheduling yield. Exact counts, and even whether more than one worker
wins a tiny deterministic parallel queue, are scheduler-dependent, so worker
use is not a behavioral equality oracle and is not stored in generated
receipts. The comparator still requires the native count to stay within one to
`num_threads`; an omitted or out-of-range count fails comparison. Serial cases also use deterministic
`max_errors` budgets of one, two or row-count-plus-one, so error-limit
cancellation itself is part of the oracle; DSPy's cancellation exception and
DSZig's `error.ExecutionCanceled` compare as one exact category. Parallel cases keep the budget above
the row count because cancellation timing under concurrent scheduling cannot
provide a stable cross-runtime oracle. The deterministic module uses no
LM, isolating worker execution, result reassembly and aggregation rather than
provider behavior.

```sh
# Normally run as part of tools/dspy_reference/check.sh. Direct local run:
uv run --project tools/dspy_reference --locked \
  tools/dspy_reference/concurrency_fuzz.py generate /tmp/concurrency_fuzz.json
zig build-exe -fllvm --dep dszig -Mroot=tools/concurrency_fuzz_consumer.zig \
  -Mdszig=src/root.zig -femit-bin=/tmp/concurrency_fuzz_consumer
/tmp/concurrency_fuzz_consumer /tmp/concurrency_fuzz.json /tmp/concurrency_fuzz_native.json
uv run --project tools/dspy_reference --locked \
  tools/dspy_reference/concurrency_fuzz.py compare /tmp/concurrency_fuzz.json /tmp/concurrency_fuzz_native.json
```

This complements the cancellation and scheduler tests in `tests/parallel.zig`;
it does not claim stable ordering for cancellation or racing provider streams.
A corrupted native-output negative control exits nonzero and writes
`zig-out/concurrency_fuzz_mismatches.json`.

## Cross-runtime verification

```sh
# Native modules, independent golden fixtures, behavior, full-suite replay,
# positional trace selection, Optuna and compile-fail cases:
zig build test examples --summary all
zig build test examples -Doptimize=ReleaseSafe --summary all

# Regenerate the golden fixtures with locked DSPy 3.5.1, check artifact
# round-tripping, and replay the mock and available 3.5.0 recordings in both
# runtimes without making model requests:
tools/dspy_reference/check.sh

# Exercise the actual native replay executable, without a network or API key:
zig build replay -- tests/fixtures/dspy_3_5_0_mock_suite.json
```

`tools/dspy_reference` uses real DSPy adapters, predictors, optimizers, evaluation
and state serialization. Only provider responses in deterministic fixtures are
scripted. The independently recorded full-suite fixture contains **687 model
requests, eight adapter cases and nine pipelines**:

- RAG + BootstrapFewShot;
- dates + BootstrapFewShot and random search;
- dates + MIPROv2, with and without the program-aware proposer;
- dates + COPRO;
- RAG ReAct + BootstrapFewShot;
- dates + SIMBA and GEPA.

Replay requires exact request metadata and consumption, output values, evaluation
scores, saved artifact bytes, instruction candidates, trial logs, candidate
scores and SIMBA train scores. It is **mock-provider behavioral evidence**, not
proof of real-model performance or complete DSPy equivalence.

JSONAdapter's fallback object search now takes linear time without allocating
scratch storage. It still selects the leftmost balanced brace group, including
braces inside quoted strings, as DSPy 3.5.0's regex does. A local DSPy `Predict`
probe confirmed the first-object, nested-object, and no-match outcomes. The
retained typed Zig regression covers all three, including a 128 KiB unmatched
brace prefix. The same standalone ReleaseSafe `Predict` smoke went from 11.49 s
to 0.15 s elapsed locally and returned the same answers and parse error.
Debug and ReleaseSafe each passed 849 tests and all 40 steps, including examples;
native replay matched all 687 requests, eight adapter cases, and nine pipelines.
No blocker remained for object extraction at that checkpoint.

For truncated JSON strings, escape decoding now updates brace and regex-class
tracking in place instead of rescanning the accumulated string for every
escape. A pinned DSPy 3.5.1 `Predict` with json-repair 0.64.2 confirmed the
decoded output on 1 KiB and 256 KiB completions. The same standalone native
ReleaseSafe `Predict` smoke recovered identical bytes before and after on
256 KiB and 1 MiB completions; combined elapsed time fell from 26.23 s to
0.20 s locally, excluding compilation. The retained typed regression checks
the entire decoded 1 MiB completion, including escaped braces, brackets,
backslash runs, and a Unicode tail.

Debug and ReleaseSafe each passed 850 tests and all 40 steps, including
examples; native replay again matched all 687 requests, eight adapter cases,
and nine pipelines. No blocker remains for this escape-decoding change. The
full reference gate and authenticated inference were not rerun. Next, measure
whether repeated closing-brace lookahead still rescans long truncated strings
without a closing quote.

For that no-closing-quote path, JSON repair now reuses the colon search miss
and the next unescaped closing-brace position instead of rescanning the same
suffix. Pinned DSPy 3.5.1 `Predict` with json-repair 0.64.2 confirmed the
recovered text on a 24 KiB completion and the escape-parity, nearby-brace,
and unescaped-colon boundaries. The retained typed regression checks every
output byte with 65,536 closing braces and covers those boundary cases.
The same standalone native ReleaseSafe `Predict` smoke returned identical
answers before and after on 24, 96, and 192 KiB inputs; combined elapsed time
fell from 8.45 s to 0.16 s locally, excluding compilation.

Debug and ReleaseSafe each passed 851 tests and all 40 steps, including
examples. Native replay consumed all 687 requests and matched all eight
adapter cases and nine pipelines. No blocker remains for this path. The
full reference gate and authenticated inference were not rerun. Next,
measure the separate path where many braces look ahead to the same closing
quote followed by a long whitespace suffix.

JSON repair now classifies the text after each shared closing quote once per
string scan. Pinned DSPy 3.5.1 `Predict` with json-repair 0.64.2 confirmed the
recovered text for an escaped value followed by a long whitespace suffix and
no object close. The retained typed regression checks all output bytes with
32,768 closing braces and covers Unicode whitespace and a later quote with
and without a following colon. The standalone native ReleaseSafe `Predict`
smoke returned identical answers on all three inputs (4,096 to 32,768 braces);
combined elapsed time fell from 3.33 s to 0.16 s, excluding compilation.

Debug and ReleaseSafe each passed 852 tests and all 40 steps, including
examples. Native replay consumed all 687 requests and matched all eight adapter
cases and nine pipelines. No blocker remains for this path. The full reference
gate and authenticated inference were not rerun. Next, measure whether repeated
`]` characters in a malformed quoted array value rescan for the same distant
closing quote.

JSON repair now reuses the next unescaped quote when scanning closing brackets
inside a quoted array item. Pinned DSPy 3.5.1 `Predict` with json-repair 0.64.2
confirmed the decoded text and the missing-quote, odd/even backslash, and
multiple-item boundaries. The retained typed regression checks every output
byte with 32,768 brackets and covers those boundaries. The same standalone
native ReleaseSafe `Predict` returned identical answers on three inputs
(4,096 to 32,768 brackets); combined elapsed time fell from 2.18 s to 0.16 s
locally, excluding compilation.

Debug and ReleaseSafe each passed 853 tests and all 40 build steps, including
examples. Native replay consumed all 687 requests and matched all eight
adapter cases and nine pipelines. No blocker remains for this change. The
full reference gate and authenticated inference were not rerun. Next, measure
whether repeated colons inside a malformed quoted object key rescan for the
same later quotes.

JSON repair now reuses the quote lookahead across colons in a malformed quoted
object key. Pinned DSPy 3.5.1 `Predict` with json-repair 0.64.2 confirmed the
decoded key and value with 8,192 colons, as well as escaped-quote, single-quote,
multiple-key, and refusal cases. The retained typed `Predict` regression
checks the full key with 32,768 colons and covers those boundaries. A standalone
ReleaseSafe `Predict` returned identical dictionaries before and after on
three inputs (4,096 to 16,384 colons); in two warm runs, combined runtime
fell from about 0.53 s to 0.006 s, excluding compilation.

Formatting passed, and Debug and ReleaseSafe each passed 854 tests and all
40 build steps, including examples. Native replay consumed all 687 requests
and matched all eight adapter cases and nine pipelines. No blocker remains
for this path. The full reference gate and authenticated inference were not
rerun. Next, measure malformed keys with mixed quote delimiters to see whether
different first quotes can still trigger repeated scans to the same second
quote.

Malformed JSON keys with opening smart quotes now reuse a shared closing-quote
search instead of rescanning the same suffix after each opening quote.
Pinned DSPy 3.5.1 `Predict` with json-repair 0.64.2 established the expected
dictionary for 8,192 repetitions and the outcomes for escaped delimiters,
nested quote spans, multiple keys, and malformed input. The retained typed
`Predict` regression checks the full decoded key at 32,768 repetitions and
those boundary cases. The standalone ReleaseSafe `Predict` smoke returned
identical dictionaries before and after on three inputs (4,096 to 16,384
repetitions); combined elapsed time fell from 0.62 s to 0.16 s in one local
comparison, excluding compilation.

Formatting passed, and Debug and ReleaseSafe each passed 855 tests and all
40 build steps. Native mock replay matched all 687 requests, eight adapter
cases, and nine pipelines. The full offline DSPy reference gate passed,
including replay of the existing 3.5.0 recordings. No blocker remains for
this change; no new authenticated inference was needed or run. Next, measure
whether repeated quotes in a JSON string containing a regex character class
rescan its growing prefix and revisit the same closing bracket.

JSON repair now tracks whether the current regex character class contains
whitespace as it decodes the string, and reuses the next unescaped closing
bracket (or end of input) across bare quotes. Pinned DSPy 3.5.1 `Predict` with
json-repair 0.64.2 confirmed the decoded answer at 8,192 bare quotes and on
six boundary cases. The retained typed `Predict` regression checks every
output byte at 32,768 bare quotes and covers Unicode whitespace, new opening
brackets, odd/even backslash runs, a missing close, and consecutive classes.
A standalone ReleaseSafe `Predict` returned byte-identical answers before
and after on three inputs with 8,192 to 65,536 bare quotes; combined elapsed
time fell from 26.83 s to 0.17 s locally, excluding compilation.

Formatting passed, and Debug and ReleaseSafe each passed 856 tests and all
40 build steps, including examples. Native mock replay consumed all 687
requests and matched all eight adapter cases and nine pipelines. The full
offline DSPy reference gate passed, including replay of existing 3.5.0
recordings. No blocker remains for this change, and no new authenticated
inference was needed or run. Next, measure whether the separate quote-before-
comma repair path repeatedly scans past the same distant quote to distinguish
an embedded comma from the next object member.

JSON repair now classifies the text after a shared closing quote once when
deciding whether embedded commas begin an object member. Pinned DSPy 3.5.1
`Predict` with json-repair 0.64.2 confirmed the full answer at 4,096 commas
and the boundary behavior for actual members, escaped quotes, a second
quoted span, and end of input. The retained typed `Predict` regression
checks every output byte at 32,768 commas followed by a long Unicode
whitespace suffix. A standalone ReleaseSafe `Predict` returned identical
answers before and after on three inputs with 4,096 to 32,768 commas;
combined local runtime fell from 1.60 s to under 0.01 s, excluding compilation.

Formatting passed, and Debug and ReleaseSafe each passed 857 tests and all
40 build steps, including examples. Native mock replay consumed all 687
requests and matched all eight adapter cases and nine pipelines. The full
offline DSPy reference gate also passed, including replay of existing 3.5.0
recordings. No blocker remains for this change; no authenticated inference
was needed or run. Next, measure whether malformed values with many braces
before a Markdown fence repeatedly scan the same post-fence suffix.

JSON repair now reuses the search for a closing quote across embedded Markdown
fences that look ahead to the same suffix. A pinned DSPy 3.5.1 `Predict` with
json-repair 0.64.2 confirmed the decoded answer at 8,192 fences and five
boundary cases covering wrapper fences, escaped quotes, nonclosing quotes,
and post-fence containers. The retained typed `Predict` regression checks
every decoded byte at 32,768 fences and covers those same boundaries. A
standalone ReleaseSafe `Predict` returned identical bytes before and after on
three inputs with 4,096 to 32,768 fences; combined local elapsed time fell
from 9.56 s to 0.17 s, excluding compilation.

Formatting passed. Debug and ReleaseSafe each passed 863 tests and all 40
build steps, including examples. Native mock replay consumed all 687 requests
and matched all eight adapter cases and nine pipelines. The full offline
DSPy reference gate passed, including replay of existing 3.5.0 recordings.
No blocker remains for this quote-search change, and no new authenticated
inference was needed. Next, measure the separate post-fence container scan
when repeated fences precede unterminated inline containers.

Local verification on 2026-11-15 of the File/Reasoning/BoundingBox native
runtime-value and nullable-completion cutover passed **274/274 tests** in both
Debug and ReleaseSafe, with all 28 build steps, including the actual
RAG/bootstrap examples. Its actual replay executable consumed all **687**
deterministic mock calls and matched every adapter case and pipeline; the
independent real-DSPy reference gate also passed.

At the preceding 261-test File checkpoint, the actual
`zig build live -- --smoke` CLI completed once through Chat
Completions and once through Responses against an isolated localhost HTTP
fixture, returning `4` and writing each protocol's transcript. A separate
negative run exited before HTTP when a dummy `CODEX_LB_API_KEY` was supplied
without `OPENAI_BASE_URL`. These are native CLI/transport/configuration checks,
**not authenticated homelab inference or live-model parity**.

Separate post-cutover pinned native consumer smokes matched the actual DSPy
File oracle for **8 shapes, 64 exact prompts (including TwoStep), 198 parses,
24 typed Predicts, 26 marker cases and 8 persistence/masking/loaded-demo
behaviors**. An identity consumer matched six actual source/native tool-result
cases: actual File versus plain lookalike dictionary, repeated nested instances
of each, escaped file IDs and late invalid-File formatting. It also checked
class-validation pointer identity, a deep-owned clone surviving source-arena
destruction and allocator cleanup, and exact escaped streamed marker JSON.
That last check exercises the JSON writer, not provider streaming.
The post-cutover provider consumer also matched **all 14 actual HTTP request
bodies byte-for-byte and all 17 typed predictions**, including cache behavior
and retained provider JSON. It still reports six unresolved cross-API
comparisons: five compare native replay text with the source's structured SDK
output view, and one compares a private SDK Chat display serializer with public
Chat preflight. Those are not successful SDK-equivalence checks.
A separate constructor executable compared **393/429 constructor cases,
47/51 filesystem cases and 5/6 constructor-I/O controls**, with **5,107 assertions
and zero failures**. This includes nine actual File-instance construction,
validation and copy cases: native instances are reconstructed as boxed Files,
not substituted with lookalike dictionaries, and recorded same-instance
validation checks compare native box identity. Across exercised cases it
compared 3,671 source operations and 329 additional streaming-writer outputs.
Explicitly skipped dispatches and Python DocumentPart operations remain limits.
These smokes do not establish exhaustive constructor or DocumentPart coverage,
full File parity or full provider/SDK compatibility.

The subsequent Reasoning/BoundingBox native-object consumer matched **592**
assertions against independently executed DSPy 3.5 source receipts: 63
Reasoning validation rows, eight constructor view sets, equality and nested
JSON/tool boundaries, five valid and four unvalidated BoundingBox cases, plus
Refine/SIMBA masking, model truthiness and majority hashability. It rebuilt
actual native boxes rather than substituting their dictionaries. The checks
explicitly exclude tuple repr/dispatch, shared deepcopy aliases, NaN
cross-instance float-object identity and Reasoning's Python string operators.
The later independent clone-context proof above addresses shared custom-box
aliases, without relabeling these older excluded observations as passed.

Additional native executable checks exercised hosted OpenAI/Azure embeddings,
base64/index ordering, cache reuse, vector KNN, repeated KNNFewShot predictions
and retained traces against a scripted localhost HTTP provider. Azure checks
covered refreshed retry credentials, explicit Authorization precedence and
callback errors. Transport checks covered idle headers/body, a 903 ms dripping
body under a 120 ms inactivity timeout, disabled/zero timeouts, and the existing
Chat Completions/Responses CLIs. Further actual HTTP checks exercised an exhausted
async worker budget and cancellation without duplicate attempts. A private-CA
HTTPS check covered untimed and timed clients followed by a fresh untimed TLS
handshake, proving the caller's trust remained usable. An exhaustive native
representation digest matched actual pinned CPython `repr` for all 1,112,064 Unicode scalar values.
The shared HTTP transport was also exercised with an actual bodiless gzip GET,
raw non-success status inspection, per-retry header refresh and override,
unchanged callback errors, response-size rejection, an inactivity timeout and
the actual live CLI against a scripted localhost provider. OpenAI generation
passes HTTP statuses below 400 to its JSON or SSE parser, matching DSPy’s
provider status check. A valid response body is still required. Other callers
retain their own status policies.
An actual native ColBERT executable also matched the pinned DSPy oracle's
**81 HTTP requests byte-for-byte**, with 87 value/error-category/alias checks:
GET/POST and signed slicing, Unicode URLs and JSON bodies, typed/missing
`long_text`, malformed-response cache timing, two-layer promotion, nested
mutation isolation, eviction, distinct request keys and preseeded cap bypass.
A separate HTTP consumer exercised negative-`k` Retrieve, RAG and Ensemble,
preserved retrieval errors before LM invocation, and verified copied strings
after cache destruction. Five scripted generation prompts were used, not a
real inference endpoint. Redirect checks matched 57 actual requests across
GET/POST 301/302/303/307/308, relative Unicode redirects, cross-port credential
stripping and redirect-loop termination. URI requoting matched pinned requests
across all 1,112,064 Unicode scalar values; this is not full requests/session
equivalence.
These are protocol and formatting checks, not homelab or real-model evidence.

The independent optimizer source probes can also be run directly:

```sh
uv run --project tools/dspy_reference --locked tools/dspy_reference/infer_rules_oracle.py
uv run --project tools/dspy_reference --locked tools/dspy_reference/bootstrap_optuna_oracle.py
uv run --project tools/dspy_reference --locked tools/dspy_reference/code_oracle.py
uv run --project tools/dspy_reference --locked tools/dspy_reference/embeddings_oracle.py
uv run --project tools/dspy_reference --locked tools/dspy_reference/refine_oracle.py
uv run --project tools/dspy_reference --locked tools/dspy_reference/refine_react_oracle.py
uv run --project tools/dspy_reference --locked tools/dspy_reference/two_step_oracle.py
uv run --project tools/dspy_reference --locked tools/dspy_reference/colbertv2_oracle.py
uv run --project tools/dspy_reference --locked tools/dspy_reference/bounding_box_oracle.py
uv run --project tools/dspy_reference --locked tools/dspy_reference/file_oracle.py
```

These execute actual pinned DSPy/Optuna. They cover rule metadata/settings
persistence, source alias mutations and failure timing, independent integer TPE
suggestions and optimizer probes, Code validation/adapters, dense retrieval and
NumPy persistence, Refine feedback/selection and ReAct object masking, and actual
two-stage extraction/fallback. The File oracle additionally records constructor,
filesystem, adapter, marker, persistence and provider observations; source
observations alone are not native coverage. Native behavior tests preserve
the corresponding source-backed consumer boundaries; the probes do not add
real-model inference evidence.

### DSPy 3.5.0 real-model parity (gpt-5.6-luna, gpt-6-luna)

Both reasoning models accept only temperature 1 (or none), so these recordings
run the suite with `DSZIG_LIVE_TEMPERATURE=1 DSZIG_LIVE_COPRO_TEMPERATURE=1`
(DSZig also sets `DSZIG_LIVE_REASONING=1`, matching DSPy's capability flags).
The non-default settings are written into each transcript and every replay
reads them back. Each recording replays through the other runtime with every
request byte-matched and consumed; `check.sh` runs all four.

| Pipeline | 5.6-luna DSPy | 5.6-luna DSZig | 6-luna DSPy | 6-luna DSZig |
|---|---|---|---|---|
| RAG + BootstrapFewShot | 100% → 100% | 100% → 100% | 100% → 100% | 100% → 100% |
| Dates + BootstrapFewShot | 0% → 100% | 0% → 100% | 0% → 100% | 0% → 100% |
| Dates + BootstrapFewShotWithRandomSearch | 0% → 100% | 0% → 100% | 0% → 100% | 0% → 100% |
| Dates + MIPROv2 | 0% → 100% | 0% → 100% | 0% → 100% | 0% → 100% |
| Dates + MIPROv2 (program-aware proposer) | 0% → 100% | 0% → 100% | 0% → 0% | 0% → 100% |
| RAG ReAct + BootstrapFewShot | 80% → 80% | 80% → 80% | 80% → 80% | 80% → 80% |
| Dates + COPRO (init_temperature 1) | 0% → 0% | 0% → 0% | 0% → 100% | 0% → 100% |
| Dates + SIMBA (small configuration) | 0% → 0% | 0% → 0% | 0% → 0% | 0% → 0% |
| Dates + GEPA | 0% → 100% | 0% → 100% | 0% → 100% | 0% → 100% |
| Real calls | 667 | 667 | 667 | 666 |

At temperature 1 the independent runs sample different completions, so their
scores agree only within sampling noise: the one difference (6-luna, program-aware
MIPROv2) comes from sampling, and each runtime reproduces the other's 0% or 100%
exactly when replaying its completions. These recordings exposed one ordering
bug: DSPy appends natively returned reasoning after the parsed output fields,
which GEPA's reflection prompt shows; DSZig now does the same.
DSPy 3.5 routes `openai/*` models through the Responses API, so `dz-live` records
both runtimes with `DSZIG_LIVE_API=responses`; a Chat Completions recording returns
native tool calls where Responses returns text and does not cross-replay.
This is finite live-model coverage, not proof of every optimizer option or
full DSPy parity.

Separate native live checks exercised asynchronous field streaming on both
Chat Completions and Responses. These runs do not qualify the homelab endpoint.

Additional authenticated runs on `https://api.openai.com/v1` verified
ChainOfThought, native ReAct `submit` (one typed tool call), and asynchronous
field streaming through both Chat Completions and Responses with
`gpt-4o-mini`. In both streaming dialects the routed deltas reconstructed the
answer and preceded the correct final prediction. A three-request
Responses run accepted one BootstrapFewShot trace, verified the demo in
the held-out request, and returned the correct typed answer both before
and after compilation. A separate native KNN run using
`text-embedding-3-small` returned the expected nearest example and reused
the cached query embedding on the second lookup.

## Real inference

The live executable reads `OPENAI_API_KEY`, or `CODEX_LB_API_KEY` for the local
homelab configuration. Selecting `CODEX_LB_API_KEY` requires an explicit
`OPENAI_BASE_URL`; the homelab key is never sent to the public default endpoint.
It never reads or mutates personal agent settings and never embeds credentials
in transcripts.

Credentials are provisioned through SecretSpec, profile `live`, stored in the OS
keyring (`tools/live/secretspec.toml`; it is not at the repository root because
devenv auto-loads a root manifest into every shell):

```sh
secretspec --file tools/live/secretspec.toml set OPENAI_API_KEY --profile live --reason "dszig live inference"
# Optional: DSZIG_LIVE_MODEL, DSZIG_LIVE_API (chat_completions|responses)
devenv shell -- dz-live-smoke           # one real native CoT request
devenv shell -- dz-live-stream-smoke    # one streamed typed prediction
devenv shell -- dz-live-document-smoke  # one typed File prediction on Responses
devenv shell -- dz-live-tool-smoke /tmp/dszig-tool-smoke.json
devenv shell -- dz-live-optimization-smoke /tmp/dszig-bootstrap-smoke.json
devenv shell -- dz-live-verify /tmp/dszig-release-receipts # directory must not exist
devenv shell -- dz-live                 # DSPy and DSZig recordings on gpt-5.6-luna and gpt-6-luna (or DSZIG_LIVE_MODELS / DSZIG_LIVE_MODEL), cross-replayed
```

These managed commands use `OPENAI_API_KEY` and pin `OPENAI_BASE_URL` to
`https://api.openai.com/v1`, regardless of inherited endpoint settings.
The streaming smoke routes live SSE text through the XML field listener,
checks the reconstructed field against the typed prediction, and writes a
compact receipt. Its default is Chat Completions; the optional
`DSZIG_LIVE_API=responses` setting exercises the Responses transport instead.
The optimization smoke makes two model calls: it bootstraps one verified CoT
demo, saves and reloads the optimized program state, and checks that the
held-out request actually includes the reloaded demo and returns the expected
answer. Its receipt contains both requests and their responses.
The tool smoke checks a native ReAct round trip: the model calls a local
shipment lookup, then uses its result in a separate `submit` call. It requires
both native function calls in order, verifies the successful lookup result in
the trace, and checks the submitted code, which is not in the initial prompt.
The document smoke forces Responses, attaches a synthetic text file, and
checks the model's extracted code before writing its receipt. Both DSZig and
the pinned DSPy 3.5.1 returned the expected code with `gpt-4o-mini` on the
official endpoint.

`dz-live-verify` runs thirteen native workloads: ChainOfThought, typed SSE
streaming, strict JSON-schema output, ReAct tool execution, and BootstrapFewShot
with state reload on both Chat Completions and Responses; typed document input
on Responses; hosted `text-embedding-3-small`
retrieval through KNN with a verified repeat-query cache hit; and native
reasoning with `gpt-5-mini` on Responses. The reasoning workload requires
both the correct typed answer and a nonempty typed reasoning summary matching
the provider summary. The schema workload checks that the strict request
contains the Unicode property `résultat_pair` with the title `Résultat Pair`,
and that the typed result is correct without adapter fallback.
The gate enables capabilities only where a workload requires them, fails on
the first error, and writes each receipt to a new directory without
modifying the reference recordings. It publishes `verification.json` only
after all workloads pass. Individual transcripts can be left by failed
workloads for diagnosis and are not a pass signal. A passing run verifies
those model and provider paths; use `dz-check` separately for the pinned
DSPy reference gate.
This gate does not qualify other providers or certify that an arbitrary DSPy
program can be migrated. For a standalone check with the
same strict summary assertion, use `--reasoning-smoke` with an authenticated
`zig build live` invocation. The following diagnostic variant instead reports
whether a summary arrived without requiring one:

```sh
DSZIG_LIVE_REASONING=1 DSZIG_LIVE_API=responses DSZIG_LIVE_MODEL=gpt-5-mini \
  devenv shell -- dz-live-smoke /tmp/dszig-reasoning-smoke.json
```

The diagnostic variant reports `native summary: yes` when the provider
returns one. Like DSPy, DSZig's prediction bridge requests `summary="auto"` when
native reasoning is enabled; a provider can still omit a summary. Direct
canonical SDK calls retain their own reasoning configuration.
The DSPy recorder (`tools/dspy_reference/live.py`) passes that URL as
`api_base` and maps `chat_completions` to DSPy's `chat` model type.
Direct `zig build live` invocations can still select a compatible endpoint.
Unknown flags and extra arguments fail before credential lookup or network use;
they never fall through to the full, paid recording suite.

For an OpenAI-compatible Responses endpoint:

```sh
export OPENAI_BASE_URL=http://codexlb.homelab:2455/v1
export DSZIG_LIVE_API=responses
# Set DSZIG_LIVE_MODEL to an actual model served by the authenticated endpoint.
# Supply CODEX_LB_API_KEY in the environment, not in source or committed files.
zig build live -- --smoke
zig build live -- tests/fixtures/live/dszig_3.5.0_gpt-5.6-luna.json
```

`DSZIG_LIVE_REASONING=1`, `DSZIG_LIVE_RESPONSE_SCHEMA=1` and
`DSZIG_LIVE_FUNCTION_CALLING=1` advertise the corresponding capabilities; enable
only capabilities the actual served model supports. Defaults use Chat
Completions, the public OpenAI URL and `gpt-4o-mini`.

With native function calling enabled and no `ToolCalls` output, `Predict`
leaves explicit `tool_choice` and `parallel_tool_calls` for the LM to interpret.
Disabling native calling strips both options, as does declaring a `ToolCalls`
output on a model without function-calling support.

For a fresh full-suite transcript recorded by either runtime, replay in the other:

```sh
zig build replay -- path/to/dspy_3.5.0.json
uv run --project tools/dspy_reference --locked \
  tools/dspy_reference/check_live.py path/to/dszig_3.5.0.json
```

An authentication failure, a deterministic replay, or a local scripted HTTP
provider does not count as successful inference from the configured homelab.

