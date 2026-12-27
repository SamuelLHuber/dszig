# Benchmark methodology and results

## Benchmarks against DSPy

`dz-bench` (in `devenv shell`) builds ReleaseFast and has both runtimes replay
the same full-suite transcript: eight adapter cases and nine optimizer
pipelines, 687 LM calls. Replay removes network and model time, so these are
framework-overhead numbers: prompt formatting, parsing, optimizer logic,
evaluation, serialization and the replay lookup. Each run is verified first
(every request matched, every call consumed, identical outputs, scores and
artifacts), so accuracy is equal by construction on this transcript.
Segments end where DSPy starts the next pipeline's first LM call.
DSPy's own progress printing and logging stay enabled (stdout to /dev/null,
logging disabled). Peak heap is the bytes the program requested: `tracemalloc`
for DSPy, and for DSZig a counting allocator in front of the suite's arena and
general-purpose allocator. DSZig's figure is an upper bound: scratch arenas
that DSZig creates internally on the general-purpose allocator count their
whole chunks, unused capacity included. The suite arena is a
`FixedBufferAllocator` over `arena_bytes_max` (32 MiB) reserved once at
startup, so it never grows and a run that outgrows it fails with
`OutOfMemory`; reserved heap counts that whole buffer. A full run uses about
3 MiB of it on the mock transcript and 9 MiB on the gpt-5.6-luna and gpt-6-luna recordings. Untouched pages of the
buffer are not resident, so they do not show in RSS.
Measured 2026-12-07 on an 8-vCPU Intel Xeon Linux VM:

Transcript: `tests/fixtures/dspy_3_5_0_mock_suite.json`, 687 LM calls; DSZig fast x20, dspy 3.5.0 (Python 3.11.17) x5. Medians; no network. Per-call p100 rows are worst single observed inter-call gaps in finite runs and are noise-sensitive, not stable distributional bounds.

| Segment | DSPy ms | DSZig ms | Speedup |
|---|---:|---:|---:|
| cases | 23.0 | 0.10 | 235x |
| rag | 51.7 | 0.19 | 276x |
| dates | 114.4 | 0.35 | 324x |
| dates_search | 341.9 | 1.16 | 296x |
| dates_mipro | 397.9 | 1.35 | 294x |
| dates_mipro_aware | 207.3 | 0.74 | 278x |
| rag_react | 159.0 | 0.65 | 246x |
| dates_copro | 378.2 | 1.08 | 350x |
| dates_simba | 283.7 | 1.50 | 189x |
| dates_gepa | 277.8 | 1.29 | 216x |
| total | 2419.7 | 8.61 | 281x |

| Metric | DSPy | DSZig |
|---|---:|---:|
| Throughput (LM calls/s of framework work) | 284 | 79,766 |
| Per-call overhead p50 (us) | 2,966.6 | 10.8 |
| Per-call overhead p99 (us) | 8,808.7 | 33.3 |
| Per-call overhead p100 (us) | 110,404.4 | 1,223.1 |
| Startup: `import dspy` vs none (ms) | 381 | 0 |
| Peak heap, one run (MiB) | 6.5 (tracemalloc) | 2.2 (requested, upper bound) |
| Heap reserved incl. fixed suite arena (MiB) | n/a | 40.0 |
| Fixed suite arena used / reserved at startup (MiB) | n/a | 2.9 / 32 |
| Peak RSS, process (MiB) | 120 | 20 |

### Inline media memory

`dz-bench` also sends the same caller-owned PNG bytes as one inline image
through both runtimes against a local OpenAI-compatible server. There is no
network beyond loopback; the server counts exact request bytes. DSPy is
measured with `tracemalloc`; DSZig with a counting allocator in front of its
arena and HTTP client. Input bytes are allocated before measurement because
`Image.fromBorrowedEncodedBytes` models caller-owned media. Both runtimes warm
lazy client state before the measured repetitions. Measured in this workspace on
2026-12-07:

| media bytes | wire DSPy | wire DSZig | body SHA-256 match | peak DSPy | peak DSZig | median time DSPy | median time DSZig |
| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 1 MiB | 1,398,942 | 1,398,942 | yes | 8,407,930 | 2,128,148 | 0.034s | 0.036s |
| 8 MiB | 11,185,650 | 11,185,650 | yes | 67,128,242 | 16,808,210 | 0.276s | 0.274s |
| 32 MiB | 44,740,082 | 44,740,082 | yes | 268,454,306 | 67,139,858 | 1.206s | 1.151s |

The request bodies are byte-identical. DSZig keeps one encoded media copy at
the owning SDK boundary and streams it twice (once to measure exact
`Content-Length`, once onto the socket) without materializing the body. Its
measured peak still includes arena chunk over-reservation; it is requested
heap, not a whole-runtime static-memory proof.

### Longitudinal microbenchmarks

`dz-perf` builds ReleaseFast, runs `examples/perf_bench.zig` through
`tools/dspy_reference/perf_bench.py`, prints the Markdown report and writes
`zig-out/bench/perf.json`. Optimizer evolution remains covered end-to-end by
`dz-bench`; this suite isolates the five lower-level areas below:

| Area | Cases |
|---|---|
| Adapter | chat/json/xml format+parse with 0/10/100 demos, plus nested-object input at 10 demos |
| Cache | streaming canonical-key hashing at 1 KiB/1 MiB/8 MiB, steady-state hit, 128 inserts into capacity 64, dump/load of 32 entries |
| Parallel | identical 128-task compute workload serially and on 1/4/16 startup-created workers |
| Persistence | compiled-program save/load with 0/10/100 demos |
| Wire | loopback OpenAI Chat Completions with small request/response, 8 MiB request, and 1 MiB response |

Every case runs one warmup and then seven measured repetitions by default
(`DSZIG_PERF_REPS` overrides it). Each measured repetition gets a fresh arena.
The harness hashes the semantic result after each measured operation and fails
with `NonReproducibleDigest` if any repetition differs. Timing and allocation
snapshots end before that fingerprinting, so verification work is not included
in either measurement. For wire cases the Python server independently
requires the warmup and measured request bodies to have one exact
`Content-Length` and one SHA-256 per case. Allocation metrics come from a
counting allocator: allocation/resizing events, cumulative requested bytes,
and peak live requested heap. Parallel tasks use zero-byte fixed scratch, so
zero allocations there is the intended result rather than missing
instrumentation. Cache keys are streamed directly into SHA-256, so their zero
heap is also intentional.

The JSON artifact has `schema_version`, revision metadata (base commit,
dirty-tree flag, revision label, Zig version, optimize mode and benchmark-binary
SHA-256), repetition count, machine metadata, workload parameters, raw arrays
for seconds, peak heap, allocation counts and allocation bytes, plus p50,
conditionally meaningful p99, p100 time and median/maximum memory summaries.
A dirty tree gets a distinct `+dirty` revision label instead of being presented
as the clean HEAD commit. With the default seven repetitions, `seconds_p99` is
null and `p99_meaningful` is false; use 100 or more repetitions when a p99
regression decision matters. p100 is always only the worst observed sample in
that finite run and is noise-sensitive. Keep those artifacts by revision label
for trend analysis. Timing is noisy, so compare base and head back-to-back on
the same machine. Adapter, cache, parallel and persistence heap/allocation
measurements are deterministic for a fixed commit and workload; wire timings
include Python loopback-server scheduling/serialization and TCP behavior, and
wire memory can vary with network-buffer segmentation, so compare wire memory
maxima/medians only as coarse signals rather than requiring byte identity.
Counting-allocator memory is requested backing-allocator bytes and can reflect
arena chunk sizing rather than individual allocation sites. Correctness
digests, wire byte counts and wire SHA-256 must always reproduce exactly. CI
runs a two-repetition benchmark smoke on Ubuntu ReleaseSafe to keep the harness
and deterministic digests executable; that smoke is not a performance trend
result.
Measured in this workspace on 2026-12-08 from the ReleaseFast binary at commit `1444641a0747a025f60c315b65c86daa852a448d`:

| Benchmark | Case | p50 ms | p99 ms | p100 ms | Median peak heap B | Median alloc count | Median alloc bytes |
|---|---|---:|---:|---:|---:|---:|---:|
| adapter | `chat_simple_h0` | 0.001 | n/a | 0.001 | 5,160 | 4 | 6,294 |
| adapter | `chat_simple_h10` | 0.003 | n/a | 0.004 | 14,636 | 8 | 25,838 |
| adapter | `chat_simple_h100` | 0.059 | n/a | 0.067 | 203,280 | 14 | 254,166 |
| adapter | `chat_nested_h10` | 0.004 | n/a | 0.005 | 26,088 | 8 | 32,288 |
| adapter | `json_simple_h0` | 0.001 | n/a | 0.002 | 4,348 | 3 | 4,348 |
| adapter | `json_simple_h10` | 0.003 | n/a | 0.004 | 24,278 | 5 | 24,278 |
| adapter | `json_simple_h100` | 0.063 | n/a | 0.076 | 138,038 | 12 | 209,818 |
| adapter | `json_nested_h10` | 0.004 | n/a | 0.019 | 26,434 | 6 | 32,888 |
| adapter | `xml_simple_h0` | 0.001 | n/a | 0.001 | 2,798 | 3 | 2,798 |
| adapter | `xml_simple_h10` | 0.004 | n/a | 0.005 | 21,684 | 13 | 60,242 |
| adapter | `xml_simple_h100` | 0.050 | n/a | 0.055 | 126,520 | 15 | 165,078 |
| adapter | `xml_nested_h10` | 0.004 | n/a | 0.005 | 25,908 | 8 | 34,910 |
| cache | `cache_key_1024B` | 0.006 | n/a | 0.006 | 0 | 0 | 0 |
| cache | `cache_key_1048576B` | 3.616 | n/a | 3.714 | 0 | 0 | 0 |
| cache | `cache_key_8388608B` | 28.976 | n/a | 29.419 | 0 | 0 | 0 |
| cache | `cache_hit` | 0.003 | n/a | 0.003 | 1,212 | 1 | 1,212 |
| cache | `cache_eviction_128_to_64` | 0.564 | n/a | 0.602 | 481,556 | 25 | 1,163,476 |
| cache | `cache_dump_load_32` | 0.365 | n/a | 0.379 | 993,918 | 24 | 2,468,798 |
| parallel | `parallel_serial` | 12.700 | n/a | 12.779 | 0 | 0 | 0 |
| parallel | `parallel_workers_1` | 22.917 | n/a | 33.033 | 0 | 0 | 0 |
| parallel | `parallel_workers_4` | 3.590 | n/a | 3.700 | 0 | 0 | 0 |
| parallel | `parallel_workers_16` | 2.039 | n/a | 3.354 | 0 | 0 | 0 |
| persistence | `program_save_load_d0` | 0.003 | n/a | 0.005 | 12,110 | 13 | 38,582 |
| persistence | `program_save_load_d10` | 0.008 | n/a | 0.009 | 25,972 | 20 | 111,104 |
| persistence | `program_save_load_d100` | 0.075 | n/a | 0.075 | 183,796 | 49 | 1,992,842 |
| wire | `wire-in-1024-out-1024` | 0.560 | n/a | 1.031 | 81,516 | 7 | 84,232 |
| wire | `wire-in-8388608-out-1024` | 56.858 | n/a | 60.086 | 12,592,536 | 5 | 12,595,252 |
| wire | `wire-in-1024-out-1048576` | 7.039 | n/a | 7.554 | 12,759,474 | 11 | 12,762,190 |

Note: with 7 measured repetitions, p99 is omitted as not meaningful and p100 is only the worst observed sample, not a stable distributional bound. Use 100+ repetitions for p99 trend decisions; treat p100 as noise-sensitive.

Real-model accuracy and latency come from the live transcripts (see Real
inference); there the model dominates latency in both runtimes.

