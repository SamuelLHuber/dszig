#!/usr/bin/env bash
# Cross-runtime gate against real DSPy 3.5.1 (uv.lock pins every package by
# version and sha256):
#   1. regenerating the golden fixtures with DSPy (and the Optuna 4.5.0 TPE
#      trace MIPROv2 relies on, and positional multi-hop trace selections)
#      reproduces the committed ones;
#   2. DSPy loads the DSZig-compiled program and re-saves it byte-for-byte;
#   3. Seeded mutations of real/mock transcript completions produce the same
#      adapter parse outputs and failure categories in both runtimes.
#   4. Seeded scripted completion streams produce the same module, wrapper,
#      few-shot/random-search, COPRO, MIPROv2, SIMBA and GEPA outcomes,
#      artifacts, scores, consumed-call counts and exact LM request digests in
#      both runtimes.
#   5. Seeded OpenAI Responses/Chat JSON and Chat SSE wire bytes produce the
#      same exact request bodies, convenience outputs, broad success/failure agreement
#      and canonical stream-event prefixes. Python exception classes/messages are
#      audit evidence there, not a cross-language error-interface oracle.
#   6. Seeded concurrent arithmetic evaluation produces the same input-order
#      rows, failure_score substitutions, serial error-limit outcomes,
#      aggregate scores and bounded worker-use counts.
#   7. The error/runtime API/compile-callback oracles compare exact taxonomy,
#      provider-envelope classification, reasoning validation, callback
#      parentage, exposed output type and recursion suppression, with a
#      compile-output negative control. The auto-evaluation oracle compares
#      exact judge prompts, adapter fallback, numeric/boolean outcomes and
#      retrieved-context formatting, with an outcome negative control. The
#      streamify oracle executes DSPy's actual nested-module streaming path and
#      compares exact event metadata; the streaming-response oracle executes
#      the async raw-chunk path and compares exact SSE bytes modulo object ids;
#      stream/status negative controls must
#      reject mutated bytes. The stream status oracle compares default/custom
#      tool, module and LM messages. The production example harness validates
#      the offline self-improving loop, versioned artifacts, callbacks and OTLP
#      evidence with a feedback-removal negative control.
#   8. Both runtimes replay the independently recorded deterministic mock
#      suite and reproduce every request, output, score and compiled artifact.
#      Both also replay current-version live recordings when present, offline.
#      Immutable older-version live recordings remain historical, not current-version proof.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$here/../.."
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
# Direct Debug commands bypass build.zig: same x86_64 LLVM rule as -Dllvm.
zig_backend=()
if [ "$(uname -m)" = x86_64 ]; then zig_backend=(-fllvm); fi

cd "$here"
uv sync --locked --quiet
uv run --locked check_optimizer_exports.py
(cd "$root" && zig build-exe "${zig_backend[@]}" --dep dszig -Mroot=tools/errors_consumer.zig -Mdszig=src/root.zig -femit-bin="$tmp/errors_consumer")
uv run --locked errors_oracle.py "$tmp/errors_consumer"
(cd "$root" && zig build-exe "${zig_backend[@]}" --dep dszig -Mroot=tools/dataloader_consumer.zig -Mdszig=src/root.zig -femit-bin="$tmp/dataloader_consumer")
uv run --locked dataloader_oracle.py "$tmp/dataloader_consumer"
uv run --locked dataloader_oracle.py "$tmp/dataloader_consumer" --negative
(cd "$root" && zig build-exe "${zig_backend[@]}" --dep dszig -Mroot=tools/prompt_cache_consumer.zig -Mdszig=src/root.zig -femit-bin="$tmp/prompt_cache_consumer")
uv run --locked prompt_cache_oracle.py "$tmp/prompt_cache_consumer"
uv run --locked prompt_cache_oracle.py "$tmp/prompt_cache_consumer" --negative
(cd "$root" && zig build-exe "${zig_backend[@]}" --dep dszig -Mroot=tools/prompt_cache_wire_consumer.zig -Mdszig=src/root.zig -femit-bin="$tmp/prompt_cache_wire_consumer")
uv run --locked prompt_cache_wire_oracle.py "$tmp/prompt_cache_wire_consumer"
uv run --locked prompt_cache_wire_oracle.py "$tmp/prompt_cache_wire_consumer" --negative
(cd "$root" && zig build-exe "${zig_backend[@]}" --dep dszig -Mroot=tools/runtime_apis_consumer.zig -Mdszig=src/root.zig -femit-bin="$tmp/runtime_apis_consumer")
uv run --locked runtime_apis_oracle.py "$tmp/runtime_apis_consumer"
uv run --locked compile_callbacks_oracle.py generate "$tmp/compile_callbacks.json"
(cd "$root" && zig build-exe "${zig_backend[@]}" --dep dszig -Mroot=tools/compile_callbacks_consumer.zig -Mdszig=src/root.zig -femit-bin="$tmp/compile_callbacks_consumer")
"$tmp/compile_callbacks_consumer" "$tmp/compile_callbacks_native.json"
uv run --locked compile_callbacks_oracle.py compare "$tmp/compile_callbacks.json" "$tmp/compile_callbacks_native.json"
python3 - "$tmp/compile_callbacks_native.json" "$tmp/compile_callbacks_bad.json" <<'PYCONTROL'
import json, sys
rows = json.load(open(sys.argv[1], encoding="utf-8"))
for case in rows["cases"]:
    for event in case["events"]:
        if event.get("output_type") == "Program":
            event["output_type"] = "other"
            json.dump(rows, open(sys.argv[2], "w", encoding="utf-8"))
            raise SystemExit
raise SystemExit("compile callback negative-control setup found no Program output")
PYCONTROL
if uv run --locked compile_callbacks_oracle.py compare "$tmp/compile_callbacks.json" "$tmp/compile_callbacks_bad.json" >"$tmp/compile_negative.out" 2>&1; then
  echo "compile callback oracle negative control unexpectedly passed" >&2
  exit 1
fi
(cd "$root" && zig build-exe "${zig_backend[@]}" --dep dszig -Mroot=tools/image_consumer.zig -Mdszig=src/root.zig -femit-bin="$tmp/image_consumer")
uv run --locked image_oracle.py "$tmp/image_consumer"
(cd "$root" && zig build-exe "${zig_backend[@]}" --dep dszig -Mroot=tools/audio_consumer.zig -Mdszig=src/root.zig -femit-bin="$tmp/audio_consumer")
uv run --locked audio_oracle.py "$tmp/audio_consumer"
(cd "$root" && zig build-exe "${zig_backend[@]}" --dep dszig -Mroot=tools/bootstrap_trace_consumer.zig -Mdszig=src/root.zig -femit-bin="$tmp/bootstrap_trace_consumer")
uv run --locked bootstrap_trace_oracle.py "$tmp/bootstrap_trace_consumer"
(cd "$root" && zig build-exe "${zig_backend[@]}" --dep dszig -Mroot=tools/reanchor_consumer.zig -Mdszig=src/root.zig -femit-bin="$tmp/reanchor_consumer")
uv run --locked reanchor_oracle.py "$tmp/reanchor_consumer"
(cd "$root" && zig build-exe "${zig_backend[@]}" --dep dszig -Mroot=tools/better_together_consumer.zig -Mdszig=src/root.zig -femit-bin="$tmp/better_together_consumer")
uv run --locked better_together_oracle.py "$tmp/better_together_consumer"
(cd "$root" && zig build-exe "${zig_backend[@]}" --dep dszig -Mroot=tools/usage_tracker_consumer.zig -Mdszig=src/root.zig -femit-bin="$tmp/usage_tracker_consumer")
uv run --locked usage_tracker_oracle.py "$tmp/usage_tracker_consumer"
(cd "$root" && zig build-exe "${zig_backend[@]}" --dep dszig -Mroot=tools/streamify_consumer.zig -Mdszig=src/root.zig -femit-bin="$tmp/streamify_consumer")
uv run --locked streamify_oracle.py "$tmp/streamify_consumer"
uv run --locked streamify_oracle.py "$tmp/streamify_consumer" --negative
(cd "$root" && zig build-exe "${zig_backend[@]}" --dep dszig -Mroot=tools/streaming_response_consumer.zig -Mdszig=src/root.zig -femit-bin="$tmp/streaming_response_consumer")
uv run --locked streaming_response_oracle.py "$tmp/streaming_response_consumer"
uv run --locked streaming_response_oracle.py "$tmp/streaming_response_consumer" --negative
(cd "$root" && zig build-exe "${zig_backend[@]}" --dep dszig -Mroot=tools/stream_status_consumer.zig -Mdszig=src/root.zig -femit-bin="$tmp/stream_status_consumer")
uv run --locked stream_status_oracle.py "$tmp/stream_status_consumer"
uv run --locked stream_status_oracle.py "$tmp/stream_status_consumer" --negative
(cd "$root" && zig build self_improving >/dev/null)
python3 "$root/tools/docs_examples/check_self_improving.py"
python3 "$root/tools/docs_examples/check.py" --all
(cd "$root" && zig build docs_getting_started docs_installation docs_async_streaming docs_signatures docs_modules docs_saving docs_language_models docs_cheatsheet docs_evaluation_data docs_tools docs_metrics docs_adapters docs_rag docs_multihop docs_agents docs_audio docs_gepa >/dev/null)
docs_src="/home/ubuntu/repos/dspy-upstream/docs/docs"
if [[ ! -d "$docs_src" ]]; then
  docs_pin="d1cc394a546c2d55ebb9a6f28e8f1703591d25e3"
  git init -q "$tmp/dspy-upstream"
  git -C "$tmp/dspy-upstream" remote add origin https://github.com/stanfordnlp/dspy.git
  git -C "$tmp/dspy-upstream" fetch -q --depth 1 --filter=blob:none origin "$docs_pin"
  git -C "$tmp/dspy-upstream" sparse-checkout init --cone
  git -C "$tmp/dspy-upstream" sparse-checkout set docs/docs
  git -C "$tmp/dspy-upstream" checkout -q "$docs_pin"
  docs_src="$tmp/dspy-upstream/docs/docs"
fi
python3 "$root/tools/docs_examples/inventory.py" "$docs_src" --out "$tmp/docs_examples_inventory.json"
diff <(python3 -c 'import json,sys; print(json.dumps(json.load(open(sys.argv[1])),sort_keys=True))' "$root/site/data/docs-examples.json") <(python3 -c 'import json,sys; print(json.dumps(json.load(open(sys.argv[1])),sort_keys=True))' "$tmp/docs_examples_inventory.json") >/dev/null
echo "ok: site docs-example inventory matches tools/docs_examples inventory"
uv run --locked auto_evaluation_oracle.py --out "$tmp/auto_evaluation.json"
(cd "$root" && zig build-exe "${zig_backend[@]}" --dep dszig -Mroot=tools/auto_evaluation_consumer.zig -Mdszig=src/root.zig -femit-bin="$tmp/auto_evaluation_consumer")
"$tmp/auto_evaluation_consumer" "$tmp/auto_evaluation.json"
echo "auto-evaluation oracle: exact prompts, judge fallback, score/pass behavior and context formatting matched"
python3 - "$tmp/auto_evaluation.json" "$tmp/auto_evaluation_bad.json" <<'PYCONTROL'
import json, sys
rows=json.load(open(sys.argv[1],encoding="utf-8"))
case=rows["cases"][0]
if case["output"]["type"] != "score":
    raise SystemExit("auto-evaluation negative-control setup expected a numeric first case")
case["output"]["value"] += 0.25
json.dump(rows,open(sys.argv[2],"w",encoding="utf-8"))
PYCONTROL
if "$tmp/auto_evaluation_consumer" "$tmp/auto_evaluation_bad.json" >"$tmp/auto_evaluation_negative.out" 2>&1; then
  echo "auto-evaluation oracle negative control unexpectedly passed" >&2
  exit 1
fi
uv run --locked canonical_retry_oracle.py
uv run --locked probe_simba_prompt_lm.py
uv run --locked bootstrap_teacher_oracle.py
uv run --locked adapter_fuzz.py generate "$tmp/adapter_fuzz.json"
(cd "$root" && zig build-exe "${zig_backend[@]}" --dep dszig -Mroot=tools/adapter_fuzz_consumer.zig -Mdszig=src/root.zig -femit-bin="$tmp/adapter_fuzz_consumer")
"$tmp/adapter_fuzz_consumer" "$tmp/adapter_fuzz.json" "$tmp/adapter_fuzz_native.json"
uv run --locked adapter_fuzz.py compare "$tmp/adapter_fuzz.json" "$tmp/adapter_fuzz_native.json"
if ! uv run --locked module_fuzz.py generate "$tmp/module_fuzz.json" >"$tmp/module_fuzz.out" 2>"$tmp/module_fuzz.err"; then
  cat "$tmp/module_fuzz.out" >&2
  cat "$tmp/module_fuzz.err" >&2
  exit 1
fi
cat "$tmp/module_fuzz.out"
(cd "$root" && zig build-exe "${zig_backend[@]}" --dep dszig -Mroot=tools/module_fuzz_consumer.zig -Mdszig=src/root.zig -femit-bin="$tmp/module_fuzz_consumer")
"$tmp/module_fuzz_consumer" "$tmp/module_fuzz.json" "$tmp/module_fuzz_native.json"
uv run --locked module_fuzz.py compare "$tmp/module_fuzz.json" "$tmp/module_fuzz_native.json"
if ! uv run --locked wire_fuzz.py generate "$tmp/wire_fuzz.json" >"$tmp/wire_fuzz.out" 2>"$tmp/wire_fuzz.err"; then
  cat "$tmp/wire_fuzz.out" >&2
  cat "$tmp/wire_fuzz.err" >&2
  exit 1
fi
cat "$tmp/wire_fuzz.out"
(cd "$root" && zig build-exe "${zig_backend[@]}" --dep dszig -Mroot=tools/wire_fuzz_consumer.zig -Mdszig=src/root.zig -femit-bin="$tmp/wire_fuzz_consumer")
"$tmp/wire_fuzz_consumer" "$tmp/wire_fuzz.json" "$tmp/wire_fuzz_native.json"
uv run --locked wire_fuzz.py compare "$tmp/wire_fuzz.json" "$tmp/wire_fuzz_native.json"
if ! uv run --locked concurrency_fuzz.py generate "$tmp/concurrency_fuzz.json" >"$tmp/concurrency_fuzz.out" 2>"$tmp/concurrency_fuzz.err"; then
  cat "$tmp/concurrency_fuzz.out" >&2
  cat "$tmp/concurrency_fuzz.err" >&2
  exit 1
fi
cat "$tmp/concurrency_fuzz.out"
(cd "$root" && zig build-exe "${zig_backend[@]}" --dep dszig -Mroot=tools/concurrency_fuzz_consumer.zig -Mdszig=src/root.zig -femit-bin="$tmp/concurrency_fuzz_consumer")
"$tmp/concurrency_fuzz_consumer" "$tmp/concurrency_fuzz.json" "$tmp/concurrency_fuzz_native.json"
uv run --locked concurrency_fuzz.py compare "$tmp/concurrency_fuzz.json" "$tmp/concurrency_fuzz_native.json"
if ! uv run --locked fewshot_options_oracle.py "$tmp/fewshot_options.json" >"$tmp/fewshot_options.log" 2>&1; then
  cat "$tmp/fewshot_options.log" >&2
  exit 1
fi
(cd "$root" && zig run "${zig_backend[@]}" --dep dszig -Mroot=tools/fewshot_options_consumer.zig -Mdszig=src/root.zig -- "$tmp/fewshot_options.json")
(cd "$root" && zig build-exe "${zig_backend[@]}" --dep dszig -Mroot=tools/gepa_restart_consumer.zig -Mdszig=src/root.zig -femit-bin="$tmp/gepa_restart_consumer")
uv run --locked gepa_restart_oracle.py "$tmp/gepa_restart_consumer"
(cd "$root" && zig run "${zig_backend[@]}" --dep dszig -Mroot=tools/otel_consumer.zig -Mdszig=src/root.zig -- "$tmp/otel.pb")
uv run --locked otel_oracle.py "$tmp/otel.pb"
uv run --locked otlp_env_receiver.py "$tmp/otlp.port" &
receiver=$!
for _ in $(seq 600); do [ -s "$tmp/otlp.port" ] && break; sleep 0.1; done
(cd "$root" && env -u OTEL_EXPORTER_OTLP_TRACES_ENDPOINT -u OTEL_EXPORTER_OTLP_TRACES_HEADERS \
  -u OTEL_EXPORTER_OTLP_PROTOCOL -u OTEL_EXPORTER_OTLP_TRACES_PROTOCOL -u OTEL_SDK_DISABLED -u OTEL_TRACES_EXPORTER \
  OTEL_EXPORTER_OTLP_ENDPOINT="http://127.0.0.1:$(cat "$tmp/otlp.port")/api/public/otel" \
  OTEL_EXPORTER_OTLP_HEADERS="Authorization=Basic%20cGstbGYtdGVzdDpzay1sZi10ZXN0,x-langfuse-ingestion-version=4" \
  OTEL_SERVICE_NAME="dszig env check" \
  zig run "${zig_backend[@]}" --dep dszig -Mroot=tools/otel_consumer.zig -Mdszig=src/root.zig -- --env)
wait "$receiver"
# Disabled export must not need, or contact, a backend.
(cd "$root" && env -u OTEL_EXPORTER_OTLP_TRACES_ENDPOINT -u OTEL_TRACES_EXPORTER \
  OTEL_SDK_DISABLED=true OTEL_EXPORTER_OTLP_PROTOCOL=grpc OTEL_EXPORTER_OTLP_ENDPOINT="http://127.0.0.1:9" \
  zig run "${zig_backend[@]}" --dep dszig -Mroot=tools/otel_consumer.zig -Mdszig=src/root.zig -- --env)
echo "OTLP env config: OTEL_SDK_DISABLED=true exported nothing"
uv run --locked gen_fixtures.py "$tmp/fixtures" 2>/dev/null
uv run --locked gen_optuna.py "$tmp/fixtures"
uv run --locked gen_trace_selection.py "$tmp/fixtures"
uv run --locked gen_react.py "$tmp/fixtures" 2>/dev/null
uv run --locked gen_ensemble.py "$tmp/fixtures" 2>/dev/null
uv run --locked gen_parallel.py "$tmp/fixtures"
uv run --locked gen_straggler.py "$tmp/fixtures" 2>/dev/null
uv run --locked gen_simba.py "$tmp/fixtures" 2>/dev/null
uv run --locked gen_gepa.py "$tmp/fixtures" 2>/dev/null
uv run --locked gen_nested.py "$tmp/fixtures" 2>/dev/null
uv run --locked gen_xml.py "$tmp/fixtures"
uv run --locked gen_callbacks.py "$tmp/fixtures" 2>/dev/null
uv run --locked gen_suite_replay.py "$tmp/fixtures" 2>/dev/null
diff -r --exclude=live "$root/tests/fixtures" "$tmp/fixtures"
echo "ok: DSPy 3.5.1 regenerates tests/fixtures unchanged"
uv run --locked gen_unicode.py "$tmp/src"
zig fmt "$tmp/src/unicode_tables.zig" >/dev/null
diff "$root/src/unicode_tables.zig" "$tmp/src/unicode_tables.zig"
echo "ok: CPython 3.11 regenerates src/unicode_tables.zig unchanged"
uv run --locked gen_dpr_unicode.py "$tmp/src/dpr_unicode.zig"
zig fmt "$tmp/src/dpr_unicode.zig" >/dev/null
diff "$root/src/dpr_unicode.zig" "$tmp/src/dpr_unicode.zig"
echo "ok: DSPy 3.5.1/regex regenerates src/dpr_unicode.zig unchanged"
uv run --locked gen_program_code.py "$tmp/program_code"
diff "$root/examples/dates_program_code.txt" "$tmp/program_code/dates_program_code.txt"
diff "$root/examples/dates_class_source.txt" "$tmp/program_code/dates_class_source.txt"
echo "ok: DSPy 3.5.1 regenerates examples/dates_program_code.txt and dates_class_source.txt unchanged"

(cd "$root" && zig build bootstrap -- "$tmp/dszig_rag.json" >/dev/null)
uv run --locked upstream_report.py
uv run --locked export_feature_map.py "$tmp/features.json"
diff "$root/site/data/features.json" "$tmp/features.json"
echo "ok: site compatibility feature map matches tools/dspy_reference/features.json"
uv run --locked check_artifact.py "$tmp/dszig_rag.json"

(cd "$root" && zig build-exe "${zig_backend[@]}" --dep dszig -Mroot=tools/mcp_consumer.zig -Mdszig=src/root.zig -femit-bin="$tmp/mcp_consumer")
uv run --locked mcp_oracle.py --binary "$tmp/mcp_consumer"
if ! uv run --locked mcp_oracle.py --binary "$tmp/mcp_consumer" --negative >"$tmp/mcp_negative.out" 2>&1; then
  cat "$tmp/mcp_negative.out"
  echo "mcp negative control did not pass" >&2
  exit 1
fi
echo "mcp oracle: stdio+streamable-HTTP client exactly matches the python MCP client, negative control passed"

mock_transcript="$root/tests/fixtures/dspy_3_5_1_mock_suite.json"
(cd "$root" && zig build replay -- "$mock_transcript")
uv run --locked check_live.py "$mock_transcript"
shopt -s nullglob
live_transcripts=("$root"/tests/fixtures/live/*_3.5.1*.json)
if ((${#live_transcripts[@]} == 0)); then
  echo "note: no DSPy 3.5.1 live-model transcript is present; deterministic mock replay is not live proof"
fi
for transcript in "${live_transcripts[@]}"; do
  (cd "$root" && zig build replay -- "$transcript")
  uv run --locked check_live.py "$transcript"
done
