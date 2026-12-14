#!/usr/bin/env python3
"""Differential oracle for DSPy 3.5.0 error taxonomy, retryability, and provider
HTTP error classification against DSZig (`src/errors.zig`)."""

import json
import pathlib
import random
import subprocess
import sys
import tempfile
from datetime import datetime, timezone

import dspy
from dspy.clients.errors import wrap_error
import dspy.clients._http as dspy_http
from dspy.clients._http import retry_after_seconds
from dspy._vendor.lm15.errors import map_http_error
from dspy._vendor.lm15.rate_limits import milliseconds_seconds
from dspy._vendor.lm15.providers.anthropic import AnthropicLM
from dspy._vendor.lm15.providers.gemini import GeminiLM
from dspy._vendor.lm15.providers.openai import OpenAILM



FIXED_NOW = 1_445_500_000


class FixedDatetime(datetime):
    @classmethod
    def now(cls, tz=None):
        return datetime.fromtimestamp(FIXED_NOW, timezone.utc)


dspy_http.datetime = FixedDatetime


CLASSES = [
    ("dspy_error", dspy.DSPyError),
    ("lm_error", dspy.LMError),
    ("transport", dspy.LMTransportError),
    ("lock_timeout", dspy.LMLockTimeoutError),
    ("collection_limit", dspy.LMCollectionLimitError),
    ("configuration", dspy.LMConfigurationError),
    ("not_configured", dspy.LMNotConfiguredError),
    ("unsupported_feature", dspy.LMUnsupportedFeatureError),
    ("provider", dspy.LMProviderError),
    ("unexpected", dspy.LMUnexpectedError),
    ("stream_assembly", dspy.LMStreamAssemblyError),
    ("auth", dspy.LMAuthError),
    ("billing", dspy.LMBillingError),
    ("rate_limit", dspy.LMRateLimitError),
    ("invalid_request", dspy.LMInvalidRequestError),
    ("context_window_exceeded", dspy.ContextWindowExceededError),
    ("unsupported_model", dspy.LMUnsupportedModelError),
    ("timeout", dspy.LMTimeoutError),
    ("server", dspy.LMServerError),
    ("adapter_parse_error", dspy.AdapterParseError),
]

CLS_TO_KIND = {cls: kind for kind, cls in CLASSES}


def instantiate(cls):
    if cls is dspy.AdapterParseError:
        return cls("ChatAdapter", dspy.Signature("q -> a"), "raw")
    return cls()


def wrapped_kind(lm15_err):
    wrapped = wrap_error(lm15_err, model="test/model", provider="test")
    return CLS_TO_KIND[type(wrapped)]


def build_cases():
    taxonomy = []
    for kind, cls in CLASSES:
        inst = instantiate(cls)
        taxonomy.append(
            {
                "kind": kind,
                "default_code": cls.default_code,
                "retryable": dspy.is_retryable_lm_error(inst),
                "is_dspy_error": issubclass(cls, dspy.DSPyError),
                "is_lm_error": issubclass(cls, dspy.LMError),
                "is_config_error": issubclass(cls, dspy.LMConfigurationError),
                "is_provider_error": issubclass(cls, dspy.LMProviderError),
                "is_invalid_request_error": issubclass(cls, dspy.LMInvalidRequestError),
                "is_unexpected_error": issubclass(cls, dspy.LMUnexpectedError),
            }
        )

    status_cases = []
    for status in (400, 401, 402, 403, 404, 408, 409, 413, 418, 422, 429, 500, 502, 503, 504, 599):
        err = map_http_error(status, f"HTTP {status}", provider="generic")
        status_cases.append({"status": status, "kind": wrapped_kind(err)})

    openai_lm = OpenAILM(api_key="sk-test")
    anthropic_lm = AnthropicLM(api_key="sk-ant-test")
    gemini_lm = GeminiLM(api_key="gm-test")

    raw_provider_cases = [
        # OpenAI
        ("openai", 400, '{"error":{"code":"context_length_exceeded","message":"too long"}}'),
        ("openai", 429, '{"error":{"code":"insufficient_quota","message":"quota exceeded"}}'),
        ("openai", 429, '{"error":{"code":"1113","message":"Insufficient balance"}}'),
        ("openai", 429, '{"error":{"type":"exceeded_current_quota_error","message":"no balance"}}'),
        ("openai", 429, '{"error":{"code":"rate_limit_exceeded","message":"slow down"}}'),
        ("openai", 401, '{"error":{"code":"invalid_api_key","message":"bad key"}}'),
        ("openai", 400, '{"error":{"type":"authentication_error","message":"bad key"}}'),
        ("openai", 404, '{"error":{"code":"model_not_found","message":"no such model"}}'),
        ("openai", 404, '{"error":{"code":"DeploymentNotFound","message":"deployment missing"}}'),
        ("openai", 404, '{"error":{"message":"The model foo does not exist"}}'),
        ("openai", 400, '{"error":{"code":"invalid-argument","message":"Incorrect API key provided: sk-bad"}}'),
        ("openai", 400, '{"error":{"code":"400","message":"foo/bar is not a valid model ID"}}'),
        ("openai", 400, '{"error":{"code":"invalid_request_error","message":"bad param"}}'),
        ("openai", 503, "not json"),
        ("openai", 408, "{bad"),
        # Anthropic
        ("anthropic", 401, '{"error":{"type":"authentication_error","message":"invalid x-api-key"}}'),
        ("anthropic", 403, '{"error":{"type":"permission_error","message":"denied"}}'),
        ("anthropic", 400, '{"error":{"type":"billing_error","message":"credit balance too low"}}'),
        ("anthropic", 429, '{"error":{"type":"rate_limit_error","message":"rate limited"}}'),
        ("anthropic", 529, '{"error":{"type":"overloaded_error","message":"overloaded"}}'),
        ("anthropic", 500, '{"error":{"type":"api_error","message":"internal"}}'),
        ("anthropic", 504, '{"error":{"type":"timeout_error","message":"timed out"}}'),
        ("anthropic", 400, '{"error":{"type":"invalid_request_error","message":"prompt is too long: 250000 tokens"}}'),
        ("anthropic", 404, '{"error":{"type":"not_found_error","message":"model: claude-missing"}}'),
        ("anthropic", 404, '{"code":"DeploymentNotFound","message":"missing deployment"}'),
        ("anthropic", 400, '{"error":{"type":"invalid_request_error","message":"bad field"}}'),
        ("anthropic", 502, "gateway error"),
        # Gemini
        (
            "gemini",
            400,
            '{"error":{"status":"INVALID_ARGUMENT","message":"API key not valid","details":[{"@type":"type.googleapis.com/google.rpc.ErrorInfo","reason":"API_KEY_INVALID"}]}}',
        ),
        ("gemini", 400, '{"error":{"status":"FAILED_PRECONDITION","message":"billing required"}}'),
        ("gemini", 403, '{"error":{"status":"PERMISSION_DENIED","message":"forbidden"}}'),
        ("gemini", 401, '{"error":{"status":"UNAUTHENTICATED","message":"no creds"}}'),
        ("gemini", 429, '{"error":{"status":"RESOURCE_EXHAUSTED","message":"quota"}}'),
        ("gemini", 504, '{"error":{"status":"DEADLINE_EXCEEDED","message":"deadline"}}'),
        ("gemini", 500, '{"error":{"status":"INTERNAL","message":"boom"}}'),
        ("gemini", 503, '{"error":{"status":"UNAVAILABLE","message":"down"}}'),
        ("gemini", 404, '{"error":{"status":"NOT_FOUND","message":"models/foo is not found"}}'),
        ("gemini", 400, '{"error":{"status":"INVALID_ARGUMENT","message":"input token count exceeds limit"}}'),
        ("gemini", 400, '{"error":"context length exceeded"}'),
        ("gemini", 400, '{"error":["input too long"]}'),
        ("gemini", 400, '{"error":{"status":"INVALID_ARGUMENT","message":"bad arg"}}'),
        ("gemini", 503, "not json"),
    ]

    big = "x" * 70000
    raw_provider_cases.extend([
        ("openai", 429, '{"error":{"code":1113,"message":"Insufficient balance"}}'),
        ("openai", 400, '{"error":{"code":400,"message":"foo/bar is not a valid model ID"}}'),
        ("openai", 400, json.dumps({"error":{"code":"context_length_exceeded","message":big}})),
        ("openai", 429, json.dumps({"error":{"code":"insufficient_quota","message":big}})),
        ("openai", 429, '{"error":{"code":"rate_limit_exceeded","code":"insufficient_quota","message":"m"}}'),
        ("gemini", 400, '{"error":{"status":"RESOURCE_EXHAUSTED","message":"quota","x":NaN}}'),
        ("anthropic", 400, '{"error":{"type":"rate_limit_error","message":123}}'),
        ("anthropic", 400, '{"error":{"type":"invalid_request_error","message":"input TO\u212aEN limit"}}'),
        (
            "gemini",
            400,
            json.dumps(
                {
                    "error": {
                        "status": "INVALID_ARGUMENT",
                        "message": "bad",
                        "details": [
                            {"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": f"R{i}"}
                            for i in range(16)
                        ]
                        + [{"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": "API_KEY_INVALID"}],
                    }
                }
            ),
        ),
        ("anthropic", 429, '{"error":{"type":7,"message":"m"}}'),
    ])

    envelope_rng = random.Random(0xE440)
    error_words = [
        "rate limit",
        "quota",
        "timeout",
        "server error",
        "token limit",
        "context length exceeded",
        "not a valid model ID",
        "API key invalid",
        "permission denied",
        "billing hard limit",
        "ordinary failure",
        "",
    ]
    error_types = [
        "rate_limit_error",
        "invalid_request_error",
        "authentication_error",
        "permission_error",
        "not_found_error",
        "overloaded_error",
        "timeout_error",
        "invalid_error",
        7,
        None,
    ]
    gemini_statuses = [
        "RESOURCE_EXHAUSTED",
        "INVALID_ARGUMENT",
        "UNAUTHENTICATED",
        "PERMISSION_DENIED",
        "NOT_FOUND",
        "UNAVAILABLE",
        "DEADLINE_EXCEEDED",
        "UNKNOWN",
    ]
    openai_codes = [
        "rate_limit_exceeded",
        "insufficient_quota",
        "context_length_exceeded",
        "DeploymentNotFound",
        "invalid_request_error",
        1113,
        400,
        None,
    ]

    def random_message(index: int):
        shape = index % 7
        word = error_words[(index * 5) % len(error_words)]
        if shape == 0:
            return word
        if shape == 1:
            return {"message": word}
        if shape == 2:
            return [word, {"nested": index}]
        if shape == 3:
            return 123
        if shape == 4:
            return None
        if shape == 5:
            return word.upper()
        return {"message": {"message": word}}

    scalar_error_bodies = [
        '{"error":123}',
        '{"error":null}',
        '{"error":true}',
        '{"error":false}',
        '{"error":0}',
        '{"error":["model not found"]}',
        '{"error":["rate limit"]}',
        '{"error":{"message":[],"code":"insufficient_quota"}}',
        '{"error":{"message":{},"code":"insufficient_quota"}}',
        '{"error":{"message":0,"code":"insufficient_quota"}}',
        '{"error":{"message":false,"code":"insufficient_quota"}}',
        '{"error":{"message":1.5,"code":"insufficient_quota"}}',
        '{"error":{"message":NaN,"code":"insufficient_quota"}}',
        '{"error":{"message":Infinity,"code":"insufficient_quota"}}',
        '{"error":{"message":-Infinity,"code":"insufficient_quota"}}',
    ]
    for body in scalar_error_bodies:
        for status in (400, 404, 429):
            raw_provider_cases.append(("openai", status, body))

    for index in range(240):
        provider = ("openai", "anthropic", "gemini")[index % 3]
        status = (400, 401, 403, 404, 408, 409, 429, 500, 503)[index % 9]
        message = random_message(index)
        if provider == "openai":
            body_obj = {"error": {"message": message, "code": openai_codes[(index * 7) % len(openai_codes)], "type": error_types[(index * 3) % len(error_types)]}}
        elif provider == "anthropic":
            body_obj = {"error": {"message": message, "type": error_types[(index * 5) % len(error_types)]}}
        else:
            details = []
            if index % 4 == 0:
                details.append({"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": "API_KEY_INVALID" if index % 8 == 0 else "OTHER"})
            body_obj = {"error": {"message": message, "status": gemini_statuses[(index * 5) % len(gemini_statuses)], "details": details}}
        raw_provider_cases.append((provider, status, json.dumps(body_obj, separators=(",", ":"))))

    providers = {"openai": openai_lm, "anthropic": anthropic_lm, "gemini": gemini_lm}
    provider_cases = []
    for prov, status, body in raw_provider_cases:
        err = providers[prov].normalize_error(status, body)
        provider_cases.append({"provider": prov, "status": status, "body": body, "kind": wrapped_kind(err)})

    retry_after_inputs = [
        "0",
        " 2.5 ",
        "-1",
        "NaN",
        "inf",
        "",
        "Wed, 21 Oct 2015 07:28:00 GMT",
        "21 Oct 2015 07:29:00 GMT",
        "Wed, 21 Oct 2015 09:29:00 +0100",
        "not a date",
        "2e3",
        "1_000",
        "1__000",
        "0_1.2_3",
        "1e1_0",
        "0x10",
        "+0x10",
        "-0x10",
        "0X1P4",
        "Sunday, 06-Nov-94 08:49:37 GMT",
        "Sun Nov  6 08:49:37 1994",
        "21 Oct 2015 07:28 GMT",
        "Wed Oct 21 07:28:00 2015",
        "32 Oct 2015 07:28:00 GMT",
        "21 Oct 2015 07:28:60 GMT",
        "21 Oct 2015 07:28:00 +9999",
        "21 Oct 2015 07:28:00 PST",
        "21 Oct 2015 07:28:00 -0000",
        "21 Oct 2015 07:28:00 +000000",
        "21 Oct 2015 07.28.00 GMT",
        "21 Oct 2015 07:28",
        "21 October 2015 07:28:00 GMT",
        "Thu, 22 Oct 2015 08:49:37 GMT",
        "Thursday, 22-Oct-15 08:49:37 GMT",
        "Thu Oct 22 08:49:37 2015",
        "22 Oct 2015 08:49 GMT",
        "22 October 2015 08.49.37 GMT",
        "22 Oct 2015 08:49:37 EST",
        "22 Oct 2015 08:49:37 -0500",
        "22 Oct 2015 08:49:37 +000000",
        "32 October 2015 08:49:37 GMT",
        "22 Oct 2015 08:49:60 GMT",
        "22 Oct 2015 08:49:37 +9999",
    ]
    # Deterministic grammar coverage for the email-date forms Python's
    # parsedate_to_datetime accepts: RFC 2822, RFC 850, asctime, full month
    # names, dot-separated times, named/numeric/naive zones, and extra tokens.
    generated_retry_inputs = []
    for zone in ("GMT", "PST", "-0500", "+0130", "-0000", ""):
        generated_retry_inputs.extend(
            [
                f"Thu, 22 Oct 2015 08:49:37 {zone}".strip(),
                f"Thursday, 22-Oct-15 08:49:37 {zone}".strip(),
                f"Thu Oct 22 08:49:37 2015 {zone}".strip(),
                f"22 October 2015 08.49.37 {zone}".strip(),
                f"22 Oct 2015 08:49 {zone}".strip(),
            ]
        )
    generated_retry_inputs.extend(
        [
            "Garbage, 22 Oct 2015 08:49:37 GMT trailing tokens ignored",
            "Thu, 22 Oct 2015 08:49:37 GMT trailing tokens ignored",
            "29 Feb 2016 08:49:37 GMT",
            "29 Feb 2015 08:49:37 GMT",
            "31 Apr 2015 08:49:37 GMT",
            "22 Oct 69 08:49:37 GMT",
            "22 Oct 68 08:49:37 GMT",
            "22 Oct 2015 24:00:00 GMT",
            "22 Oct 2015 08:60:00 GMT",
            "22 Oct 2015 08:49:61 GMT",
            "22 Foo 2015 08:49:37 GMT",
        ]
    )
    retry_after_inputs.extend(generated_retry_inputs)

    numeric_rng = random.Random(0xD51E)
    numeric_alphabet = "0123456789+-xXpPeE._naninfNANINF \t"
    retry_after_inputs.extend(
        "".join(numeric_rng.choice(numeric_alphabet) for _ in range(numeric_rng.randint(1, 18)))
        for _ in range(160)
    )

    date_rng = random.Random(0xDA7E)
    weekdays = ["Thu", "Thursday", "Thu,", "Thursday,", "Wed", "Garbage,", ""]
    days = ["22", "06", "29", "31", "00", "+22"]
    months = ["Oct", "October", "oct", "10", "Foo"]
    years = ["2015", "15", "94", "0000", "99"]
    times = ["08:49:37", "08:49", "08.49.37", "24:00:00", "08:60:00", "08:49:60"]
    zones = ["GMT", "PST", "-0500", "+0130", "-0000", "+000000", "", "BOGUS"]
    layouts = ("rfc2822", "rfc850", "asctime", "shuffled")
    for index in range(240):
        weekday = weekdays[index % len(weekdays)]
        day = days[index % len(days)]
        month = months[(index * 3) % len(months)]
        year = years[(index * 5) % len(years)]
        clock = times[(index * 7) % len(times)]
        zone = zones[(index * 11) % len(zones)]
        layout = layouts[index % len(layouts)]
        if layout == "rfc2822":
            tokens = [weekday, day, month, year, clock, zone]
        elif layout == "rfc850":
            tokens = [weekday, f"{day}-{month}-{year[2:] if len(year) == 4 else year}", clock, zone]
        elif layout == "asctime":
            tokens = [weekday, month, day, clock, year, zone]
        else:
            tokens = [day, month, year, clock, zone, weekday]
        retry_after_inputs.append(" ".join(token for token in tokens if token))

    retry_after_cases = [
        {"input": value, "seconds": retry_after_seconds(value)} for value in retry_after_inputs
    ]
    retry_after_ms_inputs = [
        "125.5", "-0", "0x10", "1e999", ".5", "+2", "1.", "nan",
        " " * 253 + "125",  # raw length 256: valid after strip
        " " * 254 + "125",  # raw length 257: rejected before strip
        "\t" * 255 + "2",
    ]
    retry_after_ms_cases = [
        {"input": value, "seconds": milliseconds_seconds(value)} for value in retry_after_ms_inputs
    ]

    return {
        "taxonomy": taxonomy,
        "status_cases": status_cases,
        "provider_cases": provider_cases,
        "retry_after_cases": retry_after_cases,
        "retry_after_ms_cases": retry_after_ms_cases,
    }


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: errors_oracle.py <consumer-binary>")
    consumer = sys.argv[1]
    data = build_cases()
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f:
        json.dump(data, f, indent=1)
        path = pathlib.Path(f.name)
    try:
        proc = subprocess.run([consumer, str(path)], capture_output=True, text=True)
        if proc.returncode != 0:
            sys.stderr.write(proc.stdout)
            sys.stderr.write(proc.stderr)
            raise SystemExit(proc.returncode)
        print(
            f"ok: DSPy 3.5.0 error taxonomy oracle matched "
            f"({len(data['taxonomy'])} classes, {len(data['status_cases'])} HTTP statuses, "
            f"{len(data['provider_cases'])} provider envelopes, "
            f"{len(data['retry_after_cases']) + len(data['retry_after_ms_cases'])} retry hints)"
        )
    finally:
        path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
