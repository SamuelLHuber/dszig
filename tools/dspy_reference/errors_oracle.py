#!/usr/bin/env python3
"""Differential oracle for DSPy 3.5.0 error taxonomy, retryability, and provider
HTTP error classification against DSZig (`src/errors.zig`)."""

import json
import pathlib
import subprocess
import sys
import tempfile

import dspy
from dspy.clients.errors import wrap_error
from dspy._vendor.lm15.errors import map_http_error
from dspy._vendor.lm15.providers.anthropic import AnthropicLM
from dspy._vendor.lm15.providers.gemini import GeminiLM
from dspy._vendor.lm15.providers.openai import OpenAILM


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

    providers = {"openai": openai_lm, "anthropic": anthropic_lm, "gemini": gemini_lm}
    provider_cases = []
    for prov, status, body in raw_provider_cases:
        err = providers[prov].normalize_error(status, body)
        provider_cases.append({"provider": prov, "status": status, "body": body, "kind": wrapped_kind(err)})

    return {"taxonomy": taxonomy, "status_cases": status_cases, "provider_cases": provider_cases}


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
            f"{len(data['provider_cases'])} provider envelopes)"
        )
    finally:
        path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
