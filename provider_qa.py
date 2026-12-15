#!/usr/bin/env python3
"""
NeuroRouters Automated 9-Suite Provider QA Verifier.

Zero-dependency Python 3.10+ CLI designed to plug directly into self-service
provider onboarding (e.g., Laravel queue jobs) to gate-check OpenAI-compatible
inference providers before enabling live router traffic.

Exit codes:
  0 -> GO (all enabled suites passed)
  1 -> NO_GO (one or more required suites failed)
  2 -> Usage / configuration error

Example:
  python3 serving/provider_qa_verifier.py \
    --base-url https://inference-api.neurorouters.com/v1 \
    --api-key "$API_KEY" \
    --model qwen/qwen3-vl-8b-instruct \
    --vision \
    --burst-size 16 \
    --json
"""

from __future__ import annotations

import argparse
import base64
import json
import re
import statistics
import struct
import sys
import time
import urllib.error
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Any

LEAK_PATTERNS = re.compile(
    r"(vast\.ai|runpod\.io|openrouter\.ai|127\.0\.0\.1|10\.\d+\.\d+\.\d+|192\.168\.\d+\.\d+)",
    re.IGNORECASE,
)


@dataclass
class SuiteResult:
    id: int
    name: str
    status: str  # PASS | FAIL | SKIP
    duration_ms: float
    metrics: dict[str, Any] = field(default_factory=dict)
    failures: list[str] = field(default_factory=list)


class ProviderClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        timeout: float = 45.0,
        provider_only: str = "",
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self.provider_only = provider_only.strip()

    def _with_provider(self, payload: dict[str, Any] | None) -> dict[str, Any] | None:
        if not self.provider_only or payload is None:
            return payload
        out = dict(payload)
        out["provider"] = {"only": [self.provider_only], "allow_fallbacks": False}
        return out

    def request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        api_key_override: str | None = None,
        timeout: float | None = None,
    ) -> tuple[int, str, float, dict[str, str]]:
        url = f"{self.base_url}{path}"
        payload = self._with_provider(payload)
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        key = self.api_key if api_key_override is None else api_key_override
        headers = {
            "User-Agent": "NeuroRouters-ProviderQA/1.0",
            "Accept": "text/event-stream" if (payload and payload.get("stream")) else "application/json",
        }
        if key:
            headers["Authorization"] = f"Bearer {key}"
        if data is not None:
            headers["Content-Type"] = "application/json"

        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
                body = resp.read().decode("utf-8", errors="replace")
                return resp.status, body, (time.perf_counter() - t0) * 1000.0, dict(resp.headers)
        except urllib.error.HTTPError as err:
            body = err.read().decode("utf-8", errors="replace")
            return err.code, body, (time.perf_counter() - t0) * 1000.0, dict(err.headers)
        except Exception as exc:
            return -1, str(exc), (time.perf_counter() - t0) * 1000.0, {}

    def stream_chat(
        self, payload: dict[str, Any], timeout: float | None = None
    ) -> tuple[int, dict[str, Any]]:
        url = f"{self.base_url}/chat/completions"
        data = json.dumps(self._with_provider(payload)).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
                "User-Agent": "NeuroRouters-ProviderQA/1.0",
            },
            method="POST",
        )
        t0 = time.perf_counter()
        ttft_ms: float | None = None
        content_parts: list[str] = []
        tool_calls_acc: dict[int, dict[str, Any]] = {}
        finish_reason: str | None = None
        saw_done = False
        usage: dict[str, Any] | None = None
        chunks = 0

        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        saw_done = True
                        break
                    try:
                        obj = json.loads(data_str)
                    except Exception:
                        continue
                    if obj.get("usage"):
                        usage = obj["usage"]
                    choices = obj.get("choices") or []
                    if not choices:
                        continue
                    c0 = choices[0]
                    if c0.get("finish_reason"):
                        finish_reason = c0["finish_reason"]
                    delta = c0.get("delta") or {}
                    piece = delta.get("content")
                    if isinstance(piece, str) and piece:
                        if ttft_ms is None:
                            ttft_ms = (time.perf_counter() - t0) * 1000.0
                        content_parts.append(piece)
                        chunks += 1
                    for tc in delta.get("tool_calls") or []:
                        idx = int(tc.get("index", 0))
                        entry = tool_calls_acc.setdefault(idx, {"name": "", "arguments": ""})
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            entry["name"] += fn["name"]
                        if fn.get("arguments"):
                            entry["arguments"] += fn["arguments"]
                        if ttft_ms is None:
                            ttft_ms = (time.perf_counter() - t0) * 1000.0
                total_ms = (time.perf_counter() - t0) * 1000.0
                return resp.status, {
                    "content": "".join(content_parts),
                    "tool_calls": [tool_calls_acc[k] for k in sorted(tool_calls_acc)],
                    "finish_reason": finish_reason,
                    "saw_done": saw_done,
                    "usage": usage,
                    "ttft_ms": ttft_ms,
                    "total_ms": total_ms,
                    "chunks": chunks,
                }
        except urllib.error.HTTPError as err:
            return err.code, {"error": err.read().decode("utf-8", errors="replace")[:300]}
        except Exception as exc:
            return -1, {"error": str(exc)}


def make_test_png() -> str:
    """Create a deterministic 128x64 PNG with 2 red squares and 1 green square on white background."""
    w, h = 128, 64
    rows = []
    for y in range(h):
        row = bytearray([0])
        for x in range(w):
            if (10 <= x < 34 and 16 <= y < 40) or (46 <= x < 70 and 16 <= y < 40):
                row.extend([240, 20, 20])
            elif 82 <= x < 106 and 16 <= y < 40:
                row.extend([20, 200, 40])
            else:
                row.extend([255, 255, 255])
        rows.append(bytes(row))
    raw = b"".join(rows)

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def suite_1_catalog_hygiene(client: ProviderClient, model: str) -> SuiteResult:
    t0 = time.perf_counter()
    fails: list[str] = []
    st, body, ms, hdrs = client.request("GET", "/models")
    models_found: list[str] = []
    if st != 200:
        fails.append(f"GET /models returned HTTP {st}: {body[:160]}")
    else:
        try:
            d = json.loads(body)
            models_found = [m.get("id", "") for m in (d.get("data") or []) if isinstance(m, dict)]
            if model not in models_found:
                fails.append(f"Target model '{model}' not listed in GET /models ({len(models_found)} models)")
        except Exception as exc:
            fails.append(f"Invalid JSON from GET /models: {exc}")
    hdr_blob = json.dumps(hdrs)
    if LEAK_PATTERNS.search(hdr_blob) or LEAK_PATTERNS.search(body):
        fails.append("Potential internal host or upstream provider string leaked in /models response")
    return SuiteResult(
        id=1,
        name="catalog_hygiene",
        status="PASS" if not fails else "FAIL",
        duration_ms=round((time.perf_counter() - t0) * 1000, 1),
        metrics={"models_http": st, "models_count": len(models_found), "latency_ms": round(ms, 1)},
        failures=fails,
    )


def suite_2_streaming(client: ProviderClient, model: str) -> SuiteResult:
    t0 = time.perf_counter()
    fails: list[str] = []
    ttfts: list[float] = []
    tps_list: list[float] = []
    prompts = [
        "Explain HTTP 429 Retry-After in three concise sentences.",
        "List five benefits of prefix caching in LLM serving.",
        "Write a short Python function that merges two sorted lists.",
    ]
    for idx, prompt in enumerate(prompts, 1):
        st, info = client.stream_chat({
            "model": model,
            "temperature": 0,
            "max_tokens": 128,
            "stream": True,
            "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": prompt}],
        })
        if st != 200:
            fails.append(f"run {idx}: HTTP {st} {info.get('error', '')}")
            continue
        if not info["saw_done"]:
            fails.append(f"run {idx}: missing [DONE] sentinel")
        if not info["content"].strip():
            fails.append(f"run {idx}: empty streamed content")
        if info["ttft_ms"] is not None:
            ttfts.append(info["ttft_ms"])
        usage = info.get("usage") or {}
        ctok = int(usage.get("completion_tokens") or 0)
        if ctok <= 0:
            fails.append(f"run {idx}: missing final usage chunk (completion_tokens={ctok})")
        else:
            decode_s = max(0.05, (info["total_ms"] - (info["ttft_ms"] or 0.0)) / 1000.0)
            tps_list.append(ctok / decode_s)
    return SuiteResult(
        id=2,
        name="streaming",
        status="PASS" if not fails else "FAIL",
        duration_ms=round((time.perf_counter() - t0) * 1000, 1),
        metrics={
            "runs": len(prompts),
            "ttft_median_ms": round(statistics.median(ttfts), 1) if ttfts else None,
            "tps_median": round(statistics.median(tps_list), 1) if tps_list else None,
        },
        failures=fails,
    )


def suite_3_json_object(client: ProviderClient, model: str) -> SuiteResult:
    t0 = time.perf_counter()
    fails: list[str] = []
    cases = [
        ("paris_nonstream", False, "Return an object with keys city and country for Paris, France.", {"city": "Paris", "country": "France"}),
        ("paris_stream", True, "Return an object with keys city and country for Paris, France.", {"city": "Paris", "country": "France"}),
        ("ana_no_json_word", False, "Extract keys name and age from: Ana is 31 years old.", {"name": "Ana", "age": 31}),
        ("ada_first_last", False, "Provide keys first and last for Ada Lovelace.", {"first": "Ada", "last": "Lovelace"}),
        ("product_price_stream", True, "Give keys product and price for Widget costing 49.", {"product": "Widget", "price": 49}),
    ]
    passed = 0
    for label, strm, prompt, expected in cases:
        payload = {
            "model": model,
            "temperature": 0,
            "max_tokens": 128,
            "stream": strm,
            "messages": [{"role": "user", "content": prompt}],
            "response_format": {"type": "json_object"},
        }
        if strm:
            st, info = client.stream_chat(payload)
            raw = info.get("content", "") if st == 200 else ""
            fin = info.get("finish_reason")
        else:
            st, body, _, _ = client.request("POST", "/chat/completions", payload)
            raw, fin = "", None
            if st == 200:
                d = json.loads(body)
                raw = d["choices"][0]["message"]["content"]
                fin = d["choices"][0]["finish_reason"]
        if st != 200:
            fails.append(f"{label}: HTTP {st}")
            continue
        if "```" in raw:
            fails.append(f"{label}: markdown fence in json_object output: {raw[:80]!r}")
            continue
        try:
            obj = json.loads(raw)
        except Exception as exc:
            fails.append(f"{label}: invalid JSON ({exc}): {raw[:80]!r}")
            continue
        if not isinstance(obj, dict) or any(k.startswith(("/", ".")) or k == "" for k in obj):
            fails.append(f"{label}: corrupted keys in {obj!r}")
            continue
        if fin != "stop":
            fails.append(f"{label}: finish_reason={fin}")
            continue
        mismatch = False
        for k, v in expected.items():
            if k not in obj:
                mismatch = True
            elif isinstance(v, (int, float)) and obj[k] != v:
                mismatch = True
            elif isinstance(v, str) and str(obj[k]).strip().lower() != v.lower():
                mismatch = True
        if mismatch:
            fails.append(f"{label}: expected {expected!r}, got {obj!r}")
        else:
            passed += 1
    return SuiteResult(
        id=3,
        name="json_object",
        status="PASS" if not fails else "FAIL",
        duration_ms=round((time.perf_counter() - t0) * 1000, 1),
        metrics={"passed": passed, "total": len(cases)},
        failures=fails,
    )


def suite_4_json_schema(client: ProviderClient, model: str) -> SuiteResult:
    t0 = time.perf_counter()
    fails: list[str] = []
    cases = [
        (
            "invoice_strict",
            True,
            "Invoice INV-77 for $120.50 is paid.",
            {
                "type": "object",
                "properties": {"invoice": {"type": "string"}, "amount": {"type": "number"}, "paid": {"type": "boolean"}},
                "required": ["invoice", "amount", "paid"],
                "additionalProperties": False,
            },
            {"invoice": "INV-77", "amount": 120.5, "paid": True},
        ),
        (
            "oslo_negative_strict",
            True,
            "Weather report: city is Oslo, temperature is -3.5 C, snowing is true.",
            {
                "type": "object",
                "properties": {"city": {"type": "string"}, "temp_c": {"type": "number"}, "snowing": {"type": "boolean"}},
                "required": ["city", "temp_c", "snowing"],
                "additionalProperties": False,
            },
            {"city": "Oslo", "temp_c": -3.5, "snowing": True},
        ),
        (
            "oslo_negative_nonstrict",
            False,
            "Weather report: city is Oslo, temperature is -3.5 C, snowing is true.",
            {
                "type": "object",
                "properties": {"city": {"type": "string"}, "temp_c": {"type": "number"}, "snowing": {"type": "boolean"}},
                "required": ["city", "temp_c", "snowing"],
            },
            {"city": "Oslo", "temp_c": -3.5, "snowing": True},
        ),
        (
            "nested_enum_strict",
            True,
            "Order 42 has status shipped and priority high.",
            {
                "type": "object",
                "properties": {
                    "order_id": {"type": "integer"},
                    "meta": {
                        "type": "object",
                        "properties": {
                            "status": {"type": "string", "enum": ["pending", "shipped", "cancelled"]},
                            "priority": {"type": "string", "enum": ["low", "medium", "high"]},
                        },
                        "required": ["status", "priority"],
                        "additionalProperties": False,
                    },
                },
                "required": ["order_id", "meta"],
                "additionalProperties": False,
            },
            {"order_id": 42, "meta": {"status": "shipped", "priority": "high"}},
        ),
    ]
    passed = 0
    for label, strict, prompt, schema, expected in cases:
        st, body, _, _ = client.request("POST", "/chat/completions", {
            "model": model,
            "temperature": 0,
            "max_tokens": 160,
            "messages": [{"role": "user", "content": prompt}],
            "response_format": {"type": "json_schema", "json_schema": {"name": label, "strict": strict, "schema": schema}},
        })
        if st != 200:
            fails.append(f"{label}: HTTP {st} {body[:160]}")
            continue
        d = json.loads(body)
        raw = d["choices"][0]["message"]["content"]
        fin = d["choices"][0]["finish_reason"]
        try:
            obj = json.loads(raw)
        except Exception as exc:
            fails.append(f"{label}: invalid JSON ({exc}): {raw[:100]!r}")
            continue
        if fin != "stop":
            fails.append(f"{label}: finish_reason={fin}")
            continue
        if obj != expected:
            fails.append(f"{label}: expected {expected!r}, got {obj!r}")
        else:
            passed += 1
    return SuiteResult(
        id=4,
        name="json_schema",
        status="PASS" if not fails else "FAIL",
        duration_ms=round((time.perf_counter() - t0) * 1000, 1),
        metrics={"passed": passed, "total": len(cases)},
        failures=fails,
    )


def suite_5_enum_array_streaming(client: ProviderClient, model: str) -> SuiteResult:
    t0 = time.perf_counter()
    fails: list[str] = []
    cats = ["trains", "airports", "weather", "flights", "hotels", "finance", "sports", "food"]
    cases = [
        ("raileurope_unbounded", "Classify the API 'RailEurope Timetable API' into matching categories and return title and values.", cats, None, False, False, "trains"),
        ("airport_forecast_unbounded", "Classify the API 'Hourly Airport Forecasts API' into matching categories and return title and values.", cats, None, False, False, "weather"),
        ("raileurope_uniqueItems", "Classify the API 'RailEurope Timetable API' into matching categories and return title and values.", cats, None, True, False, "trains"),
        ("raileurope_maxItems3", "Classify the API 'RailEurope Timetable API' into matching categories and return title and values.", cats, 3, False, False, "trains"),
        ("min1_no_list_trains", "Classify the text into relevant values: The commuter rail and freight locomotives were delayed.", ["trains", "planes", "cars", "boats", "bikes", "buses"], None, False, True, "trains"),
    ]
    passed = 0
    for label, prompt, enum_vals, max_items, unique_items, min1, must_have in cases:
        arr: dict[str, Any] = {"type": "array", "items": {"type": "string", "enum": enum_vals}}
        if max_items is not None:
            arr["maxItems"] = max_items
        if unique_items:
            arr["uniqueItems"] = True
        if min1:
            arr["minItems"] = 1
        props: dict[str, Any] = {"values": arr}
        req_fields = ["values"]
        if "title" in prompt:
            props["title"] = {"type": "string"}
            req_fields.append("title")
        schema = {"type": "object", "properties": props, "required": req_fields, "additionalProperties": False}
        st, info = client.stream_chat({
            "model": model,
            "temperature": 0,
            "max_tokens": 512,
            "stream": True,
            "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": prompt}],
            "response_format": {"type": "json_schema", "json_schema": {"name": label, "strict": True, "schema": schema}},
        })
        if st != 200:
            fails.append(f"{label}: HTTP {st} {info.get('error', '')}")
            continue
        if not info["saw_done"] or info["finish_reason"] != "stop":
            fails.append(f"{label}: saw_done={info['saw_done']} finish={info['finish_reason']} raw={info['content'][:120]!r}")
            continue
        try:
            obj = json.loads(info["content"])
            vals = obj.get("values")
            if not isinstance(vals, list) or len(vals) == 0:
                fails.append(f"{label}: empty/invalid values in {obj!r}")
                continue
            if len(vals) != len(set(vals)):
                fails.append(f"{label}: duplicate enum values {vals!r}")
                continue
            if not all(v in enum_vals for v in vals) or must_have not in vals:
                fails.append(f"{label}: expected '{must_have}' in {vals!r}")
                continue
            passed += 1
        except Exception as exc:
            fails.append(f"{label}: invalid JSON ({exc}): {info['content'][:120]!r}")
    return SuiteResult(
        id=5,
        name="enum_array_streaming",
        status="PASS" if not fails else "FAIL",
        duration_ms=round((time.perf_counter() - t0) * 1000, 1),
        metrics={"passed": passed, "total": len(cases)},
        failures=fails,
    )


def suite_6_tool_calling(client: ProviderClient, model: str) -> SuiteResult:
    t0 = time.perf_counter()
    fails: list[str] = []
    tools = [{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["city", "unit"],
            },
        },
    }]
    cases = [
        ("auto", False, "auto"),
        ("forced", False, {"type": "function", "function": {"name": "get_weather"}}),
        ("streaming_auto", True, "auto"),
    ]
    passed = 0
    for label, strm, tc_mode in cases:
        payload = {
            "model": model,
            "temperature": 0,
            "max_tokens": 128,
            "stream": strm,
            "tools": tools,
            "tool_choice": tc_mode,
            "messages": [{"role": "user", "content": "Check the weather in Madrid in celsius using the tool."}],
        }
        if strm:
            st, info = client.stream_chat(payload)
            if st != 200:
                fails.append(f"{label}: HTTP {st}")
                continue
            tcs = info.get("tool_calls") or []
            if not tcs:
                fails.append(f"{label}: no tool_calls in stream")
                continue
            name, raw_args = tcs[0]["name"], tcs[0]["arguments"]
        else:
            st, body, _, _ = client.request("POST", "/chat/completions", payload)
            if st != 200:
                fails.append(f"{label}: HTTP {st} {body[:140]}")
                continue
            d = json.loads(body)
            tcs = d["choices"][0]["message"].get("tool_calls") or []
            if not tcs:
                fails.append(f"{label}: no tool_calls returned")
                continue
            name = tcs[0]["function"]["name"]
            raw_args = tcs[0]["function"]["arguments"]
        try:
            args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        except Exception as exc:
            fails.append(f"{label}: invalid tool JSON args ({exc}): {raw_args!r}")
            continue
        if name != "get_weather" or "madrid" not in str(args.get("city", "")).lower() or args.get("unit") != "celsius":
            fails.append(f"{label}: unexpected tool call name={name!r} args={args!r}")
        else:
            passed += 1
    return SuiteResult(
        id=6,
        name="tool_calling",
        status="PASS" if not fails else "FAIL",
        duration_ms=round((time.perf_counter() - t0) * 1000, 1),
        metrics={"passed": passed, "total": len(cases)},
        failures=fails,
    )


def suite_7_vision_strict_json(client: ProviderClient, model: str, enabled: bool) -> SuiteResult:
    if not enabled:
        return SuiteResult(id=7, name="vision_strict_json", status="SKIP", duration_ms=0.0, metrics={"reason": "text-only model"})
    t0 = time.perf_counter()
    fails: list[str] = []
    img_url = make_test_png()
    schema = {
        "type": "object",
        "properties": {"red": {"type": "integer"}, "green": {"type": "integer"}, "total": {"type": "integer"}},
        "required": ["red", "green", "total"],
        "additionalProperties": False,
    }
    passed = 0
    for run_idx in range(1, 4):
        st, body, _, _ = client.request("POST", "/chat/completions", {
            "model": model,
            "temperature": 0,
            "max_tokens": 128,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "Count the red squares and green squares in this image, and return total = red + green."},
                    {"type": "image_url", "image_url": {"url": img_url}},
                ],
            }],
            "response_format": {"type": "json_schema", "json_schema": {"name": "color_counts", "strict": True, "schema": schema}},
        })
        if st != 200:
            fails.append(f"run {run_idx}: HTTP {st} {body[:140]}")
            continue
        d = json.loads(body)
        raw = d["choices"][0]["message"]["content"]
        fin = d["choices"][0]["finish_reason"]
        if fin != "stop":
            fails.append(f"run {run_idx}: finish_reason={fin} (possible whitespace loop) raw={raw[:100]!r}")
            continue
        try:
            obj = json.loads(raw)
        except Exception as exc:
            fails.append(f"run {run_idx}: invalid JSON ({exc}): {raw[:100]!r}")
            continue
        if obj != {"red": 2, "green": 1, "total": 3}:
            fails.append(f"run {run_idx}: expected red=2, green=1, total=3, got {obj!r}")
        else:
            passed += 1
    return SuiteResult(
        id=7,
        name="vision_strict_json",
        status="PASS" if not fails else "FAIL",
        duration_ms=round((time.perf_counter() - t0) * 1000, 1),
        metrics={"passed": passed, "total": 3},
        failures=fails,
    )


def suite_8_prefix_caching(client: ProviderClient, model: str, enabled: bool) -> SuiteResult:
    if not enabled:
        return SuiteResult(id=8, name="prefix_caching", status="SKIP", duration_ms=0.0, metrics={"reason": "disabled"})
    t0 = time.perf_counter()
    fails: list[str] = []
    # ~2,500-token deterministic shared system prefix
    long_sys = "You are a strict compliance assistant. Policy clause: " + " ".join(
        f"Rule {i}: Always verify invoice totals, currency codes, and retention headers before replying."
        for i in range(1, 175)
    )
    cached_tokens = 0
    prompt_tokens = 0
    for idx, q in enumerate(("Reply with OK1.", "Reply with OK2."), 1):
        st, body, _, _ = client.request("POST", "/chat/completions", {
            "model": model,
            "temperature": 0,
            "max_tokens": 16,
            "messages": [
                {"role": "system", "content": long_sys},
                {"role": "user", "content": q},
            ],
        })
        if st != 200:
            fails.append(f"call {idx}: HTTP {st} {body[:140]}")
            break
        u = json.loads(body).get("usage") or {}
        if idx == 2:
            prompt_tokens = int(u.get("prompt_tokens") or 0)
            cached_tokens = int((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    if not fails and cached_tokens <= 0:
        fails.append(f"Expected cached_tokens > 0 on second identical-prefix call (got {cached_tokens}/{prompt_tokens})")
    return SuiteResult(
        id=8,
        name="prefix_caching",
        status="PASS" if not fails else "FAIL",
        duration_ms=round((time.perf_counter() - t0) * 1000, 1),
        metrics={"prompt_tokens": prompt_tokens, "cached_tokens": cached_tokens},
        failures=fails,
    )


def suite_9_concurrency_hygiene(client: ProviderClient, model: str, burst_size: int) -> SuiteResult:
    t0 = time.perf_counter()
    fails: list[str] = []

    def one_req(i: int) -> tuple[int, float, str | None]:
        st, _, ms, hdrs = client.request("POST", "/chat/completions", {
            "model": model,
            "temperature": 0,
            "max_tokens": 48,
            "messages": [{"role": "user", "content": f"Define integer {i} in one sentence."}],
        }, timeout=60.0)
        ra = hdrs.get("Retry-After") or hdrs.get("retry-after")
        return st, ms, ra

    with ThreadPoolExecutor(max_workers=burst_size) as ex:
        results = list(ex.map(one_req, range(burst_size)))

    codes: dict[int, int] = {}
    lat_429: list[float] = []
    missing_ra = 0
    for st, ms, ra in results:
        codes[st] = codes.get(st, 0) + 1
        if st == 429:
            lat_429.append(ms)
            if not ra:
                missing_ra += 1
        elif st != 200:
            fails.append(f"Unexpected status {st} during burst (expected 200 or 429)")

    if codes.get(200, 0) == 0:
        fails.append("Zero 200 OK responses during burst")
    if missing_ra > 0:
        fails.append(f"{missing_ra} HTTP 429 response(s) missing Retry-After header")

    st401, _, _, _ = client.request(
        "POST",
        "/chat/completions",
        {"model": model, "messages": [{"role": "user", "content": "hi"}]},
        api_key_override="sk-invalid-qa-probe",
    )
    if st401 not in (401, 403):
        fails.append(f"Invalid key returned HTTP {st401} (expected 401)")

    st404, _, _, _ = client.request(
        "POST",
        "/chat/completions",
        {"model": "nonexistent/qa-probe-model", "messages": [{"role": "user", "content": "hi"}]},
    )
    if st404 not in (400, 404):
        fails.append(f"Unknown model returned HTTP {st404} (expected 404 or 400)")

    return SuiteResult(
        id=9,
        name="concurrency_hygiene",
        status="PASS" if not fails else "FAIL",
        duration_ms=round((time.perf_counter() - t0) * 1000, 1),
        metrics={
            "burst_size": burst_size,
            "codes": codes,
            "max_429_ms": round(max(lat_429), 1) if lat_429 else None,
            "auth_check_http": st401,
            "unknown_model_http": st404,
        },
        failures=fails,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="NeuroRouters 9-Suite Automated Provider QA Verifier")
    parser.add_argument("--base-url", required=True, help="OpenAI-compatible base URL, e.g. https://host/v1")
    parser.add_argument("--api-key", required=True, help="Provider evaluation Bearer API key")
    parser.add_argument("--model", required=True, help="Target model slug to verify")
    parser.add_argument("--vision", action="store_true", help="Enable Suite 7 (Vision + strict JSON schema)")
    parser.add_argument("--skip-prefix-cache", action="store_true", help="Skip Suite 8 (Prefix caching check)")
    parser.add_argument("--burst-size", type=int, default=16, help="Concurrent request count for Suite 9 (default: 16)")
    parser.add_argument("--provider-only", default="", help="Optional OpenRouter upstream provider pin (injects provider.only with allow_fallbacks=false)")
    parser.add_argument("--timeout", type=float, default=45.0, help="Per-request timeout seconds (default: 45)")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON verdict to stdout")
    parser.add_argument("--json-out", default="", help="Optional path to write full JSON report")
    args = parser.parse_args()

    client = ProviderClient(args.base_url, args.api_key, timeout=args.timeout, provider_only=args.provider_only)
    t_start = time.perf_counter()

    suites = [
        suite_1_catalog_hygiene(client, args.model),
        suite_2_streaming(client, args.model),
        suite_3_json_object(client, args.model),
        suite_4_json_schema(client, args.model),
        suite_5_enum_array_streaming(client, args.model),
        suite_6_tool_calling(client, args.model),
        suite_7_vision_strict_json(client, args.model, enabled=args.vision),
        suite_8_prefix_caching(client, args.model, enabled=not args.skip_prefix_cache),
        suite_9_concurrency_hygiene(client, args.model, burst_size=max(2, args.burst_size)),
    ]

    passed = sum(1 for s in suites if s.status == "PASS")
    failed = sum(1 for s in suites if s.status == "FAIL")
    skipped = sum(1 for s in suites if s.status == "SKIP")
    verdict = "GO" if failed == 0 else "NO_GO"

    report = {
        "verdict": verdict,
        "base_url": args.base_url.rstrip("/"),
        "model": args.model,
        "summary": {"passed": passed, "failed": failed, "skipped": skipped, "total": len(suites)},
        "total_duration_sec": round(time.perf_counter() - t_start, 2),
        "suites": [asdict(s) for s in suites],
    }

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"VERDICT: {verdict} ({passed} PASS / {failed} FAIL / {skipped} SKIP in {report['total_duration_sec']}s)")
        for s in suites:
            print(f"  [{s.status:4s}] {s.id}. {s.name:22s} ({s.duration_ms:6.0f}ms) metrics={s.metrics}")
            for f in s.failures:
                print(f"         - {f}")

    return 0 if verdict == "GO" else 1


if __name__ == "__main__":
    raise SystemExit(main())
