# llm-provider-qa

Zero-dependency 9-suite production QA verifier for OpenAI-compatible LLM inference endpoints (vLLM, SGLang, TGI, or hosted API gateways).

Most provider checks only verify `GET /v1/models` and a single chat completion. In production router traffic, real failures happen in structured JSON schemas, streaming enum arrays, multimodal vision+JSON prompts, tool calling, prefix caching, and burst concurrency.

We built and open-sourced this harness while hardening Qwen3-VL-8B-Instruct on vLLM 0.35 for live router traffic at [NeuroRouters](https://neurorouters.com). Full engineering postmortem: [Fixing Qwen3 xgrammar JSON Corruption, Enum Loops, and Burst 521s in Production vLLM](https://neurorouters.com/blog/fixing-xgrammar-qwen3-json-loops-edge-429).

## What It Tests (9 Suites)

| # | Suite | What It Catches |
| :--- | :--- | :--- |
| 1 | `catalog_hygiene` | `/v1/models` availability and internal host/IP/provider leaks in headers or error payloads |
| 2 | `streaming` | SSE framing, `[DONE]` termination, final `usage` object, median TTFT, and tokens/sec |
| 3 | `json_object` | Strict JSON object validity across prompts (including prompts without the word "JSON") and BPE key/value corruption |
| 4 | `json_schema` | Strict and non-strict schemas covering nested fields, negative numbers, booleans, enums, and prefixed strings |
| 5 | `enum_array_streaming` | Infinite enum repetition loops (`["trains","trains",...]`) and duplicate values under `temperature=0` streaming |
| 6 | `tool_calling` | Auto tool choice, forced tool choice, and streaming tool-call argument assembly |
| 7 | `vision_strict_json` | Multimodal image input combined with strict `json_schema` (catches runaway xgrammar whitespace loops) |
| 8 | `prefix_caching` | Repeated ~3.5k-token prefix caching and accurate `prompt_tokens_details.cached_tokens` reporting |
| 9 | `concurrency_hygiene` | Burst load test checking clean `200` / fast `429` behavior with zero `5xx`, plus `401` invalid-key and `404` unknown-model checks |

## Quickstart

Requires **Python 3.9+** and **zero third-party packages** (standard library only).

```bash
git clone https://github.com/Zyla-Labs/llm-provider-qa.git
cd llm-provider-qa

python3 provider_qa.py \
  --base-url "https://api.your-provider.com/v1" \
  --api-key "YOUR_API_KEY" \
  --model "qwen/qwen3-vl-8b-instruct" \
  --vision \
  --burst-size 20
```

Omit `--vision` for text-only models (suite 7 marks `SKIP`). Pass `--skip-prefix-cache` if the endpoint does not expose `cached_tokens`.

### Pinning a Specific Upstream Provider (OpenRouter Benchmarks)

To reproduce provider-by-provider benchmarks through OpenRouter without silent fallback, pass `--provider-only`:

```bash
python3 provider_qa.py \\
  --base-url "https://openrouter.ai/api/v1" \\
  --api-key "$OPENROUTER_API_KEY" \\
  --model "qwen/qwen3-vl-8b-instruct" \\
  --provider-only "Parasail" \\
  --vision \\
  --burst-size 8
```

### CI / Provider Onboarding Mode (JSON Output + Exit Code)

Returns exit code `0` (`GO`) when all active suites pass, or `1` (`NO_GO`) if any suite fails:

```bash
python3 provider_qa.py \
  --base-url "https://api.your-provider.com/v1" \
  --api-key "YOUR_API_KEY" \
  --model "your-model-id" \
  --json \
  --json-out report.json
```

### Sample Output

```text
VERDICT: GO (9 PASS / 0 FAIL / 0 SKIP in 28.9s)
  [PASS] 1. catalog_hygiene        (  341ms) metrics={'models_http': 200, 'models_count': 1, 'latency_ms': 341.1}
  [PASS] 2. streaming              ( 6501ms) metrics={'runs': 3, 'ttft_median_ms': 756.4, 'tps_median': 73.1}
  [PASS] 3. json_object            ( 4166ms) metrics={'passed': 5, 'total': 5}
  [PASS] 4. json_schema            ( 4069ms) metrics={'passed': 4, 'total': 4}
  [PASS] 5. enum_array_streaming   ( 5507ms) metrics={'passed': 5, 'total': 5}
  [PASS] 6. tool_calling           ( 2670ms) metrics={'passed': 3, 'total': 3}
  [PASS] 7. vision_strict_json     ( 2697ms) metrics={'passed': 3, 'total': 3}
  [PASS] 8. prefix_caching         ( 1592ms) metrics={'prompt_tokens': 3574, 'cached_tokens': 3520}
  [PASS] 9. concurrency_hygiene    ( 1354ms) metrics={'burst_size': 20, 'codes': {200: 15, 429: 5}, 'max_429_ms': 561.1, 'auth_check_http': 401, 'unknown_model_http': 404}
```

## Related Resources

- Engineering postmortem: https://neurorouters.com/blog/fixing-xgrammar-qwen3-json-loops-edge-429
- Dedicated ZDR open-weight inference: https://compute.neurorouters.com
- Multi-model AI router with EU/GDPR controls: https://neurorouters.com

## License

MIT
