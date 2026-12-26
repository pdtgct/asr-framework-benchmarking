# Offline HTTP transcription

`http-transcription` measures a server's complete-file route. One session is one
`POST` of a whole clip as a multipart WAV file to an OpenAI-style transcription
endpoint, answered by one JSON body. It is offline only and unpaced: `--mode
offline --no-pacing`. Streaming mode is refused, and the request never sets
`stream=true`.

It reports the same offline measures as `riva-grpc` in offline mode (unary
`Recognize`): offline RTFx, latency per file (`finalization_s`) and WER, with
the same lane barrier, timeout and error classes, so the two transports can be
read side by side. `HTTP_OFFLINE_TRANSCRIPTION_DEFINITION` in the receipt
states the clock; connection setup is the one difference, because HTTP opens a
connection on a lane's first request.

## Routes

`target.endpoint_url` is the server origin and `transport_options.path` is the
route. Two routes speak the shape:

| Server | `path` |
|---|---|
| vLLM's own transcription route | `/v1/audio/transcriptions` (the default) |
| The Riva frontend plugin's file route, beside core's | `/plugins/riva/v1/audio/transcriptions` |

The request carries the `file` part and the text parts `model`, `language`
(unless `send_language` is false), `response_format` (`json`) and `stream`
(`false`). Extra parts go in `transport_options.form_fields`; an object is sent
as JSON, as `vllm_xargs` needs. A success body is `{"text", "usage"}`. An error
body is `{"error": {"message", "type", "param", "code"}}`.

## Running it

```bash
uv pip install -e ".[http]"
asrbench run --preset presets/offline-http.json \
  --endpoint-url http://127.0.0.1:8000 --model <served model name> \
  --checkpoint-id <weights id> \
  --manifest corpus/librispeech-test-clean/manifest.json \
  --lanes 32 --iterations 3 --warmup 0 --trials 3 \
  --out receipts/offline-http-n32.json
```

For the Riva frontend's route set `transport_options.path` in the preset. For a
whole corpus choose `--iterations` as `ceil(clip_count / lanes)` (see
[`corpus.md`](corpus.md#clip-to-lane-assignment)); a shorter run is recorded as
incomplete, not refused.

## Outcomes

A status maps to the gRPC name of the `google.rpc.Code` HTTP mapping and is
classified as on gRPC after audio has started. The HTTP status stays on the
protocol error.

| Result | Session |
|---|---|
| 200 with `text` (empty included) | completed; an empty text is an empty transcript |
| 429 `RESOURCE_EXHAUSTED`, 503 `UNAVAILABLE`, other 4xx and 5xx | errored |
| 504 or 408, or no response in `timeout_s` | timed out (`DEADLINE_EXCEEDED`) |
| 401, 403 | `lane_unavailable` |
| connection never opened | `lane_unavailable` (`UNAVAILABLE`) |
| connection lost after it opened | errored (`UNAVAILABLE`) |
| a redirect, which is not followed | errored (`UNKNOWN`) |
| 200 without a `text` field | errored (`MALFORMED_RESPONSE`) |

Every failed session stays in the denominators. A bearer token is read from the
variable named by `target.auth_env`, is not stored, and is refused over
plaintext `http` unless `transport_options.allow_insecure_auth` is true.
