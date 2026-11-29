# Enterprise hooks: which hook fires where

Izwi's server calls a bundle of hooks (`izwi_hooks::EnterpriseHooks`) at fixed points. The community build
passes no-op hooks that allow everything and record nothing. A separate build supplies its own implementations
and starts the same server:

```rust
fn main() -> anyhow::Result<()> {
    izwi_server::run_from_cli_blocking(my_hooks()?)
}
```

This repository never depends on an implementation. This document is the contract: for each hook, where the
server calls it, with what, and what the server does with the answer. `crates/izwi-server/src/enterprise_hooks_tests.rs`
and the tests in `crates/izwi-gateway/src/api/request_context.rs` hold the server to it with a recording hook
bundle.

## Compatibility rule

The contract only grows. New information travels in the `metadata` and `attributes` maps and in new enum
variants; no field is added to a struct an implementation builds. An implementation must therefore ignore
metadata keys and enum variants it does not know.

## Summary

| Hook | Called | Where |
|---|---|---|
| `AuthProvider` | yes | Every request to the local server. On the gateway, every request whose credential no gateway key matches. |
| `PolicyEngine` | yes | Every request (`HttpRequest` on the local server, `Inference` on the gateway), the model of every inference (`InferenceModel`, see [Model check](#model-check)), and every typed action below. |
| `AuditSink` | yes | Request end, denied requests (a policy hook that refuses with `HookError::Denied` too), WebSocket session end, typed actions, job cancel and retry (the job's owner as `tenant_id`), tenant operations (`AdminOperation`). |
| `ObservabilitySink` | yes | Request end (`http_request`) and WebSocket session end (`websocket_session`). |
| `ModelArtifactPolicy` | yes | Model download, load, unload and delete. |
| `DataGovernanceProvider` | yes | Reading, exporting and deleting stored records; creating one (`Write`, whose retention days set its expiry); each family a tenant purge, export or reassignment touches; each pass of the retention sweep. See [Stored records](#stored-records) and [Tenant data](#tenant-data). |
| `QuotaLimiter` | yes | Before every inference request runs (`evaluate`), and once when it has run (`commit`, with what it used). See [Usage and quotas](#usage-and-quotas). On the gateway, a tenant's rate and concurrency limits (`tenant_limits`), once per tenant per TTL. See [Tenant limits](#tenant-limits). |
| `DatabaseProvider`, `MediaStorageResolver` | yes | Once, at startup. |
| `SecretProvider`, `AgentToolPolicy`, `AdminWorkflowHooks`, `DesktopPolicyProvider`, `EditionCapabilities` | no | Nothing calls them yet. An implementation may provide them; they have no effect. |

## Requests

Every request to the local server passes, in order:

1. `AuthProvider::authenticate(RequestEnvelope)`. An error answers `401` (`Denied`), `400` (`Invalid`) or `500`;
   a call that takes longer than 2 s answers `503`. A realtime socket opened with a client secret this server
   minted skips the hook and acts for the principal that minted the secret.
2. `PolicyEngine::authorize` with action `HttpRequest` and an `HttpRoute` resource whose `id` is the request
   path. A refusal answers `403` and is audited (`Security`, `Denied`). A hook error answers `403`, `400` or `500`;
   a call that takes longer than 2 s answers `503`.
3. The handler.
4. When the response body ends: one `AuditEvent` (`Request`, `HttpRequest`) and one `ObservabilityEvent`
   (`Request`, name `http_request`) with the same correlation id. They are recorded on their own task and never
   delay the response.

The gateway does the same with its own key check in step 1 and action `Inference` in step 2 (also bounded to
2 s). Its key check tries, in order, the perimeter key, the principal keys of its boot manifest and a realtime
client secret it relayed; only when none matches does it ask the enterprise `AuthProvider`:

- A request carrying no credential at all (no `Authorization`, `x-api-key`, cookie or `ek_` subprotocol) answers
  `401` without calling the hook.
- The hook sees the request's `Authorization` header and `X-Izwi-Tenant`, the header a trusted service key names
  the tenant it acts for with. It never sees `x-principal-id`, `x-tenant-id`, `x-scopes`, `x-roles` or a client's
  `X-Izwi-Gateway-Tenant`; the gateway strips them. The gateway never relays `X-Izwi-Tenant` upstream.
- The principal it returns must carry the literal role **`inference`**, as every gateway principal must; without
  it the request answers `403`. Map the data-plane scopes of your keys to this role.
- Returning `Principal::local_anonymous()` means "no credential" (`401`), which is what the no-op hook does, so a
  community gateway answers as before.
- `Denied`, `Invalid` and `NotFound` answer `401` and are remembered for 30 s (keyed by the credential and
  `X-Izwi-Tenant`), so a refused key does not reach the hook again at once. `Failed` and a call longer than 2 s
  answer `503`. Never `500`.
- At most `IZWI_GATEWAY_AUTH_HOOK_MAX_IN_FLIGHT` calls (default 256) run at once; more answer `503`.
- A principal whose `id` or `tenant_id` contains `/` answers `401`; one that names the perimeter key's tenant
  (`IZWI_GATEWAY_TENANT_ID`) answers `403`. Attributes whose name starts with `izwi.` are dropped: only Izwi sets
  them. The gateway adds `izwi.credential_source = auth_hook`.
- The principal's tenant then works like a manifest principal's: it keys the tenant's rate limits, concurrency
  and quota calls, is named to izwi-server upstreams, and is remembered with any realtime client secret the
  principal mints.

`RequestEnvelope` carries the correlation id (`x-request-id`, or a generated one), method, path, headers and
`remote_addr`: the address of the TCP peer as the listener saw it, without a port, never a forwarded header.

The policy request's `metadata`, and the metadata of both request-end events, carry:

| Key | Value |
|---|---|
| `route` | The route template (`/v1/admin/models/{variant}/load`), or `unmatched` for a request no route matched. |
| `route_group` | `inference`, `data`, `model_admin`, `metrics` or `public`. |

The request-end events also carry:

| Key | Value |
|---|---|
| `method`, `path`, `status` | As sent and answered. |
| `body` | `completed`, `failed`, `interrupted` (the client went away) or `upgraded` (a WebSocket). |
| `latency_ms` | From the request's arrival to the end of its response body; for a WebSocket, to its `101`. |
| `error_type` | Only on a failure: `invalid_request`, `unauthenticated`, `permission_denied`, `not_found`, `conflict`, `payload_too_large`, `rate_limited`, `timeout`, `unavailable`, `client_error`, `server_error`, `stream_failed`, `response_body_failed` or `client_disconnected`. |
| `remote_addr` | The peer address, when known. |

The `http_request` observability event of a request that ran inference also carries what it used, the
figures of its usage commit: the [usage keys](#usage-and-quotas) other than `correlation_id`, plus
`input_units` and `output_units`. The audit record does not.

The audit outcome is `Failure` exactly when `error_type` is present.

`route_group` comes from the route template and method alone
(`crates/izwi-gateway/src/api/route_group.rs`): health detail and metrics are `metrics`; everything under
`/v1/admin` is `model_admin`; probes, the API description, the UI and unmatched requests are `public`; WebSockets
and requests that create work are `inference`; reading, writing and deleting stored records, voices, files and
settings are `data`.

## Through a gateway

An izwi-server upstream of a gateway sees every relayed request arrive with the gateway's one upstream API key.
So that the server's own hooks see the caller, a gateway with a signing key (`IZWI_GATEWAY_IDENTITY_KEY_REF`)
vouches for the principal it authenticated, and a server that lists the key in `IZWI_TRUSTED_GATEWAY_KEY_REFS`
acts for that principal:

- The server builds the principal from the gateway's signed identity (`id`, `tenant_id`, `roles`) and does **not**
  call its own `AuthProvider` for the request. `PolicyEngine`, quotas, data governance and audit then see the
  caller's tenant, and its records are filed under the same tenant scope it has when it reaches the server
  directly.
- The principal carries the attributes `credential_type = gateway_assertion`, `gateway_correlation_id` and
  `izwi.gateway_admitted = true`. The gateway has already admitted the request (its policy `Inference` call, its
  rate limits and its tenant concurrency), so a policy hook must not count it against the tenant's rate again. A
  per-server limit, such as a licence's concurrency cap, still applies. The server's own
  [model check](#model-check) of the request is not an admission either.
- An identity the server cannot verify answers `401`: a key it does not list, a signature over another method,
  path or query, one more than 60 s from the server's clock, half of the header pair, or any signed identity
  on a server that trusts no key. A principal whose `id` or `tenant_id` contains `/` is refused.
- With a trusted key configured, a keyed request without a signed identity acts as the local anonymous
  principal, and that principal has no admin rights there. Without one, the local anonymous principal owns
  every record, as on a single node.
- The old `X-Izwi-Gateway-Tenant` header names no tenant on a server. `IZWI_TRUST_GATEWAY_TENANT_HEADER` is
  deprecated; set without a trusted key, the server refuses to start.

## Records and tenants

Every first-party record the server stores belongs to the tenant scope of the principal that made it: chat,
voice profiles, sessions and observations, onboarding, transcriptions, diarizations, speech history, saved voices
and consents, Studio projects and folders, media uploads, durable jobs, files and batches
([Multi-tenant servers](../user/multi-tenant.md) lists the routes). The scope is `anonymous` for the local
anonymous principal, and otherwise the lowercase hex SHA-256 of the principal's namespace: `tenant:<tenant_id>`,
or `principal:<id>` for a principal with no tenant. `izwi_hooks::TenantScope::for_tenant(id)` and
`TenantScope::for_principal(&principal)` compute it, so an implementation never copies the rule. The
`tenant_id` the server names in media provider metadata (see [Stored records](#stored-records)) is the same
value.

- A principal lists, counts and searches only its own scope, and creates records in it.
- A record of another scope answers `404`, the same answer as an id that names nothing, never `403`. The
  check runs before the route changes, cancels or deletes anything.
- Work the server does later for a record (a durable stage, a Studio render) acts in that record's scope, and
  a WebSocket keeps the scope of the caller that opened it.
- Records stored before records had a scope are `anonymous`, the local anonymous principal's, unless they
  named their tenant (durable jobs, artifacts, and what a durable job wrote).

Roles:

- **`admin`** (the literal role) reaches every tenant's records by id on every first-party record route: read,
  download, update, delete, cancel, rerun and retry. Its lists, counts and searches stay in its own scope, and
  what it adds to another tenant's record (a message, a rerun, a paragraph) belongs to that record's tenant.
  It also reaches every `/v1/media` object, and only it may create shared voices (`"shared": true`), change
  the install's analytics preference, list another scope's records (`tenant_scope=<scope>` or `*` on the
  first-party lists, see [Tenant data](#tenant-data)), and call `POST /v1/admin/tenant-scopes/repair` and the
  `/v1/admin/tenants/*` and `/v1/admin/tenant-operations/*` routes (anyone else gets `403`).
  A gateway's signed identity carries its roles, so a principal the gateway gives `admin` is an admin
  on the server too. Give the role only to operator credentials.
- **The local anonymous principal** (the no-op hook's caller) is an admin only on a server that trusts no
  gateway key (`IZWI_TRUSTED_GATEWAY_KEY_REFS` unset), where it owns every record, as on a single node. With a
  trusted key configured it has no admin rights.
- The other `/v1/admin` routes (models, storage) have no role gate on the server; gate them with the policy
  hook (`route_group` `model_admin`).

## Model check

Before an inference runs, the policy hook is asked whether its caller may run the model it asked for, and,
for speech, with the voice it named. This is the model check: `PolicyEngine::authorize` with action
**`InferenceModel`**.

- **The request.** The principal is the caller, the resource is `ResourceDescriptor::inference(model_id,
  tenant_id)` (kind `InferenceRequest`, `model_id` the canonical model id, `tenant_id` the principal's own),
  `request` is `None`, and the metadata is (`izwi_hooks::model_check`):

  | Key | Value |
  |---|---|
  | `route_class` | What kind of inference it is: the same [`route_class`](#metadata-keys) its quota request and usage commit carry. |
  | `route` | The route template it came in on (`/v1/audio/speech`); absent for a `/v1/batches` line. |
  | `voice_kind` | Speech only: `built_in` (a speaker by name), `saved` (a saved voice), `reference` (reference audio sent with the request), `designed` (a voice described in `instructions`) or `default` (the model's own). |
  | `voice_id` | Speech only, when the voice has one: the saved voice's id, or the speaker's name. |
  | `trigger` | `background`, for work acting as `izwi-background` (a batch stored before batches remembered their creator). |

- **It is a check, not an admission.** A policy must not count `InferenceModel` as a request, nor admit the
  tenant again on it: the request was admitted, and counted, once already, by `HttpRequest` on the server and
  by `Inference` on the gateway, which stays the gateway's once-per-request admission. A policy that has no
  rule for `InferenceModel` should allow it.
- **When.** Once per inference, after the request's body is parsed and its model resolved, and before the
  quota hook's `evaluate`, before the request is admitted to the engine, before its first streamed byte and
  before a socket's `101`. It runs wherever [`evaluate`](#before-evaluate) runs, including durable work at
  creation (but not when a `/v1/batches` batch is created: it names no model yet), and also:
  - for each item of `/v1/audio/speech/batch`, once the item is validated (the batch's quota is asked about as
    a whole first); a refused item fails on its own in the batch's results;
  - for each line of a `/v1/batches` batch, when the line runs, for the principal that created the batch,
    with the line's `batch_req_…` id as the audit correlation id; a refused line is a line error (`403`) in
    the batch's error file, and a `503` is retried like a line the server had no capacity for;
  - when a realtime client secret is minted (`POST /v1/realtime/client_secrets`), for the session it binds;
  - in-band, on a socket that names its model after its `101`: the speech stream's `session.config`, the
    media stream's `start`, the voice socket's `input_stream_start` and the speech-to-text socket's
    `session_start` refuse with an error event (code `permission_denied`, or `policy_unavailable`) and close;
  - when a realtime `session.update` (or the session a client secret or a call binds) names a voice or a
    transcription model the session does not use yet: the speaking model with the new voice, or the new
    transcription model. A refused update is an error event (`permission_denied`) and the session keeps the
    config it had.

  A chat thread title the policy refuses gets the thread's opening words instead, as a quota refusal does.
- **Answers.** `allowed: true` records nothing more; the request is audited when it ends. `allowed: false`
  answers `403` with the hook's `reason` as the OpenAI error message (type `permission_denied_error`) and is
  audited (`Inference`, action `InferenceModel`, `Denied`, with `reason`); nothing is charged and nothing runs.
  The hook failing, or not answering within 2 s, answers `503` with code `policy_unavailable`.
- **The gateway** checks the chat completions it runs on its workers, after the request is parsed and before
  its rate limits and quota, with `route_class` `chat` and `route` `/v1/chat/completions`. It does not check
  the audio it relays to izwi-servers: the server checks it, for the principal the gateway signed.
- The no-op policy allows every model, so a community build answers as before.

## Usage and quotas

`QuotaLimiter` hears about every inference the server runs, and about the inference the gateway runs on
its workers (chat completions and the realtime relays). Each inference is asked about once before it
runs and committed once after.

### Before: `evaluate`

The server calls `QuotaLimiter::evaluate` after a request's body is parsed and its model resolved, and
before it is admitted, right after the [model check](#model-check) allowed it. Durable work is asked about when it is queued, not when it runs: speech-to-text and
text-to-speech records, diarizations, Studio renders and `/v1/batches` (one call per batch, which names no
model, since its lines are read later; the lines are not asked about again).

- The request is a `QuotaRequest` with action `Inference`, the resource
  `ResourceDescriptor::inference(model_id, tenant_id)` (kind `InferenceRequest`; `tenant_id` is the
  principal's own) and the metadata keys below: `correlation_id`, `model`, `route_class`, `units_kind`, and
  `characters` for speech or `audio_input_seconds` when the server knows it.
- `estimated_units` is the output token budget for chat, the characters to speak for speech, whole seconds
  of audio for speech-to-text when known, and absent otherwise.
- A refusal (`allowed: false`) answers `429` with OpenAI's error code `insufficient_quota` and the hook's
  `reason` as the message. The response carries no `Retry-After`. Nothing runs and nothing is committed.
- A hook error, or no answer within 2 s, answers `503`.
- A WebSocket whose model is known when it opens (`/v1/realtime`) is asked before its `101`. One that names
  its model later is asked then and refuses in-band, with an error event whose code is `insufficient_quota`
  (or `quota_unavailable`), then closes: the speech stream at `session.config`, the media stream at its
  call's `start`, the voice socket at `input_stream_start` and the speech-to-text socket at
  `session_start`.
- A chat thread title is auxiliary: a refusal gives the thread its opening-words title instead of an
  error.

The gateway asks before every chat completion, after its own rate limits, with the same metadata keys and
the same resource, `ResourceDescriptor::inference(model_id, tenant_id)`.

### After: `commit`

Each inference commits in exactly one place, for the principal that asked for it:

| Route | Commits | When |
|---|---|---|
| `/v1/chat/completions`, `/v1/responses`, chat thread messages | the request | when the response body ends: tokens, or `cancelled` when the client leaves a stream (with the text deltas it was sent as output units) |
| `/v1/audio/speech` | the request | when the response body ends |
| `/v1/audio/speech/batch` | the request, once, the sum of its items | when the response body ends |
| `/v1/audio/transcriptions`, `/translations`, `/align` | the request | when the response body ends |
| `/v1/audio/speech/stream` | each utterance | `session.done`, also for a cancelled utterance that produced audio |
| `/v1/realtime`, `/v1/realtime/media-stream` | each response and each transcription | `response.done`; a transcription's completion |
| `/v1/voice/realtime/ws`, `/v1/speech-to-text/realtime/ws` | the session, with the audio it carried | when the socket closes |
| speech-to-text and text-to-speech records, diarizations | the record | when the record completes |
| Studio renders | each segment | when it is rendered |
| `/v1/batches` | each line | when the line has run |
| summaries, chat titles | the generation (`route_class` `auxiliary`) | when it is written |
| gateway chat | the request | at its end, or `failed`/`cancelled` with what it produced |
| gateway realtime relays to workers | the session, with its `duration_ms`; the translator also its input audio | when the relay ends |
| gateway relays to izwi-servers (`/v1/audio/*`, `/v1/realtime`) | nothing: the server commits | – |

Work that runs after its request answered (a durable job, a batch's lines, a Studio render) commits for
the principal that created it: the server keeps `{id, tenant_id, roles}` with the work. Work stored before
it did so commits for `izwi-background`. A request relayed by a signed gateway is committed by the server,
for the principal the gateway signed (with `izwi.gateway_admitted`); in a fleet, run the same hooks on every
izwi-server upstream.

A commit is a `QuotaUsage` with action `Inference`, the resource
`ResourceDescriptor::inference(model_id, tenant_id)`, the evaluated `estimated_units` when known, and
`input_units`/`output_units`: prompt and generated tokens for chat and realtime replies, `0` and the
generated audio tokens for speech, and `0`/`0` (`units_kind` `none`) for speech-to-text, whose use is in
its audio seconds. Characters count Unicode scalar values of the text spoken.

Commits never delay or fail a response. Each runs on its own task, gives up after 2 s, and at most 1024 run
at once; past that a commit is dropped and counted in `izwi_quota_commit_dropped_total` (no labels), on the
server's and the gateway's Prometheus exposition. With the no-op hooks a commit goes nowhere.

### Metadata keys

`izwi_hooks::usage_keys` names them. Values are strings: integers in decimal, seconds with three decimals.
A key that does not apply is absent.

| Key | `evaluate` | `commit` | Value |
|---|---|---|---|
| `correlation_id` | yes | yes | The request's correlation id, or a batch line's `batch_req_…` id. |
| `model` | when known | yes | The canonical model id, the same as `resource.model_id`. For a session or response: the model that replies (the chat or unified model); for a gateway relay, its public model alias. |
| `route_class` | yes | yes | `chat`, `responses`, `chat_thread`, `speech`, `speech_batch`, `speech_stream`, `transcription`, `translation`, `align`, `diarization`, `stt_job`, `tts_job`, `studio_render`, `realtime`, `realtime_transcription`, `voice_agent`, `batch_line` or `auxiliary` (`usage_keys::route_class`). |
| `units_kind` | yes | yes | `tokens` or `none`. |
| `characters` | speech | speech | Characters spoken (or to speak). |
| `audio_input_seconds` | when known | when used | Audio the model heard. |
| `audio_output_seconds` | – | when produced | Audio the model produced. |
| `outcome` | – | yes | `completed`, `failed` or `cancelled`. |
| `duration_ms` | – | sessions | How long a relayed realtime session ran. |

## Tenant limits

The gateway holds every tenant to its `IZWI_GATEWAY_TENANT_*` limits: requests per minute, burst, chat tokens
per minute and concurrent requests. `QuotaLimiter::tenant_limits` can name other limits for one tenant (a plan,
a licence). Its default body answers `Ok(None)`, so every tenant keeps the defaults and an implementation that
does not override it compiles and behaves as before.

- The request is a `TenantLimitsRequest`: the `principal` whose request needed the limits, and `tenant_scope`,
  the tenant key the gateway counts the caller under (`TenantScope::for_tenant(id)`, or
  `TenantScope::for_principal` for a principal with no tenant). The answer is the whole tenant's: every key of
  it shares one request bucket and one concurrency count.
- The answer is a `TenantLimits` whose fields are all `Option`: `requests_per_minute`, `burst_requests`,
  `tokens_per_minute` and `max_concurrent`. `None` keeps the default for that limit. Build it with
  `..Default::default()`. Fields may be added, the one exception to the compatibility rule: a new field is
  always an `Option` whose `None` keeps the gateway's own limit.
- Values mean what the environment variables mean. They are fleet totals: a gateway in a partitioned fleet
  (`IZWI_GATEWAY_FLEET_SIZE`) takes its share, as it does of the defaults. Each is clamped to the gateway's
  hard caps (1,000,000 requests a minute, a burst of 100,000, 1,000,000,000 tokens a minute, 100,000 concurrent
  requests), and concurrency also to `--gateway-max-in-flight`. A `0` request rate, burst or concurrency
  counts as `1`; `tokens_per_minute: Some(0)` turns the token limit off for the tenant.
- The gateway keeps each answer for `IZWI_GATEWAY_TENANT_LIMITS_TTL_SECS` (30 s by default), for at most as
  many tenants as it tracks (`IZWI_GATEWAY_MAX_TRACKED_TENANTS`). A tenant seen for the first time waits for
  the call; later requests read the kept answer. An expired answer keeps serving while one call refreshes it
  in the background, so a change lands within about one TTL. At most one call per tenant runs at a time, and
  each gets 2 s.
- A hook error or timeout keeps the last answer, or uses the defaults for a tenant that has none, and the
  tenant is asked again 5 s later. Each fallback is logged and counted in
  `izwi_gateway_tenant_limits_fallbacks_total` (no labels). No request fails because of it.
- It is not an admission and must not count as a request. Only the gateway calls it, and only for an
  authenticated tenant; a local server does not.
- Chat always spends a request unit and reserves tokens. The other inference routes only check that the
  tenant's bucket is not empty, and realtime opens are not rate limited, unless
  `IZWI_GATEWAY_RATE_LIMIT_ALL_INFERENCE` is on: then audio inference, realtime opens, client-secret mints and
  batch creates each spend one unit too. Every inference route takes a lease within the tenant's concurrency,
  and relayed audio holds it until its response body ends. The `x-ratelimit-*` headers report the tenant's
  own limits.

## WebSocket sessions

A WebSocket's request is not over when its `101` is written. For `/v1/realtime`, `/v1/realtime/media-stream`,
`/v1/audio/speech/stream`, `/v1/speech-to-text/realtime/ws` and `/v1/voice/realtime/ws`:

- Nothing is recorded while the socket is open.
- When it closes, the request's own events are recorded first (`status` `101`, outcome `Success`), then a
  session-end `AuditEvent` (`Inference`, action `Inference`) and an `ObservabilityEvent` (`Inference`, name
  `websocket_session`), all with the request's correlation id.

A hook that frees a concurrency slot on `http_request` therefore holds the slot for as long as the socket is
open. The session-end events carry `method`, `path`, `route`, `route_group`, `remote_addr` and:

| Key | Value |
|---|---|
| `event` | `session_end` |
| `duration_ms` | How long the socket was open. |
| `audio_seconds_in` | Audio the client sent, in seconds with three decimals. |
| `audio_seconds_out` | Audio sent to the client. For the speech stream this is the audio generated for it. |
| `close_reason` | `client_closed`, `client_disconnected`, `completed`, `session_stopped`, `socket_error`, `session_capacity`, `idle_timeout`, `invalid_call`, `start_timeout`, an error code of the speech stream (`missing_session_config`, ...), or the reason the server dropped a client that stopped reading (`outbound_audio_saturated`, ...). `unspecified` when a handler ended without saying. |

The outcome is `Success` for an intended close and `Failure` for one the server or the transport cut short.
The gateway's relayed sockets get the same events with the duration; they do not count audio or name a close
reason yet.

## Typed actions

Beyond "this HTTP request", the server asks about specific actions through one helper
(`crates/izwi-server/src/enterprise_actions.rs`, `authorize_action`):

1. `PolicyEngine::authorize` with the action, the resource and `request: None`.
2. For a model action, `ModelArtifactPolicy::evaluate`; for a record action, `DataGovernanceProvider::evaluate`.
3. A refusal from either is audited (`Denied`, with `reason`) and answers `403`; a hook that refuses with
   `HookError::Denied` instead of a decision is a refusal too. Any other hook error answers `400` (`Invalid`)
   or `503`, and the action does not happen.
4. When the action ends, one `AuditEvent` with outcome `Success` or `Failure` (with `reason`). An action whose
   caller stopped waiting is a `Failure` with reason `abandoned`.

The principal is the caller of the request the action happens for; a WebSocket's own task keeps acting as the
caller that opened it. Work with no request behind it (a batch line, a preload at startup, a model reloaded for a
queued job, a task a request or socket spawned and left running) acts as the principal `izwi-background` with the
single role `background`, and its metadata carries `trigger: background`.

| Action | Resource | Second hook | Fires at |
|---|---|---|---|
| `ModelDownload` | `ModelArtifact`, `id` and `model_id` the catalog id | `ModelArtifactPolicy` (`Download`) | `POST /v1/admin/models/{variant}/download` |
| `ModelLoad` | same | `ModelArtifactPolicy` (`Load`) | Whenever a model that is not in memory is loaded: `POST .../load`, a request that needs the model, a session, a preload. |
| `ModelUnload` | same | `ModelArtifactPolicy` (`Unload`) | `POST /v1/admin/models/{variant}/unload` |
| `ModelDelete` | same | `ModelArtifactPolicy` (`Delete`) | `DELETE /v1/admin/models/{variant}` |
| `VoiceClone` | `VoiceProfile` | none | Storing a voice, and reference audio sent with a synthesis request (below). |
| `DataRead`, `DataExport`, `DataDelete` | `DataRecord` | `DataGovernanceProvider` (`Read`, `Export`, `Delete`) | Record routes (below). |
| `InferenceModel` | `InferenceRequest`, `model_id` the model, `tenant_id` the caller's | none | Every inference: the [model check](#model-check), with its own rules (2 s, `503` for any hook error, no audit record when allowed). |

Audit categories: `Model` for model actions, `Data` for record actions and voice clones, `Inference` for the
model check.

### Models

`ModelArtifactRequest` carries the principal, the operation, `model_id` and, for a download, `source`: the
configured Hub endpoint. The decision is honoured as follows.

- `allowed: false` refuses the operation (`403`).
- `source_override`, on a download: the model's Hub files are fetched from that endpoint instead (an `http(s)`
  URL, optionally with a path prefix, serving the Hub's paths). The configured token is not sent to it.
- `required_sha256`, on a download: the finished model must have that digest, or it is removed and the download
  fails. On a load: the model on disk must have that digest, or the load is refused (`403`).

The digest is one SHA-256 over the files the catalog downloads for the model, and nothing a load writes beside
them later. Run in the model's directory, this reproduces it:

```bash
sha256sum <the model's downloaded files, in path order> | sha256sum
```

A download is audited when it ends (`Success`, or `Failure` for an error or a cancel), a load when the model is
ready or has failed. A load is only put to the hooks when it starts: a model already in memory is used without
asking again. Automatic eviction of an idle model is not an `ModelUnload`.

The model source is configured with `IZWI_HF_ENDPOINT` (default `https://huggingface.co`) and `IZWI_HF_TOKEN`,
a bearer token sent to that endpoint only. Files the catalog pins by URL on the Hub follow the endpoint; the few
it pins on GitHub (Chatterbox's watermarker and Chinese segmenter) still come from GitHub and are held to a
SHA-256 in the catalog.

### Voice clones

`VoiceClone` fires with this metadata:

| Key | Value |
|---|---|
| `voice_source` | `saved_voice` (a voice being stored), `inline_reference` or `url_reference` (audio sent with a request). |
| `voice_clone_consent` | `true` when the caller stated or proved permission, `false` otherwise. |
| `consent_mode` | `attestation`, `recording` or `verified`; `none` for audio sent with a request. |
| `consent_id` | The stored consent recording, when the voice links one. |
| `voice_name` | The name of a voice being stored. |
| `model` | The model of a synthesis request. |

It fires at:

- `POST /v1/voices` and `POST /v1/audio/voices`, after the server's own consent check and before the voice is
  stored. The audit record names the stored voice (`resource.id`). A voice saved from a voice design is synthetic
  and is not a clone.
- Any synthesis request that carries reference audio: `reference_audio` (inline or a URL) or a dialogue
  reference's `audio`, on `/v1/audio/speech`, `/v1/audio/speech/batch`, the speech stream socket, speech lines of
  `/v1/batches`, `/v1/text-to-speech` and `/v1/voice-clones`. It fires before a URL is fetched. The server holds
  no consent for such audio, so `voice_clone_consent` is `false`.

Speaking with a voice that is already saved is not a `VoiceClone`; its consent was checked when it was stored,
and a revoked voice is refused by the server itself.

### Stored records

Routes that read, export or delete stored records pass `DataRead`, `DataExport` or `DataDelete` before their
handler runs, and are audited with how they ended (`Success` for a 2xx or 3xx answer). The resource is a
`DataRecord` with the attribute `record_kind` and, when the route names one record, its `id`.

| `record_kind` | Routes under `/v1` |
|---|---|
| `transcription` | `/speech-to-text/jobs` |
| `diarization` | `/diarizations` |
| `speech` | `/text-to-speech`, `/audio/speech/{speech_id}` |
| `voice_design`, `voice_clone` | `/voice-designs`, `/voice-clones` |
| `chat_thread` | `/chat/threads` |
| `response` | `/responses` |
| `saved_voice` | `/voices`, `/audio/voices` |
| `voice_consent` | `/audio/voice_consents` |
| `voice_session`, `voice_observation`, `voice_profile` | `/voice/sessions`, `/voice/observations`, `/voice/profile` |
| `studio_project`, `studio_folder` | `/studio/projects`, `/studio/folders` |
| `file`, `batch`, `job`, `media` | `/files`, `/batches`, `/jobs`, `/media` |

On those routes `DELETE` (and `POST .../bulk-delete`) is a delete; a `GET` ending in `/audio`, `/content`,
`/export` or `/events`, or of a media file, is an export; any other `GET` is a read, a listing included (its
resource has no `id`). Updating records is not governed yet.

**Creating a record** asks `DataGovernanceAction::Write` once, before the record is stored, for the caller of
the request: a transcription, diarization or speech record (also the placeholder a durable job's request
creates), a saved voice (`/v1/voices`, `/v1/audio/voices`), a voice consent, a chat thread
(`POST /v1/chat/threads`), a voice session (`POST /v1/voice/sessions`), a Studio project or a `/v1/media`
upload. Records a socket or a background task creates on its own (a voice socket's session, a chat
thread a voice session keeps its memory in, a voice observation) are not checked and do not expire. The resource has no `id`, its kind follows the record (`DataRecord` for transcriptions,
diarizations, chat, voice sessions and Studio; `MediaObject` for speech and media; `VoiceProfile` for voices
and consents) and its attributes are `record_kind` and `tenant_scope` (the scope the record is stored under);
`tenant_id` is the caller's.

- A decision with `allowed: false`, or `HookError::Denied`, refuses the create with `403` and audits a
  `DataWrite` `Denied`.
- `retain_for_days: Some(n)` stores the record with `expires_at` `n` days later; the retention sweep deletes
  it then (below). `None` keeps it until something deletes it, as before. The days are fixed when the record
  is created, so a later policy change does not reach older records.
- Any other error, or no answer within 1 s, keeps the record without an expiry, logs a warning and counts it
  in `izwi_record_retention_hook_failures_total` (no labels).
- Return days on `Write` only for the `record_kind`s you want aged. Never return them for voices, consents or
  Studio unless they should be deleted after that many days.

**The retention sweep** runs every 30 s in the local role. For each family whose records can expire
(speech history, transcriptions, diarizations, voices, consents, chat, voice, Studio, media) that has expired
rows, it asks `DataGovernanceAction::Delete` once per pass for the background principal, with the family's
resource (attributes `record_kind`, `family`, `tenant_scope` `*`, `operation` `retention`); a denial (a legal
hold) keeps the rows until a later pass is allowed. It deletes up to 500 parent rows per family per pass,
media first. The no-op hook never returns days, so nothing expires.

Every object the server writes through the media storage provider names the tenant scope that owns it in
`MediaWriteRequest.metadata["tenant_id"]`. Reads and deletes name it the same way wherever the server knows the
owner (`/v1/media`, `/v1/files`, saved voices and consents, transcription and diarization audio, speech history
audio and the reference clips a durable text-to-speech job reads back, and cleanups of objects it just wrote).

## Tenant data

An admin purges, exports or reassigns one tenant's stored data with `POST /v1/admin/tenants/{tenant_scope}/purge`,
`/export` or `/reassign` (the [API reference](../user/api.md#tenant-data) has the shapes). The route has the role
gate (`admin`) and still passes the policy middleware as an `HttpRequest`; map `/v1/admin/tenants/*` and
`/v1/admin/tenant-operations/*` to your admin scope. `{tenant_scope}` is the stored form:
`TenantScope::for_tenant(id)`. A body's optional `tenant_id` is passed to the hooks as the resource's
`tenant_id`, and must name the path's scope (`400` otherwise).

A worker in the local role runs one operation at a time, family by family. Before it touches a family it asks
the data governance hook once:

| Operation | Action | Resource |
|---|---|---|
| purge (dry run too) | `Delete` | |
| export | `Export` | kind per family (`MediaObject` for `media`, `files` and `speech_history`, `VoiceProfile` for `voices` and `consents`, else `DataRecord`); attributes `record_kind`, `family`, `tenant_scope`, `operation`; metadata `operation_id` |
| reassign | `Write` | |

A denial (or a hook error, or no answer within 2 s) skips the family, keeps its rows, records the reason in the
operation's counts, and ends the operation `completed_with_skips`. The principal is the admin that queued the
operation. The worker audits an `AdminOperation` (category `Admin`, resource kind `AdminWorkflow` with the
operation id) when it starts or resumes an operation (metadata `phase` `started` or `resumed`) and when it ends
(`finished`, with `status`, the per-family `counts` as JSON, and `reason` for a failure).

## What the hooks do not see yet

- Tool calls (built-in, MCP, Realtime approvals): `AgentToolPolicy` is not called.
- Edition and capability flags: no endpoint exposes `EditionCapabilities`.
- A worker process of a gateway fleet loads its models without hooks; the hooks run in the gateway and in a
  local server.
- A batch's lines act as `izwi-background` for typed actions (a model load, a voice clone): only their model
  checks and usage commits name the caller who created the batch.
- A realtime relay on the gateway commits its duration (and, for the translator, the audio it was sent),
  not the audio or text its worker produced.

## Testing an implementation

`izwi_hooks::recording::RecordingHooks` (feature `test-support`) is a bundle that records every call to the
policy, audit, observability, model artifact, data governance and quota hooks, and can be told to deny an
action, a model operation, a data action or a quota (`deny_quota`), to refuse an action with an error
(`refuse_action`), to answer a data action with a decision of its own for one `record_kind`, retention days
included (`decide_data`), to fail an action's policy check (`fail_action`) or quota checks (`fail_quota`), to make commits slow
(`delay_quota_commits`), and to answer `tenant_limits` for one tenant (`set_tenant_limits`), fail it
(`fail_tenant_limits`) or answer it slowly (`delay_tenant_limits`). The server's own tests use it; an implementation's contract
tests can too.
