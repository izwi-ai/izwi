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
| `PolicyEngine` | yes | Every request (`HttpRequest` on the local server, `Inference` on the gateway), and every typed action below. |
| `AuditSink` | yes | Request end, denied requests, WebSocket session end, typed actions, job cancel and retry. |
| `ObservabilitySink` | yes | Request end (`http_request`) and WebSocket session end (`websocket_session`). |
| `ModelArtifactPolicy` | yes | Model download, load, unload and delete. |
| `DataGovernanceProvider` | yes | Reading, exporting and deleting stored records. |
| `QuotaLimiter` | gateway only | Chat completions on the gateway (`evaluate`, then `commit` with token counts). |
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
  per-server limit, such as a licence's concurrency cap, still applies.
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
  the install's analytics preference and call `POST /v1/admin/tenant-scopes/repair` (anyone else gets `403`).
  A gateway's signed identity carries its roles, so a principal the gateway gives `admin` is an admin
  on the server too. Give the role only to operator credentials.
- **The local anonymous principal** (the no-op hook's caller) is an admin only on a server that trusts no
  gateway key (`IZWI_TRUSTED_GATEWAY_KEY_REFS` unset), where it owns every record, as on a single node. With a
  trusted key configured it has no admin rights.
- The other `/v1/admin` routes (models, storage) have no role gate on the server; gate them with the policy
  hook (`route_group` `model_admin`).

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
3. A refusal from either is audited (`Denied`, with `reason`) and answers `403`. A hook error answers `403`
   (`Denied`), `400` (`Invalid`) or `500`, and the action does not happen.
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

Audit categories: `Model` for model actions, `Data` for record actions and voice clones.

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
resource has no `id`). Creating and updating records is not governed yet, and
`DataGovernanceDecision::retain_for_days` is not read.

Every object the server writes through the media storage provider names the tenant scope that owns it in
`MediaWriteRequest.metadata["tenant_id"]`. Reads and deletes name it the same way wherever the server knows the
owner (`/v1/media`, `/v1/files`, saved voices and consents, transcription and diarization audio, speech history
audio and the reference clips a durable text-to-speech job reads back, and cleanups of objects it just wrote).

## What the hooks do not see yet

- Tool calls (built-in, MCP, Realtime approvals): `AgentToolPolicy` is not called.
- Usage on the local server and audio usage anywhere: `QuotaLimiter` runs for gateway chat completions only.
- Edition and capability flags: no endpoint exposes `EditionCapabilities`.
- A worker process of a gateway fleet loads its models without hooks; the hooks run in the gateway and in a
  local server.
- A batch keeps its tenant, not the caller who submitted it, so its lines act as `izwi-background`.

## Testing an implementation

`izwi_hooks::recording::RecordingHooks` (feature `test-support`) is a bundle that records every call to the
policy, audit, observability, model artifact and data governance hooks, and can be told to deny an action, a
model operation or a data action. The server's own tests use it; an implementation's contract tests can too.
