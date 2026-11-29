---
title: "Multi-tenant servers"
description: "Run one Izwi server for several tenants: which records are kept per tenant, how a tenant's scope is named, what an admin can reach, and what happens to records stored before records had a tenant."
sidebarTitle: "Multi-tenant servers"
icon: "users"
---
One `izwi-server` can serve several tenants. Every record a request stores belongs to the caller's tenant: a tenant lists only its own records, and another tenant's record id answers `404`, exactly as an id that names nothing. A single-user install (the desktop app, or `izwi serve` with no authentication hook) has one caller, the local user, and keeps seeing every record it has.

This page is for the operator who runs a server for several tenants, behind an authentication hook or a gateway.

---

## How a request gets a tenant

A request's tenant comes from the principal that authenticated it:

- **An authentication hook.** The enterprise `AuthProvider` returns a principal with a `tenant_id` (or, for a principal with no tenant, only an `id`). See the [enterprise hooks contract](https://github.com/izwi-ai/izwi/blob/main/docs/dev/enterprise-hooks.md).
- **A gateway with a signing key.** A server that lists the gateway's key in `IZWI_TRUSTED_GATEWAY_KEY_REFS` acts for the principal the gateway signed on each request, so a tenant has the same records through the gateway as it has when it reaches the server directly.
- **Nobody.** With no hook (or the no-op hook), every request is the local user's, and so is every record.

## How a tenant's records are named

Records are stored under the tenant's **scope**, one string per tenant:

| Caller | Scope |
|--------|-------|
| The local user (no authentication) | `anonymous` |
| A principal with tenant `<id>` | The lowercase hex SHA-256 of `tenant:<id>` |
| A principal with no tenant, id `<id>` | The lowercase hex SHA-256 of `principal:<id>` |

So the scope of tenant `acme` is the digest `printf 'tenant:%s' acme | shasum -a 256` prints. Rust code computes it with `izwi_hooks::TenantScope::for_tenant("acme")` (or `TenantScope::for_principal`), so a hook implementation and admin tooling use the same rule as the server. Files, batches, durable jobs and idempotency keys use the same scope.

## What is kept per tenant

| Records | Routes |
|---------|--------|
| Saved voices and consents | `/v1/voices*`, `/v1/audio/voices*`, `/v1/audio/voice_consents*`. Names are unique within a tenant. Every route that speaks a saved voice (`/v1/audio/speech` and its batch and stream routes, `/v1/batches` speech lines, `/v1/realtime`, `/v1/realtime/media-stream`, `/v1/text-to-speech`, Studio) speaks only the caller's voices and the shared ones. |
| Media uploads | `/v1/media*`: a tenant reaches only what its own uploads stored. |
| Transcriptions and diarizations | `/v1/speech-to-text/jobs*` (every `job_kind`) and `/v1/diarizations*`: read, audio, update, delete, rerun, cancel and summary regenerate. |
| Speech history | `/v1/text-to-speech*`, `/v1/voice-designs*`, `/v1/voice-clones*`: read, audio, delete, cancel, the `/events` journal, and the takes `previous_take_ids` continues. |
| Chat | `/v1/chat/threads*` and their messages: list, search, read, rename, delete, title, and sending, editing, deleting or regenerating a message. |
| Voice agent | `/v1/voice/profile` (one profile per tenant), `/v1/voice/observations*`, `/v1/voice/sessions*` with their turns and exports, and what `/v1/voice/realtime/ws` and a persisted `/v1/realtime` session store. |
| First-run setup | `/v1/onboarding*`: each tenant completes and resets its own. |
| Studio | `/v1/studio/projects*` with every segment, metadata, pronunciation, snapshot, render job and audio, and `/v1/studio/folders`. A project renders as its own tenant. |
| Durable jobs | `/v1/jobs/{job_id}`, `/artifacts`, `/cancel`, `/retry`. |
| Files, batches, responses | `/v1/files*`, `/v1/batches*`, `/v1/responses*` and `/v1/audio/speech/{speech_id}`. |

Lists, counts and searches cover only the caller's own records. Every route that names a record checks whose it is before it changes, cancels, aborts or deletes anything, so a request for another tenant's record does nothing at all.

Some things stay the install's, the same for every tenant: the models and everything under `/v1/admin/models`, the MCP servers in `/v1/voice/tool-servers`, the analytics preference (`/v1/preferences`), and **shared voices**, which an admin creates with `"shared": true` and every tenant may speak but only the admin or the voice's owner may delete.

## Admin access

A principal is an admin when its roles include the literal role `admin`. The local user is an admin only on a server that trusts no gateway key; once `IZWI_TRUSTED_GATEWAY_KEY_REFS` is set, a request that carries no signed identity acts as the local user without admin rights.

An admin:

- reaches every tenant's record by id, on every route above: read, download, update, delete, cancel, rerun and retry;
- lists, counts and searches only its own scope;
- adds to another tenant's record on that tenant's behalf: a message it sends to a tenant's thread, a rerun of a tenant's transcription or a paragraph it adds to a tenant's project belongs to that tenant;
- reaches every object under the local media root through `/v1/media`;
- may create shared voices and change the analytics preference;
- lists another tenant's records with `tenant_scope=<scope>`, or every tenant's with `tenant_scope=*`, on the first-party lists (each item then names its scope);
- may call `POST /v1/admin/tenant-scopes/repair` (below), and purge, export or reassign a tenant's records (below).

Give the `admin` role only to operator credentials.

## Records from before tenants

Records stored before this release had no tenant of their own, so they are in the `anonymous` scope: the local user's. A single-user install therefore sees every record it had. On a server that already served several tenants, those tenants' older records stay with the local user, with these exceptions, which the upgrade gives to the tenant they name:

- durable jobs, which name their tenant in their request;
- files, batch outputs and other stored artifacts, which name their tenant in their metadata;
- the speech records, input text and input media a tenant's durable job wrote.

**Older transcriptions stay `anonymous`.** Speech-to-text jobs did not name their tenant before this release, so neither the upgrade nor the repair route can place an older transcription of a tenant's; it stays with the local user (an admin still reaches it by id). Chat threads, voice sessions, Studio projects, saved voices and every other older record stay there too. To give them to the tenant they belong to, an admin moves them (see [Moving, exporting and deleting a tenant's records](#moving-exporting-and-deleting-a-tenants-records)).

### Upgrade every node together

Every node that shares one database must run the same release. A node of an earlier release stores every record it writes in `anonymous`, whatever its tenant, so its tenants stop seeing those records on upgraded nodes. Once every node is upgraded, place what such a node wrote with:

```bash
curl -X POST http://localhost:8080/v1/admin/tenant-scopes/repair \
  -H "Authorization: Bearer <an admin's credential>"
```

```json
{
  "repaired": {
    "media_assets": 0,
    "runtime_jobs": 3,
    "speech_history_records": 2,
    "text_assets": 1,
    "transcription_records": 0
  }
}
```

The repair gives the rows still in `anonymous` the tenant they name, as the upgrade did: durable jobs by their request, artifacts by their metadata, and the speech records, transcriptions, text and input media a durable job wrote by that job. It answers how many rows each table moved, changes nothing on a second run, and runs in one transaction, so other writes may wait for it on a large database. Anyone but an admin gets `403`. Until it runs, a tenant still reaches the durable jobs whose request names it.

### Records made through a gateway before signed identities

Before a gateway signed each caller's identity, a server that trusted the `X-Izwi-Gateway-Tenant` header filed a relayed tenant's files and batches (with their output and error files) under a scope nested inside the principal the gateway's upstream API key authenticated as, not under the tenant's own scope. Those files and batches stay under that legacy scope until an operator moves them. `izwi_hooks::TenantScope::legacy_gateway_scope(inner_namespace, &scope)` computes it from that principal's namespace (`tenant:<id>`, or `principal:<id>` for a key with no tenant) and the tenant's scope. Voices and consents made through the gateway then had no scope at all, so they are in `anonymous`, like every other older record.

## Moving, exporting and deleting a tenant's records

An admin acts on all of one tenant's records at once, family by family (`chat`, `voices`, `studio`, `media`, `jobs`, ...; the [API reference](/api#tenant-data) lists them):

- **Move** records from one scope to another. After an upgrade, move a tenant's older records out of `anonymous`:

  ```bash
  curl -X POST http://localhost:8080/v1/admin/tenants/anonymous/reassign \
    -H "Authorization: Bearer <an admin's credential>" \
    -H "Content-Type: application/json" \
    -d '{"to_tenant_scope": "<tenant scope>", "families": ["chat", "voices", "studio"]}'
  ```

  Add `"dry_run": true` to count first. A voice whose name the tenant already uses stays where it was and is counted as a conflict.
- **Export** them to a `tar.gz` with every record as JSON and the media they name, kept for `IZWI_TENANT_EXPORT_RETENTION_HOURS` (default a week).
- **Purge** them: media first, then the records, then a final pass. While a purge runs, the tenant's writes answer `409`, so revoke its access first. `"dry_run": true` only counts.

Each request answers `202` with an operation; follow it with `GET /v1/admin/tenant-operations/{id}`. If the enterprise data governance hook refuses a family (a legal hold), that family is left alone and the operation ends `completed_with_skips` with the reason. The [enterprise hooks contract](https://github.com/izwi-ai/izwi/blob/main/docs/dev/enterprise-hooks.md#tenant-data) describes what the hooks are asked.

## Records that expire

When the enterprise data governance hook answers a new record's `Write` check with retention days, the record expires that many days later and is deleted, with its media, within a minute or so of that time. With no hook (or the no-op hook) nothing expires, as before.

