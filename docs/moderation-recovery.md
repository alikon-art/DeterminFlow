# Workflow moderation recovery

A workflow Agent node may recover once from a gateway-confirmed content review
failure using its existing automatic retry budget. Core owns workflow state and
output validity. The gateway owns eligibility, authorization and routing; Core
never selects a fallback channel or replacement model.

## Wire contract

For OpenAI-compatible Chat Completions, the gateway returns a terminal HTTP or
SSE error whose `error.code` is `upstream_moderation`. Its `error.recovery` object
contains `version=1`, `source_request_id`, `eligible` and `fallback_used`.
The source ID is 1–64 ASCII letters, digits, underscores or hyphens. Both flags
must be JSON booleans. An SDK exception may expose the full envelope or its
inner `error` object. Error text alone never authorizes recovery.

An eligible automatic retry creates a new Session and a new HTTP request with:

| Header | Value |
| --- | --- |
| `X-Newapi-Recovery-Source` | Source ID supplied by the gateway |
| `X-Newapi-Recovery-Reason` | `upstream_moderation` |
| `X-DeterminFlow-Request-Fingerprint` | Existing stable workflow request fingerprint |

The gateway generates a new HTTP request ID. The source ID links attempts;
it is not reused as the new request ID. These headers are request metadata and
must not enter prompts or output-repair feedback.

Native Core model calls within a session also send the independent
`X-DeterminFlow-Session-Fingerprint` header. Its opaque value follows the same
persisted session across turns, tool continuations and restarts. A new or
forked session gets its own value. Gateways may use this header for session
cache routing. Workflow recovery continues to use the request fingerprint
listed above.

A Workflow retry that creates a new session sends a new session fingerprint
and the same Workflow request fingerprint. Cache routing by session groups
calls within that particular attempt.

## Retry and persistence

The source record follows the real SDK error through Session completion,
`NodeResult` and durable node state. Attempt history retains the minimal record
needed to distinguish the original failure from the recovery attempt. Pending
recovery survives a scheduled retry and process restart.

The workflow marks recovery submitted before starting its request. After a
restart, a submitted attempt cannot be blindly reissued. Only the existing
`auto_retry_count` authorizes the next attempt: zero means no automatic recovery,
and an already exhausted budget does not gain a special moderation exception.

Structured moderation errors and `moderation_recovery_denied` do not trigger
SDK or transport retries. A recovery request disables those retries for all
failures, including timeouts and connection errors. If the recovery request fails, or the
gateway reports `eligible=false` or `fallback_used=true`, remaining automatic
retry budget cannot launch another attempt. Explicit manual retry remains a
separate user action governed by the existing workflow policy.

Partial output from the failed attempt is invalid. It cannot be promoted to a
successful node result, written as a completed artifact, or appended to the
next attempt. The retry starts with the frozen node input. Successful recovery
still passes the ordinary output gates and usage recording.

## Gateway requirement

Recovery works only with a gateway that supports this contract. A gateway which
ignores recovery headers must not be treated as supporting the protocol. Gateway
expiry or permission failure is a terminal denial to Core. Core does not increase
existing workflow retry counts and does not replay previously failed tasks.
