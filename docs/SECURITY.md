# Security

AquaSentinel+ is a **demo-grade** application built for a college mini-project. It is not hardened
for production, and this file says exactly what is and is not protected so nobody mistakes the demo
login for real access control.

## Reporting

Open a private security advisory on the repository (Security → Advisories → New draft advisory)
instead of a public issue. There is no bug bounty and no formal SLA.

## What is in place

| Control | Implementation |
|---|---|
| Password storage | Demo password stored as a salted PBKDF2-SHA256 hash (200 000 rounds), compared with `hmac.compare_digest`. No plaintext password in the code path. |
| Tokens | HS256 JWT, 24 h expiry, signed with `AQUASENTINEL_SECRET`. Unset secret falls back to a development value **and logs a warning**; set the variable for any shared deployment. |
| Login throttling | 5 attempts per 60 s per client IP, then `429`. In-memory, resets on restart. |
| Authorisation | Every pond, history, alert, CSV and (planned) guide endpoint requires `Authorization: Bearer <JWT>`. Health, species, species ranges and model metrics are intentionally public. |
| Input validation | Pydantic bounds on all seven parameters (`ge`/`le`), non-finite values rejected with `422`, `mode` restricted to `technical` \| `farmer`, unknown pond or alert `404`. |
| CORS | Allow-list, default `http://localhost:3000` and `http://127.0.0.1:3000`, overridable with `AQUASENTINEL_CORS_ORIGINS`. |
| Response headers | `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `Cache-Control: no-store` (verdicts and tokens must not sit in a shared cache). |
| Error leakage | Unhandled exceptions return a generic `500` body; tracebacks stay in the server log. |
| Assistant provider key | Read from `AQUASENTINEL_LLM_API_KEY` or a git-ignored `.env.local`. It is sent only in the provider request header and never returned by an endpoint, written to a log line or committed. Provider failures log the HTTP status or exception type only. |
| Assistant throttling | 20 messages per 60 s per signed-in user, then `429`. In-memory, resets on restart. |
| Assistant input | `message` 1–1200 characters after trimming, `history` at most 6 turns with roles restricted to `user` \| `assistant`. Replies are rendered with `textContent`, never as HTML. The prompt forbids medicine, antibiotic, pesticide and dosage advice. |
| Frontend token handling | JWT lives in a JavaScript variable, never `localStorage`. A reload signs you out by design. |

## What is deliberately missing

1. **One in-memory user.** No registration, no password reset, no roles beyond a `role` field, no
   per-user data isolation. Every authenticated caller sees the same three ponds.
2. **In-memory state.** Ponds, history, alerts and incidents reset on restart. There is no database
   and no audit trail.
3. **No TLS termination.** The dev server speaks HTTP; a reverse proxy would terminate TLS in a real
   deployment.
4. **No refresh tokens or revocation.** A stolen token is valid until it expires.
5. **The demo credentials are public** (`admin@aquasentinel.demo` / `demo1234`) because judges need
   them. They must never protect anything real.
6. **No rate limiting outside login and the assistant.** Predictions and CSV exports are not
   throttled; the assistant is limited to 20 messages per minute per user. All counters are
   in-memory and reset on restart.
7. **Synthetic data only.** No personal or pond-identifying data is processed, so there is no PII
   handling to describe yet.
8. **The assistant is an outbound call.** When a provider key is configured, the latest reading, the
   verdict, the contributions and the question are sent to that third-party endpoint over HTTPS. Do
   not point it at a real farm's data without an agreement that allows it. With no key configured
   nothing leaves the machine.
9. **Prompt injection is not fully preventable.** A crafted question can try to talk the model out of
   its rules. The verdict is never model-generated, the rule-based path takes every number from the
   stored result, and the panel is labelled advisory — but a determined prompt can still produce a
   poor or unsafe sentence. Treat assistant text as advice, not as a control input.

## How this is checked

`scripts/security_check.py` runs 27 live checks against a running server: unauthenticated access,
malformed and `alg=none` tokens, CORS grants and refusals, the security headers, input bounds,
assistant payload validation, the OpenAPI schema not leaking the provider key variable, and the rate
limits returning `Retry-After`. `scripts/smoke_api.py` covers the dashboard's functional path. Both
are manual because they need a live server; the in-process pytest suite covers the same endpoints for
CI.

## Deployment checklist (if this ever leaves a laptop)

- [ ] Set `AQUASENTINEL_SECRET` to a long random value.
- [ ] Replace the demo user with a real user store and a real password policy.
- [ ] Restrict `AQUASENTINEL_CORS_ORIGINS` to the actual dashboard origin.
- [ ] Terminate TLS in front of uvicorn.
- [ ] Move state to a database and add authentication logs.
- [ ] Add request rate limiting and structured logging.
- [ ] Set `AQUASENTINEL_LLM_API_KEY` in the environment (never in git), or leave it unset to serve
      the rule-based assistant only.
