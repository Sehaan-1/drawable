# AGENTS.md

A line-art reference engine for character artists. This file is the system map for
agents and engineers working in this repository.

## Repository layout

- `apps/web` — the artist workspace (Vite + React + TypeScript). Browser-local; no
  backend is required for drawing, autosave, or export.
- `packages/contracts` — generated OpenAPI client types for the API.
- `services/api` — FastAPI backend used by `/curate` and `/setup` only.
- `ml`, `tools`, `notebooks`, `config` — dataset/ML tooling and review scripts.
- `docs/why-i-did-it` — notes explaining why significant technical choices were
  made (everything else under `docs/` is generated research output and stays out
  of Git).

## Frontend architecture (`apps/web`)

Layered, one direction of dependency: `pages → components → state → services → storage`.

- `src/pages` — routes: `/draw` (artist workspace), `/record` (consent-gated M0
  recorder), `/curate`, `/setup`, `/benchmark`, `/m0`.
- `src/state` — zustand stores. `documentStore` (document + history + revision),
  `searchStore`, `uiStore`, `viewStore`. `documentStore` is exported as both a
  vanilla store (`documentStore.getState()`) and a context-aware hook
  (`useDocumentStore`, `useDocumentStoreApi`) so tests can mount isolated stores.
- `src/services`
  - `useWorkspaceLifecycle` — the `/draw` lifecycle: startup load, restore
    dialog, autosave wiring, trace resolution, reference search scheduling.
  - `persistence` — IndexedDB `drawable-documents` (v2). Stores: `documents`
    (records keyed `document:<id>:<current|previous>` plus per-tab pointer
    records `last-document:<tabId>` and legacy `current`/`previous`), `assets`,
    `imports` (staged file imports). Also owns the localStorage unload-recovery
    buffer (`drawable-recovery:<documentId>`) and `navigator.storage.persist()`.
  - `autosave` — debounced save controller with immediate flush support.
  - `tabSession` — per-tab identity (sessionStorage) and in-tab resume id.
  - `documentLock` — cross-tab document lease (Web Locks with a
    BroadcastChannel fallback); a second tab on the same drawing gets an
    independent copy.
  - `snapshotClient` / `snapshot.worker` — off-thread render snapshots for search.
  - `recordingPersistence` — a separate research store used only by `/record`.
- `src/lib` — pure domain logic (stroke math, rendering, project file import/export).

### Autosave and restore invariants

- Edits autosave debounced (500 ms) via `autosave`; the pending save is flushed
  on `beforeunload`, `pagehide`, and `visibilitychange → hidden`, and on
  workspace unmount. `beforeunload` is the only hook whose IndexedDB write
  reliably commits during page teardown; `persistence.flushDocument` also writes
  a synchronous localStorage recovery copy because even synchronously-created
  IndexedDB transactions can be aborted when the page dies. `saveDocument`
  clears the recovery copy once the record commits; `loadDocument` prefers a
  newer recovery copy over a stale record.
- Every save writes a per-tab pointer record (`last-document:<tabId>`). Bare
  `/draw` loads resume the most recently saved drawing across pointers and
  recovery copies; a `?document=` URL (pinned on activation and on restore
  offers) or the in-tab resume id wins first so refreshes and workspace
  round-trips always return a tab to its own drawing.
- Pointer lookup is newest-`savedAt`-wins across tabs by design ("continue your
  last drawing" means the most recent drawing anywhere) — never make it
  per-tab-first without re-reading the note in `docs/why-i-did-it`.
- Canvas input is ignored until `hasHydrated` (read live from the store):
  strokes made before the saved drawing loads would be discarded by activation.

## Commands

```bash
npm ci                 # install (Node.js 22+)
npm run check          # tsc type check
npm test               # vitest unit tests (jsdom)
npm run build          # production build
npm run test:e2e       # Playwright e2e (starts vite; 3 viewport projects)
```

Python tooling uses `uv` (`uv sync --all-packages --frozen`); see README for the
curation/search workflows.

## Conventions and boundaries

- TypeScript strict; keep files under ~500 lines (hard ceiling 1000). Split at
  domain seams (storage / domain / UI) when a file grows.
- Unit tests live next to sources as `*.test.ts(x)` (vitest + jsdom); end-to-end
  tests live in `apps/web/tests/*.spec.ts` (Playwright). jsdom has no IndexedDB,
  so storage modules expose pure, unit-tested helpers and their IndexedDB paths
  are covered by e2e tests.
- The web app is browser-local: never introduce network calls into drawing,
  persistence, or export paths. `/curate` and `/setup` talk to the local API and
  stay out of the drawing workspace.
- All persistence is same-origin browser storage. Multi-tab safety comes from
  per-tab pointer records, the document lease, and URL document pinning — do not
  add shared mutable keys that one tab can clobber for another.
- Comments explain *why* (invariants, platform workarounds), not *what*.
- Commit messages carry no trailers of any kind (no `Co-authored-by:`,
  `Signed-off-by:`, `Change-Id:`-style lines) — past, present, and future.
