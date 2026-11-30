//! Browser [`KvStore`](fasm_storage::KvStore) storage backed by IndexedDB.
//!
//! IndexedDB stores the composite `flatdir` rows (`prefix ‖ key`) as binary
//! keys. Its bytewise ordering of those rows preserves the caller's key order
//! within one resolved directory.
//!
//! # Directories and revision-fenced reads
//!
//! The backend reuses [`fasm_storage::AsyncFlatEngine`] over an asynchronous
//! raw byte view. Directory metadata, the allocator, and data prefixes use the
//! same FoundationDB DirectoryLayer layout as btreemap and redb, without
//! copying the database into memory.
//!
//! `store.transaction().await?` and `store.reader().await?` perform a single
//! readonly point read of `meta/revision` to pin the handle to an expected
//! [`Revision`], keeping handle setup O(1) in both I/O and memory. No browser
//! transaction stays open across arbitrary application awaits.
//!
//! Because IndexedDB auto-commits transactions across async yields, every read
//! operation opens a short readonly `KvAndMeta` transaction that reads
//! `meta/revision` alongside the requested key (`kv.get` / `kv.getKey`) or
//! bounded `IDBKeyRange` cursor page. If another writer has advanced
//! `meta/revision`, the operation returns [`IndexedDbError::Conflict`] before
//! exposing newer rows, preserving snapshot isolation without full-database
//! scans.
//!
//! Each handle keeps a small per-handle cache of positively resolved directory
//! prefixes valid for its pinned revision, avoiding repeated directory-path
//! lookups. For `IndexedDbReader`, every data read, existence probe, directory
//! query, and scan page validates `meta/revision == expected`. For
//! `IndexedDbTransaction`, every IndexedDB-backed read, probe, cached
//! directory-existence check, range clear, and scan page validates
//! `meta/revision == expected`, while reads satisfied purely by the session's
//! local write overlay (local puts, tombstones, or metadata mutated in the
//! same session) return directly without an IndexedDB round-trip and are
//! fenced on the next IndexedDB read or at `commit()`. Removing a directory
//! invalidates that directory and its cached descendants in the session.
//! Closing the shared connection invalidates existing handles.
//!
//! # Commit and rollback
//!
//! A transaction buffers local sets, point tombstones, and coalesced half-open
//! range deletes in memory, overlaying them onto revision-fenced IndexedDB
//! reads. Commit applies only those buffered operations — using native
//! `IDBObjectStore::delete(IDBKeyRange)` for cleared ranges followed by
//! per-key puts and deletes — in one readwrite transaction over `kv` and
//! `meta`. The pinned revision must still match. Otherwise
//! [`IndexedDbError::Conflict`] rejects the complete write set, including
//! directory allocations, and the caller must retry from a fresh session. All
//! writers must use this protocol: raw external writes that bypass the
//! revision fence are unsupported.
//!
//! Empty sessions validate the fence in a readonly `meta` transaction without
//! advancing it. Concurrent commits to unrelated directories also invalidate
//! the session; the fence covers the whole named database. Dropping an
//! uncommitted session discards its changes. Once a commit future has been
//! polled, the browser operation is detached so dropping the future cannot
//! leave partially queued work to auto-commit.
//!
//! Write commits request strict durability. `Ok(())` confirms browser commit
//! and, where the browser honours that hint, a durable flush. The existing
//! error contract distinguishes retryable rollbacks from unknown outcomes.
//!
//! # Memory and range scans
//!
//! Handle memory grows only with the session's own buffered writes, range
//! deletes, and cached directory prefixes — never with total database size.
//!
//! Range scans stream lazily through [`fasm_storage::KvStream`] by fetching
//! bounded, revision-fenced `IDBKeyRange` cursor pages (ascending or
//! descending) and merging them with the session's local write overlay.
//! Uncovered sub-ranges are computed by subtracting cleared ranges first, so
//! cleared regions are never scanned from IndexedDB. `take(n)` stops fetching
//! further pages once `n` rows have been yielded. If another writer advances
//! `meta/revision` between pages, the next page fetch returns
//! [`IndexedDbError::Conflict`] so a stream never mixes revisions.
//!
//! # Database identity
//!
//! The caller always supplies the database name; there is no default. IndexedDB
//! names are scoped to a browser storage key (normally the origin), so the same
//! name under a different storage key denotes a different database. One backend
//! instance uses one such named database.
//!
//! On browser targets, `IndexedDbStore` opens and deletes those databases and
//! owns the shared connection lifecycle. It creates one-transition
//! `IndexedDbTransaction` sessions and committed-data `IndexedDbReader`
//! views. Clones of a store handle share one browser connection rather than
//! opening independent connections.
//!
//! # Tests and native builds
//!
//! Browser tests run with `wasm-pack test --headless --chrome` or
//! `wasm-pack test --headless --firefox`. Node does not provide IndexedDB, so
//! `wasm-pack test --node` is unsupported. Native targets compile this
//! documentation, [`IndexedDbError`], [`Revision`], and the pure overlay and
//! paginated merge state machine. `IndexedDbStore` and all browser API code
//! stay behind the exact `wasm32-unknown-unknown` predicate.

#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
mod commit;
mod error;
#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
mod idb;
#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
mod operation;
#[cfg(any(test, all(target_arch = "wasm32", target_os = "unknown")))]
pub(crate) mod overlay;
mod revision;
#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
mod scan;
#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
mod session;
#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
mod store;
#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
mod traits;

pub use error::IndexedDbError;
pub use revision::Revision;
#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
pub use session::{IndexedDbReader, IndexedDbTransaction};
#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
pub use store::IndexedDbStore;

#[cfg(all(test, all(target_arch = "wasm32", target_os = "unknown")))]
mod commit_tests;
#[cfg(all(test, all(target_arch = "wasm32", target_os = "unknown")))]
mod conformance_tests;
#[cfg(all(test, all(target_arch = "wasm32", target_os = "unknown")))]
mod flat_tests;
#[cfg(all(test, all(target_arch = "wasm32", target_os = "unknown")))]
mod scan_tests;
#[cfg(all(test, all(target_arch = "wasm32", target_os = "unknown")))]
mod session_tests;
#[cfg(all(test, all(target_arch = "wasm32", target_os = "unknown")))]
mod snapshot_tests;
#[cfg(all(test, all(target_arch = "wasm32", target_os = "unknown")))]
mod store_tests;
