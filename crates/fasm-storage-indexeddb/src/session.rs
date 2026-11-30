//! Revision-fenced state-transition sessions and read-only handles.

use std::{cell::RefCell, fmt, ops::Bound};

use fasm_storage::{AsyncFlatEngine, AsyncRawKv, KvPair, flatengine::FlatError, validate_dir};

use crate::{
    IndexedDbError, IndexedDbStore, Revision,
    overlay::{DirCache, HalfOpenRange, MergeCursor, MergeStep, OverlayLookup, WriteBuffer},
};

/// Default number of rows fetched per bounded IndexedDB cursor page.
pub(crate) const SCAN_PAGE_SIZE: usize = 128;

/// Asynchronous raw byte view for a writable session: reads overlay local
/// pending writes and range deletes onto revision-fenced IndexedDB reads.
pub(crate) struct TxRaw {
    pub(crate) store: IndexedDbStore,
    pub(crate) expected: Revision,
    pub(crate) buffer: WriteBuffer,
}

impl AsyncRawKv for TxRaw {
    type Error = IndexedDbError;

    async fn get(&self, key: &[u8]) -> Result<Option<Vec<u8>>, Self::Error> {
        match self.buffer.lookup(key) {
            OverlayLookup::Present(value) => Ok(Some(value)),
            OverlayLookup::Deleted => Ok(None),
            OverlayLookup::PassThrough => self.store.fenced_get(self.expected, key).await,
        }
    }

    async fn exists(&self, key: &[u8]) -> Result<bool, Self::Error> {
        match self.buffer.lookup(key) {
            OverlayLookup::Present(_) => Ok(true),
            OverlayLookup::Deleted => Ok(false),
            OverlayLookup::PassThrough => self.store.fenced_exists(self.expected, key).await,
        }
    }

    async fn scan(
        &self,
        start: Bound<&[u8]>,
        end: Bound<&[u8]>,
        forward: bool,
        limit: Option<usize>,
    ) -> Result<Vec<KvPair>, Self::Error> {
        scan_fenced_raw(
            &self.store,
            self.expected,
            Some(&self.buffer),
            start,
            end,
            forward,
            limit,
        )
        .await
    }

    async fn insert(&mut self, key: &[u8], value: &[u8]) -> Result<(), Self::Error> {
        self.buffer.insert(key, value);
        Ok(())
    }

    async fn delete(&mut self, key: &[u8]) -> Result<(), Self::Error> {
        self.buffer.delete(key);
        Ok(())
    }

    async fn clear_range(
        &mut self,
        start: Bound<&[u8]>,
        end: Bound<&[u8]>,
    ) -> Result<(), Self::Error> {
        self.buffer.clear_range(start, end);
        Ok(())
    }
}

/// Asynchronous raw byte view for a read-only handle: every read executes
/// directly against IndexedDB fenced at `expected`.
pub(crate) struct ReaderRaw {
    pub(crate) store: IndexedDbStore,
    pub(crate) expected: Revision,
}

impl AsyncRawKv for ReaderRaw {
    type Error = IndexedDbError;

    async fn get(&self, key: &[u8]) -> Result<Option<Vec<u8>>, Self::Error> {
        self.store.fenced_get(self.expected, key).await
    }

    async fn exists(&self, key: &[u8]) -> Result<bool, Self::Error> {
        self.store.fenced_exists(self.expected, key).await
    }

    async fn scan(
        &self,
        start: Bound<&[u8]>,
        end: Bound<&[u8]>,
        forward: bool,
        limit: Option<usize>,
    ) -> Result<Vec<KvPair>, Self::Error> {
        scan_fenced_raw(&self.store, self.expected, None, start, end, forward, limit).await
    }

    async fn insert(&mut self, _key: &[u8], _value: &[u8]) -> Result<(), Self::Error> {
        Err(IndexedDbError::ReadOnly)
    }

    async fn delete(&mut self, _key: &[u8]) -> Result<(), Self::Error> {
        Err(IndexedDbError::ReadOnly)
    }

    async fn clear_range(
        &mut self,
        _start: Bound<&[u8]>,
        _end: Bound<&[u8]>,
    ) -> Result<(), Self::Error> {
        Err(IndexedDbError::ReadOnly)
    }
}

async fn scan_fenced_raw(
    store: &IndexedDbStore,
    expected: Revision,
    overlay: Option<&WriteBuffer>,
    start: Bound<&[u8]>,
    end: Bound<&[u8]>,
    forward: bool,
    limit: Option<usize>,
) -> Result<Vec<KvPair>, IndexedDbError> {
    if limit == Some(0) {
        store.check_revision(expected).await?;
        return Ok(Vec::new());
    }
    let Some(range) = HalfOpenRange::from_bounds(start, end) else {
        store.check_revision(expected).await?;
        return Ok(Vec::new());
    };
    let page_size = limit.unwrap_or(SCAN_PAGE_SIZE).clamp(1, SCAN_PAGE_SIZE);
    let mut cursor = MergeCursor::new(range, forward, page_size, overlay);
    let mut rows = Vec::new();

    loop {
        match cursor.step() {
            MergeStep::CheckFence => {
                store.check_revision(expected).await?;
                cursor.mark_fence_checked();
            }
            MergeStep::FetchPage {
                range,
                forward,
                page_size,
            } => {
                let page = store
                    .fenced_scan_page(expected, &range, forward, page_size)
                    .await?;
                cursor.push_base_page(page.rows, page.exhausted, overlay);
            }
            MergeStep::Yield(pair) => {
                rows.push(pair);
                if limit.is_some_and(|max| rows.len() >= max) {
                    break;
                }
            }
            MergeStep::Done => break,
        }
    }
    Ok(rows)
}

/// One state transition pinned to a database revision.
///
/// Opening the session reads only `meta/revision` and retains O(1) memory.
/// Reads and bounded range scans consult the local write overlay first; every
/// IndexedDB-backed read, existence probe, cached directory-existence check,
/// range clear, and scan page verifies that `meta/revision` still matches,
/// while reads satisfied purely by the local overlay reflect the session's own
/// pending writes and are fenced on the next IndexedDB read or at commit. Only
/// pending writes and coalesced range deletes are submitted at commit; a
/// changed revision rejects the entire session with
/// [`IndexedDbError::Conflict`]. Dropping the session before polling commit
/// discards every change.
pub struct IndexedDbTransaction {
    pub(crate) store: IndexedDbStore,
    pub(crate) engine: AsyncFlatEngine<TxRaw>,
    pub(crate) dir_cache: RefCell<DirCache>,
    pub(crate) expected: Revision,
    #[cfg(test)]
    pub(crate) faults: FaultInjection,
}

/// Test-only failures injected at distinct commit phases.
#[cfg(test)]
#[derive(Default)]
pub(crate) struct FaultInjection {
    pub fail_conversion_of: Option<Vec<u8>>,
    pub fail_enqueue_of: Option<Vec<u8>>,
    pub fail_request_of: Option<Vec<u8>>,
    pub fail_abort: bool,
}

impl fmt::Debug for IndexedDbTransaction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("IndexedDbTransaction")
            .field("pending_len", &self.pending_len())
            .field("expected_revision", &self.expected)
            .finish()
    }
}

impl IndexedDbTransaction {
    pub(crate) fn new(store: IndexedDbStore, expected: Revision) -> Self {
        let raw = TxRaw {
            store: store.clone(),
            expected,
            buffer: WriteBuffer::default(),
        };
        Self {
            store,
            engine: AsyncFlatEngine::new(raw),
            dir_cache: RefCell::new(DirCache::default()),
            expected,
            #[cfg(test)]
            faults: FaultInjection::default(),
        }
    }

    #[cfg(test)]
    pub(crate) fn inject_faults(&mut self, faults: FaultInjection) {
        self.faults = faults;
    }

    /// Number of pending write operations (sets, point tombstones, and
    /// coalesced range deletes), including layout rows.
    pub fn pending_len(&self) -> usize {
        self.engine.raw().buffer.len()
    }

    /// Revision captured when this session opened.
    pub fn expected_revision(&self) -> Revision {
        self.expected
    }

    /// Resolves `dir` to its allocated prefix, returning `(prefix, from_cache)`.
    pub(crate) async fn resolve_prefix(
        &self,
        dir: &[&[u8]],
    ) -> Result<(Option<Vec<u8>>, bool), IndexedDbError> {
        validate_dir(dir)?;
        if let Some(prefix) = self.dir_cache.borrow().get(dir) {
            return Ok((Some(prefix), true));
        }
        let prefix = self.engine.prefix_of(dir).await.map_err(layout_error)?;
        if let Some(ref prefix) = prefix {
            self.dir_cache.borrow_mut().insert(dir, prefix.clone());
        }
        Ok((prefix, false))
    }

    /// Resolves `dir` or allocates it (and missing ancestors), updating the
    /// per-session prefix cache.
    pub(crate) async fn allocate_prefix(
        &mut self,
        dir: &[&[u8]],
    ) -> Result<Vec<u8>, IndexedDbError> {
        validate_dir(dir)?;
        if let Some(prefix) = self.dir_cache.borrow().get(dir) {
            return Ok(prefix);
        }
        let prefix = self.engine.allocate_dir(dir).await.map_err(layout_error)?;
        self.dir_cache.borrow_mut().insert(dir, prefix.clone());
        Ok(prefix)
    }

    #[cfg(test)]
    pub(crate) async fn raw_read(&self, key: &[u8]) -> Result<Option<Vec<u8>>, IndexedDbError> {
        self.engine.raw().get(key).await
    }
}

/// A read-only handle pinned to one committed database revision, created by
/// `store.reader().await`.
///
/// Opening the reader reads only `meta/revision` and retains O(1) memory.
/// Every read, existence check, bounded scan page, and directory query checks
/// that `meta/revision` still matches, returning [`IndexedDbError::Conflict`]
/// if another writer committed. Create a new reader to observe later commits.
/// Closing its connection invalidates this handle just as it does a session.
pub struct IndexedDbReader {
    pub(crate) store: IndexedDbStore,
    pub(crate) engine: AsyncFlatEngine<ReaderRaw>,
    pub(crate) dir_cache: RefCell<DirCache>,
    pub(crate) expected: Revision,
}

impl fmt::Debug for IndexedDbReader {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("IndexedDbReader")
            .field("store", &self.store)
            .field("expected_revision", &self.expected)
            .finish()
    }
}

impl IndexedDbReader {
    pub(crate) fn new(store: IndexedDbStore, expected: Revision) -> Self {
        let raw = ReaderRaw {
            store: store.clone(),
            expected,
        };
        Self {
            store,
            engine: AsyncFlatEngine::new(raw),
            dir_cache: RefCell::new(DirCache::default()),
            expected,
        }
    }

    /// Revision captured when this reader opened.
    pub fn expected_revision(&self) -> Revision {
        self.expected
    }

    /// Resolves `dir` to its allocated prefix, returning `(prefix, from_cache)`.
    pub(crate) async fn resolve_prefix(
        &self,
        dir: &[&[u8]],
    ) -> Result<(Option<Vec<u8>>, bool), IndexedDbError> {
        validate_dir(dir)?;
        if let Some(prefix) = self.dir_cache.borrow().get(dir) {
            return Ok((Some(prefix), true));
        }
        let prefix = self.engine.prefix_of(dir).await.map_err(layout_error)?;
        if let Some(ref prefix) = prefix {
            self.dir_cache.borrow_mut().insert(dir, prefix.clone());
        }
        Ok((prefix, false))
    }
}

pub(crate) fn layout_error(error: FlatError<IndexedDbError>) -> IndexedDbError {
    match error {
        FlatError::Foreign => IndexedDbError::Foreign,
        FlatError::Corrupt => IndexedDbError::Corrupt {
            detail: "directory layout is malformed".to_owned(),
        },
        FlatError::Key(error) => IndexedDbError::Key(error),
        FlatError::Engine(error) => error,
    }
}
