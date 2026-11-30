//! Lazy, paginated, revision-fenced range streams over IndexedDB.

use std::ops::Bound;

use fasm_storage::{KvPair, KvStream, bound_as_slice, flatengine::map_data_bounds};

use crate::{
    IndexedDbError, IndexedDbReader, IndexedDbStore, IndexedDbTransaction, Revision,
    overlay::{HalfOpenRange, MergeCursor, MergeStep, WriteBuffer},
    session::SCAN_PAGE_SIZE,
};

pub(crate) fn transaction_range_stream<'a>(
    tx: &'a IndexedDbTransaction,
    dir: Vec<Vec<u8>>,
    start: Bound<&'a [u8]>,
    end: Bound<&'a [u8]>,
    reverse: bool,
) -> KvStream<'a, IndexedDbError> {
    KvStream::new(async move {
        tx.store.database()?;
        let dir_refs: Vec<&[u8]> = dir.iter().map(Vec::as_slice).collect();
        let (Some(prefix), from_cache) = tx.resolve_prefix(&dir_refs).await? else {
            return Ok(None);
        };
        let Some(bounds) = map_data_bounds(&prefix, start, end) else {
            if from_cache {
                tx.store.check_revision(tx.expected).await?;
            }
            return Ok(None);
        };
        let Some(range) =
            HalfOpenRange::from_bounds(bound_as_slice(&bounds.start), bound_as_slice(&bounds.end))
        else {
            if from_cache {
                tx.store.check_revision(tx.expected).await?;
            }
            return Ok(None);
        };
        let overlay = Some(&tx.engine.raw().buffer);
        let cursor = MergeCursor::new(range, !reverse, SCAN_PAGE_SIZE, overlay);
        step_cursor(&tx.store, tx.expected, bounds.prefix.len(), cursor, overlay).await
    })
}

pub(crate) fn reader_range_stream<'a>(
    reader: &'a IndexedDbReader,
    dir: Vec<Vec<u8>>,
    start: Bound<&'a [u8]>,
    end: Bound<&'a [u8]>,
    reverse: bool,
) -> KvStream<'a, IndexedDbError> {
    KvStream::new(async move {
        reader.store.database()?;
        let dir_refs: Vec<&[u8]> = dir.iter().map(Vec::as_slice).collect();
        let (Some(prefix), from_cache) = reader.resolve_prefix(&dir_refs).await? else {
            return Ok(None);
        };
        let Some(bounds) = map_data_bounds(&prefix, start, end) else {
            if from_cache {
                reader.store.check_revision(reader.expected).await?;
            }
            return Ok(None);
        };
        let Some(range) =
            HalfOpenRange::from_bounds(bound_as_slice(&bounds.start), bound_as_slice(&bounds.end))
        else {
            if from_cache {
                reader.store.check_revision(reader.expected).await?;
            }
            return Ok(None);
        };
        let cursor = MergeCursor::new(range, !reverse, SCAN_PAGE_SIZE, None);
        step_cursor(
            &reader.store,
            reader.expected,
            bounds.prefix.len(),
            cursor,
            None,
        )
        .await
    })
}

async fn step_cursor<'a>(
    store: &'a IndexedDbStore,
    expected: Revision,
    prefix_len: usize,
    mut cursor: MergeCursor,
    overlay: Option<&'a WriteBuffer>,
) -> Result<Option<(KvPair, KvStream<'a, IndexedDbError>)>, IndexedDbError> {
    store.database()?;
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
                let stripped = KvPair {
                    key: pair.key[prefix_len..].to_vec(),
                    value: pair.value,
                };
                let rest = KvStream::new(step_cursor(store, expected, prefix_len, cursor, overlay));
                return Ok(Some((stripped, rest)));
            }
            MergeStep::Done => return Ok(None),
        }
    }
}
