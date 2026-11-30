//! Point-read I/O bounds, revision-fenced isolation, cancellation, and
//! complex overlay/commit round-trips in a real browser.

use std::{
    future::Future,
    ops::Bound,
    pin::Pin,
    task::{Context, Poll, Waker},
};

use fasm_storage::{Commit, KvDirNav, KvStore, RetryableStorageError, flatdir::ops};
use wasm_bindgen::JsValue;
use wasm_bindgen_test::wasm_bindgen_test;
use web_sys::IdbTransactionMode;

use crate::{
    IndexedDbError, IndexedDbStore,
    commit_tests::join2,
    idb::{
        KV_STORE, TransactionOutcome, bytes_to_js, dom_error,
        fixture::{await_complete, seed_root_rows, unique_name},
    },
    session::SCAN_PAGE_SIZE,
    store::Scope,
};

fn poll_once<F: Future>(future: Pin<&mut F>) -> Poll<F::Output> {
    future.poll(&mut Context::from_waker(Waker::noop()))
}

fn be_key(index: u32) -> Vec<u8> {
    index.to_be_bytes().to_vec()
}

fn assert_conflict<T>(result: Result<T, IndexedDbError>, label: &str) {
    match result {
        Err(error) => {
            assert!(
                matches!(error, IndexedDbError::Conflict),
                "{label}: expected Conflict, got {error:?}"
            );
            assert!(error.is_retryable(), "{label}: Conflict must be retryable");
        }
        Ok(_) => panic!("{label}: expected Conflict, got Ok"),
    }
}

#[wasm_bindgen_test]
async fn point_reads_and_narrow_scans_never_read_unrelated_keys() -> Result<(), IndexedDbError> {
    let name = unique_name("point-read-io-bounds");
    let store = IndexedDbStore::open(&name).await?;

    // Seed 300 keys across 3 directories (100 per directory).
    let mut seed = store.transaction().await?;
    for dir in [b"dir_a".as_slice(), b"dir_b", b"dir_c"] {
        for i in 0_u32..100 {
            seed.set(&[dir], &be_key(i), format!("v-{i}").as_bytes())
                .await?;
        }
    }
    seed.commit().await?;

    // Opening a reader or transaction performs ONLY a 1-key meta/revision read.
    store.reset_read_stats();
    let reader = store.reader().await?;
    let stats = store.read_stats();
    assert_eq!(stats.meta_reads, 1);
    assert_eq!(stats.kv_point_reads, 0);
    assert_eq!(stats.kv_key_reads, 0);
    assert_eq!(stats.kv_cursor_opens, 0);
    assert_eq!(stats.kv_cursor_rows, 0);

    let mut session = store.transaction().await?;
    let stats = store.read_stats();
    assert_eq!(stats.meta_reads, 2);
    assert_eq!(stats.kv_point_reads, 0);
    assert_eq!(stats.kv_key_reads, 0);
    assert_eq!(stats.kv_cursor_opens, 0);
    assert_eq!(stats.kv_cursor_rows, 0);

    // First point read in dir_a resolves version + anchor + dir_a + data key (4 point reads, 0 cursors).
    store.reset_read_stats();
    assert_eq!(
        reader.get(&[b"dir_a"], &be_key(42)).await?,
        Some(b"v-42".to_vec())
    );
    let stats = store.read_stats();
    assert_eq!(stats.kv_point_reads, 4);
    assert_eq!(stats.kv_cursor_opens, 0);
    assert_eq!(stats.kv_cursor_rows, 0);

    // Subsequent point read in the cached directory performs only 1 kv.get!
    store.reset_read_stats();
    assert_eq!(
        reader.get(&[b"dir_a"], &be_key(43)).await?,
        Some(b"v-43".to_vec())
    );
    let stats = store.read_stats();
    assert_eq!(stats.meta_reads, 1);
    assert_eq!(stats.kv_point_reads, 1);
    assert_eq!(stats.kv_cursor_opens, 0);
    assert_eq!(stats.kv_cursor_rows, 0);

    // Existence probe in the cached directory performs only 1 kv.getKey!
    store.reset_read_stats();
    assert!(reader.exists(&[b"dir_a"], &be_key(44)).await?);
    let stats = store.read_stats();
    assert_eq!(stats.meta_reads, 1);
    assert_eq!(stats.kv_point_reads, 0);
    assert_eq!(stats.kv_key_reads, 1);
    assert_eq!(stats.kv_cursor_opens, 0);
    assert_eq!(stats.kv_cursor_rows, 0);

    // Narrow 5-key range scan visits ONLY those 5 rows out of 300 in the DB.
    store.reset_read_stats();
    let lo = be_key(10);
    let hi = be_key(14);
    let narrow = reader
        .range(
            &[b"dir_a"],
            Bound::Included(lo.as_slice()),
            Bound::Included(hi.as_slice()),
            false,
        )
        .collect()
        .await?;
    assert_eq!(narrow.len(), 5);
    let stats = store.read_stats();
    assert_eq!(stats.kv_cursor_opens, 1);
    assert_eq!(stats.kv_cursor_rows, 5);

    // clear_range records a range tombstone without opening any kv cursor.
    store.reset_read_stats();
    session
        .clear_range(&[b"dir_a"], Bound::Unbounded, Bound::Unbounded)
        .await?;
    let stats = store.read_stats();
    assert_eq!(stats.kv_cursor_opens, 0);
    assert_eq!(stats.kv_cursor_rows, 0);

    // take(1) on a 250-key directory fetches at most one cursor page.
    let mut big = store.transaction().await?;
    for i in 0_u32..250 {
        big.set(&[b"big"], &be_key(i), b"x").await?;
    }
    big.commit().await?;

    let fresh_reader = store.reader().await?;
    assert!(fresh_reader.exists(&[b"big"], &be_key(0)).await?);
    store.reset_read_stats();
    let first = fresh_reader
        .range(&[b"big"], Bound::Unbounded, Bound::Unbounded, false)
        .take(1)
        .await?;
    assert_eq!(first.len(), 1);
    assert_eq!(first[0].key, be_key(0));
    let stats = store.read_stats();
    assert_eq!(stats.kv_cursor_opens, 1);
    assert!(stats.kv_cursor_rows <= SCAN_PAGE_SIZE);

    drop(fresh_reader);
    drop(reader);
    drop(session);
    drop(store);
    IndexedDbStore::delete(&name).await
}

#[wasm_bindgen_test]
async fn external_revision_advancement_conflicts_on_all_operations() -> Result<(), IndexedDbError> {
    let name = unique_name("revision-fence-conflict");
    let store = IndexedDbStore::open(&name).await?;
    let other = IndexedDbStore::open(&name).await?;

    // Seed enough rows in dir_a to require multiple cursor pages (> SCAN_PAGE_SIZE).
    let row_count = (SCAN_PAGE_SIZE as u32) + 20;
    let mut seed = store.transaction().await?;
    for i in 0..row_count {
        seed.set(&[b"old"], &be_key(i), b"before").await?;
    }
    seed.set(&[b"other_dir"], b"k", b"v").await?;
    seed.commit().await?;

    let reader = store.reader().await?;
    let tx_read = store.transaction().await?;
    let mut tx_clear = store.transaction().await?;
    let mut tx_nav = store.transaction().await?;
    let mut tx_commit = store.transaction().await?;

    // Warm the per-handle directory cache on handles before the concurrent commit.
    assert_eq!(
        reader.get(&[b"old"], &be_key(0)).await?,
        Some(b"before".to_vec())
    );
    assert_eq!(
        tx_read.get(&[b"old"], &be_key(0)).await?,
        Some(b"before".to_vec())
    );
    assert!(tx_clear.dir_exists(&[b"old"]).await?);
    assert!(tx_nav.dir_exists(&[b"old"]).await?);
    tx_commit.set(&[b"old"], b"local", b"v").await?;

    // Start a multi-page scan and consume the first row (page 1 is fetched at rev 1).
    let (first, rest) = reader
        .range(&[b"old"], Bound::Unbounded, Bound::Unbounded, false)
        .next()
        .await?
        .expect("seeded first row");
    assert_eq!(first.key, be_key(0));

    // Another connection commits, advancing the revision from 1 to 2.
    let mut writer = other.transaction().await?;
    writer.remove_dir(&[b"old"]).await?;
    writer.set(&[b"new"], b"c", b"after").await?;
    writer.commit().await?;

    // Reader operations must all fail closed with Conflict.
    assert_conflict(reader.get(&[b"old"], &be_key(1)).await, "reader.get");
    assert_conflict(reader.exists(&[b"old"], &be_key(1)).await, "reader.exists");
    assert_conflict(
        reader.dir_exists(&[b"old"]).await,
        "reader.dir_exists(cached)",
    );
    assert_conflict(
        reader.dir_exists(&[b"missing"]).await,
        "reader.dir_exists(missing)",
    );
    assert_conflict(reader.list_dirs(&[]).await, "reader.list_dirs");
    assert_conflict(
        reader
            .range(&[b"old"], Bound::Unbounded, Bound::Unbounded, true)
            .next()
            .await,
        "reader.range(new)",
    );
    assert_conflict(
        reader
            .range(
                &[b"old"],
                Bound::Included(b"z"),
                Bound::Included(b"a"),
                false,
            )
            .next()
            .await,
        "reader.range(empty)",
    );
    assert_conflict(
        fasm_storage::AsyncRawKv::scan(
            reader.engine.raw(),
            Bound::Included(b"z"),
            Bound::Included(b"a"),
            true,
            None,
        )
        .await,
        "reader.raw.scan(empty)",
    );
    // Draining the multi-page continuation hits page 2 and must fail with Conflict
    // rather than mixing rows from revision 1 and revision 2.
    assert_conflict(rest.collect().await, "reader.range(page 2)");

    // Transaction read, range, clear_range, directory nav, and commit must all conflict.
    assert_conflict(tx_read.get(&[b"old"], &be_key(1)).await, "tx.get");
    assert_conflict(tx_read.exists(&[b"old"], &be_key(1)).await, "tx.exists");
    assert_conflict(
        tx_read
            .range(&[b"old"], Bound::Unbounded, Bound::Unbounded, false)
            .next()
            .await,
        "tx.range",
    );
    assert_conflict(
        tx_clear
            .clear_range(&[b"old"], Bound::Unbounded, Bound::Unbounded)
            .await,
        "tx.clear_range(cached)",
    );
    assert_conflict(tx_nav.dir_exists(&[b"old"]).await, "tx.dir_exists(cached)");
    assert_conflict(tx_nav.list_dirs(&[]).await, "tx.list_dirs");
    assert_conflict(tx_nav.remove_dir(&[b"other_dir"]).await, "tx.remove_dir");
    assert_conflict(tx_commit.commit().await, "tx.commit");

    // A fresh reader observes the committed revision and validates cleanly.
    let fresh = store.reader().await?;
    assert_eq!(fresh.expected_revision().get(), 2);
    assert_eq!(
        fresh.list_dirs(&[]).await?,
        vec![b"new".to_vec(), b"other_dir".to_vec()]
    );
    ops::validate_async(fresh.engine.raw())
        .await
        .expect("persisted removal keeps a valid layout");

    drop(reader);
    drop(tx_read);
    drop(tx_clear);
    drop(tx_nav);
    drop(fresh);
    drop(store);
    drop(other);
    IndexedDbStore::delete(&name).await
}

#[wasm_bindgen_test]
async fn open_race_with_commit_never_mixes_revisions() -> Result<(), IndexedDbError> {
    for open_first in [true, false] {
        let name = unique_name("open-commit-race");
        let store = IndexedDbStore::open(&name).await?;
        let other = IndexedDbStore::open(&name).await?;
        let rows: Vec<_> = (0_u32..300)
            .map(|i| (be_key(i), b"before".to_vec()))
            .collect();
        let refs: Vec<_> = rows
            .iter()
            .map(|(k, v)| (k.as_slice(), v.as_slice()))
            .collect();
        seed_root_rows(&store, &refs).await?;

        let mut writer = other.transaction().await?;
        for (key, _) in &rows {
            writer.set(&[], key, b"after").await?;
        }
        let mut open = Box::pin(store.transaction());
        let mut commit = Box::pin(writer.commit());
        if open_first {
            assert!(poll_once(open.as_mut()).is_pending());
            assert!(poll_once(commit.as_mut()).is_pending());
        } else {
            assert!(poll_once(commit.as_mut()).is_pending());
            assert!(poll_once(open.as_mut()).is_pending());
        }
        let (opened, committed) = join2(open, commit).await;
        committed?;
        let opened = opened?;

        if opened.expected_revision().get() == 0 {
            // Revision advanced to 1: reads and commit must reject with Conflict
            // rather than exposing revision-1 rows under revision 0.
            assert_conflict(
                opened
                    .range(&[], Bound::Unbounded, Bound::Unbounded, false)
                    .collect()
                    .await,
                "stale raced range",
            );
            assert_conflict(opened.commit().await, "stale raced commit");
        } else {
            assert_eq!(opened.expected_revision().get(), 1);
            let actual = opened
                .range(&[], Bound::Unbounded, Bound::Unbounded, false)
                .collect()
                .await?;
            assert_eq!(actual.len(), 300);
            assert!(actual.iter().all(|p| p.value == b"after"));
            opened.commit().await?;
        }

        drop(store);
        drop(other);
        IndexedDbStore::delete(&name).await?;
    }
    Ok(())
}

#[wasm_bindgen_test]
async fn dropped_open_transaction_future_does_not_write_or_block_later_commits()
-> Result<(), IndexedDbError> {
    let name = unique_name("drop-open-tx");
    let store = IndexedDbStore::open(&name).await?;
    seed_root_rows(&store, &[(b"a", b"old")]).await?;
    let mut open = Box::pin(store.transaction());
    assert!(poll_once(open.as_mut()).is_pending());
    drop(open);

    let mut next = store.transaction().await?;
    assert_eq!(next.expected_revision().get(), 0);
    assert_eq!(next.get(&[], b"a").await?, Some(b"old".to_vec()));
    next.set(&[], b"a", b"new").await?;
    next.commit().await?;
    assert_eq!(
        store.reader().await?.get(&[], b"a").await?,
        Some(b"new".to_vec())
    );
    drop(store);
    IndexedDbStore::delete(&name).await
}

#[wasm_bindgen_test]
async fn corrupt_binary_rows_fail_on_point_read_and_scan() -> Result<(), IndexedDbError> {
    // Non-binary value on a valid data key fails point read with Corrupt.
    {
        let name = unique_name("corrupt-value-point-read");
        let store = IndexedDbStore::open(&name).await?;
        let mut seed = store.transaction().await?;
        seed.set(&[], b"k", b"good").await?;
        let prefix = seed.engine.prefix_of(&[]).await.unwrap().unwrap();
        seed.commit().await?;

        let mut raw_key = prefix;
        raw_key.extend_from_slice(b"k");
        let tx = store.begin(IdbTransactionMode::Readwrite, Scope::Kv)?;
        let outcome = TransactionOutcome::new(tx.clone());
        let kv = tx.object_store(KV_STORE).map_err(|v| dom_error(&v))?;
        kv.put_with_key(&JsValue::from_str("not binary"), &bytes_to_js(&raw_key))
            .map_err(|v| dom_error(&v))?;
        await_complete(outcome).await?;

        let reader = store.reader().await?;
        assert!(matches!(
            reader.get(&[], b"k").await,
            Err(IndexedDbError::Corrupt { .. })
        ));
        assert!(matches!(
            reader
                .range(&[], Bound::Unbounded, Bound::Unbounded, false)
                .collect()
                .await,
            Err(IndexedDbError::Corrupt { .. })
        ));
        drop(reader);
        drop(store);
        IndexedDbStore::delete(&name).await?;
    }

    // Non-binary key in kv fails an unbounded raw scan with Corrupt.
    {
        let name = unique_name("corrupt-key-scan");
        let store = IndexedDbStore::open(&name).await?;
        let tx = store.begin(IdbTransactionMode::Readwrite, Scope::Kv)?;
        let outcome = TransactionOutcome::new(tx.clone());
        let kv = tx.object_store(KV_STORE).map_err(|v| dom_error(&v))?;
        kv.put_with_key(&bytes_to_js(b"value"), &JsValue::from_str("not binary"))
            .map_err(|v| dom_error(&v))?;
        await_complete(outcome).await?;

        let reader = store.reader().await?;
        assert!(matches!(
            ops::validate_async(reader.engine.raw()).await,
            Err(fasm_storage::FlatError::Engine(
                IndexedDbError::Corrupt { .. }
            ))
        ));
        drop(reader);
        drop(store);
        IndexedDbStore::delete(&name).await?;
    }
    Ok(())
}

#[wasm_bindgen_test]
async fn interleaved_sets_deletes_clear_ranges_and_dir_recreate_round_trip()
-> Result<(), IndexedDbError> {
    let name = unique_name("interleaved-overlay-commit");
    let store = IndexedDbStore::open(&name).await?;

    // Initial committed state across two directories.
    let mut seed = store.transaction().await?;
    for k in [b"a", b"b", b"c", b"d", b"e", b"f"] {
        seed.set(&[b"work"], k, k).await?;
    }
    seed.set(&[b"ephemeral", b"child"], b"old", b"gone").await?;
    seed.commit().await?;

    // Complex interleaved mutations in a single session.
    let mut tx = store.transaction().await?;
    // Warm caches for both directories.
    assert_eq!(tx.get(&[b"work"], b"a").await?, Some(b"a".to_vec()));
    assert_eq!(
        tx.get(&[b"ephemeral", b"child"], b"old").await?,
        Some(b"gone".to_vec())
    );

    tx.set(&[b"work"], b"b", b"b-new").await?;
    tx.clear_range(&[b"work"], Bound::Included(b"b"), Bound::Excluded(b"e"))
        .await?;
    tx.set(&[b"work"], b"c", b"c-reborn").await?;
    tx.set(&[b"work"], b"c2", b"c2-added").await?;
    tx.delete(&[b"work"], b"c2").await?;
    tx.delete(&[b"work"], b"f").await?;
    tx.set(&[b"work"], b"g", b"g-added").await?;

    // Remove and recreate a cached directory subtree within the same transaction.
    assert!(tx.remove_dir(&[b"ephemeral"]).await?);
    assert!(!tx.dir_exists(&[b"ephemeral"]).await?);
    assert!(!tx.dir_exists(&[b"ephemeral", b"child"]).await?);
    assert_eq!(tx.get(&[b"ephemeral", b"child"], b"old").await?, None);
    tx.set(&[b"ephemeral", b"child"], b"fresh", b"alive")
        .await?;

    let expected_forward = vec![
        (b"a".to_vec(), b"a".to_vec()),
        (b"c".to_vec(), b"c-reborn".to_vec()),
        (b"e".to_vec(), b"e".to_vec()),
        (b"g".to_vec(), b"g-added".to_vec()),
    ];
    let mut expected_reverse = expected_forward.clone();
    expected_reverse.reverse();

    // Verify in-session reads and scans in both directions before commit.
    let fwd: Vec<_> = tx
        .range(&[b"work"], Bound::Unbounded, Bound::Unbounded, false)
        .collect()
        .await?
        .into_iter()
        .map(|p| (p.key, p.value))
        .collect();
    let rev: Vec<_> = tx
        .range(&[b"work"], Bound::Unbounded, Bound::Unbounded, true)
        .collect()
        .await?
        .into_iter()
        .map(|p| (p.key, p.value))
        .collect();
    assert_eq!(fwd, expected_forward);
    assert_eq!(rev, expected_reverse);

    tx.commit().await?;

    // Verify persisted state from a fresh reader.
    let reader = store.reader().await?;
    let persisted_fwd: Vec<_> = reader
        .range(&[b"work"], Bound::Unbounded, Bound::Unbounded, false)
        .collect()
        .await?
        .into_iter()
        .map(|p| (p.key, p.value))
        .collect();
    let persisted_rev: Vec<_> = reader
        .range(&[b"work"], Bound::Unbounded, Bound::Unbounded, true)
        .collect()
        .await?
        .into_iter()
        .map(|p| (p.key, p.value))
        .collect();
    assert_eq!(persisted_fwd, expected_forward);
    assert_eq!(persisted_rev, expected_reverse);
    assert_eq!(reader.get(&[b"ephemeral", b"child"], b"old").await?, None);
    assert_eq!(
        reader.get(&[b"ephemeral", b"child"], b"fresh").await?,
        Some(b"alive".to_vec())
    );
    ops::validate_async(reader.engine.raw())
        .await
        .expect("committed layout validates");

    drop(reader);
    drop(store);
    IndexedDbStore::delete(&name).await
}
