//! Transaction write overlay, half-open range arithmetic, directory prefix
//! cache, and pure paginated merge cursor.
//!
//! Every session mutation is represented without loading committed rows into
//! memory:
//! - `cleared_ranges`: sorted, disjoint, non-adjacent half-open byte intervals
//!   masking committed base keys (`IDBObjectStore::delete(IDBKeyRange)` at
//!   commit).
//! - `entries`: per-key puts (`Some(value)`) and point tombstones (`None`)
//!   applied on top of `(base \ cleared_ranges)`.
//!
//! Because IndexedDB executes queued requests in FIFO order inside a single
//! readwrite transaction, applying `cleared_ranges` first and `entries` second
//! reproduces the exact visible state of any interleaved sequence of `insert`,
//! `delete`, and `clear_range` operations.

use std::{
    cmp::Ordering,
    collections::{BTreeMap, VecDeque},
    ops::Bound,
};

use fasm_storage::KvPair;

/// A non-empty half-open byte-key interval `[start, end)`, where `end: None`
/// means unbounded above.
///
/// Invariant: when `end` is `Some(ref upper)`, `start < *upper`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct HalfOpenRange {
    pub(crate) start: Vec<u8>,
    pub(crate) end: Option<Vec<u8>>,
}

impl HalfOpenRange {
    /// Normalizes any Rust bound pair over byte slices into a canonical
    /// half-open interval, returning `None` when the bounds name no keys.
    ///
    /// For lexicographically ordered byte strings, `k ‖ [0x00]` is the exact
    /// immediate successor of `k`, so:
    /// - `Bound::Excluded(k)` as a lower bound equals `Bound::Included(k ‖ [0x00])`.
    /// - `Bound::Included(k)` as an upper bound equals `Bound::Excluded(k ‖ [0x00])`.
    /// - `Bound::Unbounded` as a lower bound equals `Bound::Included(&[])`.
    pub(crate) fn from_bounds(start: Bound<&[u8]>, end: Bound<&[u8]>) -> Option<Self> {
        let start = match start {
            Bound::Unbounded => Vec::new(),
            Bound::Included(bytes) => bytes.to_vec(),
            Bound::Excluded(bytes) => immediate_successor(bytes),
        };
        let end = match end {
            Bound::Unbounded => None,
            Bound::Excluded(bytes) => Some(bytes.to_vec()),
            Bound::Included(bytes) => Some(immediate_successor(bytes)),
        };
        if let Some(ref upper) = end
            && start >= *upper
        {
            return None;
        }
        Some(Self { start, end })
    }

    /// Reports whether `key` falls within `[self.start, self.end)`.
    pub(crate) fn contains(&self, key: &[u8]) -> bool {
        key >= self.start.as_slice() && self.end.as_deref().is_none_or(|upper| key < upper)
    }

    /// Borrows this interval as `(Bound<&[u8]>, Bound<&[u8]>)`.
    ///
    /// An empty `start` maps to `Bound::Unbounded` because `[]` is the minimum
    /// binary key; using an unbounded lower side lets raw scans such as layout
    /// validation surface corrupt non-binary keys instead of silently skipping
    /// them.
    #[cfg(any(test, all(target_arch = "wasm32", target_os = "unknown")))]
    pub(crate) fn as_bounds(&self) -> (Bound<&[u8]>, Bound<&[u8]>) {
        let start = if self.start.is_empty() {
            Bound::Unbounded
        } else {
            Bound::Included(self.start.as_slice())
        };
        let end = match &self.end {
            Some(upper) => Bound::Excluded(upper.as_slice()),
            None => Bound::Unbounded,
        };
        (start, end)
    }

    /// Narrows this interval to keys strictly greater than `key`, for forward
    /// pagination resumes.
    pub(crate) fn narrow_after(&self, key: &[u8]) -> Option<Self> {
        let next_start = immediate_successor(key);
        let start = if next_start > self.start {
            next_start
        } else {
            self.start.clone()
        };
        if let Some(ref upper) = self.end
            && start >= *upper
        {
            return None;
        }
        Some(Self {
            start,
            end: self.end.clone(),
        })
    }

    /// Narrows this interval to keys strictly less than `key`, for reverse
    /// pagination resumes.
    pub(crate) fn narrow_before(&self, key: &[u8]) -> Option<Self> {
        let end = match &self.end {
            Some(upper) if upper.as_slice() <= key => upper.clone(),
            _ => key.to_vec(),
        };
        if self.start >= end {
            return None;
        }
        Some(Self {
            start: self.start.clone(),
            end: Some(end),
        })
    }
}

fn immediate_successor(bytes: &[u8]) -> Vec<u8> {
    let mut next = Vec::with_capacity(bytes.len() + 1);
    next.extend_from_slice(bytes);
    next.push(0x00);
    next
}

fn cmp_end(left: &Option<Vec<u8>>, right: &Option<Vec<u8>>) -> Ordering {
    match (left, right) {
        (None, None) => Ordering::Equal,
        (None, Some(_)) => Ordering::Greater,
        (Some(_), None) => Ordering::Less,
        (Some(a), Some(b)) => a.cmp(b),
    }
}

fn max_end(left: Option<Vec<u8>>, right: Option<Vec<u8>>) -> Option<Vec<u8>> {
    if cmp_end(&left, &right) == Ordering::Less {
        right
    } else {
        left
    }
}

/// Result of consulting a transaction's local write overlay for a single key.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum OverlayLookup {
    /// The transaction set this key to a pending value.
    Present(Vec<u8>),
    /// The transaction deleted this key via point delete or range clear.
    Deleted,
    /// The transaction did not touch this key; read from IndexedDB.
    PassThrough,
}

/// One ordered raw mutation emitted when committing a [`WriteBuffer`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum WriteOp {
    /// Delete every committed row in this half-open range.
    ClearRange(HalfOpenRange),
    /// Insert or overwrite one row.
    Put { key: Vec<u8>, value: Vec<u8> },
    /// Delete one row.
    Delete { key: Vec<u8> },
}

/// Pending sets, point tombstones, and coalesced range deletes for one session.
#[derive(Default)]
pub(crate) struct WriteBuffer {
    /// Sorted, strictly disjoint, non-adjacent cleared base intervals.
    cleared_ranges: Vec<HalfOpenRange>,
    /// Per-key overrides applied on top of `(base \ cleared_ranges)`.
    entries: BTreeMap<Vec<u8>, Option<Vec<u8>>>,
}

impl WriteBuffer {
    pub(crate) fn is_empty(&self) -> bool {
        self.cleared_ranges.is_empty() && self.entries.is_empty()
    }

    pub(crate) fn len(&self) -> usize {
        self.cleared_ranges.len() + self.entries.len()
    }

    pub(crate) fn has_entry(&self, key: &[u8]) -> bool {
        self.entries.contains_key(key)
    }

    /// Reports whether `key` falls inside any cleared base interval.
    pub(crate) fn is_cleared(&self, key: &[u8]) -> bool {
        let idx = self
            .cleared_ranges
            .partition_point(|range| range.start.as_slice() <= key);
        if idx == 0 {
            return false;
        }
        self.cleared_ranges[idx - 1].contains(key)
    }

    /// Resolves `key` against this session's buffered writes without I/O.
    pub(crate) fn lookup(&self, key: &[u8]) -> OverlayLookup {
        if let Some(entry) = self.entries.get(key) {
            return match entry {
                Some(value) => OverlayLookup::Present(value.clone()),
                None => OverlayLookup::Deleted,
            };
        }
        if self.is_cleared(key) {
            OverlayLookup::Deleted
        } else {
            OverlayLookup::PassThrough
        }
    }

    pub(crate) fn insert(&mut self, key: &[u8], value: &[u8]) {
        self.entries.insert(key.to_vec(), Some(value.to_vec()));
    }

    pub(crate) fn delete(&mut self, key: &[u8]) {
        if self.is_cleared(key) {
            // The base row is already masked by a cleared range; dropping any
            // re-inserted entry returns it to the deleted state cleanly.
            self.entries.remove(key);
        } else {
            self.entries.insert(key.to_vec(), None);
        }
    }

    pub(crate) fn clear_range(&mut self, start: Bound<&[u8]>, end: Bound<&[u8]>) {
        let Some(range) = HalfOpenRange::from_bounds(start, end) else {
            return;
        };

        // Drop all per-key overrides inside `[range.start, range.end)`.
        let removed: Vec<Vec<u8>> = {
            let lo = Bound::Included(range.start.as_slice());
            let hi = match &range.end {
                Some(upper) => Bound::Excluded(upper.as_slice()),
                None => Bound::Unbounded,
            };
            self.entries
                .range::<[u8], _>((lo, hi))
                .map(|(key, _)| key.clone())
                .collect()
        };
        for key in removed {
            self.entries.remove(&key);
        }

        // Union `range` into `cleared_ranges`, coalescing overlapping or
        // adjacent intervals so the invariant stays canonical.
        self.insert_cleared_interval(range);
    }

    fn insert_cleared_interval(&mut self, new_range: HalfOpenRange) {
        let mut merged = Vec::with_capacity(self.cleared_ranges.len() + 1);
        let mut pending = Some(new_range);

        for existing in self.cleared_ranges.drain(..) {
            let Some(current) = pending.take() else {
                merged.push(existing);
                continue;
            };

            let existing_before_current = existing
                .end
                .as_deref()
                .is_some_and(|upper| upper < current.start.as_slice());
            if existing_before_current {
                merged.push(existing);
                pending = Some(current);
                continue;
            }

            let current_before_existing = current
                .end
                .as_deref()
                .is_some_and(|upper| upper < existing.start.as_slice());
            if current_before_existing {
                merged.push(current);
                merged.push(existing);
                continue;
            }

            // Overlapping or adjacent: merge into `pending`.
            let start = if existing.start <= current.start {
                existing.start
            } else {
                current.start
            };
            let end = max_end(existing.end, current.end);
            pending = Some(HalfOpenRange { start, end });
        }

        if let Some(current) = pending {
            merged.push(current);
        }
        self.cleared_ranges = merged;
    }

    /// Returns the sorted, disjoint sub-intervals of `query` not covered by
    /// `cleared_ranges`.
    pub(crate) fn subtract_cleared(&self, query: &HalfOpenRange) -> Vec<HalfOpenRange> {
        let mut remaining = Vec::new();
        let mut cursor = query.start.clone();

        for cleared in &self.cleared_ranges {
            // Skip cleared intervals strictly below `cursor`.
            if cleared
                .end
                .as_deref()
                .is_some_and(|upper| upper <= cursor.as_slice())
            {
                continue;
            }
            // Stop once cleared intervals start at or beyond `query.end`.
            if query
                .end
                .as_deref()
                .is_some_and(|upper| cleared.start.as_slice() >= upper)
            {
                break;
            }
            // Emit the uncovered prefix `[cursor, cleared.start)`.
            if cleared.start > cursor {
                remaining.push(HalfOpenRange {
                    start: cursor,
                    end: Some(cleared.start.clone()),
                });
            }
            match &cleared.end {
                None => return remaining,
                Some(upper) => {
                    if query
                        .end
                        .as_deref()
                        .is_some_and(|q_end| upper.as_slice() >= q_end)
                    {
                        return remaining;
                    }
                    cursor = upper.clone();
                }
            }
        }

        if query
            .end
            .as_deref()
            .is_none_or(|q_end| cursor.as_slice() < q_end)
        {
            remaining.push(HalfOpenRange {
                start: cursor,
                end: query.end.clone(),
            });
        }
        remaining
    }

    /// Collects all buffered `Some(value)` entries within `query`, ordered in
    /// the requested scan direction.
    pub(crate) fn overlay_sets_in(&self, query: &HalfOpenRange, forward: bool) -> VecDeque<KvPair> {
        let lo = Bound::Included(query.start.as_slice());
        let hi = match &query.end {
            Some(upper) => Bound::Excluded(upper.as_slice()),
            None => Bound::Unbounded,
        };
        let iter = self
            .entries
            .range::<[u8], _>((lo, hi))
            .filter_map(|(key, value)| {
                value.as_ref().map(|value| KvPair {
                    key: key.clone(),
                    value: value.clone(),
                })
            });
        if forward {
            iter.collect()
        } else {
            iter.rev().collect()
        }
    }

    /// Drains all pending operations in canonical commit order: range deletes
    /// first, then per-key puts and deletes in deterministic raw-key order.
    pub(crate) fn drain_ops(self) -> Vec<WriteOp> {
        let mut ops = Vec::with_capacity(self.cleared_ranges.len() + self.entries.len());
        for range in self.cleared_ranges {
            ops.push(WriteOp::ClearRange(range));
        }
        for (key, value) in self.entries {
            match value {
                Some(value) => ops.push(WriteOp::Put { key, value }),
                None => ops.push(WriteOp::Delete { key }),
            }
        }
        ops
    }
}

/// Per-handle cache of verified directory prefixes at one fixed revision.
///
/// Only positive lookups (existing directories whose layout version has been
/// verified) are stored. Missing directories are never cached so probes of
/// missing paths continue to validate the revision fence against IndexedDB.
#[derive(Default)]
pub(crate) struct DirCache {
    prefixes: BTreeMap<Vec<Vec<u8>>, Vec<u8>>,
}

impl DirCache {
    pub(crate) fn get(&self, dir: &[&[u8]]) -> Option<Vec<u8>> {
        self.prefixes.get(&owned_dir(dir)).cloned()
    }

    pub(crate) fn insert(&mut self, dir: &[&[u8]], prefix: Vec<u8>) {
        self.prefixes.insert(owned_dir(dir), prefix);
    }

    /// Invalidates `dir` and every cached descendant path beneath it.
    pub(crate) fn remove_subtree(&mut self, dir: &[&[u8]]) {
        let prefix = owned_dir(dir);
        self.prefixes.retain(|path, _| !path.starts_with(&prefix));
    }
}

fn owned_dir(dir: &[&[u8]]) -> Vec<Vec<u8>> {
    dir.iter().map(|segment| segment.to_vec()).collect()
}

/// Next action requested by [`MergeCursor`].
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum MergeStep {
    /// Verify the revision fence when no base range scan is needed.
    CheckFence,
    /// Fetch one bounded, revision-fenced cursor page from IndexedDB.
    FetchPage {
        range: HalfOpenRange,
        forward: bool,
        page_size: usize,
    },
    /// Emit the next merged key-value pair in scan order.
    Yield(KvPair),
    /// The scan is exhausted.
    Done,
}

/// Pure two-way merge state machine combining paginated base scans with an
/// optional [`WriteBuffer`] overlay.
pub(crate) struct MergeCursor {
    forward: bool,
    page_size: usize,
    fence_checked: bool,
    base_ranges: VecDeque<HalfOpenRange>,
    current_base_range: Option<HalfOpenRange>,
    base_page: VecDeque<KvPair>,
    overlay_sets: VecDeque<KvPair>,
}

impl MergeCursor {
    pub(crate) fn new(
        query: HalfOpenRange,
        forward: bool,
        page_size: usize,
        overlay: Option<&WriteBuffer>,
    ) -> Self {
        let page_size = page_size.max(1);
        let mut base_ranges = match overlay {
            Some(buffer) => buffer.subtract_cleared(&query),
            None => vec![query.clone()],
        };
        if !forward {
            base_ranges.reverse();
        }
        let overlay_sets = match overlay {
            Some(buffer) => buffer.overlay_sets_in(&query, forward),
            None => VecDeque::new(),
        };
        Self {
            forward,
            page_size,
            fence_checked: false,
            base_ranges: base_ranges.into(),
            current_base_range: None,
            base_page: VecDeque::new(),
            overlay_sets,
        }
    }

    /// Records that the caller validated the revision fence directly.
    pub(crate) fn mark_fence_checked(&mut self) {
        self.fence_checked = true;
    }

    /// Feeds one fetched base cursor page into the merge cursor, narrowing the
    /// active range past the last raw base key and dropping keys shadowed by
    /// `overlay`.
    pub(crate) fn push_base_page(
        &mut self,
        rows: Vec<KvPair>,
        exhausted: bool,
        overlay: Option<&WriteBuffer>,
    ) {
        self.fence_checked = true;
        if exhausted || rows.is_empty() {
            self.current_base_range = None;
        } else if let Some(last) = rows.last() {
            self.current_base_range = self.current_base_range.as_ref().and_then(|range| {
                if self.forward {
                    range.narrow_after(&last.key)
                } else {
                    range.narrow_before(&last.key)
                }
            });
        }
        for row in rows {
            if !overlay.is_some_and(|buffer| buffer.has_entry(&row.key)) {
                self.base_page.push_back(row);
            }
        }
    }

    /// Advances the merge state machine to the next required I/O or output row.
    pub(crate) fn step(&mut self) -> MergeStep {
        if self.base_page.is_empty() {
            if self.current_base_range.is_none() {
                self.current_base_range = self.base_ranges.pop_front();
            }
            if let Some(range) = self.current_base_range.clone() {
                return MergeStep::FetchPage {
                    range,
                    forward: self.forward,
                    page_size: self.page_size,
                };
            }
            if !self.fence_checked {
                return MergeStep::CheckFence;
            }
        }

        match (self.base_page.front(), self.overlay_sets.front()) {
            (Some(base), Some(overlay)) => {
                let pick_base = if self.forward {
                    base.key < overlay.key
                } else {
                    base.key > overlay.key
                };
                if pick_base {
                    MergeStep::Yield(self.base_page.pop_front().expect("base front was Some"))
                } else {
                    MergeStep::Yield(
                        self.overlay_sets
                            .pop_front()
                            .expect("overlay front was Some"),
                    )
                }
            }
            (Some(_), None) => {
                MergeStep::Yield(self.base_page.pop_front().expect("base front was Some"))
            }
            (None, Some(_)) => MergeStep::Yield(
                self.overlay_sets
                    .pop_front()
                    .expect("overlay front was Some"),
            ),
            (None, None) => MergeStep::Done,
        }
    }
}

#[cfg(all(test, not(all(target_arch = "wasm32", target_os = "unknown"))))]
mod tests {
    use super::*;
    use proptest::{
        collection::{btree_map, vec},
        prelude::*,
    };

    fn bound_contains(key: &[u8], start: Bound<&[u8]>, end: Bound<&[u8]>) -> bool {
        let above = match start {
            Bound::Unbounded => true,
            Bound::Included(s) => key >= s,
            Bound::Excluded(s) => key > s,
        };
        let below = match end {
            Bound::Unbounded => true,
            Bound::Included(e) => key <= e,
            Bound::Excluded(e) => key < e,
        };
        above && below
    }

    struct ScanReport {
        rows: Vec<(Vec<u8>, Vec<u8>)>,
        base_rows_read: usize,
        fence_checked: bool,
    }

    fn run_merge_scan(
        base: &BTreeMap<Vec<u8>, Vec<u8>>,
        buffer: &WriteBuffer,
        start: Bound<&[u8]>,
        end: Bound<&[u8]>,
        forward: bool,
        page_size: usize,
    ) -> ScanReport {
        let Some(query) = HalfOpenRange::from_bounds(start, end) else {
            return ScanReport {
                rows: Vec::new(),
                base_rows_read: 0,
                fence_checked: false,
            };
        };
        let mut cursor = MergeCursor::new(query, forward, page_size, Some(buffer));
        let mut out = Vec::new();
        let mut base_rows_read = 0usize;
        let mut fence_checked = false;

        loop {
            match cursor.step() {
                MergeStep::CheckFence => {
                    fence_checked = true;
                    cursor.mark_fence_checked();
                }
                MergeStep::FetchPage {
                    range,
                    forward,
                    page_size,
                } => {
                    fence_checked = true;
                    let (lo, hi) = range.as_bounds();
                    let all_in_range: Vec<KvPair> = if forward {
                        base.range::<[u8], _>((lo, hi))
                            .map(|(k, v)| KvPair {
                                key: k.clone(),
                                value: v.clone(),
                            })
                            .collect()
                    } else {
                        base.range::<[u8], _>((lo, hi))
                            .rev()
                            .map(|(k, v)| KvPair {
                                key: k.clone(),
                                value: v.clone(),
                            })
                            .collect()
                    };
                    // Every fetched base row must NOT lie inside a cleared range.
                    for row in &all_in_range {
                        assert!(
                            !buffer.is_cleared(&row.key),
                            "base fetch touched cleared key {:?}",
                            row.key
                        );
                    }
                    let exhausted = all_in_range.len() < page_size;
                    let page: Vec<KvPair> = all_in_range.into_iter().take(page_size).collect();
                    base_rows_read += page.len();
                    cursor.push_base_page(page, exhausted, Some(buffer));
                }
                MergeStep::Yield(pair) => out.push((pair.key, pair.value)),
                MergeStep::Done => break,
            }
        }
        ScanReport {
            rows: out,
            base_rows_read,
            fence_checked,
        }
    }

    fn replay_ops(
        base: &BTreeMap<Vec<u8>, Vec<u8>>,
        ops: Vec<WriteOp>,
    ) -> BTreeMap<Vec<u8>, Vec<u8>> {
        let mut map = base.clone();
        for op in ops {
            match op {
                WriteOp::ClearRange(range) => {
                    map.retain(|k, _| !range.contains(k));
                }
                WriteOp::Put { key, value } => {
                    map.insert(key, value);
                }
                WriteOp::Delete { key } => {
                    map.remove(&key);
                }
            }
        }
        map
    }

    fn arb_bound() -> impl Strategy<Value = Bound<Vec<u8>>> {
        prop_oneof![
            Just(Bound::Unbounded),
            vec(any::<u8>(), 0..4).prop_map(Bound::Included),
            vec(any::<u8>(), 0..4).prop_map(Bound::Excluded),
        ]
    }

    fn as_slice_bound(bound: &Bound<Vec<u8>>) -> Bound<&[u8]> {
        match bound {
            Bound::Unbounded => Bound::Unbounded,
            Bound::Included(v) => Bound::Included(v.as_slice()),
            Bound::Excluded(v) => Bound::Excluded(v.as_slice()),
        }
    }

    #[test]
    fn half_open_range_boundary_edge_cases() {
        // Immediate-successor gaps contain no byte keys at all.
        assert_eq!(
            HalfOpenRange::from_bounds(Bound::Excluded(b"a"), Bound::Excluded(b"a\x00")),
            None
        );
        assert_eq!(
            HalfOpenRange::from_bounds(Bound::Excluded(&[]), Bound::Excluded(&[0x00])),
            None
        );
        // Nothing sorts strictly below the empty byte slice.
        assert_eq!(
            HalfOpenRange::from_bounds(Bound::Unbounded, Bound::Excluded(&[])),
            None
        );

        let full = HalfOpenRange::from_bounds(Bound::Unbounded, Bound::Unbounded).unwrap();
        assert_eq!(full.as_bounds(), (Bound::Unbounded, Bound::Unbounded));
        assert_eq!(
            full.narrow_after(&[]),
            Some(HalfOpenRange {
                start: vec![0x00],
                end: None,
            })
        );
        assert_eq!(full.narrow_before(&[]), None);

        let upper_only =
            HalfOpenRange::from_bounds(Bound::Unbounded, Bound::Excluded(&[0xFE, 0x00])).unwrap();
        assert_eq!(
            upper_only.as_bounds(),
            (Bound::Unbounded, Bound::Excluded([0xFE, 0x00].as_slice()))
        );
        let non_empty_start =
            HalfOpenRange::from_bounds(Bound::Included(b"a"), Bound::Excluded(b"z")).unwrap();
        assert_eq!(
            non_empty_start.as_bounds(),
            (
                Bound::Included(b"a".as_slice()),
                Bound::Excluded(b"z".as_slice())
            )
        );
    }

    #[test]
    fn dir_cache_invalidates_only_removed_subtree() {
        let mut cache = DirCache::default();
        cache.insert(&[], vec![1]);
        cache.insert(&[b"a"], vec![2]);
        cache.insert(&[b"a", b"b"], vec![3]);
        cache.insert(&[b"a", b"b", b"c"], vec![4]);
        cache.insert(&[b"a", b"bc"], vec![5]);
        cache.insert(&[b"z"], vec![6]);

        cache.remove_subtree(&[b"a", b"b"]);

        assert_eq!(cache.get(&[]), Some(vec![1]));
        assert_eq!(cache.get(&[b"a"]), Some(vec![2]));
        assert_eq!(cache.get(&[b"a", b"b"]), None);
        assert_eq!(cache.get(&[b"a", b"b", b"c"]), None);
        assert_eq!(cache.get(&[b"a", b"bc"]), Some(vec![5]));
        assert_eq!(cache.get(&[b"z"]), Some(vec![6]));
    }

    #[test]
    fn cleared_ranges_coalesce_overlapping_and_adjacent_intervals() {
        let mut buf = WriteBuffer::default();
        assert!(buf.is_empty());
        assert_eq!(buf.len(), 0);
        buf.clear_range(Bound::Included(b"b"), Bound::Excluded(b"d"));
        buf.clear_range(Bound::Included(b"f"), Bound::Excluded(b"h"));
        assert!(!buf.is_empty());
        assert_eq!(buf.len(), 2);
        assert_eq!(buf.cleared_ranges.len(), 2);

        // Adjacent bridge `[d, f)` merges all three into `[b, h)`.
        buf.clear_range(Bound::Included(b"d"), Bound::Excluded(b"f"));
        assert_eq!(buf.cleared_ranges.len(), 1);
        assert_eq!(buf.cleared_ranges[0].start, b"b");
        assert_eq!(buf.cleared_ranges[0].end.as_deref(), Some(b"h".as_slice()));

        // Re-inserting inside a cleared range is visible; deleting it drops
        // back to the cleared range without adding a redundant tombstone.
        buf.insert(b"e", b"val");
        assert_eq!(buf.lookup(b"e"), OverlayLookup::Present(b"val".to_vec()));
        buf.delete(b"e");
        assert_eq!(buf.lookup(b"e"), OverlayLookup::Deleted);
        assert!(buf.entries.is_empty());
    }

    #[test]
    fn scanning_a_completely_cleared_range_reads_zero_base_rows_and_checks_fence() {
        let mut base = BTreeMap::new();
        for i in 0u8..50 {
            base.insert(vec![i], vec![i]);
        }
        let mut buf = WriteBuffer::default();
        buf.clear_range(Bound::Included(&[10]), Bound::Excluded(&[40]));
        buf.insert(&[20], b"reinserted");

        let report = run_merge_scan(
            &base,
            &buf,
            Bound::Included(&[10]),
            Bound::Excluded(&[40]),
            true,
            4,
        );
        assert_eq!(report.rows, vec![(vec![20], b"reinserted".to_vec())]);
        assert_eq!(report.base_rows_read, 0);
        assert!(report.fence_checked);
    }

    proptest! {
        /// Verify point lookups, paginated forward/reverse range scans across
        /// small page sizes, range-subtraction isolation, and commit replay
        /// against an independent `BTreeMap` oracle.
        #[test]
        fn overlay_merge_and_commit_replay_match_model(
            initial in btree_map(vec(any::<u8>(), 0..4), vec(any::<u8>(), 0..6), 0..30),
            ops in vec((0_u8..4, vec(any::<u8>(), 0..4), vec(any::<u8>(), 0..4), arb_bound(), arb_bound()), 0..80),
            queries in vec((arb_bound(), arb_bound(), any::<bool>(), 1_usize..5), 1..15),
        ) {
            let mut buffer = WriteBuffer::default();
            let mut model = initial.clone();

            for (kind, key, value, start_b, end_b) in ops {
                match kind {
                    0 => {
                        buffer.insert(&key, &value);
                        model.insert(key, value);
                    }
                    1 => {
                        buffer.delete(&key);
                        model.remove(&key);
                    }
                    2 => {
                        let s = as_slice_bound(&start_b);
                        let e = as_slice_bound(&end_b);
                        buffer.clear_range(s, e);
                        model.retain(|k, _| !bound_contains(k, s, e));
                    }
                    _ => {
                        let actual = match buffer.lookup(&key) {
                            OverlayLookup::Present(v) => Some(v),
                            OverlayLookup::Deleted => None,
                            OverlayLookup::PassThrough => initial.get(&key).cloned(),
                        };
                        prop_assert_eq!(actual, model.get(&key).cloned());
                    }
                }
                // Check cleared_ranges canonical invariants: strictly sorted,
                // disjoint, and non-adjacent.
                for pair in buffer.cleared_ranges.windows(2) {
                    let prev_end = pair[0].end.as_ref().expect("non-last range must be bounded");
                    prop_assert!(prev_end < &pair[1].start);
                }
            }

            // Check every query in both directions and across small page sizes.
            for (start_b, end_b, forward, page_size) in queries {
                let s = as_slice_bound(&start_b);
                let e = as_slice_bound(&end_b);
                let actual = run_merge_scan(&initial, &buffer, s, e, forward, page_size).rows;
                let mut expected: Vec<_> = model
                    .iter()
                    .filter(|(k, _)| bound_contains(k, s, e))
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect();
                if !forward {
                    expected.reverse();
                }
                prop_assert_eq!(actual, expected);
            }

            // Replay drained WriteOps onto `initial` and verify exact equality.
            let replayed = replay_ops(&initial, buffer.drain_ops());
            prop_assert_eq!(replayed, model);
        }
    }

    /// End-to-end native verification of `AsyncFlatEngine` + `WriteBuffer` +
    /// `MergeCursor` + `DirCache` over a revision-fenced mock store.
    #[test]
    fn fenced_async_flat_engine_enforces_revision_point_reads_and_commit_replay() {
        use std::{
            future::Future,
            pin::pin,
            sync::{Arc, Mutex},
            task::{Context, Poll, Waker},
        };

        use fasm_storage::{
            AsyncFlatEngine, AsyncRawKv, FlatError, bound_as_slice, flatdir::ops,
            flatengine::map_data_bounds,
        };

        use crate::{IndexedDbError, Revision};

        fn block_ready<F: Future>(fut: F) -> F::Output {
            let mut fut = pin!(fut);
            let mut cx = Context::from_waker(Waker::noop());
            match fut.as_mut().poll(&mut cx) {
                Poll::Ready(out) => out,
                Poll::Pending => panic!("mock future unexpectedly pended"),
            }
        }

        #[derive(Default)]
        struct MockDbInner {
            rows: BTreeMap<Vec<u8>, Vec<u8>>,
            revision: u64,
            kv_gets: usize,
            kv_exists: usize,
            kv_cursor_rows: usize,
        }

        #[derive(Clone, Default)]
        struct MockDb(Arc<Mutex<MockDbInner>>);

        struct MockTxRaw {
            db: MockDb,
            expected: Revision,
            buffer: WriteBuffer,
        }

        impl MockTxRaw {
            fn commit(self) -> Result<(), IndexedDbError> {
                let mut inner = self.db.0.lock().unwrap();
                if inner.revision != self.expected.get() {
                    return Err(IndexedDbError::Conflict);
                }
                if self.buffer.is_empty() {
                    return Ok(());
                }
                let next = self.expected.next()?;
                inner.rows = replay_ops(&inner.rows, self.buffer.drain_ops());
                inner.revision = next.get();
                Ok(())
            }
        }

        impl AsyncRawKv for MockTxRaw {
            type Error = IndexedDbError;

            async fn get(&self, key: &[u8]) -> Result<Option<Vec<u8>>, Self::Error> {
                match self.buffer.lookup(key) {
                    OverlayLookup::Present(v) => Ok(Some(v)),
                    OverlayLookup::Deleted => Ok(None),
                    OverlayLookup::PassThrough => {
                        let mut inner = self.db.0.lock().unwrap();
                        if inner.revision != self.expected.get() {
                            return Err(IndexedDbError::Conflict);
                        }
                        inner.kv_gets += 1;
                        Ok(inner.rows.get(key).cloned())
                    }
                }
            }

            async fn exists(&self, key: &[u8]) -> Result<bool, Self::Error> {
                match self.buffer.lookup(key) {
                    OverlayLookup::Present(_) => Ok(true),
                    OverlayLookup::Deleted => Ok(false),
                    OverlayLookup::PassThrough => {
                        let mut inner = self.db.0.lock().unwrap();
                        if inner.revision != self.expected.get() {
                            return Err(IndexedDbError::Conflict);
                        }
                        inner.kv_exists += 1;
                        Ok(inner.rows.contains_key(key))
                    }
                }
            }

            async fn scan(
                &self,
                start: Bound<&[u8]>,
                end: Bound<&[u8]>,
                forward: bool,
                limit: Option<usize>,
            ) -> Result<Vec<KvPair>, Self::Error> {
                if limit == Some(0) {
                    let inner = self.db.0.lock().unwrap();
                    if inner.revision != self.expected.get() {
                        return Err(IndexedDbError::Conflict);
                    }
                    return Ok(Vec::new());
                }
                let Some(query) = HalfOpenRange::from_bounds(start, end) else {
                    let inner = self.db.0.lock().unwrap();
                    if inner.revision != self.expected.get() {
                        return Err(IndexedDbError::Conflict);
                    }
                    return Ok(Vec::new());
                };
                let page_size = limit.unwrap_or(4).clamp(1, 4);
                let mut cursor = MergeCursor::new(query, forward, page_size, Some(&self.buffer));
                let mut out = Vec::new();
                loop {
                    match cursor.step() {
                        MergeStep::CheckFence => {
                            let inner = self.db.0.lock().unwrap();
                            if inner.revision != self.expected.get() {
                                return Err(IndexedDbError::Conflict);
                            }
                            cursor.mark_fence_checked();
                        }
                        MergeStep::FetchPage {
                            range,
                            forward,
                            page_size,
                        } => {
                            let mut inner = self.db.0.lock().unwrap();
                            if inner.revision != self.expected.get() {
                                return Err(IndexedDbError::Conflict);
                            }
                            let (lo, hi) = range.as_bounds();
                            let all: Vec<KvPair> = if forward {
                                inner
                                    .rows
                                    .range::<[u8], _>((lo, hi))
                                    .map(|(k, v)| KvPair {
                                        key: k.clone(),
                                        value: v.clone(),
                                    })
                                    .collect()
                            } else {
                                inner
                                    .rows
                                    .range::<[u8], _>((lo, hi))
                                    .rev()
                                    .map(|(k, v)| KvPair {
                                        key: k.clone(),
                                        value: v.clone(),
                                    })
                                    .collect()
                            };
                            let exhausted = all.len() < page_size;
                            let page: Vec<KvPair> = all.into_iter().take(page_size).collect();
                            inner.kv_cursor_rows += page.len();
                            cursor.push_base_page(page, exhausted, Some(&self.buffer));
                        }
                        MergeStep::Yield(pair) => {
                            out.push(pair);
                            if limit.is_some_and(|max| out.len() >= max) {
                                break;
                            }
                        }
                        MergeStep::Done => break,
                    }
                }
                Ok(out)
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

        let db = MockDb::default();
        // Seed 20 keys across two directories.
        let mut seed = AsyncFlatEngine::new(MockTxRaw {
            db: db.clone(),
            expected: Revision::ZERO,
            buffer: WriteBuffer::default(),
        });
        for i in 0_u8..10 {
            block_ready(seed.set(&[b"alpha"], &[i], &[i])).unwrap();
            block_ready(seed.set(&[b"beta"], &[i], &[i + 100])).unwrap();
        }
        seed.into_raw().commit().unwrap();

        // Point read and narrow scan on a fresh handle at rev 1.
        {
            let mut inner = db.0.lock().unwrap();
            inner.kv_gets = 0;
            inner.kv_exists = 0;
            inner.kv_cursor_rows = 0;
        }
        let reader = AsyncFlatEngine::new(MockTxRaw {
            db: db.clone(),
            expected: Revision::from_f64(1.0).unwrap(),
            buffer: WriteBuffer::default(),
        });
        let mut cache = DirCache::default();
        let prefix = block_ready(reader.prefix_of(&[b"alpha"])).unwrap().unwrap();
        cache.insert(&[b"alpha"], prefix.clone());

        {
            let mut inner = db.0.lock().unwrap();
            inner.kv_gets = 0;
            inner.kv_exists = 0;
            inner.kv_cursor_rows = 0;
        }
        let mut raw_k = prefix.clone();
        raw_k.push(5);
        assert_eq!(
            block_ready(reader.raw().get(&raw_k)).unwrap(),
            Some(vec![5])
        );
        assert!(block_ready(reader.raw().exists(&raw_k)).unwrap());
        let bounds =
            map_data_bounds(&prefix, Bound::Included(&[2]), Bound::Included(&[4])).unwrap();
        let narrow = block_ready(reader.raw().scan(
            bound_as_slice(&bounds.start),
            bound_as_slice(&bounds.end),
            true,
            None,
        ))
        .unwrap();
        assert_eq!(narrow.len(), 3);
        {
            let inner = db.0.lock().unwrap();
            assert_eq!(inner.kv_gets, 1);
            assert_eq!(inner.kv_exists, 1);
            assert_eq!(inner.kv_cursor_rows, 3);
        }

        // Mutate + clear_range + remove_dir + recreate + commit in another session.
        let mut writer = AsyncFlatEngine::new(MockTxRaw {
            db: db.clone(),
            expected: Revision::from_f64(1.0).unwrap(),
            buffer: WriteBuffer::default(),
        });
        block_ready(writer.clear_range(&[b"alpha"], Bound::Included(&[2]), Bound::Excluded(&[8])))
            .unwrap();
        block_ready(writer.set(&[b"alpha"], &[5], &[55])).unwrap();
        assert!(block_ready(writer.remove_dir(&[b"beta"])).unwrap());
        block_ready(writer.set(&[b"beta"], &[0], &[200])).unwrap();
        writer.into_raw().commit().unwrap();

        // Stale reader at rev 1 must observe Conflict on get/exists/scan/empty-scan/nav.
        assert!(matches!(
            block_ready(reader.get(&[b"alpha"], &[1])),
            Err(FlatError::Engine(IndexedDbError::Conflict))
        ));
        assert!(matches!(
            block_ready(reader.exists(&[b"alpha"], &[1])),
            Err(FlatError::Engine(IndexedDbError::Conflict))
        ));
        assert!(matches!(
            block_ready(reader.scan(&[b"alpha"], Bound::Unbounded, Bound::Unbounded, true)),
            Err(FlatError::Engine(IndexedDbError::Conflict))
        ));
        assert!(matches!(
            block_ready(reader.raw().scan(
                Bound::Included(b"z"),
                Bound::Included(b"a"),
                true,
                None
            )),
            Err(IndexedDbError::Conflict)
        ));
        assert!(matches!(
            block_ready(reader.list_dirs(&[])),
            Err(FlatError::Engine(IndexedDbError::Conflict))
        ));

        // Fresh reader at rev 2 validates layout and observes exact post-commit state.
        let fresh = AsyncFlatEngine::new(MockTxRaw {
            db: db.clone(),
            expected: Revision::from_f64(2.0).unwrap(),
            buffer: WriteBuffer::default(),
        });
        let alpha_keys: Vec<(Vec<u8>, Vec<u8>)> =
            block_ready(fresh.scan(&[b"alpha"], Bound::Unbounded, Bound::Unbounded, true))
                .unwrap()
                .into_iter()
                .map(|p| (p.key, p.value))
                .collect();
        assert_eq!(
            alpha_keys,
            vec![
                (vec![0], vec![0]),
                (vec![1], vec![1]),
                (vec![5], vec![55]),
                (vec![8], vec![8]),
                (vec![9], vec![9]),
            ]
        );
        assert_eq!(
            block_ready(fresh.get(&[b"beta"], &[0])).unwrap(),
            Some(vec![200])
        );
        assert_eq!(block_ready(fresh.get(&[b"beta"], &[1])).unwrap(), None);
        block_ready(ops::validate_async(fresh.raw())).expect("committed layout must validate");
    }
}
