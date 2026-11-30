//! `KvStore` and `KvDirNav` implementations over revision-fenced IndexedDB I/O.

use std::ops::Bound;

use fasm_storage::{
    AsyncRawKv, KvDirNav, KvStore, KvStream, bound_as_slice, flatdir::ops,
    flatengine::map_data_bounds, validate_dir,
};

use crate::{
    IndexedDbError, IndexedDbReader, IndexedDbTransaction,
    scan::{reader_range_stream, transaction_range_stream},
    session::layout_error,
};

impl KvStore for IndexedDbTransaction {
    type Error = IndexedDbError;

    async fn get(&self, dir: &[&[u8]], key: &[u8]) -> Result<Option<Vec<u8>>, Self::Error> {
        self.store.database()?;
        let (Some(prefix), _) = self.resolve_prefix(dir).await? else {
            return Ok(None);
        };
        let mut raw_key = prefix;
        raw_key.extend_from_slice(key);
        self.engine.raw().get(&raw_key).await
    }

    async fn exists(&self, dir: &[&[u8]], key: &[u8]) -> Result<bool, Self::Error> {
        self.store.database()?;
        let (Some(prefix), _) = self.resolve_prefix(dir).await? else {
            return Ok(false);
        };
        let mut raw_key = prefix;
        raw_key.extend_from_slice(key);
        self.engine.raw().exists(&raw_key).await
    }

    async fn set(&mut self, dir: &[&[u8]], key: &[u8], value: &[u8]) -> Result<(), Self::Error> {
        self.store.database()?;
        let prefix = self.allocate_prefix(dir).await?;
        let mut raw_key = prefix;
        raw_key.extend_from_slice(key);
        self.engine.raw_mut().insert(&raw_key, value).await
    }

    async fn delete(&mut self, dir: &[&[u8]], key: &[u8]) -> Result<(), Self::Error> {
        self.store.database()?;
        let (Some(prefix), _) = self.resolve_prefix(dir).await? else {
            return Ok(());
        };
        let mut raw_key = prefix;
        raw_key.extend_from_slice(key);
        self.engine.raw_mut().delete(&raw_key).await
    }

    async fn clear_range(
        &mut self,
        dir: &[&[u8]],
        start: Bound<&[u8]>,
        end: Bound<&[u8]>,
    ) -> Result<(), Self::Error> {
        self.store.database()?;
        let (Some(prefix), from_cache) = self.resolve_prefix(dir).await? else {
            return Ok(());
        };
        if from_cache {
            self.store.check_revision(self.expected).await?;
        }
        let Some(bounds) = map_data_bounds(&prefix, start, end) else {
            return Ok(());
        };
        self.engine
            .raw_mut()
            .clear_range(bound_as_slice(&bounds.start), bound_as_slice(&bounds.end))
            .await
    }

    fn range<'a>(
        &'a self,
        dir: &[&[u8]],
        start: Bound<&'a [u8]>,
        end: Bound<&'a [u8]>,
        reverse: bool,
    ) -> KvStream<'a, Self::Error> {
        let owned_dir = dir.iter().map(|segment| segment.to_vec()).collect();
        transaction_range_stream(self, owned_dir, start, end, reverse)
    }
}

impl KvDirNav for IndexedDbTransaction {
    async fn list_dirs(&self, dir: &[&[u8]]) -> Result<Vec<Vec<u8>>, Self::Error> {
        self.store.database()?;
        let (Some(prefix), _) = self.resolve_prefix(dir).await? else {
            return Ok(Vec::new());
        };
        let names = ops::list_children_async(self.engine.raw(), &prefix)
            .await
            .map_err(layout_error)?;
        Ok(names.into_iter().map(String::into_bytes).collect())
    }

    async fn dir_exists(&self, dir: &[&[u8]]) -> Result<bool, Self::Error> {
        self.store.database()?;
        let (prefix, from_cache) = self.resolve_prefix(dir).await?;
        if from_cache {
            self.store.check_revision(self.expected).await?;
        }
        Ok(prefix.is_some())
    }

    async fn remove_dir(&mut self, dir: &[&[u8]]) -> Result<bool, Self::Error> {
        self.store.database()?;
        let result = self.engine.remove_dir(dir).await.map_err(layout_error);
        if !dir.is_empty() {
            self.dir_cache.borrow_mut().remove_subtree(dir);
        }
        result
    }
}

impl KvStore for IndexedDbReader {
    type Error = IndexedDbError;

    async fn get(&self, dir: &[&[u8]], key: &[u8]) -> Result<Option<Vec<u8>>, Self::Error> {
        self.store.database()?;
        let (Some(prefix), _) = self.resolve_prefix(dir).await? else {
            return Ok(None);
        };
        let mut raw_key = prefix;
        raw_key.extend_from_slice(key);
        self.engine.raw().get(&raw_key).await
    }

    async fn exists(&self, dir: &[&[u8]], key: &[u8]) -> Result<bool, Self::Error> {
        self.store.database()?;
        let (Some(prefix), _) = self.resolve_prefix(dir).await? else {
            return Ok(false);
        };
        let mut raw_key = prefix;
        raw_key.extend_from_slice(key);
        self.engine.raw().exists(&raw_key).await
    }

    async fn set(&mut self, dir: &[&[u8]], _key: &[u8], _value: &[u8]) -> Result<(), Self::Error> {
        validate_dir(dir)?;
        Err(IndexedDbError::ReadOnly)
    }

    async fn delete(&mut self, dir: &[&[u8]], _key: &[u8]) -> Result<(), Self::Error> {
        validate_dir(dir)?;
        Err(IndexedDbError::ReadOnly)
    }

    async fn clear_range(
        &mut self,
        dir: &[&[u8]],
        _start: Bound<&[u8]>,
        _end: Bound<&[u8]>,
    ) -> Result<(), Self::Error> {
        validate_dir(dir)?;
        Err(IndexedDbError::ReadOnly)
    }

    fn range<'a>(
        &'a self,
        dir: &[&[u8]],
        start: Bound<&'a [u8]>,
        end: Bound<&'a [u8]>,
        reverse: bool,
    ) -> KvStream<'a, Self::Error> {
        let owned_dir = dir.iter().map(|segment| segment.to_vec()).collect();
        reader_range_stream(self, owned_dir, start, end, reverse)
    }
}

impl KvDirNav for IndexedDbReader {
    async fn list_dirs(&self, dir: &[&[u8]]) -> Result<Vec<Vec<u8>>, Self::Error> {
        self.store.database()?;
        let (Some(prefix), _) = self.resolve_prefix(dir).await? else {
            return Ok(Vec::new());
        };
        let names = ops::list_children_async(self.engine.raw(), &prefix)
            .await
            .map_err(layout_error)?;
        Ok(names.into_iter().map(String::into_bytes).collect())
    }

    async fn dir_exists(&self, dir: &[&[u8]]) -> Result<bool, Self::Error> {
        self.store.database()?;
        let (prefix, from_cache) = self.resolve_prefix(dir).await?;
        if from_cache {
            self.store.check_revision(self.expected).await?;
        }
        Ok(prefix.is_some())
    }

    async fn remove_dir(&mut self, dir: &[&[u8]]) -> Result<bool, Self::Error> {
        validate_dir(dir)?;
        Err(IndexedDbError::ReadOnly)
    }
}
