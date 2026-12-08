use ahash::AHashMap;
use fhir_core::{load_chart, ChartIndex, LoadOptions};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct CacheKey {
    path: PathBuf,
    legacy_compat: bool,
    patient_filter: Option<String>,
}

struct PoolInner {
    map: AHashMap<CacheKey, Arc<ChartIndex>>,
    order: VecDeque<CacheKey>,
    capacity: usize,
}

/// Thread-safe LRU cache of immutable `Arc<ChartIndex>` patient shards.
/// 64–512 concurrent RL rollouts share one loaded MIMIC/Synthea shard with O(1) `Arc::clone`!
pub struct ChartPool {
    inner: RwLock<PoolInner>,
}

impl ChartPool {
    pub fn new(capacity: usize) -> Self {
        Self {
            inner: RwLock::new(PoolInner {
                map: AHashMap::with_capacity(capacity.min(256)),
                order: VecDeque::with_capacity(capacity.min(256)),
                capacity: capacity.max(1),
            }),
        }
    }

    pub fn get_or_load(
        &self,
        path: &Path,
        opts: &LoadOptions,
        legacy_compat: bool,
    ) -> Result<Arc<ChartIndex>, String> {
        let key = CacheKey {
            path: path.to_path_buf(),
            legacy_compat,
            patient_filter: opts.patient_filter.clone(),
        };

        // Fast read-lock hit path!
        {
            let guard = self.inner.read().map_err(|_| "ChartPool lock poisoned")?;
            if let Some(arc) = guard.map.get(&key) {
                return Ok(Arc::clone(arc));
            }
        }

        // Load outside lock so concurrent threads can load distinct shards in parallel!
        let loaded = Arc::new(load_chart(path, opts)?);

        let mut guard = self.inner.write().map_err(|_| "ChartPool lock poisoned")?;
        if let Some(existing) = guard.map.get(&key) {
            return Ok(Arc::clone(existing));
        }
        while guard.order.len() >= guard.capacity {
            if let Some(evicted) = guard.order.pop_front() {
                guard.map.remove(&evicted);
            }
        }
        guard.order.push_back(key.clone());
        guard.map.insert(key, Arc::clone(&loaded));
        Ok(loaded)
    }

    pub fn cached_count(&self) -> usize {
        self.inner.read().map(|g| g.map.len()).unwrap_or(0)
    }
}
