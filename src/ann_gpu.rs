use std::ffi::{CStr, c_char, c_int, c_void};
use std::marker::PhantomData;

use anyhow::{Context, Result, bail, ensure};
use cuvs::Resources;
use cuvs::distance::DistanceType;
use cuvs::dlpack::{
    AsDlTensor, AsDlTensorMut, DLDevice, DLDeviceType, DLPackError, DLTensorView, DLTensorViewMut,
    DType,
};
use cuvs::neighbors::brute_force;
use cuvs::neighbors::cagra::{
    self, HashMode, IndexParams, PaddedDataset, SearchAlgo, SearchParams,
};

use crate::ann::{AnnIndex, GraphStats, WeightedEdge, finalize_undirected_edges};
use crate::encode::EncodedEmbeddings;

#[allow(non_camel_case_types)]
type cudaError_t = c_int;

const CUDA_SUCCESS: cudaError_t = 0;
const CUDA_MEMCPY_HOST_TO_DEVICE: c_int = 1;
const CUDA_MEMCPY_DEVICE_TO_HOST: c_int = 2;

/// Below this active-vector threshold (or when `k_query > 256`), exact GPU brute-force is sub-millisecond
/// and avoids CAGRA graph-degree / `itopk_size <= 512` constraints.
const CAGRA_MIN_ACTIVE_ROWS: usize = 2_048;
/// Query batch size keeping output `(neighbors + distances)` scratch buffers around ~11 MB VRAM.
const QUERY_BATCH_ROWS: usize = 65_536;

#[link(name = "cudart")]
unsafe extern "C" {
    fn cudaGetDeviceCount(count: *mut c_int) -> cudaError_t;
    fn cudaGetDevice(device: *mut c_int) -> cudaError_t;
    fn cudaGetErrorString(error: cudaError_t) -> *const c_char;
    fn cudaMalloc(ptr: *mut *mut c_void, size: usize) -> cudaError_t;
    fn cudaFree(ptr: *mut c_void) -> cudaError_t;
    fn cudaMemcpyAsync(
        dst: *mut c_void,
        src: *const c_void,
        count: usize,
        kind: c_int,
        stream: *mut c_void,
    ) -> cudaError_t;
}

fn check_cuda(status: cudaError_t, op: &str) -> Result<()> {
    if status == CUDA_SUCCESS {
        return Ok(());
    }
    let msg = unsafe {
        let ptr = cudaGetErrorString(status);
        if ptr.is_null() {
            "unknown CUDA error"
        } else {
            CStr::from_ptr(ptr).to_str().unwrap_or("unknown CUDA error")
        }
    };
    bail!("CUDA error in {op} (code {status}): {msg}")
}

fn active_cuda_device() -> Result<c_int> {
    let mut count: c_int = 0;
    check_cuda(
        unsafe { cudaGetDeviceCount(&mut count) },
        "cudaGetDeviceCount",
    )?;
    ensure!(count > 0, "no CUDA-capable GPU devices detected");
    let mut dev: c_int = 0;
    check_cuda(unsafe { cudaGetDevice(&mut dev) }, "cudaGetDevice")?;
    Ok(dev)
}

/// Verify at startup that a CUDA GPU is reachable and cuVS resources initialize cleanly.
pub fn check_gpu_available() -> Result<String> {
    let mut count: c_int = 0;
    check_cuda(
        unsafe { cudaGetDeviceCount(&mut count) },
        "cudaGetDeviceCount",
    )?;
    ensure!(count > 0, "no CUDA-capable GPU devices detected");
    let dev = active_cuda_device()?;
    let res = Resources::new().context("failed to initialize cuVS GPU resources")?;
    res.sync_stream()
        .context("failed to synchronize cuVS CUDA stream")?;
    Ok(format!("cuda:{dev} ({count} visible device(s))"))
}

struct DeviceMatrix<T: DType> {
    ptr: *mut c_void,
    rows: usize,
    cols: usize,
    bytes: usize,
    device_id: c_int,
    _marker: PhantomData<T>,
}

// SAFETY: Device memory pointers are owned exclusively by `DeviceMatrix<T>` and only mutated via `&mut self`.
unsafe impl<T: DType + Send> Send for DeviceMatrix<T> {}
unsafe impl<T: DType + Sync> Sync for DeviceMatrix<T> {}

impl<T: DType> DeviceMatrix<T> {
    fn alloc(rows: usize, cols: usize, device_id: c_int) -> Result<Self> {
        let elems = rows
            .checked_mul(cols)
            .context("GPU tensor shape overflow")?;
        let bytes = elems
            .checked_mul(std::mem::size_of::<T>())
            .context("GPU tensor byte size overflow")?;
        let mut ptr: *mut c_void = std::ptr::null_mut();
        if bytes > 0 {
            check_cuda(unsafe { cudaMalloc(&mut ptr, bytes) }, "cudaMalloc")?;
        }
        Ok(Self {
            ptr,
            rows,
            cols,
            bytes,
            device_id,
            _marker: PhantomData,
        })
    }

    fn from_host_slice(
        res: &Resources,
        host: &[T],
        rows: usize,
        cols: usize,
        device_id: c_int,
    ) -> Result<Self> {
        ensure!(
            host.len() == rows.saturating_mul(cols),
            "host slice len {} != {} * {}",
            host.len(),
            rows,
            cols
        );
        let mat = Self::alloc(rows, cols, device_id)?;
        if mat.bytes > 0 {
            let stream = res
                .stream()
                .context("failed to get cuVS stream")?
                .cast::<c_void>();
            check_cuda(
                unsafe {
                    cudaMemcpyAsync(
                        mat.ptr,
                        host.as_ptr().cast::<c_void>(),
                        mat.bytes,
                        CUDA_MEMCPY_HOST_TO_DEVICE,
                        stream,
                    )
                },
                "cudaMemcpyAsync(H2D)",
            )?;
            res.sync_stream().context("cuVS H2D stream sync failed")?;
        }
        Ok(mat)
    }

    fn copy_prefix_to_host(&self, res: &Resources, dst: &mut [T], copy_rows: usize) -> Result<()> {
        ensure!(
            copy_rows <= self.rows,
            "copy_rows exceeds allocated device rows"
        );
        let elems = copy_rows * self.cols;
        ensure!(dst.len() >= elems, "destination host buffer too small");
        let bytes = elems * std::mem::size_of::<T>();
        if bytes > 0 {
            let stream = res
                .stream()
                .context("failed to get cuVS stream")?
                .cast::<c_void>();
            check_cuda(
                unsafe {
                    cudaMemcpyAsync(
                        dst.as_mut_ptr().cast::<c_void>(),
                        self.ptr,
                        bytes,
                        CUDA_MEMCPY_DEVICE_TO_HOST,
                        stream,
                    )
                },
                "cudaMemcpyAsync(D2H)",
            )?;
            res.sync_stream().context("cuVS D2H stream sync failed")?;
        }
        Ok(())
    }

    fn row_slice(&self, start_row: usize, num_rows: usize) -> Result<DeviceSlice<'_, T>> {
        ensure!(
            start_row + num_rows <= self.rows,
            "DeviceSlice [{}..{}] out of bounds for {} rows",
            start_row,
            start_row + num_rows,
            self.rows
        );
        let byte_offset = start_row * self.cols * std::mem::size_of::<T>();
        let ptr = if self.ptr.is_null() {
            std::ptr::null_mut()
        } else {
            unsafe { self.ptr.byte_add(byte_offset) }
        };
        Ok(DeviceSlice {
            ptr,
            rows: num_rows,
            cols: self.cols,
            device_id: self.device_id,
            _marker: PhantomData,
        })
    }

    fn prefix_mut(&mut self, num_rows: usize) -> Result<DeviceSliceMut<'_, T>> {
        ensure!(
            num_rows <= self.rows,
            "DeviceSliceMut {} rows exceeds capacity {}",
            num_rows,
            self.rows
        );
        Ok(DeviceSliceMut {
            ptr: self.ptr,
            rows: num_rows,
            cols: self.cols,
            device_id: self.device_id,
            _marker: PhantomData,
        })
    }
}

impl<T: DType> Drop for DeviceMatrix<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = cudaFree(self.ptr);
            }
        }
    }
}

impl<T: DType> AsDlTensor for DeviceMatrix<T> {
    fn as_dl_tensor(&self) -> std::result::Result<DLTensorView<'_>, DLPackError> {
        let shape = [self.rows as i64, self.cols as i64];
        unsafe {
            DLTensorView::from_raw_parts(
                self.ptr,
                DLDevice {
                    device_type: DLDeviceType::kDLCUDA,
                    device_id: self.device_id,
                },
                &shape,
                None,
                T::dl_dtype(),
            )
        }
    }
}

impl<T: DType> AsDlTensorMut for DeviceMatrix<T> {
    fn as_dl_tensor_mut(&mut self) -> std::result::Result<DLTensorViewMut<'_>, DLPackError> {
        let shape = [self.rows as i64, self.cols as i64];
        unsafe {
            DLTensorViewMut::from_raw_parts(
                self.ptr,
                DLDevice {
                    device_type: DLDeviceType::kDLCUDA,
                    device_id: self.device_id,
                },
                &shape,
                None,
                T::dl_dtype(),
            )
        }
    }
}

struct DeviceSlice<'a, T: DType> {
    ptr: *mut c_void,
    rows: usize,
    cols: usize,
    device_id: c_int,
    _marker: PhantomData<&'a T>,
}

impl<T: DType> AsDlTensor for DeviceSlice<'_, T> {
    fn as_dl_tensor(&self) -> std::result::Result<DLTensorView<'_>, DLPackError> {
        let shape = [self.rows as i64, self.cols as i64];
        unsafe {
            DLTensorView::from_raw_parts(
                self.ptr,
                DLDevice {
                    device_type: DLDeviceType::kDLCUDA,
                    device_id: self.device_id,
                },
                &shape,
                None,
                T::dl_dtype(),
            )
        }
    }
}

struct DeviceSliceMut<'a, T: DType> {
    ptr: *mut c_void,
    rows: usize,
    cols: usize,
    device_id: c_int,
    _marker: PhantomData<&'a mut T>,
}

impl<T: DType> AsDlTensor for DeviceSliceMut<'_, T> {
    fn as_dl_tensor(&self) -> std::result::Result<DLTensorView<'_>, DLPackError> {
        let shape = [self.rows as i64, self.cols as i64];
        unsafe {
            DLTensorView::from_raw_parts(
                self.ptr,
                DLDevice {
                    device_type: DLDeviceType::kDLCUDA,
                    device_id: self.device_id,
                },
                &shape,
                None,
                T::dl_dtype(),
            )
        }
    }
}

impl<T: DType> AsDlTensorMut for DeviceSliceMut<'_, T> {
    fn as_dl_tensor_mut(&mut self) -> std::result::Result<DLTensorViewMut<'_>, DLPackError> {
        let shape = [self.rows as i64, self.cols as i64];
        unsafe {
            DLTensorViewMut::from_raw_parts(
                self.ptr,
                DLDevice {
                    device_type: DLDeviceType::kDLCUDA,
                    device_id: self.device_id,
                },
                &shape,
                None,
                T::dl_dtype(),
            )
        }
    }
}

pub struct CuvsBackend {
    dataset: DeviceMatrix<f32>,
    /// `None` when `zero_norm_count == 0` (`active_id == uid`); otherwise maps `active_id -> uid`.
    active_to_uid: Option<Vec<u32>>,
    indexed_count: usize,
    dim: usize,
    neighbors_hint: usize,
    device_id: c_int,
}

impl CuvsBackend {
    pub fn build(
        embeddings: &EncodedEmbeddings,
        neighbors_hint: usize,
    ) -> Result<(Self, &'static str)> {
        let data = &embeddings.data;
        let dim = embeddings.dim;
        let device_id = active_cuda_device()?;
        let res = Resources::new().context("failed to create cuVS Resources")?;

        let n_nodes = embeddings.is_zero_norm.len();
        let (dataset, active_to_uid, indexed_count) = if embeddings.zero_norm_count == 0 {
            let mat = DeviceMatrix::from_host_slice(&res, data, n_nodes, dim, device_id)
                .context("failed to upload dense embeddings to GPU")?;
            (mat, None, n_nodes)
        } else {
            let active_ids: Vec<u32> = (0..n_nodes)
                .filter(|&i| !embeddings.is_zero_norm[i])
                .map(|i| i as u32)
                .collect();
            let count = active_ids.len();
            let mut compact = Vec::with_capacity(count * dim);
            for &uid in &active_ids {
                let u = uid as usize;
                compact.extend_from_slice(&data[u * dim..(u + 1) * dim]);
            }
            let mat = DeviceMatrix::from_host_slice(&res, &compact, count, dim, device_id)
                .context("failed to upload compacted dense embeddings to GPU")?;
            (mat, Some(active_ids), count)
        };

        let label = if indexed_count > CAGRA_MIN_ACTIVE_ROWS {
            "cuVS CAGRA"
        } else {
            "cuVS brute-force"
        };

        Ok((
            Self {
                dataset,
                active_to_uid,
                indexed_count,
                dim,
                neighbors_hint,
                device_id,
            },
            label,
        ))
    }

    #[inline]
    fn map_uid(&self, active_idx: usize) -> u32 {
        match &self.active_to_uid {
            Some(map) => map[active_idx],
            None => active_idx as u32,
        }
    }

    #[inline]
    fn l2_sq_to_cosine(dist_sq: f32) -> f32 {
        (1.0 - 0.5 * dist_sq).clamp(0.0, 1.0)
    }

    fn use_cagra(&self, k_query: usize) -> bool {
        self.indexed_count > CAGRA_MIN_ACTIVE_ROWS && k_query <= 256
    }

    fn cagra_params(&self, k_query: usize) -> Result<(IndexParams, SearchParams)> {
        let graph_degree = self.neighbors_hint.next_multiple_of(32).clamp(32, 64);
        let intermediate_degree = (graph_degree * 2).max(128);
        let index_params = IndexParams::builder()
            .metric(DistanceType::L2Expanded)
            .graph_degree(graph_degree)
            .intermediate_graph_degree(intermediate_degree)
            .nn_descent()
            .build()
            .context("failed to configure cuVS CAGRA IndexParams")?;

        let itopk_size = (k_query * 4).next_multiple_of(32).clamp(64, 512);
        let search_params = SearchParams::builder()
            .itopk_size(itopk_size)
            .algo(SearchAlgo::Auto)
            .hashmap_mode(HashMode::Auto)
            .build()
            .context("failed to configure cuVS CAGRA SearchParams")?;

        Ok((index_params, search_params))
    }
}

impl AnnIndex for CuvsBackend {
    fn knn_edges(
        &self,
        embeddings: &EncodedEmbeddings,
        k: usize,
        min_similarity: f32,
    ) -> Result<(Vec<WeightedEdge>, GraphStats)> {
        let n_nodes = embeddings.is_zero_norm.len();
        if self.indexed_count <= 1 || k == 0 {
            return Ok((
                Vec::new(),
                GraphStats {
                    num_nodes: n_nodes,
                    num_edges: 0,
                    isolated_nodes: n_nodes,
                    mean_degree: 0.0,
                    max_degree: 0,
                },
            ));
        }
        ensure!(
            self.dim == embeddings.dim,
            "query embedding dim {} != indexed GPU dim {}",
            embeddings.dim,
            self.dim
        );

        let k_query = (k + 1).min(self.indexed_count);
        let batch_cap = QUERY_BATCH_ROWS.min(self.indexed_count);
        let res = Resources::new().context("failed to create cuVS search Resources")?;

        let mut raw_edges: Vec<WeightedEdge> = Vec::with_capacity(self.indexed_count * k);
        let mut dists_host = vec![0.0_f32; batch_cap * k_query];

        if self.use_cagra(k_query) {
            let (index_params, search_params) = self.cagra_params(k_query)?;
            let padded_owner: Option<PaddedDataset> = if !self.dim.is_multiple_of(4) {
                Some(
                    PaddedDataset::new(&res, &self.dataset)
                        .context("failed to pad GPU dataset to 16-byte CAGRA alignment")?,
                )
            } else {
                None
            };
            let index = match &padded_owner {
                Some(padded) => cagra::Index::build_from_dataset(&res, &index_params, padded)
                    .context("cuVS CAGRA index build (padded) failed")?,
                None => cagra::Index::build(&res, &index_params, &self.dataset)
                    .context("cuVS CAGRA index build failed")?,
            };

            let mut neighbors_dev = DeviceMatrix::<u32>::alloc(batch_cap, k_query, self.device_id)?;
            let mut distances_dev = DeviceMatrix::<f32>::alloc(batch_cap, k_query, self.device_id)?;
            let mut nbrs_host = vec![0_u32; batch_cap * k_query];

            let mut start = 0usize;
            while start < self.indexed_count {
                let b_rows = (self.indexed_count - start).min(batch_cap);
                let queries_view = self.dataset.row_slice(start, b_rows)?;
                let mut nbrs_view = neighbors_dev.prefix_mut(b_rows)?;
                let mut dists_view = distances_dev.prefix_mut(b_rows)?;

                index
                    .search(
                        &res,
                        &search_params,
                        &queries_view,
                        &mut nbrs_view,
                        &mut dists_view,
                    )
                    .context("cuVS CAGRA k-NN search failed")?;

                neighbors_dev.copy_prefix_to_host(&res, &mut nbrs_host, b_rows)?;
                distances_dev.copy_prefix_to_host(&res, &mut dists_host, b_rows)?;

                for q_local in 0..b_rows {
                    let u = self.map_uid(start + q_local);
                    let row_base = q_local * k_query;
                    for slot in 0..k_query {
                        let cand_active = nbrs_host[row_base + slot] as usize;
                        if cand_active >= self.indexed_count {
                            continue;
                        }
                        let v = self.map_uid(cand_active);
                        if v == u {
                            continue;
                        }
                        let sim = Self::l2_sq_to_cosine(dists_host[row_base + slot]);
                        if sim >= min_similarity {
                            raw_edges.push(WeightedEdge {
                                u: u.min(v),
                                v: u.max(v),
                                weight: sim,
                            });
                        }
                    }
                }
                start += b_rows;
            }
        } else {
            let index = brute_force::Index::build(&res, DistanceType::L2Expanded, &self.dataset)
                .context("cuVS brute-force index build failed")?;

            let mut neighbors_dev = DeviceMatrix::<i64>::alloc(batch_cap, k_query, self.device_id)?;
            let mut distances_dev = DeviceMatrix::<f32>::alloc(batch_cap, k_query, self.device_id)?;
            let mut nbrs_host = vec![0_i64; batch_cap * k_query];

            let mut start = 0usize;
            while start < self.indexed_count {
                let b_rows = (self.indexed_count - start).min(batch_cap);
                let queries_view = self.dataset.row_slice(start, b_rows)?;
                let mut nbrs_view = neighbors_dev.prefix_mut(b_rows)?;
                let mut dists_view = distances_dev.prefix_mut(b_rows)?;

                index
                    .search(&res, &queries_view, &mut nbrs_view, &mut dists_view)
                    .context("cuVS brute-force k-NN search failed")?;

                neighbors_dev.copy_prefix_to_host(&res, &mut nbrs_host, b_rows)?;
                distances_dev.copy_prefix_to_host(&res, &mut dists_host, b_rows)?;

                for q_local in 0..b_rows {
                    let u = self.map_uid(start + q_local);
                    let row_base = q_local * k_query;
                    for slot in 0..k_query {
                        let cand_raw = nbrs_host[row_base + slot];
                        if cand_raw < 0 || (cand_raw as usize) >= self.indexed_count {
                            continue;
                        }
                        let v = self.map_uid(cand_raw as usize);
                        if v == u {
                            continue;
                        }
                        let sim = Self::l2_sq_to_cosine(dists_host[row_base + slot]);
                        if sim >= min_similarity {
                            raw_edges.push(WeightedEdge {
                                u: u.min(v),
                                v: u.max(v),
                                weight: sim,
                            });
                        }
                    }
                }
                start += b_rows;
            }
        }

        let (edges, mut stats) = finalize_undirected_edges(raw_edges, n_nodes);
        stats.num_edges = edges.len();
        Ok((edges, stats))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ann::dense_dot;

    #[test]
    fn cuvs_brute_force_separates_clusters_skips_zero_norm_and_matches_cosine() {
        let raw_vecs: Vec<[f32; 4]> = vec![
            [1.0, 0.0, 0.0, 0.0],
            [0.99, 0.14106736, 0.0, 0.0],
            [0.98, -0.19899749, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.99, 0.14106736],
            [0.0, 0.0, 0.98, -0.19899749],
            [0.0, 0.0, 0.0, 0.0],
        ];
        let emb = EncodedEmbeddings {
            data: raw_vecs.iter().flat_map(|v| v.iter().copied()).collect(),
            dim: 4,
            is_zero_norm: vec![false, false, false, false, false, false, true],
            active_words: 4,
            total_words: 4,
            zero_norm_count: 1,
        };

        let (backend, label) = CuvsBackend::build(&emb, 10).unwrap();
        assert_eq!(label, "cuVS brute-force");
        let (edges, stats) = backend.knn_edges(&emb, 10, 0.8).unwrap();

        assert_eq!(stats.num_nodes, 7);
        assert_eq!(stats.isolated_nodes, 1);
        assert_eq!(edges.len(), 6);
        for e in &edges {
            let same_group = (e.u < 3 && e.v < 3) || (e.u >= 3 && e.u < 6 && e.v >= 3 && e.v < 6);
            assert!(same_group, "unexpected cross-cluster edge: {e:?}");
            let expected = dense_dot(&raw_vecs[e.u as usize], &raw_vecs[e.v as usize]);
            assert!(
                (e.weight - expected).abs() < 1e-4,
                "GPU cosine {} drifted from CPU dot {}",
                e.weight,
                expected
            );
        }
    }

    #[test]
    fn cuvs_cagra_recalls_separated_islands_above_threshold() {
        // 4 orthogonal islands x 600 points = 2,400 (> CAGRA_MIN_ACTIVE_ROWS = 2,048), dim = 32.
        let dim = 32usize;
        let per_island = 600usize;
        let n = 4 * per_island;
        let mut data = vec![0.0_f32; n * dim];

        for island in 0..4usize {
            let base_col = island * 8;
            for i in 0..per_island {
                let uid = island * per_island + i;
                let row = &mut data[uid * dim..(uid + 1) * dim];
                row[base_col] = 0.98;
                row[base_col + 1 + (i % 7)] = 0.19899749;
                let norm = row.iter().map(|x| x * x).sum::<f32>().sqrt();
                for v in row.iter_mut() {
                    *v /= norm;
                }
            }
        }

        let emb = EncodedEmbeddings {
            data,
            dim,
            is_zero_norm: vec![false; n],
            active_words: dim,
            total_words: dim,
            zero_norm_count: 0,
        };

        let (backend, label) = CuvsBackend::build(&emb, 20).unwrap();
        assert_eq!(label, "cuVS CAGRA");
        let (edges, stats) = backend.knn_edges(&emb, 20, 0.90).unwrap();

        assert_eq!(
            stats.isolated_nodes, 0,
            "no island nodes should be isolated"
        );
        assert!(edges.len() >= n * 5);
        for e in &edges {
            assert_eq!(
                (e.u as usize) / per_island,
                (e.v as usize) / per_island,
                "unexpected cross-island CAGRA edge: {e:?}"
            );
        }
    }
}
