#pragma once

#include "superkmeans/common.h"
#include "superkmeans/pdx/pdx_ivf.h"
#include "superkmeans/pdx/pdxearch.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <memory>
#include <string>

namespace skmeans {

struct PDXDimensionSplit {
    size_t horizontal_d{0};
    size_t vertical_d{0};
};

/**
 * @brief PDX layout manager
 *
 * PDX is a hybrid data layout that splits dimensions into:
 * - Vertical dimensions: stored column-major for efficient early termination scanning
 * - Horizontal dimensions: stored in row-major blocks for efficient SIMD operations
 * Reference: https://dl.acm.org/doi/abs/10.1145/3725333
 * TODO(lkuffo, high): In this version of PDX we don't use the vertical dimensions
 *
 * @tparam q Quantization type (f32 or u8)
 * @tparam alpha Distance function (l2 or dp)
 */
template <Quantization q = Quantization::f32, DistanceFunction alpha = DistanceFunction::l2>
class PDXLayout {

    using index_t = IndexPDXIVF<q>;
    using scalar_t = skmeans_value_t<q>;
    using cluster_t = Cluster<q>;
    using pruner_t = ADSamplingPruner<q>;
    using searcher_t = PDXearch<q, IndexPDXIVF<q>, alpha>;

  public:
    /**
     * @brief Constructor
     *
     * @param pdx_data Pointer to an already PDX-formatted data buffer
     * @param pruner Reference to the ADSamplingPruner for search operations
     * @param n_points Number of data points
     * @param d Number of dimensions
     * @param hor_data Optional pointer to auxiliary horizontal data for faster pruning
     */
    PDXLayout(scalar_t* pdx_data, pruner_t& pruner, size_t n_points, size_t d, scalar_t* hor_data) {
        index = std::make_unique<index_t>(); // PDXLayout is owner of the Index
        FromBufferToPDXIndex(pdx_data, n_points, d, hor_data);
        searcher = std::make_unique<searcher_t>(*index, pruner);
    }

    /**
     * @brief Initializes the PDX index structure from a data buffer.
     *
     * Partitions the data into clusters of VECTOR_CHUNK_SIZE vectors each,
     * setting up the index structure for PDXearch.
     *
     * @param pdx_data Pointer to PDX-formatted data
     * @param n_points Number of data points
     * @param d Number of dimensions
     * @param hor_data Optional auxiliary horizontal data for the vertical dimensions
     */
    void FromBufferToPDXIndex(
        scalar_t* SKM_RESTRICT pdx_data,
        const size_t n_points,
        const size_t d,
        scalar_t* SKM_RESTRICT hor_data
    ) {
        auto [horizontal_d, vertical_d] = GetDimensionSplit(d);
        size_t n_pdx_clusters = n_points / VECTOR_CHUNK_SIZE;
        const size_t full_clusters = n_points / VECTOR_CHUNK_SIZE;
        const size_t n_remaining = n_points % VECTOR_CHUNK_SIZE;
        if (n_remaining) {
            n_pdx_clusters++;
        }
        index->num_clusters = n_pdx_clusters;
        centroid_ids.resize(n_points);
        std::iota(centroid_ids.begin(), centroid_ids.end(), 0);
        index->num_horizontal_dimensions = horizontal_d;
        index->num_vertical_dimensions = vertical_d;
        index->num_dimensions = d;
        index->clusters.resize(n_pdx_clusters);
        auto pdx_data_p = pdx_data;
        auto hor_data_p = hor_data;
        size_t cluster_idx = 0;
        for (; cluster_idx < full_clusters; cluster_idx++) {
            cluster_t& cluster = index->clusters[cluster_idx];
            cluster.num_embeddings = VECTOR_CHUNK_SIZE;
            cluster.data = pdx_data_p;
            cluster.indices = centroid_ids.data() + (cluster_idx * VECTOR_CHUNK_SIZE);
            cluster.aux_vertical_dimensions_in_horizontal_layout = hor_data_p;
            hor_data_p += VECTOR_CHUNK_SIZE * vertical_d;
            pdx_data_p += VECTOR_CHUNK_SIZE * d;
        }
        if (n_remaining) {
            cluster_t& cluster = index->clusters[cluster_idx];
            cluster.num_embeddings = n_remaining;
            cluster.data = pdx_data_p;
            cluster.indices = centroid_ids.data() + (cluster_idx * VECTOR_CHUNK_SIZE);
            cluster.aux_vertical_dimensions_in_horizontal_layout = hor_data_p;
        }
    }

    /**
     * @brief Get number of vertical and horizontal dimensions.
     * 25% vertical and 75% horizontal.
     *
     * @param d Number of dimensions (cols) in the data
     * @return PDXDimensionSplit
     */
    static PDXDimensionSplit GetDimensionSplit(const size_t d) {
        auto local_proportion_horizontal_dim = PROPORTION_HORIZONTAL_DIM;
        if (d <= 256) {
            local_proportion_horizontal_dim = 0.25;
        }
        size_t horizontal_d =
            static_cast<size_t>(static_cast<double>(d) * local_proportion_horizontal_dim);
        size_t vertical_d = d - horizontal_d;
        if (horizontal_d % H_DIM_SIZE > 0) {
            horizontal_d =
                static_cast<size_t>(
                    std::lround(static_cast<double>(horizontal_d) / static_cast<double>(H_DIM_SIZE))
                ) *
                H_DIM_SIZE;
            vertical_d = d - horizontal_d;
        }
        if (!vertical_d) {
            horizontal_d = H_DIM_SIZE;
            vertical_d = d - horizontal_d;
        }
        if (d <= H_DIM_SIZE) {
            horizontal_d = 0;
            vertical_d = d;
        }
        return {horizontal_d, vertical_d};
    }

    /**
     * @brief Cache-blocked transpose: out(out_rows x out_cols) = in(out_cols x out_rows)^T,
     * both row-major. `in`'s rows are `out_rows`-wide slices starting `in_ld` apart (in_ld may
     * exceed out_rows, e.g. when transposing only the leading columns of a wider row).
     *
     * Tiling keeps both the strided read side and the strided write side within a small
     * working set, instead of sweeping the full `in_ld` (or `out_cols`) stride on every step.
     */
    static void TransposeBlocked(
        const skmeans_value_t<q>* SKM_RESTRICT in,
        skmeans_value_t<q>* SKM_RESTRICT out,
        const size_t out_rows,
        const size_t out_cols,
        const size_t in_ld
    ) {
        constexpr size_t kTile = 64;
        for (size_t rb = 0; rb < out_rows; rb += kTile) {
            const size_t r_end = std::min(rb + kTile, out_rows);
            for (size_t cb = 0; cb < out_cols; cb += kTile) {
                const size_t c_end = std::min(cb + kTile, out_cols);
                for (size_t r = rb; r < r_end; ++r) {
                    for (size_t c = cb; c < c_end; ++c) {
                        out[r * out_cols + c] = in[c * in_ld + r];
                    }
                }
            }
        }
    }

    /**
     * @brief Transform RowMajor matrix to the PDX layout.
     *
     * @tparam q Determines scalar_t
     * @tparam FULLY_TRANSPOSED Whether to do a full ColumMajor transposition every
     * VECTOR_CHUNK_SIZE vectors or the transposition in 25% ColumnMajor and 75% RowMajor dimensions
     * (in blocks of H_DIM_SIZE)
     * @param in_vectors The RowMajor data matrix
     * @param out_pdx_vectors The output buffer of PDX data
     * @param n Number of points (rows) in the data matrix
     * @param d Number of dimensions (cols) in the data matrix
     * @return void
     */
    template <bool FULLY_TRANSPOSED = false, size_t CHUNK_SIZE = VECTOR_CHUNK_SIZE>
    static void PDXify(
        const skmeans_value_t<q>* SKM_RESTRICT in_vectors,
        skmeans_value_t<q>* SKM_RESTRICT out_pdx_vectors,
        const size_t n,
        const size_t d
    ) {
        using scalar_t = skmeans_value_t<q>;

        auto [horizontal_d, vertical_d] = GetDimensionSplit(d);
        assert(horizontal_d % H_DIM_SIZE == 0);

        const size_t full_chunks = n / CHUNK_SIZE;
        const size_t n_remaining = n % CHUNK_SIZE;

        // `in` is `chunk_p` viewed row-major as (rows x d): in(r, c) == chunk_p[r * d + c].
        // Each output view below is row-major too, just written out with plain index math
        // instead of an Eigen expression.
        for (size_t i = 0; i < full_chunks; ++i) {
            auto chunk_offset = (i * CHUNK_SIZE) * d; // Chunk offset is the same in both layouts
            const scalar_t* SKM_RESTRICT chunk_p = in_vectors + chunk_offset;
            scalar_t* SKM_RESTRICT out_chunk_p = out_pdx_vectors + chunk_offset;
            constexpr size_t rows = CHUNK_SIZE;
            if constexpr (FULLY_TRANSPOSED) {
                // out(d x rows) = in(rows x d)^T
                TransposeBlocked(chunk_p, out_chunk_p, d, rows, d);
            } else {
                // Vertical Block: out(vertical_d x rows) = in.leftCols(vertical_d)^T
                TransposeBlocked(chunk_p, out_chunk_p, vertical_d, rows, d);
                out_chunk_p += rows * vertical_d;

                // Horizontal Blocks: contiguous row-slices, no transpose
                for (size_t j = 0; j < horizontal_d; j += H_DIM_SIZE) {
                    for (size_t r = 0; r < rows; ++r) {
                        std::copy_n(
                            chunk_p + r * d + vertical_d + j,
                            H_DIM_SIZE,
                            out_chunk_p + r * H_DIM_SIZE
                        );
                    }
                    out_chunk_p += rows * H_DIM_SIZE;
                }
            }
        }
        if (n_remaining) {
            auto chunk_offset =
                (full_chunks * CHUNK_SIZE) * d; // Chunk offset is the same in both layouts
            const scalar_t* SKM_RESTRICT chunk_p = in_vectors + chunk_offset;
            scalar_t* SKM_RESTRICT out_chunk_p = out_pdx_vectors + chunk_offset;
            const size_t rows = n_remaining;
            if constexpr (FULLY_TRANSPOSED) {
                TransposeBlocked(chunk_p, out_chunk_p, d, rows, d);
            } else {
                // Vertical Block
                TransposeBlocked(chunk_p, out_chunk_p, vertical_d, rows, d);
                out_chunk_p += rows * vertical_d;

                // Horizontal Blocks
                for (size_t j = 0; j < horizontal_d; j += H_DIM_SIZE) {
                    for (size_t r = 0; r < rows; ++r) {
                        std::copy_n(
                            chunk_p + r * d + vertical_d + j,
                            H_DIM_SIZE,
                            out_chunk_p + r * H_DIM_SIZE
                        );
                    }
                    out_chunk_p += rows * H_DIM_SIZE;
                }
            }
        }
    }

    std::unique_ptr<searcher_t> searcher = nullptr;
    std::unique_ptr<index_t> index;

  protected:
    std::vector<uint32_t> centroid_ids;
};

} // namespace skmeans
