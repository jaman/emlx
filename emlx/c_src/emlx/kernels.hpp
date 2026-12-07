#pragma once

#include "mlx/mlx.h"

namespace emlx {
namespace kernels {

mlx::core::array group_norm(const mlx::core::array &x,
                            const mlx::core::array &weight,
                            const mlx::core::array &bias, int groups,
                            float eps, mlx::core::StreamOrDevice s = {});

mlx::core::array nearest_upsample_2x(const mlx::core::array &x,
                                     mlx::core::StreamOrDevice s = {});

std::vector<mlx::core::array>
gated_delta(const mlx::core::array &q, const mlx::core::array &k,
            const mlx::core::array &v, const mlx::core::array &g,
            const mlx::core::array &beta, const mlx::core::array &state,
            bool keep_steps, mlx::core::StreamOrDevice s = {});

std::vector<mlx::core::array> gated_delta_projections(
    const mlx::core::array &q, const mlx::core::array &k,
    const mlx::core::array &v, const mlx::core::array &a,
    const mlx::core::array &b, const mlx::core::array &decay_rate,
    const mlx::core::array &dt_bias, const mlx::core::array &state,
    bool keep_steps, mlx::core::StreamOrDevice s = {});

}
}
