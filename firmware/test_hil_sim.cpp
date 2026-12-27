/*
 * Host-side Hardware-in-the-Loop (HIL) simulator verifying the exact C++17
 * decentralized UnitCellController firmware with zero central gradient bus.
 *
 * Trains Task B on N=6 hinge nodes where every node communicates ONLY via
 * NeighborPacket messages with its immediate neighbors (i - 1, i + 1).
 */

#include <cmath>
#include <cstdio>
#include <vector>
#include "unit_cell.hpp"

using namespace metamaterials;

struct PlantState {
    std::vector<float> theta;
    std::vector<float> vel;
};

static PlantState settle_chain(
    const std::vector<UnitCellController>& nodes,
    const std::vector<int>& clamped_idx,
    const std::vector<float>& clamped_val,
    float k_e = 1.0f,
    float inertia = 0.05f,
    float damping = 0.5f,
    float dt = 0.01f,
    int max_steps = 4000
) {
    const size_t n = nodes.size();
    PlantState st{std::vector<float>(n, 0.0f), std::vector<float>(n, 0.0f)};
    std::vector<bool> is_clamped(n, false);
    for (size_t k = 0; k < clamped_idx.size(); ++k) {
        int i = clamped_idx[k];
        is_clamped[i] = true;
        st.theta[i] = clamped_val[k];
    }

    std::vector<NeighborPacket> pkts(n);
    std::vector<float> tau(n, 0.0f);

    for (int step = 0; step < max_steps; ++step) {
        // Phase 1: each node broadcasts its local packet ONLY to neighbors
        for (size_t i = 0; i < n; ++i) {
            pkts[i] = nodes[i].make_packet(st.theta[i]);
        }
        // Phase 2: each node computes its own motor torque locally
        for (size_t i = 0; i < n; ++i) {
            const NeighborPacket* left = (i > 0) ? &pkts[i - 1] : nullptr;
            const NeighborPacket* right = (i + 1 < n) ? &pkts[i + 1] : nullptr;
            tau[i] = nodes[i].compute_motor_torque(st.theta[i], left, right);
        }
        // Phase 3: mechanical plant integration (semi-implicit Euler)
        float max_v = 0.0f;
        for (size_t i = 0; i < n; ++i) {
            if (is_clamped[i]) continue;
            float net = -k_e * st.theta[i] + tau[i] - damping * st.vel[i];
            st.vel[i] += (net / inertia) * dt;
            st.theta[i] += st.vel[i] * dt;
            st.theta[i] = std::max(-1.5707963f, std::min(1.5707963f, st.theta[i]));
            max_v = std::max(max_v, std::fabs(st.vel[i]));
        }
        if (step > 40 && max_v < 1e-6f) break;
    }
    return st;
}

int main() {
    constexpr size_t N = 6;
    std::vector<UnitCellController> nodes;
    for (size_t i = 0; i < N; ++i) {
        UnitConfig cfg;
        cfg.unit_id = static_cast<uint8_t>(i);
        cfg.has_left = (i > 0);
        cfg.has_right = (i + 1 < N);
        cfg.enable_nonreciprocal = true;
        cfg.enable_nnn = false;
        cfg.k_e = 1.0f;
        cfg.tau_max = 2.0f;
        cfg.gamma = 0.30f;
        cfg.reg_weight = 0.05f;
        cfg.k_star = 0.2f;
        cfg.weight_clip = 1.5f;
        cfg.use_cross_area = true;

        LocalWeights init;
        init.k_o = 0.1f;
        init.k_p = 0.01f;
        init.k_a = 0.0f;
        nodes.emplace_back(cfg, init);
    }

    // Task B (N=6): U2(+) -> U5(+), U5(+) -> U2(-)
    struct Target { std::vector<int> ii; std::vector<float> iv; std::vector<int> oi; std::vector<float> ov; };
    const std::vector<Target> targets = {
        {{1}, {0.5f}, {4}, {+0.3f}},
        {{4}, {0.5f}, {1}, {-0.3f}},
    };

    float final_mse = 0.0f;
    for (int ep = 0; ep < 900; ++ep) {
        for (const auto& t : targets) {
            PlantState st_f = settle_chain(nodes, t.ii, t.iv);
            for (size_t i = 0; i < N; ++i) nodes[i].record_free_phase(st_f.theta[i]);

            std::vector<int> cl_i = t.ii;
            std::vector<float> cl_v = t.iv;
            cl_i.insert(cl_i.end(), t.oi.begin(), t.oi.end());
            cl_v.insert(cl_v.end(), t.ov.begin(), t.ov.end());
            PlantState st_c = settle_chain(nodes, cl_i, cl_v);
            for (size_t i = 0; i < N; ++i) nodes[i].record_clamped_phase(st_c.theta[i]);

            // Strictly local neighbor-only update (i reads only i+1)
            for (size_t i = 0; i < N; ++i) {
                float rf = (i + 1 < N) ? nodes[i + 1].theta_free : 0.0f;
                float rc = (i + 1 < N) ? nodes[i + 1].theta_clamped : 0.0f;
                nodes[i].apply_contrastive_update(rf, rc);
            }
        }
    }

    // Evaluate with clamps released (only input applied)
    for (const auto& t : targets) {
        PlantState st = settle_chain(nodes, t.ii, t.iv);
        float err = st.theta[t.oi[0]] - t.ov[0];
        final_mse += err * err;
    }
    final_mse /= static_cast<float>(targets.size());

    std::printf("C++ Decentralized HIL Firmware Simulation (Task B, N=6, NN non-reciprocal)\n");
    std::printf("Final MSE: %.6e rad^2\n", final_mse);
    for (size_t i = 0; i + 1 < N; ++i) {
        std::printf("  Bond (%zu,%zu): k_p=%+.4f  k_a=%+.4f  K[i,i+1]=%+.4f  K[i+1,i]=%+.4f\n",
                    i, i + 1, nodes[i].w.k_p, nodes[i].w.k_a,
                    -(nodes[i].w.k_p - nodes[i].w.k_a),
                    -(nodes[i].w.k_p + nodes[i].w.k_a));
    }

    bool ok = (final_mse < 1e-2f);
    std::printf("HIL Status: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
