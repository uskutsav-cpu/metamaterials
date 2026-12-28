#pragma once
/*
 * Decentralized hinge unit-cell controller for physical contrastive learning.
 *
 * Strictly local communication: each node i exchanges ONLY scalar messages
 * (angle delta_theta, contrast delta_theta^C - delta_theta^F, and its own
 * bond parameters) with nearest neighbors (i +/- 1) and, when NNN mode is
 * enabled, next-nearest neighbors (i +/- 2).
 *
 * No central PC or global gradient bus participates in control or learning.
 * Matches src/metamaterials/params.py and src/metamaterials/learning.py exactly.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace metamaterials {

struct NeighborPacket {
    uint8_t sender_id = 0;
    float theta = 0.0f;         // Current or free-phase deflection (rad)
    float diff_mag = 0.0f;      // |delta_theta^C - delta_theta^F| (for local alpha_i)
    float k_p_bond = 0.0f;      // Sender's outgoing NN reciprocal bond k_{sender}^p
    float k_a_bond = 0.0f;      // Sender's outgoing NN non-reciprocal bond k_{sender}^a
    float k_pp_bond = 0.0f;     // Sender's outgoing NNN reciprocal bond k_{sender}^{pp}
    float k_aa_bond = 0.0f;     // Sender's outgoing NNN non-reciprocal bond k_{sender}^{aa}
};

struct UnitConfig {
    uint8_t unit_id = 0;
    bool has_left = false;
    bool has_right = false;
    bool has_left2 = false;
    bool has_right2 = false;
    bool enable_nonreciprocal = true;
    bool enable_nnn = false;
    bool use_cross_area = true; // true: signed-area path-dependent rule; false: delta_mag sign alpha
    bool enable_stability_guard = false; // local symmetric-feedback loop guard (caps k+ * k- <= cap)

    // Calibrated hardware parameters (from Phase 4 system ID)
    float k_e = 1.0f;           // Passive flexural hinge stiffness (N*m/rad)
    float tau_max = 1.2f;       // Hard saturation torque (N*m)
    float deadband = 0.0f;      // Motor deadband torque (N*m)
    float deadband_comp = 0.0f; // Firmware feed-forward deadband pre-compensation (N*m)
    float dither_amp = 0.0f;    // Zero-mean high-frequency PWM anti-stiction dither (N*m)
    float torque_lsb = 0.0f;    // PWM torque quantization step (0 = off)
    float k_t = 0.8f;           // Torque constant (N*m/A)
    float theta_max = 1.5707963f;  // Hard angular stop (rad, pi/2)
    float enc_offset = 0.0f;    // Zeroed encoder offset (rad)

    // Learning hyperparameters
    float gamma = 0.05f;
    float reg_weight = -1.0f;   // < 0 uses exact default 2 * gamma
    float k_star = 0.1f;        // > -k_e monostable, < -k_e bistable/multistable
    float weight_clip = 2.0f;
};

struct LocalWeights {
    float k_o = 0.1f;           // Self-stiffness k_i^o
    float k_p = 0.01f;          // Outgoing NN bond (i -> i+1) reciprocal k_i^p
    float k_a = 0.0f;           // Outgoing NN bond (i -> i+1) non-reciprocal k_i^a
    float k_pp = 0.0f;          // Outgoing NNN bond (i -> i+2) reciprocal k_i^{pp}
    float k_aa = 0.0f;          // Outgoing NNN bond (i -> i+2) non-reciprocal k_i^{aa}
};

struct TelemetryFrame {
    uint8_t unit_id = 0;
    float theta_free = 0.0f;
    float theta_clamped = 0.0f;
    mutable float dither_sign = 1.0f;
    float k_o = 0.0f;
    float k_p = 0.0f;
    float k_a = 0.0f;
    float k_pp = 0.0f;
    float k_aa = 0.0f;
    float tau_motor = 0.0f;
};

class UnitCellController {
public:
    UnitConfig cfg;
    LocalWeights w;
    float theta_free = 0.0f;
    float theta_clamped = 0.0f;
    mutable float dither_sign = 1.0f;

    explicit UnitCellController(const UnitConfig& config, const LocalWeights& init = LocalWeights{})
        : cfg(config), w(init) {
        if (!cfg.enable_nonreciprocal) {
            w.k_a = 0.0f;
            w.k_aa = 0.0f;
        }
        if (!cfg.enable_nnn) {
            w.k_pp = 0.0f;
            w.k_aa = 0.0f;
        }
    }

    float zero_encoder(float raw_angle_rad) const {
        return clampf(raw_angle_rad - cfg.enc_offset, -cfg.theta_max, cfg.theta_max);
    }

    NeighborPacket make_packet(float current_theta) const {
        NeighborPacket pkt;
        pkt.sender_id = cfg.unit_id;
        pkt.theta = current_theta;
        pkt.diff_mag = std::fabs(theta_clamped - theta_free);
        pkt.k_p_bond = w.k_p;
        pkt.k_a_bond = w.k_a;
        pkt.k_pp_bond = w.k_pp;
        pkt.k_aa_bond = w.k_aa;
        return pkt;
    }

    /*
     * Compute real-time clipped motor torque tau_i^motor from local state and
     * neighbor packets (mirrors -(K_active @ delta_theta)_i).
     */
    float compute_motor_torque(
        float th_self,
        const NeighborPacket* left,
        const NeighborPacket* right,
        const NeighborPacket* left2 = nullptr,
        const NeighborPacket* right2 = nullptr
    ) const {
        float tau = -w.k_o * th_self;
        if (cfg.has_left && left != nullptr) {
            tau += (left->k_p_bond + left->k_a_bond) * left->theta;
        }
        if (cfg.has_right && right != nullptr) {
            tau += (w.k_p - w.k_a) * right->theta;
        }
        if (cfg.enable_nnn) {
            if (cfg.has_left2 && left2 != nullptr) {
                tau += (left2->k_pp_bond + left2->k_aa_bond) * left2->theta;
            }
            if (cfg.has_right2 && right2 != nullptr) {
                tau += (w.k_pp - w.k_aa) * right2->theta;
            }
        }
        return apply_motor_limits(tau);
    }

    void record_free_phase(float th_f) {
        theta_free = th_f;
    }

    void record_clamped_phase(float th_c) {
        theta_clamped = th_c;
    }

    /*
     * Execute strictly local path-dependent contrastive learning update.
     * Unit i owns k_i^o and its outgoing bonds (i -> i+1) and (i -> i+2).
     * It only needs Free/Clamped deflections from right (i+1) and right2 (i+2).
     */
    void apply_contrastive_update(
        float th_right_free,
        float th_right_clamped,
        float th_right2_free = 0.0f,
        float th_right2_clamped = 0.0f
    ) {
        const float gamma = cfg.gamma;
        const float reg = (cfg.reg_weight < 0.0f) ? (2.0f * gamma) : cfg.reg_weight;

        // Gershgorin-regularized self-stiffness update
        const float dk_o =
            -0.5f * gamma * (theta_clamped * theta_clamped - theta_free * theta_free)
            - reg * (w.k_o - cfg.k_star);
        w.k_o = clampf(w.k_o + dk_o, -cfg.weight_clip, cfg.weight_clip);

        const float d_self = std::fabs(theta_clamped - theta_free);

        // Outgoing nearest-neighbor bond (i -> i+1)
        if (cfg.has_right) {
            const float corr =
                theta_clamped * th_right_clamped - theta_free * th_right_free;
                w.k_p = clampf(w.k_p + gamma * corr, -cfg.weight_clip, cfg.weight_clip);
            if (cfg.enable_nonreciprocal) {
                if (cfg.use_cross_area) {
                    const float area =
                        theta_free * th_right_clamped - theta_clamped * th_right_free;
                    w.k_a = clampf(w.k_a + gamma * area, -cfg.weight_clip, cfg.weight_clip);
                } else {
                    const float d_right = std::fabs(th_right_clamped - th_right_free);
                    const float alpha = local_alpha(d_right - d_self);
                    w.k_a = clampf(w.k_a + alpha * gamma * corr, -cfg.weight_clip, cfg.weight_clip);
                }
            }
            if (cfg.enable_stability_guard) {
                apply_bond_loop_guard(w.k_p, w.k_a, 0.46f * (cfg.k_e + std::max(0.0f, w.k_o)));
            }
        }

        // Outgoing next-nearest-neighbor bond (i -> i+2)
        if (cfg.enable_nnn && cfg.has_right2) {
            const float corr2 =
                theta_clamped * th_right2_clamped - theta_free * th_right2_free;
            w.k_pp = clampf(w.k_pp + gamma * corr2, -cfg.weight_clip, cfg.weight_clip);
            if (cfg.enable_nonreciprocal) {
                if (cfg.use_cross_area) {
                    const float area2 =
                        theta_free * th_right2_clamped - theta_clamped * th_right2_free;
                    w.k_aa = clampf(w.k_aa + gamma * area2, -cfg.weight_clip, cfg.weight_clip);
                } else {
                    const float d_right2 = std::fabs(th_right2_clamped - th_right2_free);
                    const float alpha2 = local_alpha(d_right2 - d_self);
                    w.k_aa = clampf(w.k_aa + alpha2 * gamma * corr2, -cfg.weight_clip, cfg.weight_clip);
                }
            }
            if (cfg.enable_stability_guard) {
                apply_bond_loop_guard(w.k_pp, w.k_aa, 0.30f * (cfg.k_e + std::max(0.0f, w.k_o)));
            }
        }
    }

    float torque_to_pwm_duty(float tau_cmd) const {
        if (cfg.tau_max <= 0.0f) return 0.0f;
        return clampf(tau_cmd / cfg.tau_max, -1.0f, 1.0f);
    }

    TelemetryFrame make_telemetry(float last_tau_motor) const {
        TelemetryFrame f;
        f.unit_id = cfg.unit_id;
        f.theta_free = theta_free;
        f.theta_clamped = theta_clamped;
        f.k_o = w.k_o;
        f.k_p = w.k_p;
        f.k_a = w.k_a;
        f.k_pp = w.k_pp;
        f.k_aa = w.k_aa;
        f.tau_motor = last_tau_motor;
        return f;
    }

private:
    static float clampf(float x, float lo, float hi) {
        return std::max(lo, std::min(hi, x));
    }

    static float local_alpha(float diff) {
        if (diff > 1e-7f) return 1.0f;
        if (diff < -1e-7f) return -1.0f;
        return 0.0f;
    }

    static void apply_bond_loop_guard(float& kp, float& ka, float sym_cap) {
        // Positive-feedback instability arises from reciprocal |kp| > sym_cap when kp^2 - ka^2 > sym_cap^2.
        // Odd non-reciprocal coupling ka (opposite-sign off-diagonals) stabilizes complex eigenvalues!
        const float prod = kp * kp - ka * ka;
        const float max_prod = sym_cap * sym_cap;
        if (prod > max_prod) {
            const float target_kp = std::sqrt(max_prod + ka * ka);
            kp = (kp >= 0.0f ? 1.0f : -1.0f) * std::min(std::fabs(kp), target_kp);
        }
    }

    float apply_motor_limits(float tau_raw) const {
        dither_sign = -dither_sign;
        float tau = tau_raw + cfg.dither_amp * dither_sign;
        if (cfg.deadband_comp > 0.0f && std::fabs(tau_raw) > 1e-6f) {
            tau += (tau_raw > 0.0f ? cfg.deadband_comp : -cfg.deadband_comp);
        }
        if (cfg.deadband > 0.0f) {
            const float mag = std::max(0.0f, std::fabs(tau) - cfg.deadband);
            tau = (tau >= 0.0f ? 1.0f : -1.0f) * mag;
        }
        tau = clampf(tau, -cfg.tau_max, cfg.tau_max);
        if (cfg.torque_lsb > 0.0f) {
            tau = std::round(tau / cfg.torque_lsb) * cfg.torque_lsb;
            tau = clampf(tau, -cfg.tau_max, cfg.tau_max);
        }
        return tau;
    }
};

} // namespace metamaterials
