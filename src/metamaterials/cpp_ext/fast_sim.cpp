/*
 * Multithreaded C++17 nonlinear 2nd-order RK4 forward engine and local
 * contrastive learning batch simulator for 1D non-reciprocal hinge chains.
 *
 * Exposes a clean C ABI for Python ctypes integration with zero external
 * dependencies beyond the standard C++17 library.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <thread>
#include <vector>

namespace {

inline double apply_actuation_limits(
    double tau_raw,
    double tau_max,
    double deadband,
    double deadband_comp,
    double dither_val,
    double torque_lsb
) {
    double tau = tau_raw + dither_val;
    if (deadband_comp > 0.0 && std::fabs(tau_raw) > 1e-6) {
        tau += (tau_raw > 0.0 ? deadband_comp : -deadband_comp);
    }
    if (deadband > 0.0) {
        double mag = std::max(0.0, std::fabs(tau) - deadband);
        tau = (tau >= 0.0 ? 1.0 : -1.0) * mag;
    }
    tau = std::max(-tau_max, std::min(tau_max, tau));
    if (torque_lsb > 0.0) {
        tau = std::round(tau / torque_lsb) * torque_lsb;
        tau = std::max(-tau_max, std::min(tau_max, tau));
    }
    return tau;
}

struct SimPhys {
    int n = 6;
    double inertia = 0.05;
    double damping = 0.5;
    double theta_max = 1.5707963267948966;
    double dt = 0.01;
    double t_max = 25.0;
    double vel_tol = 1e-6;
    double torque_tol = 1e-5;
    double torque_lsb = 0.0;
    double coulomb_friction = 0.0;
    double deadband_comp = 0.0;
    double dither_amp = 0.0;
    int delay_steps = 0;
    double packet_drop_prob = 0.0;
};

/*
 * Exact 2nd-order inertial RK4 solver on an N-unit chain.
 * Supports optional ring-buffer neighbor communication delay, stochastic packet
 * drops (holding last received neighbor angle), Coulomb joint friction,
 * deadband + feed-forward deadband compensation + dither, and PWM quantization.
 */
int solve_rk4_chain(
    const SimPhys& cfg,
    const double* k_e,
    const double* tau_max,
    const double* deadband,
    const double* k_act_neg, // N*N row-major: -K_active
    const uint8_t* clamped_mask,
    const double* clamped_val,
    const uint8_t* nudge_mask,
    const double* nudge_val,
    double nudge_beta,
    const double* tau_ext,
    double* theta,           // in/out length N
    double* vel_out,         // out length N (optional)
    double* tau_mot_out,     // out length N (optional)
    int* steps_out,
    std::mt19937* rng = nullptr
) {
    const int n = cfg.n;
    const double inv_i = 1.0 / cfg.inertia;
    const double eta = cfg.damping;
    const double th_max = cfg.theta_max;
    const double dt = cfg.dt;
    const int max_steps = std::max(1, static_cast<int>(std::ceil(cfg.t_max / dt)));
    const bool use_comms_impair = (cfg.delay_steps > 0 || cfg.packet_drop_prob > 0.0);

    std::vector<double> vel(n, 0.0);
    for (int i = 0; i < n; ++i) {
        theta[i] = std::max(-th_max, std::min(th_max, theta[i]));
        if (clamped_mask && clamped_mask[i]) {
            theta[i] = std::max(-th_max, std::min(th_max, clamped_val[i]));
            vel[i] = 0.0;
        }
    }

    // Ring buffer for delayed/dropped neighbor readings
    const int buf_len = std::max(1, cfg.delay_steps + 1);
    std::vector<double> ring;
    std::vector<double> perceived_neighbor; // n * n perceived theta_j at node i
    int ring_head = 0;
    if (use_comms_impair) {
        ring.assign(buf_len * n, 0.0);
        perceived_neighbor.assign(n * n, 0.0);
        for (int b = 0; b < buf_len; ++b) {
            for (int i = 0; i < n; ++i) ring[b * n + i] = theta[i];
        }
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) perceived_neighbor[i * n + j] = theta[j];
        }
    }
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    std::vector<double> tau_mot(n, 0.0);
    std::vector<double> tau_net(n, 0.0);

    auto eval_forces = [&](const double* th, const double* v, double dither_phase, double* acc_dst) {
        for (int i = 0; i < n; ++i) {
            if (clamped_mask && clamped_mask[i]) {
                acc_dst[i] = 0.0;
                tau_net[i] = 0.0;
                continue;
            }
            const double* row = k_act_neg + i * n;
            double tc = 0.0;
            if (!use_comms_impair) {
                for (int j = 0; j < n; ++j) tc += row[j] * th[j];
            } else {
                for (int j = 0; j < n; ++j) {
                    const double th_j = (j == i) ? th[i] : perceived_neighbor[i * n + j];
                    tc += row[j] * th_j;
                }
            }
            const double dither = (cfg.dither_amp > 0.0) ? (cfg.dither_amp * dither_phase) : 0.0;
            const double tm = apply_actuation_limits(
                tc, tau_max[i], deadband[i], cfg.deadband_comp, dither, cfg.torque_lsb
            );
            tau_mot[i] = tm;
            double tn = -k_e[i] * th[i] + tm;
            if (tau_ext) tn += tau_ext[i];
            if (nudge_mask && nudge_mask[i]) {
                tn += nudge_beta * (nudge_val[i] - th[i]);
            }
            if (cfg.coulomb_friction > 0.0) {
                // Smooth regularized Coulomb stiction/friction
                tn -= cfg.coulomb_friction * std::tanh(v[i] / 1e-3);
            }
            tau_net[i] = tn;
            acc_dst[i] = (tn - eta * v[i]) * inv_i;
        }
    };

    std::vector<double> k1x(n), k1v(n), k2x(n), k2v(n), k3x(n), k3v(n), k4x(n), k4v(n);
    std::vector<double> th_tmp(n), v_tmp(n);

    int converged = 0;
    int step = 0;
    for (step = 1; step <= max_steps; ++step) {
        if (use_comms_impair) {
            const int delayed_slot = (ring_head + 1) % buf_len;
            for (int i = 0; i < n; ++i) {
                ring[ring_head * n + i] = theta[i];
            }
            ring_head = delayed_slot;
            for (int i = 0; i < n; ++i) {
                for (int j = std::max(0, i - 2); j <= std::min(n - 1, i + 2); ++j) {
                    if (j == i) continue;
                    bool drop = (cfg.packet_drop_prob > 0.0 && rng != nullptr && u01(*rng) < cfg.packet_drop_prob);
                    if (!drop) {
                        perceived_neighbor[i * n + j] = ring[delayed_slot * n + j];
                    }
                }
            }
        }

        const double dither_sign = (step & 1) ? 1.0 : -1.0;

        // Stage 1
        for (int i = 0; i < n; ++i) k1x[i] = vel[i];
        eval_forces(theta, vel.data(), dither_sign, k1v.data());

        // Stage 2
        for (int i = 0; i < n; ++i) {
            if (clamped_mask && clamped_mask[i]) {
                th_tmp[i] = clamped_val[i];
                v_tmp[i] = 0.0;
            } else {
                th_tmp[i] = std::max(-th_max, std::min(th_max, theta[i] + 0.5 * dt * k1x[i]));
                v_tmp[i] = vel[i] + 0.5 * dt * k1v[i];
            }
            k2x[i] = v_tmp[i];
        }
        eval_forces(th_tmp.data(), v_tmp.data(), dither_sign, k2v.data());

        // Stage 3
        for (int i = 0; i < n; ++i) {
            if (clamped_mask && clamped_mask[i]) {
                th_tmp[i] = clamped_val[i];
                v_tmp[i] = 0.0;
            } else {
                th_tmp[i] = std::max(-th_max, std::min(th_max, theta[i] + 0.5 * dt * k2x[i]));
                v_tmp[i] = vel[i] + 0.5 * dt * k2v[i];
            }
            k3x[i] = v_tmp[i];
        }
        eval_forces(th_tmp.data(), v_tmp.data(), dither_sign, k3v.data());

        // Stage 4
        for (int i = 0; i < n; ++i) {
            if (clamped_mask && clamped_mask[i]) {
                th_tmp[i] = clamped_val[i];
                v_tmp[i] = 0.0;
            } else {
                th_tmp[i] = std::max(-th_max, std::min(th_max, theta[i] + dt * k3x[i]));
                v_tmp[i] = vel[i] + dt * k3v[i];
            }
            k4x[i] = v_tmp[i];
        }
        eval_forces(th_tmp.data(), v_tmp.data(), dither_sign, k4v.data());

        for (int i = 0; i < n; ++i) {
            if (clamped_mask && clamped_mask[i]) {
                theta[i] = std::max(-th_max, std::min(th_max, clamped_val[i]));
                vel[i] = 0.0;
                continue;
            }
            theta[i] += (dt / 6.0) * (k1x[i] + 2.0 * k2x[i] + 2.0 * k3x[i] + k4x[i]);
            vel[i]   += (dt / 6.0) * (k1v[i] + 2.0 * k2v[i] + 2.0 * k3v[i] + k4v[i]);
            if (theta[i] >= th_max) {
                theta[i] = th_max;
                if (vel[i] > 0.0) vel[i] = 0.0;
            } else if (theta[i] <= -th_max) {
                theta[i] = -th_max;
                if (vel[i] < 0.0) vel[i] = 0.0;
            }
        }

        if (step >= 20 && (step % 5 == 0 || step == max_steps)) {
            double max_v = 0.0;
            for (int i = 0; i < n; ++i) {
                if (!(clamped_mask && clamped_mask[i])) {
                    max_v = std::max(max_v, std::fabs(vel[i]));
                }
            }
            if (max_v < cfg.vel_tol) {
                eval_forces(theta, vel.data(), 0.0, k1v.data());
                double max_t = 0.0;
                for (int i = 0; i < n; ++i) {
                    if (clamped_mask && clamped_mask[i]) continue;
                    bool blocked_hi = (theta[i] >= th_max - 1e-12) && (tau_net[i] > 0.0);
                    bool blocked_lo = (theta[i] <= -th_max + 1e-12) && (tau_net[i] < 0.0);
                    if (!blocked_hi && !blocked_lo) {
                        max_t = std::max(max_t, std::fabs(tau_net[i]));
                    }
                }
                const double eff_tol = std::max(cfg.torque_tol, cfg.coulomb_friction + cfg.torque_lsb + cfg.dither_amp);
                if (max_t <= eff_tol) {
                    converged = 1;
                    break;
                }
            }
        }
    }

    eval_forces(theta, vel.data(), 0.0, k1v.data());
    if (vel_out) {
        for (int i = 0; i < n; ++i) vel_out[i] = vel[i];
    }
    if (tau_mot_out) {
        for (int i = 0; i < n; ++i) tau_mot_out[i] = tau_mot[i];
    }
    if (steps_out) *steps_out = step;
    return converged;
}

inline void build_k_act_neg(
    int n,
    bool use_nr,
    bool use_nnn,
    const double* k_o,
    const double* k_p,
    const double* k_a,
    const double* k_pp,
    const double* k_aa,
    double* k_act_neg
) {
    std::fill(k_act_neg, k_act_neg + n * n, 0.0);
    for (int i = 0; i < n; ++i) {
        k_act_neg[i * n + i] = -k_o[i];
    }
    for (int i = 0; i < n - 1; ++i) {
        const double ka = use_nr ? k_a[i] : 0.0;
        k_act_neg[i * n + (i + 1)] = (k_p[i] - ka);
        k_act_neg[(i + 1) * n + i] = (k_p[i] + ka);
    }
    if (use_nnn && n >= 3) {
        for (int i = 0; i < n - 2; ++i) {
            const double kaa = use_nr ? k_aa[i] : 0.0;
            k_act_neg[i * n + (i + 2)] = (k_pp[i] - kaa);
            k_act_neg[(i + 2) * n + i] = (k_pp[i] + kaa);
        }
    }
}

/*
 * Strictly local per-node Gershgorin disk projection:
 *   Ensures k_i^e + k_i^o >= min_diag and caps row i's incoming couplings so
 *   sum_{j != i} |K_{ij}| <= (1 - margin_eps) * (k_i^e + k_i^o).
 *   For non-reciprocal modes (a, aa), each directed coupling belongs to a
 *   unique row i, so row projection is 100% local to unit i with zero cross-row
 *   coupling. For reciprocal modes (p, pp), takes min(scale_r, scale_s) to
 *   preserve exact K = K^T symmetry.
 */
inline void apply_local_gershgorin_projection(
    int n,
    bool use_nr,
    bool use_nnn,
    const double* k_e,
    double* k_o,
    double* k_p,
    double* k_a,
    double* k_pp,
    double* k_aa,
    double margin_eps = 0.06,
    double min_diag = 0.30
) {
    for (int i = 0; i < n; ++i) {
        if (k_e[i] + k_o[i] < min_diag) {
            k_o[i] = min_diag - k_e[i];
        }
    }
    if (use_nr) {
        // Bond-local positive-feedback loop guard:
        // Determinant of 2-node loop is d_r*d_s - (k_p^2 - k_a^2).
        // Opposite-sign off-diagonals (|k_a| >= |k_p|) produce stable complex
        // eigenvalues regardless of |k_a|; instability arises only when
        // symmetric positive-feedback loop gain (k_p^2 - k_a^2) exceeds cap^2.
        const double nn_factor = use_nnn ? 0.34 : 0.46;
        for (int i = 0; i < n - 1; ++i) {
            const double d_avg = std::sqrt((k_e[i] + k_o[i]) * (k_e[i + 1] + k_o[i + 1]));
            const double cap2 = (nn_factor * d_avg) * (nn_factor * d_avg);
            const double prod = k_p[i] * k_p[i] - k_a[i] * k_a[i];
            if (prod > cap2) {
                const double kp_max = std::sqrt(cap2 + k_a[i] * k_a[i]);
                k_p[i] = (k_p[i] >= 0.0 ? 1.0 : -1.0) * std::min(std::fabs(k_p[i]), kp_max);
            }
        }
        if (use_nnn && n >= 3) {
            const double nnn_factor = 0.26;
            for (int i = 0; i < n - 2; ++i) {
                const double d_avg = std::sqrt((k_e[i] + k_o[i]) * (k_e[i + 2] + k_o[i + 2]));
                const double cap2 = (nnn_factor * d_avg) * (nnn_factor * d_avg);
                const double prod = k_pp[i] * k_pp[i] - k_aa[i] * k_aa[i];
                if (prod > cap2) {
                    const double kpp_max = std::sqrt(cap2 + k_aa[i] * k_aa[i]);
                    k_pp[i] = (k_pp[i] >= 0.0 ? 1.0 : -1.0) * std::min(std::fabs(k_pp[i]), kpp_max);
                }
            }
        }
    } else {
        std::vector<double> scale(n, 1.0);
        for (int i = 0; i < n; ++i) {
            double r = 0.0;
            if (i - 1 >= 0) r += std::fabs(k_p[i - 1]);
            if (i < n - 1)  r += std::fabs(k_p[i]);
            if (use_nnn && n >= 3) {
                if (i - 2 >= 0) r += std::fabs(k_pp[i - 2]);
                if (i < n - 2)  r += std::fabs(k_pp[i]);
            }
            const double cap = (1.0 - margin_eps) * (k_e[i] + k_o[i]);
            if (r > cap && r > 1e-15) {
                scale[i] = cap / r;
            }
        }
        for (int i = 0; i < n - 1; ++i) {
            k_p[i] *= std::min(scale[i], scale[i + 1]);
        }
        if (use_nnn && n >= 3) {
            for (int i = 0; i < n - 2; ++i) {
                k_pp[i] *= std::min(scale[i], scale[i + 2]);
            }
        }
    }
}

inline void update_weights_step(
    int n,
    int rule_id,
    bool use_nr,
    bool use_nnn,
    bool use_gersh_proj,
    double gamma_eff,
    double reg_eff,
    double k_star,
    double weight_clip,
    double nudge_beta,
    const double* k_e,
    const double* th_f,
    const double* th_c,
    const double* th_c_neg, // non-null only for rule_id == 2 (two-sided +/- beta nudge)
    double* k_o,
    double* k_p,
    double* k_a,
    double* k_pp,
    double* k_aa
) {
    auto clp = [weight_clip](double x) {
        return std::max(-weight_clip, std::min(weight_clip, x));
    };

    if (rule_id == 2 && th_c_neg != nullptr && nudge_beta > 0.0) {
        // Two-sided weak nudge: contrast (C(+beta) - C(-beta)) / (2 * beta)
        const double scale = gamma_eff / (2.0 * nudge_beta);
        for (int i = 0; i < n; ++i) {
            const double dko = -0.5 * scale * (th_c[i] * th_c[i] - th_c_neg[i] * th_c_neg[i])
                               - reg_eff * (k_o[i] - k_star);
            k_o[i] = clp(k_o[i] + dko);
        }
        auto bond_twosided = [&](int d, double* kp_arr, double* ka_arr) {
            for (int r = 0; r < n - d; ++r) {
                const int s = r + d;
                const double corr = th_c[r] * th_c[s] - th_c_neg[r] * th_c_neg[s];
                kp_arr[r] = clp(kp_arr[r] + scale * corr);
                if (use_nr) {
                    // Two-sided signed area relative to free midpoint
                    const double area = th_f[r] * (th_c[s] - th_c_neg[s]) - (th_c[r] - th_c_neg[r]) * th_f[s];
                    ka_arr[r] = clp(ka_arr[r] + scale * area);
                }
            }
        };
        bond_twosided(1, k_p, k_a);
        if (use_nnn && n >= 3) bond_twosided(2, k_pp, k_aa);
    } else {
        for (int i = 0; i < n; ++i) {
            const double dko = -0.5 * gamma_eff * (th_c[i] * th_c[i] - th_f[i] * th_f[i])
                               - reg_eff * (k_o[i] - k_star);
            k_o[i] = clp(k_o[i] + dko);
        }
        auto bond_std = [&](int d, double* kp_arr, double* ka_arr) {
            for (int r = 0; r < n - d; ++r) {
                const int s = r + d;
                const double corr = th_c[r] * th_c[s] - th_f[r] * th_f[s];
                if (rule_id == 3) {
                    // Directed clamped error rule
                    const double dk_plus  = gamma_eff * (th_c[s] - th_f[s]) * th_c[r];
                    const double dk_minus = gamma_eff * (th_c[r] - th_f[r]) * th_c[s];
                    kp_arr[r] = clp(kp_arr[r] + 0.5 * (dk_plus + dk_minus));
                    if (use_nr) {
                        ka_arr[r] = clp(ka_arr[r] + 0.5 * (dk_plus - dk_minus));
                    }
                } else {
                    kp_arr[r] = clp(kp_arr[r] + gamma_eff * corr);
                    if (use_nr) {
                        if (rule_id == 4) {
                            const double dr = std::fabs(th_c[r] - th_f[r]);
                            const double ds = std::fabs(th_c[s] - th_f[s]);
                            const double alpha = (std::fabs(ds - dr) > 1e-12) ? ((ds > dr) ? 1.0 : -1.0) : 0.0;
                            ka_arr[r] = clp(ka_arr[r] + alpha * gamma_eff * corr);
                        } else {
                            // rule_id 0 or 1: cross_area
                            const double area = th_f[r] * th_c[s] - th_c[r] * th_f[s];
                            ka_arr[r] = clp(ka_arr[r] + gamma_eff * area);
                        }
                    }
                }
            }
        };
        bond_std(1, k_p, k_a);
        if (use_nnn && n >= 3) bond_std(2, k_pp, k_aa);
    }

    if (use_gersh_proj || rule_id == 1) {
        apply_local_gershgorin_projection(n, use_nr, use_nnn, k_e, k_o, k_p, k_a, k_pp, k_aa);
    }
}

} // namespace

extern "C" {

int mm_rk4_solve_single(
    int n,
    const double* k_e,
    const double* tau_max,
    const double* deadband,
    const double* k_act_neg,
    const uint8_t* clamped_mask,
    const double* clamped_val,
    const uint8_t* nudge_mask,
    const double* nudge_val,
    double nudge_beta,
    const double* tau_ext,
    double inertia,
    double damping,
    double theta_max,
    double dt,
    double t_max,
    double vel_tol,
    double torque_tol,
    double torque_lsb,
    double coulomb_friction,
    double deadband_comp,
    double dither_amp,
    int delay_steps,
    double packet_drop_prob,
    uint64_t seed,
    double* theta_inout,
    double* vel_out,
    double* tau_mot_out,
    int* steps_out
) {
    SimPhys cfg;
    cfg.n = n;
    cfg.inertia = inertia;
    cfg.damping = damping;
    cfg.theta_max = theta_max;
    cfg.dt = dt;
    cfg.t_max = t_max;
    cfg.vel_tol = vel_tol;
    cfg.torque_tol = torque_tol;
    cfg.torque_lsb = torque_lsb;
    cfg.coulomb_friction = coulomb_friction;
    cfg.deadband_comp = deadband_comp;
    cfg.dither_amp = dither_amp;
    cfg.delay_steps = delay_steps;
    cfg.packet_drop_prob = packet_drop_prob;
    std::mt19937 rng(static_cast<uint32_t>(seed));
    return solve_rk4_chain(
        cfg, k_e, tau_max, deadband, k_act_neg,
        clamped_mask, clamped_val, nudge_mask, nudge_val, nudge_beta,
        tau_ext, theta_inout, vel_out, tau_mot_out, steps_out, &rng
    );
}

void mm_train_batch_rk4(
    int n_trials,
    int n_units,
    int n_targets,
    int n_in,
    int n_out,
    const int64_t* input_idx,   // (B, N_T, n_in)
    const double* input_val,    // (B, N_T, n_in)
    const int64_t* output_idx,  // (B, N_T, n_out)
    const double* output_val,   // (B, N_T, n_out)
    int mode_code,              // 0=p, 1=a, 2=pp, 3=aa
    int rule_id,                // 0=cross_area, 1=cross_area_gersh, 2=two_sided_nudge, 3=directed_clamped, 4=delta_mag
    int use_gersh_proj,
    int cosine_lr,
    int n_epochs,
    double gamma,
    double reg_weight,
    double k_star,
    double k_o_init,
    double k_p_init,
    double weight_clip,
    double nudge_beta,
    double early_stop_mse,
    double k_e_nominal,
    double tau_max_nominal,
    double inertia,
    double damping,
    double theta_max,
    double dt,
    double t_max,
    double vel_tol,
    double torque_tol,
    double encoder_noise_std,
    double clamp_error_std,
    double k_e_mismatch_frac,
    double deadband_nominal,
    double deadband_comp,
    double dither_amp,
    double torque_lsb,
    double coulomb_friction,
    int delay_steps,
    double packet_drop_prob,
    uint64_t base_seed,
    int n_threads,
    double* final_mse_out,      // (B,)
    double* k_o_out,            // (B, N)
    double* k_p_out,            // (B, N-1)
    double* k_a_out,            // (B, N-1)
    double* k_pp_out,           // (B, max(0,N-2))
    double* k_aa_out            // (B, max(0,N-2))
) {
    const bool use_nr = (mode_code == 1 || mode_code == 3);
    const bool use_nnn = (mode_code == 2 || mode_code == 3);
    const int n_nn = n_units - 1;
    const int n_nnn = std::max(0, n_units - 2);
    const int hw = std::max(1, n_threads <= 0 ? static_cast<int>(std::thread::hardware_concurrency()) : n_threads);
    const int workers = std::min(hw, std::max(1, n_trials));

    auto worker_fn = [&](int tid) {
        SimPhys pcfg;
        pcfg.n = n_units;
        pcfg.inertia = inertia;
        pcfg.damping = damping;
        pcfg.theta_max = theta_max;
        pcfg.dt = dt;
        pcfg.t_max = t_max;
        pcfg.vel_tol = vel_tol;
        pcfg.torque_tol = torque_tol;
        pcfg.torque_lsb = torque_lsb;
        pcfg.coulomb_friction = coulomb_friction;
        pcfg.deadband_comp = deadband_comp;
        pcfg.dither_amp = dither_amp;
        pcfg.delay_steps = delay_steps;
        pcfg.packet_drop_prob = packet_drop_prob;

        std::vector<double> k_e(n_units, k_e_nominal);
        std::vector<double> tau_max(n_units, tau_max_nominal);
        std::vector<double> deadband(n_units, deadband_nominal);
        std::vector<double> k_act_neg(n_units * n_units, 0.0);
        std::vector<uint8_t> cl_mask(n_units, 0);
        std::vector<double> cl_val(n_units, 0.0);
        std::vector<uint8_t> nd_mask(n_units, 0);
        std::vector<double> nd_val(n_units, 0.0);
        std::vector<double> th_f(n_units, 0.0);
        std::vector<double> th_c(n_units, 0.0);
        std::vector<double> th_c_neg(n_units, 0.0);
        std::vector<double> th_eval(n_units, 0.0);
        std::vector<double> warm_f(n_targets * n_units, 0.0);
        std::vector<double> warm_c(n_targets * n_units, 0.0);

        for (int tr = tid; tr < n_trials; tr += workers) {
            std::fill(warm_f.begin(), warm_f.end(), 0.0);
            std::fill(warm_c.begin(), warm_c.end(), 0.0);
            std::mt19937 rng(static_cast<uint32_t>(base_seed + static_cast<uint64_t>(tr) * 2654435761ULL));
            std::uniform_real_distribution<double> u_mis(-k_e_mismatch_frac, k_e_mismatch_frac);
            std::normal_distribution<double> n_enc(0.0, encoder_noise_std > 0.0 ? encoder_noise_std : 1.0);
            std::normal_distribution<double> n_clp(0.0, clamp_error_std > 0.0 ? clamp_error_std : 1.0);

            for (int i = 0; i < n_units; ++i) {
                k_e[i] = k_e_nominal * (k_e_mismatch_frac > 0.0 ? (1.0 + u_mis(rng)) : 1.0);
            }

            double* ko = k_o_out + tr * n_units;
            double* kp = k_p_out + tr * n_nn;
            double* ka = k_a_out + tr * n_nn;
            double* kpp = (n_nnn > 0) ? (k_pp_out + tr * n_nnn) : nullptr;
            double* kaa = (n_nnn > 0) ? (k_aa_out + tr * n_nnn) : nullptr;

            std::fill(ko, ko + n_units, k_o_init);
            std::fill(kp, kp + n_nn, k_p_init);
            std::fill(ka, ka + n_nn, 0.0);
            if (n_nnn > 0) {
                std::fill(kpp, kpp + n_nnn, 0.0);
                std::fill(kaa, kaa + n_nnn, 0.0);
            }

            const int64_t* tr_ii = input_idx + tr * (n_targets * n_in);
            const double*  tr_iv = input_val + tr * (n_targets * n_in);
            const int64_t* tr_oi = output_idx + tr * (n_targets * n_out);
            const double*  tr_ov = output_val + tr * (n_targets * n_out);

            double cur_mse = 1e9;
            for (int ep = 0; ep < n_epochs; ++ep) {
                const double lr_mult = cosine_lr
                    ? (0.1 + 0.9 * 0.5 * (1.0 + std::cos(3.14159265358979323846 * ep / std::max(1, n_epochs))))
                    : 1.0;
                const double g_eff = gamma * lr_mult;
                const double r_eff = reg_weight * lr_mult;

                for (int m = 0; m < n_targets; ++m) {
                    build_k_act_neg(n_units, use_nr, use_nnn, ko, kp, ka, kpp, kaa, k_act_neg.data());

                    // Free phase (warm-started from previous epoch's equilibrium for target m)
                    std::fill(cl_mask.begin(), cl_mask.end(), 0);
                    std::fill(cl_val.begin(), cl_val.end(), 0.0);
                    std::copy(warm_f.begin() + m * n_units, warm_f.begin() + (m + 1) * n_units, th_f.begin());
                    for (int j = 0; j < n_in; ++j) {
                        int idx_u = static_cast<int>(tr_ii[m * n_in + j]);
                        double v_u = tr_iv[m * n_in + j];
                        if (clamp_error_std > 0.0) v_u += n_clp(rng);
                        cl_mask[idx_u] = 1;
                        cl_val[idx_u] = v_u;
                        th_f[idx_u] = v_u;
                    }
                    solve_rk4_chain(
                        pcfg, k_e.data(), tau_max.data(), deadband.data(), k_act_neg.data(),
                        cl_mask.data(), cl_val.data(), nullptr, nullptr, 0.0, nullptr,
                        th_f.data(), nullptr, nullptr, nullptr, &rng
                    );
                    std::copy(th_f.begin(), th_f.end(), warm_f.begin() + m * n_units);

                    // Clamped or nudged phase(s)
                    std::copy(warm_c.begin() + m * n_units, warm_c.begin() + (m + 1) * n_units, th_c.begin());
                    for (int j = 0; j < n_in; ++j) {
                        int idx_u = static_cast<int>(tr_ii[m * n_in + j]);
                        th_c[idx_u] = cl_val[idx_u];
                    }
                    if (rule_id == 2 && nudge_beta > 0.0) {
                        std::fill(nd_mask.begin(), nd_mask.end(), 0);
                        std::fill(nd_val.begin(), nd_val.end(), 0.0);
                        for (int j = 0; j < n_out; ++j) {
                            int idx_o = static_cast<int>(tr_oi[m * n_out + j]);
                            double v_o = tr_ov[m * n_out + j];
                            if (clamp_error_std > 0.0) v_o += n_clp(rng);
                            nd_mask[idx_o] = 1;
                            nd_val[idx_o] = v_o;
                        }
                        solve_rk4_chain(
                            pcfg, k_e.data(), tau_max.data(), deadband.data(), k_act_neg.data(),
                            cl_mask.data(), cl_val.data(), nd_mask.data(), nd_val.data(), nudge_beta, nullptr,
                            th_c.data(), nullptr, nullptr, nullptr, &rng
                        );
                        // Negative nudge: target reflected across th_f -> 2*th_f - v_o
                        th_c_neg = th_f;
                        for (int j = 0; j < n_out; ++j) {
                            int idx_o = static_cast<int>(tr_oi[m * n_out + j]);
                            nd_val[idx_o] = 2.0 * th_f[idx_o] - nd_val[idx_o];
                        }
                        solve_rk4_chain(
                            pcfg, k_e.data(), tau_max.data(), deadband.data(), k_act_neg.data(),
                            cl_mask.data(), cl_val.data(), nd_mask.data(), nd_val.data(), nudge_beta, nullptr,
                            th_c_neg.data(), nullptr, nullptr, nullptr, &rng
                        );
                    } else if (nudge_beta > 0.0) {
                        std::fill(nd_mask.begin(), nd_mask.end(), 0);
                        std::fill(nd_val.begin(), nd_val.end(), 0.0);
                        for (int j = 0; j < n_out; ++j) {
                            int idx_o = static_cast<int>(tr_oi[m * n_out + j]);
                            double v_o = tr_ov[m * n_out + j];
                            if (clamp_error_std > 0.0) v_o += n_clp(rng);
                            nd_mask[idx_o] = 1;
                            nd_val[idx_o] = v_o;
                        }
                        solve_rk4_chain(
                            pcfg, k_e.data(), tau_max.data(), deadband.data(), k_act_neg.data(),
                            cl_mask.data(), cl_val.data(), nd_mask.data(), nd_val.data(), nudge_beta, nullptr,
                            th_c.data(), nullptr, nullptr, nullptr, &rng
                        );
                    } else {
                        for (int j = 0; j < n_out; ++j) {
                            int idx_o = static_cast<int>(tr_oi[m * n_out + j]);
                            double v_o = tr_ov[m * n_out + j];
                            if (clamp_error_std > 0.0) v_o += n_clp(rng);
                            cl_mask[idx_o] = 1;
                            cl_val[idx_o] = v_o;
                            th_c[idx_o] = v_o;
                        }
                        solve_rk4_chain(
                            pcfg, k_e.data(), tau_max.data(), deadband.data(), k_act_neg.data(),
                            cl_mask.data(), cl_val.data(), nullptr, nullptr, 0.0, nullptr,
                            th_c.data(), nullptr, nullptr, nullptr, &rng
                        );
                    }

                    std::copy(th_c.begin(), th_c.end(), warm_c.begin() + m * n_units);

                    if (encoder_noise_std > 0.0) {
                        for (int i = 0; i < n_units; ++i) {
                            th_f[i] += n_enc(rng);
                            th_c[i] += n_enc(rng);
                            if (rule_id == 2) th_c_neg[i] += n_enc(rng);
                        }
                    }

                    update_weights_step(
                        n_units, rule_id, use_nr, use_nnn, use_gersh_proj != 0,
                        g_eff, r_eff, k_star, weight_clip, nudge_beta, k_e.data(),
                        th_f.data(), th_c.data(), (rule_id == 2 ? th_c_neg.data() : nullptr),
                        ko, kp, ka, kpp, kaa
                    );
                }

                // Periodic early-stop check every 10 epochs (and on final epoch)
                if ((early_stop_mse > 0.0 && (ep % 10 == 9)) || ep == n_epochs - 1) {
                    build_k_act_neg(n_units, use_nr, use_nnn, ko, kp, ka, kpp, kaa, k_act_neg.data());
                    double mse_acc = 0.0;
                    for (int m = 0; m < n_targets; ++m) {
                        std::fill(cl_mask.begin(), cl_mask.end(), 0);
                        std::fill(cl_val.begin(), cl_val.end(), 0.0);
                        std::fill(th_eval.begin(), th_eval.end(), 0.0);
                        for (int j = 0; j < n_in; ++j) {
                            int idx_u = static_cast<int>(tr_ii[m * n_in + j]);
                            double v_u = tr_iv[m * n_in + j];
                            cl_mask[idx_u] = 1;
                            cl_val[idx_u] = v_u;
                            th_eval[idx_u] = v_u;
                        }
                        solve_rk4_chain(
                            pcfg, k_e.data(), tau_max.data(), deadband.data(), k_act_neg.data(),
                            cl_mask.data(), cl_val.data(), nullptr, nullptr, 0.0, nullptr,
                            th_eval.data(), nullptr, nullptr, nullptr, &rng
                        );
                        double t_err = 0.0;
                        for (int j = 0; j < n_out; ++j) {
                            int idx_o = static_cast<int>(tr_oi[m * n_out + j]);
                            double d = th_eval[idx_o] - tr_ov[m * n_out + j];
                            t_err += d * d;
                        }
                        mse_acc += t_err / n_out;
                    }
                    cur_mse = mse_acc / n_targets;
                    if (early_stop_mse > 0.0 && cur_mse <= early_stop_mse) {
                        break;
                    }
                }
            }
            final_mse_out[tr] = cur_mse;
        }
    };

    std::vector<std::thread> pool;
    pool.reserve(workers);
    for (int t = 0; t < workers; ++t) pool.emplace_back(worker_fn, t);
    for (auto& th : pool) th.join();
}

void mm_continual_learning_rk4(
    int n_trials,
    int n_units,
    int n_targets,
    int n_in,
    int n_out,
    const int64_t* input_idx,
    const double* input_val,
    const int64_t* output_idx,
    const double* output_val,
    int mode_code,
    int rule_id,
    int use_gersh_proj,
    int epochs_per_phase,
    int replay_interval,        // 0 = pure sequential (no replay); K > 0 = 1 step of previous targets every K epochs
    double gamma,
    double reg_weight,
    double k_star,
    double k_o_init,
    double k_p_init,
    double weight_clip,
    double k_e_nominal,
    double tau_max_nominal,
    int n_threads,
    double* mse_curve_out       // (B, n_targets * epochs_per_phase, n_targets)
) {
    const bool use_nr = (mode_code == 1 || mode_code == 3);
    const bool use_nnn = (mode_code == 2 || mode_code == 3);
    const int n_nn = n_units - 1;
    const int n_nnn = std::max(0, n_units - 2);
    const int total_ep = n_targets * epochs_per_phase;
    const int hw = std::max(1, n_threads <= 0 ? static_cast<int>(std::thread::hardware_concurrency()) : n_threads);
    const int workers = std::min(hw, std::max(1, n_trials));

    auto worker_fn = [&](int tid) {
        SimPhys pcfg;
        pcfg.n = n_units;
        pcfg.dt = 0.02;
        pcfg.t_max = 15.0;
        pcfg.vel_tol = 1e-5;
        pcfg.torque_tol = 1e-4;

        std::vector<double> k_e(n_units, k_e_nominal);
        std::vector<double> tau_max(n_units, tau_max_nominal);
        std::vector<double> deadband(n_units, 0.0);
        std::vector<double> k_act_neg(n_units * n_units, 0.0);
        std::vector<uint8_t> cl_mask(n_units, 0);
        std::vector<double> cl_val(n_units, 0.0);
        std::vector<double> th_f(n_units, 0.0);
        std::vector<double> th_c(n_units, 0.0);
        std::vector<double> th_eval(n_units, 0.0);

        for (int tr = tid; tr < n_trials; tr += workers) {
            std::vector<double> ko(n_units, k_o_init);
            std::vector<double> kp(n_nn, k_p_init);
            std::vector<double> ka(n_nn, 0.0);
            std::vector<double> kpp(std::max(1, n_nnn), 0.0);
            std::vector<double> kaa(std::max(1, n_nnn), 0.0);

            const int64_t* tr_ii = input_idx + tr * (n_targets * n_in);
            const double*  tr_iv = input_val + tr * (n_targets * n_in);
            const int64_t* tr_oi = output_idx + tr * (n_targets * n_out);
            const double*  tr_ov = output_val + tr * (n_targets * n_out);

            auto train_one_target = [&](int m) {
                build_k_act_neg(n_units, use_nr, use_nnn, ko.data(), kp.data(), ka.data(), kpp.data(), kaa.data(), k_act_neg.data());
                std::fill(cl_mask.begin(), cl_mask.end(), 0);
                std::fill(cl_val.begin(), cl_val.end(), 0.0);
                std::fill(th_f.begin(), th_f.end(), 0.0);
                for (int j = 0; j < n_in; ++j) {
                    int idx_u = static_cast<int>(tr_ii[m * n_in + j]);
                    cl_mask[idx_u] = 1;
                    cl_val[idx_u] = tr_iv[m * n_in + j];
                    th_f[idx_u] = cl_val[idx_u];
                }
                solve_rk4_chain(pcfg, k_e.data(), tau_max.data(), deadband.data(), k_act_neg.data(), cl_mask.data(), cl_val.data(), nullptr, nullptr, 0.0, nullptr, th_f.data(), nullptr, nullptr, nullptr);
                th_c = th_f;
                for (int j = 0; j < n_out; ++j) {
                    int idx_o = static_cast<int>(tr_oi[m * n_out + j]);
                    cl_mask[idx_o] = 1;
                    cl_val[idx_o] = tr_ov[m * n_out + j];
                    th_c[idx_o] = cl_val[idx_o];
                }
                solve_rk4_chain(pcfg, k_e.data(), tau_max.data(), deadband.data(), k_act_neg.data(), cl_mask.data(), cl_val.data(), nullptr, nullptr, 0.0, nullptr, th_c.data(), nullptr, nullptr, nullptr);
                update_weights_step(
                    n_units, rule_id, use_nr, use_nnn, use_gersh_proj != 0,
                    gamma, reg_weight, k_star, weight_clip, 0.0, k_e.data(),
                    th_f.data(), th_c.data(), nullptr,
                    ko.data(), kp.data(), ka.data(), kpp.data(), kaa.data()
                );
            };

            int g_ep = 0;
            for (int phase = 0; phase < n_targets; ++phase) {
                for (int ep = 0; ep < epochs_per_phase; ++ep, ++g_ep) {
                    train_one_target(phase);
                    if (replay_interval > 0 && phase > 0 && (ep % replay_interval == 0)) {
                        for (int prev = 0; prev < phase; ++prev) {
                            train_one_target(prev);
                        }
                    }

                    build_k_act_neg(n_units, use_nr, use_nnn, ko.data(), kp.data(), ka.data(), kpp.data(), kaa.data(), k_act_neg.data());
                    double* out_row = mse_curve_out + (tr * total_ep + g_ep) * n_targets;
                    for (int m = 0; m < n_targets; ++m) {
                        std::fill(cl_mask.begin(), cl_mask.end(), 0);
                        std::fill(cl_val.begin(), cl_val.end(), 0.0);
                        std::fill(th_eval.begin(), th_eval.end(), 0.0);
                        for (int j = 0; j < n_in; ++j) {
                            int idx_u = static_cast<int>(tr_ii[m * n_in + j]);
                            cl_mask[idx_u] = 1;
                            cl_val[idx_u] = tr_iv[m * n_in + j];
                            th_eval[idx_u] = cl_val[idx_u];
                        }
                        solve_rk4_chain(pcfg, k_e.data(), tau_max.data(), deadband.data(), k_act_neg.data(), cl_mask.data(), cl_val.data(), nullptr, nullptr, 0.0, nullptr, th_eval.data(), nullptr, nullptr, nullptr);
                        double t_err = 0.0;
                        for (int j = 0; j < n_out; ++j) {
                            int idx_o = static_cast<int>(tr_oi[m * n_out + j]);
                            double d = th_eval[idx_o] - tr_ov[m * n_out + j];
                            t_err += d * d;
                        }
                        out_row[m] = t_err / n_out;
                    }
                }
            }
        }
    };

    std::vector<std::thread> pool;
    pool.reserve(workers);
    for (int t = 0; t < workers; ++t) pool.emplace_back(worker_fn, t);
    for (auto& th : pool) th.join();
}

} // extern "C"
