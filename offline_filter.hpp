// Offline replay adapter. No network, ROS, simulator state or actuator I/O.
// Call once per policy evaluation, before scaling or permuting its raw output.
// The returned output goes into the next observation as the last action.
#pragma once
#include <array>
#include <cmath>
#include <cstddef>

namespace s10_replay {
using Action = std::array<float, 16>;
using Observation = std::array<float, 57>;
using Shape = std::array<double, 38>;

struct Profile {
    int period;
    Shape nominal, x, y, yaw, early, late;
};

struct Tuning {
    Profile side, turn;
    std::array<int, 3> duration, offset;
    std::array<double, 2> bias;
    std::array<std::array<double, 2>, 476> weight;
    std::array<Action, 14> residual;
};

class Filter {
    enum { stock = -1, forward, side, turn, hold };
    static constexpr double tau = 6.283185307179586476925286766559;
    static constexpr double dt = .02;
    Tuning cfg;
    int ticks = 0, active = stock, candidate = stock, pending = 0;
    int count = 0, phase = 0, old_phase = 0, old_period = 0;
    double request = 0., integral = 0., demand = 0., adjust = 0., correction = 0.;
    bool fade = false, entering = false, old_turn = false;
    double sum_side = 0.;
    std::array<double,2> estimate{}, trim{}, filtered{};
    Action before{}, rest{};
    Shape shape{}, outgoing{};

    static double clamp(double value, double lo, double hi) {
        return value < lo ? lo : (value > hi ? hi : value);
    }

    static double smooth(double value) {
        const double v = clamp(value, 0., 1.);
        return v * v * (3. - 2. * v);
    }

    const Profile& profile(int mode) const {
        return mode == side ? cfg.side : cfg.turn;
    }

    static int classify(const Observation& obs, int warm, int mode) {
        const float gyro2 = obs[0] * obs[0] + obs[1] * obs[1] + obs[2] * obs[2];
        if (warm < 160 || -obs[5] < .99f || std::sqrt(gyro2) > .53f) return stock;
        int axis = forward;
        double total = 0., strongest = -1.;
        for (int i = 0; i < 3; ++i) {
            const double v = std::abs(obs[6 + i]);
            if (v > strongest) { strongest = v; axis = i; }
            total += v;
        }
        if (strongest < .001 && mode != stock) return hold;
        if (total - strongest > .0005) return stock;
        const double v = axis == forward ? strongest : double(obs[6 + axis]);
        const bool take = mode == axis ? (.010 <= v && v <= .097)
                                      : (.016 <= v && v <= .083);
        return take ? axis : stock;
    }

    // Policy order is twelve leg angles then four wheel rates. Joint
    // defaults and action scales are removed here and restored by the SDK.
    static void leg(Action& a, int i, double h, double hip, double knee, double wheel) {
        const float s = i % 2 ? -1.f : 1.f;
        const float f = i < 2 ? 1.f : -1.f;
        a[3*i]     = (float(h)    - .05f*s) / .125f;
        a[3*i + 1] = (float(hip)  + .35f*f) / .25f;
        a[3*i + 2] = (float(knee) - .65f*f) / .25f;
        a[12 + i]  = float(wheel) / 5.f;
    }

    static Action rolling(double v) {
        Action out{};
        for (int i = 0; i < 4; ++i) {
            const double s = i % 2 ? -1. : 1.;
            const double k = (i < 2 ? 1. : -1.) * (.56 - .005*s);
            leg(out, i, .055*s + .008, -.5*k, k, -v/.081);
        }
        return out;
    }

    static Action center(const Shape& p) {
        Action out{};
        for (int i = 0; i < 4; ++i) {
            const double s = i % 2 ? -1. : 1.;
            const double f = i < 2 ? 1. : -1.;
            const double k = f * (p[1] + s*p[4] + f*p[24]);
            leg(out, i, p[0]*s + p[3] + p[23]*f, -.5*k, k, 0.);
        }
        return out;
    }

    static Action wave(const Shape& p, int index, int n, const Observation& o) {
        const double step = tau/n, w = step/dt;
        const double sn = std::sin((index % n)*step), cs = std::cos((index % n)*step);
        const double gx = o[3], gy = o[4], wx = 4.*o[0], wy = 4.*o[1], wz = 4.*o[2];
        Action out{};
        for (int i = 0; i < 4; ++i) {
            const double s = i % 2 ? -1. : 1.;
            const double f = i < 2 ? 1. : -1.;
            const double d = s*f;
            const double h = p[0]*s + p[3] + (d*(p[5]*sn + p[6]*cs) + s*(p[7]*sn + p[8]*cs))
                           + p[22]*gy + p[23]*f + p[36]*sn + p[37]*cs
                           + (p[30]*gy - p[31]*wx);
            const double k = p[1] + p[4]*s + p[24]*f + d*p[2]*cs + s*(p[13]*sn + p[14]*cs)
                           + (s*(-p[26]*gy + p[27]*wx) + f*(-p[28]*gx - p[29]*wy)
                           + f*(p[32]*sn + p[33]*cs));
            const double hip = -.5*f*k + s*(p[9]*sn + p[10]*cs) + d*(p[11]*sn + p[12]*cs);
            const double spin = -.5*f*(-d*p[2]*sn*w + s*(p[13]*cs - p[14]*sn)*w);
            const float wheel = float(p[16] + p[17]*cs + s*(p[18]-p[19]*wz) + spin*p[15]
                                + s*(p[20]*sn+p[21]*cs) + d*(p[34]*sn+p[35]*cs));
            leg(out, i, h, hip, f*k, double(wheel) + s*p[25]*sn);
        }
        return out;
    }

    void change(int next, const Observation& obs) {
        const bool moving = active == side || active == turn;
        old_period = 0;
        if (moving && count >= cfg.duration[active]) {
            old_period = profile(active).period;
            old_turn = (active == turn);
            outgoing = shape;
            old_phase = phase + cfg.offset[active];
        }
        if (next == hold) rest = moving && count >= 10 ? center(shape) : rolling(0.);
        for (int i = 0; i < 16; ++i) before[i] = obs[41 + i];
        entering = (next == side || next == turn) && active == stock && !fade;
        estimate = trim = filtered = {};
        sum_side = 0.;
        fade = true;
        active = next;
        phase = count = 0;
        integral = demand = adjust = correction = request = 0.;
    }

    // Linear, phase-indexed estimate of mean displacement per second
    // from IMU and encoders. No access to position, contacts or terrain.
    void estimate_side(const Observation& obs, int n) {
        if (phase == 0) {
            if (count >= 5*n) {
                const double e0 = -estimate[0];
                const double e1 = sum_side/n - estimate[1];
                trim[0] = clamp(.96*trim[0] + .47*e0, -.012, .012);
                trim[1] = clamp(.96*trim[1] + .47*e1, -.023, .028);
            }
            estimate = cfg.bias;
            sum_side = 0.;
        }
        // [gyro, gravity, 12 joint displacements, 16 rates].
        for (int i = 0; i < 34; ++i) {
            const double sensor = obs[i < 6 ? i : (i < 18 ? i+3 : i+7)];
            const auto& w = cfg.weight[34*phase+i];
            estimate[0] += sensor*w[0];
            estimate[1] += sensor*w[1];
        }
        sum_side += request;
        for (int i = 0; i < 2; ++i) filtered[i] += .17*(trim[i] - filtered[i]);
    }

    Action swing(const Observation& obs) {
        const Profile& gait = profile(active);
        const int n = gait.period;
        if (count && !phase) {
            if (count >= n*3) {
                const double bound = .06;
                adjust = clamp(.985*adjust + .52*((demand-integral)/n), -bound, bound);
            }
            integral = demand = 0.;
        }
        integral -= 4.*(obs[0]*obs[3] + obs[1]*obs[4] + obs[2]*obs[5]);
        if (active == turn) demand += request;
        correction += .21*(adjust - correction);
        const double delta = clamp(request - .05, -.032, .036);
        if (active == side) estimate_side(obs, n);
        const double vy = clamp(delta + filtered[1], -.033, .036) - delta;
        const double early = entering ? 1. - smooth((count - 12.) / 23.) : 0.;
        const double late = entering ? smooth((count - 10.) / 21.) *
                                (1. - smooth((count - 42.) / 28.)) : 0.;
        for (std::size_t i = 0; i < shape.size(); ++i) {
            const double direction = active == side ? gait.y[i] : gait.yaw[i];
            shape[i] = gait.nominal[i] + direction*delta + gait.yaw[i]*correction;
            if (active == side) shape[i] += gait.x[i]*filtered[0] + gait.y[i]*vy;
            shape[i] += gait.early[i]*early + gait.late[i]*late;
        }
        Action target = wave(shape, phase + cfg.offset[active], n, obs);
        if (active == turn) {
            const Action& d = cfg.residual[(phase + cfg.offset[active]) % n];
            for (int i = 0; i < 16; ++i) target[i] += d[i];
        }
        phase = (phase + 1) % n;
        return target;
    }

public:
    // One instance per replay. Construct again at every new episode.
    explicit Filter(const Tuning& tuning, int elapsed_ticks = 0)
        : cfg(tuning), ticks(elapsed_ticks) {}

    int mode() const { return active; }

    // Input validation is also part of this replay API. Stop the test on
    // false. The caller owns all simulator checks and must not use out.
    bool step(const Observation& obs, const Action& nominal, Action& out) {
        for (float v : obs) if (!std::isfinite(v)) return false;
        for (float v : nominal) if (!std::isfinite(v)) return false;
        if (cfg.turn.period != 14 || cfg.side.period != 14) return false;
        for (int i = 0; i < 3; ++i) {
            if (cfg.duration[i] <= 0 || cfg.duration[i] > 150 ||
                cfg.offset[i] < 0 || cfg.offset[i] >= 14) return false;
        }
        const int next = classify(obs, ticks, active);
        if (ticks < 160) ++ticks;
        if (next != candidate) { candidate = next; pending = 0; }
        if (pending < 2) ++pending;
        if (next != active && (next == stock || next == hold || pending >= 2))
            change(next, obs);
        if (next == active && next >= forward && next <= turn)
            request = obs[6 + next];
        int length;
        if (active == stock) {
            out = nominal;
            length = 15;
            if (!fade) return true;
        } else if (active == hold) {
            out = rest;
            length = 9;
        } else {
            out = active == forward ? rolling(request) : swing(obs);
            length = cfg.duration[active];
        }
        if (count >= length) {
            fade = false;
            old_period = 0;
        } else {
            Action prev = old_period ? wave(outgoing, old_phase + count, old_period, obs) : before;
            if (old_period && old_turn) {
                const Action& d = cfg.residual[(old_phase + count) % old_period];
                for (int i = 0; i < 16; ++i) prev[i] += d[i];
            }
            const double mix = smooth(double(count)/length);
            for (std::size_t i = 0; i < out.size(); ++i)
                out[i] = float(1.-mix)*prev[i] + float(mix)*out[i];
        }
        if (count < 1000000) ++count;
        for (float v : out) if (!std::isfinite(v)) return false;
        return true;
    }
};
} // namespace s10_replay
