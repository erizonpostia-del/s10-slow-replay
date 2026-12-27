// Cross-check a sequence of Python observations, base actions and targets.
// Each row resets at an explicit boundary or advances an existing replay.
#include "tuning.hpp"
#include <cstdio>
#include <limits>

int main() {
    using namespace s10_replay;
    Filter pilot(tuned);
    Observation obs{};
    Action nominal{}, want{}, got{};
    int reset, axis, rows = 0, stock_rows = 0, direct = 0;
    double worst = 0.;
    while (std::scanf("%d%d", &reset, &axis) == 2) {
        if (reset >= 0) pilot = Filter(tuned, reset);
        for (float &x : obs) if (std::scanf("%f", &x) != 1) return 2;
        for (float &x : nominal) if (std::scanf("%f", &x) != 1) return 2;
        for (float &x : want) if (std::scanf("%f", &x) != 1) return 2;
        if (!pilot.step(obs, nominal, got) || axis != pilot.mode()) {
            std::fprintf(stderr, "line %d expected mode %d, got %d\n", rows + 1, axis, pilot.mode());
            return 3;
        }
        for (int i = 0; i < 16; ++i) {
            double d = std::abs(double(got[i]) - want[i]);
            if (d > worst) worst = d;
            if (!(d <= 1.e-5)) {
                std::fprintf(stderr, "line %d output %d error %.9g\n", rows + 1, i, d);
                return 4;
            }
        }
        if (axis == -1) ++stock_rows;
        if (want == nominal) {
            if (got != nominal) return 5;
            ++direct;
        }
        ++rows;
    }
    if (rows < 1000 || direct == 0 || !std::feof(stdin)) return 6;
    obs[0] = std::numeric_limits<float>::quiet_NaN();
    if (pilot.step(obs, nominal, got)) return 7;
    std::printf("{\"rows\":%d,\"stock_mode\":%d,\"exact_baseline\":%d,\"max_abs\":%.9g,\"nan_rejected\":true}\n",
                rows, stock_rows, direct, worst);
}
