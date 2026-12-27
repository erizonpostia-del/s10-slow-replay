# 离线复现手册

## 环境

本机测试为 Windows x86-64、CPython 3.12.16，使用 CPU。依赖确切版本在 requirements.txt。Python 程序全部从仓库根目录运行。先按 [准备说明](README.md) 校验输入。误用 Git LFS 占位文件、改动场景和模型、缺失上游资源都应先纠正本地检出版本，切勿跳过核验。完整场景还需要保留上游文件名大小写。

以下步骤在一个新的目录中执行一次。已存在 upstream 时不要重复运行 prepare.py。

```sh
python -m venv .venv
```

用 PowerShell 时可以通过 `.\.venv\Scripts\Activate.ps1` 激活，在 POSIX shell 用 `. .venv/bin/activate`。也可直接使用对应虚拟环境的 Python 路径执行其余命令。测试机预装了独立的同版本解释器。不要在项目目录和系统路径中放置同名第三方脚本。

```sh
python -m pip install -r requirements.txt
python prepare.py ../s10-inputs
python test_controller.py -v
python benchmark.py
python benchmark.py --track
python curbs.py
python switches.py
python stress.py
python extra.py
python extra.py --fresh
```

每个命令同步结束后再运行下一个。先用 `python benchmark.py --quick` 可只测直接三轴和一组高速对照，输出 flat_quick.json。使用 `--flat-only` 准备时跳过 `benchmark.py --track`。完整验证不使用 quick 文件。

### 生成并核对 C++ 版本

不需要 ROS、SDK 库、设备、通信服务或 GPU。用 C++17 编译离线记录读取器。本机通过 Zig 0.14.1 的 C++ 驱动完成这个测试。

```sh
python emit_tuning.py
zig c++ -std=c++17 -O2 -fno-exceptions -fno-rtti -Wall -Wextra -Werror check_filter.cpp -o check_filter.exe
python crosscheck.py check_filter.exe
python verify_evidence.py .
```

其他 C++17 工具链可将编译行替换为 `c++ -std=c++17 -O2 check_filter.cpp -o check_filter`，最后以 `python crosscheck.py ./check_filter` 核对。C++ 读取 Python 产生的相同观测、原策略动作与期望动作，逐行校验模式选择、原样通过的基线、非有限输入与数值误差。参考记录有 6,636 行，最大原始动作绝对差约 2.38 × 10⁻⁷，测试上限 10⁻⁵。含随机边界记录。它核验相同输入下两种实现的数值一致性，未运行两套独立的 C++ 动力学。

### 产物

| 程序 | 项目根下生成的文件 | 对照内容 |
| --- | --- | --- |
| benchmark.py | flat.json、track.json | 稳态与全段方向，负载，零指令后漂移 |
| curbs.py | curbs.json | 30 对单坎、通过条件和姿态 |
| switches.py | load1-switches.json | 252 次中途切换或停止 |
| stress.py | stress.json | 49 种扰动下各 3 个方向 |
| extra.py | extra.json、fresh.json | 两组不同种子，各 100 组、每组 3 个单轴试次 |
| crosscheck.py | crosscheck.json | Python 与 C++ 接口对照 |

`python verify_evidence.py` 读取随仓库提交的 evidence。参数 `.` 读取根目录实际重跑结果。检查器检查内部一致性，不能取代回放或发现所有错误。不同 CPU、线性代数库和编译器可能改变最后几位，接触仿真中小差异也可能放大。复核时请保留自己的逐例记录。

## 从零拟合六份候选参数

另解压一份副本，在其中准备上游输入。下面的命令会重新写入同名系数与 tuning.hpp。发布前另在不含六份候选参数的独立目录，从空白拟合产物开始按此顺序运行。原始 SDK 网络只参与初始状态和基线推理，未对它进行训练。

```sh
python train.py broad1 broad2 fine1 fine2 --workers 5
python load_fit.py load1-1-14-151817-fine1-234-.265
python sensitivity.py load1
python directions.py load1
python sensitivity.py fine2
python directions.py fine2
python phase_fit.py fine2-2-damped-52-863696
python soft_jac.py fine2 damped dusk2
python directions.py dusk2
python fit_transient.py load1 dusk2
python train_velocity.py load1 dusk2 820
python fit_observer.py
python emit_tuning.py
python test_controller.py -v
python benchmark.py
```

1. train.py 的 RUNS 定义种子、周期、代数和初值。先搜索横移和转向，再分别细化。ease1、ease2 是可选实验，不参与此版本。load_fit.py 对横移按多种接触参数、增益和载荷筛选。输出保留候选与损失。
2. sensitivity.py 和 directions.py 由成对参数扰动估计各目标方向附近的局部增益。load1.profile.json 包含横移基准和增益。phase_fit.py 基于 fine2 的转向波形优化四谐波修正。soft_jac.py 由 damped.json 生成逐拍转向修正 turn_adjust.json，并重新估计转向附近的变化。directions.py 生成 dusk2.profile.json。
3. fit_transient.py 单独优化前 70 拍的进入过程，生成 load1-bias.json、dusk2-bias.json。横移和转向每周期 14 拍，周期 0.28 秒。两份进入参数仅在相应的稳定基线起步时使用。
4. train_velocity.py 固定种子起点 682400，在仿真里采集带扰动的横移传感器序列，输出 stride_samples.npz。820 个候选中保留 817 条符合模式、时长和姿态条件的序列，每条含 14 个可用周期。按整条序列拆分为 653 条拟合、164 条留出。同一条模拟的周期不会跨集合。
5. 每拍输入为 6 项惯性信息、12 项腿部关节位置和 16 项速度。将一个周期 14 × 34 项线性映射到上一个完整周期的 x、y 平均速度。fit_observer.py 扫描岭回归系数。发布值 0.2 为预设折中，未按留出误差最小值挑选。此值下留出周期的两轴均方根误差为 1.958 和 2.326 mm/s。观察器参数在 observer.json。该组数据亦用于比较多个系数，另外的种子实验见 [结果](RESULTS.md)。
6. 复跑时四份初始搜索文件、load1.json、damped.json 与开发工作目录逐项核对。六份候选参数以解析后的 JSON 数值核对，全部相同。一处浮点数文本采用十进制与科学计数两种格式。重新生成的 tuning.hpp、flat.json 与参考文件按统一换行后完全一致。11 项接口测试通过。

## 仿真接口边界

- 每次新仿真采用新的 Pilot 或 Filter 实例。57 项单精度输入中，0 至 2 为角速率乘 0.25，3 至 5 为投影重力，6 至 8 为命令，9 至 24 为相对关节位置，轮位置置零，25 至 40 为速度乘 0.05，41 至 56 为实际送进模拟器的上一份原始动作。网络顺序与关节顺序由 conventions.py 内的 P 和 Q 互换。
- 进入低速分支需方向稳定两拍、主轴在 [0.016, 0.083] 内、其他分量绝对值之和不超过 0.0005，满足姿态和角速度条件。保持区间放宽到 [0.010, 0.097]。后退仅对前向轴按绝对值判断，负向侧移和负向转动保留基线。低速后零命令进入独立驻留模式。切换会有混合过渡。
- 前向为滚轮与屈膝目标，轮速按 0.081 m 的假设半径计算。横移每周期累积一次平均速度误差，使用 0.47 增益、0.96 泄漏和有限幅度的修正。横移与转向都累计沿重力轴的角速率并修正偏航，修正上限 0.06。运行时没有读取真值位置、接触标签或地形。估计器只在本实验的平面工况拟合。
- 仿真中先将选择器输出回填上一动作，再进行关节排序、缩放和关节闭环。Python 与 C++ 的同输入回放可用于独立审查。未包含向实体设备写入的入口。
