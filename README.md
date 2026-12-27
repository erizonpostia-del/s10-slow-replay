# S10 低速三轴响应的离线对照实验

**实验版本 1.0.0。仅用于仿真和回放。** 面向云深处[开源悬赏 1](https://developer.deeprobotics.cn/community/t/1-20-000-s10/336)。原始策略保持不变，另加一个有状态的动作选择器。它只读原有 57 维观测，在低速单轴运动时生成 16 维原始动作。仓库中没有机器人通信、实机启动、实机标定或远程控制程序。

在本机固定版本的 MuJoCo 中，单独输入三个 0.05 指令，得到下列机体航向坐标系的稳态平均值。横移与转向改善了目标方向的响应，也带来较明显的瞬时摆动。原地踏步的视觉观感与温度都需要实机复核。

| 唯一非零指令 | 原策略主轴 | 候选主轴 | 候选三轴均值 (x, y, yaw) | 15.4 秒主轴积分 |
| --- | ---: | ---: | --- | ---: |
| x 0.05 m/s | 0.011995 | 0.050032 | (0.050032, −0.000011, −0.000089) | 0.76143 m |
| y 0.05 m/s | 0.000041 | 0.050835 | (0.000226, 0.050835, −0.000607) | 0.77543 m |
| yaw 0.05 rad/s | −0.005693 | 0.050060 | (0.000971, −0.001383, 0.050060) | 0.74969 rad |

前三列运动量分别按 m/s、m/s、rad/s 计算。主轴积分包含进入阶段，横移积分采用每个采样间隔的航向。世界坐标的位移可在 [flat.json](evidence/flat.json) 另查。现场命令接口若采用归一化量，请同时阅读 [单位与研究边界](RESULTS.md)，尤其是横移的交叉响应。

## 先核查随附结果

只需 Python 3.12 标准库。在仓库根目录执行以下命令。它复算方向、偏差计数、配对结果、关节平方和并检查反例与输入覆盖。这里没有重新跑仿真。

```sh
python verify_evidence.py
```

[原始汇总与失败样本](RESULTS.md) · [复现和从头训练](REPRODUCE.md) · [原始输入及许可](SOURCES.md) · [完整性清单](SHA256SUMS)

## 重跑一次成对仿真

测试使用 Windows x64、CPython 3.12.16、MuJoCo 3.3.7、NumPy 1.26.4 和 ONNX Runtime 1.23.2 CPU。在已激活的独立 Python 3.12 环境内执行。用新目录存放 [原始 SDK](https://github.com/DeepRoboticsLab/sdk_deploy/tree/603206852b92bdc9c7214ce55c9b5b28efe434b5)。若已经有正确版本的检出目录，可以跳过两条 git 命令。仅需原始 ONNX 和场景数据，无需执行 SDK 内的程序。

```sh
python -m pip install -r requirements.txt
git clone --no-checkout https://github.com/DeepRoboticsLab/sdk_deploy.git ../s10-inputs
git -C ../s10-inputs checkout --detach 603206852b92bdc9c7214ce55c9b5b28efe434b5
python prepare.py ../s10-inputs
python test_controller.py -v
python benchmark.py
```

prepare.py 只从本机读取和核对输入，在根目录创建 upstream。若仅复现平地与单坎，在第一次准备时加 `--flat-only`。不同准备模式分别用干净目录。完整模式核验策略文件和 2,206 项场景文件，校验失败会停止。跑完的 flat.json 写在根目录，不覆盖 evidence 中的参考值。启动时不要加 `python -O`，模型维度和关节次序检查使用断言。

## 查看源码

| 文件 | 说明 |
| --- | --- |
| [controller.py](controller.py) 和 [trot.py](trot.py) | 周期动作、前向滚动、状态切换、慢速反馈与退出过渡 |
| [conventions.py](conventions.py) 和 [sim.py](sim.py) | 观测、关节排列、仿真、原策略推理、机体速度投影 |
| [benchmark.py](benchmark.py) 和 [track.py](track.py) | 10 类配对输入，轻量平地和完整官方场景两种入口 |
| [curbs.py](curbs.py)、[switches.py](switches.py)、[stress.py](stress.py)、[extra.py](extra.py) | 越坎、切换、参数扰动和种子留出实验 |
| [offline_filter.hpp](offline_filter.hpp) 和 [tuning.hpp](tuning.hpp) | C++17 离线等价实现与编译期参数，原始 57 维观测和 16 维策略输出作为输入 |
| [check_filter.cpp](check_filter.cpp) 和 [crosscheck.py](crosscheck.py) | 对照 Python 与 C++ 对同一批记录产生的输出 |
| [REPRODUCE.md](REPRODUCE.md) | 训练、证据和参数文件的对应关系 |

**交付范围**　附训练程序、候选参数、测试与复跑记录。未改动原始网络。个人与机器均未参加现场实机测试。方向、障碍、步态与关节温度由主办方在相同实机条件下裁定。这里没有获奖或实机验收结论。
