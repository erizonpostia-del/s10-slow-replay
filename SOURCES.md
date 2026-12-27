# 来源与许可

## 原始输入

[DeepRoboticsLab/sdk_deploy](https://github.com/DeepRoboticsLab/sdk_deploy/tree/603206852b92bdc9c7214ce55c9b5b28efe434b5) 是本实验的基准。上游仓库根目录采用 [BSD 3-Clause](https://github.com/DeepRoboticsLab/sdk_deploy/blob/603206852b92bdc9c7214ce55c9b5b28efe434b5/LICENSE)。本仓库另附 [上游版权和许可声明](UPSTREAM-LICENSE.txt)。原始 ONNX、XML、STL、SDK 源代码、网站和论坛材料均不打包。用户自行从该固定版本取得输入，并遵守上游与具体文件的适用许可。

| 上游文件，相对于 src/S10_sdk_deploy | 核验 |
| --- | --- |
| policy/policy.onnx | `92db62c118c4ebad3da8bfedb89691f8caae8803966b472b4ce541e1a32f2d0d` |
| S10_description/s10_mjcf/mjcf/S10.xml，统一 LF | `f6ef8e259b7eda9e9e780ec77e97b776332814e4039ce490888125603e2d263b` |
| 4 个 XML 与 2,202 个 STL 的有序集合 | `6e30768db0d4866d1162f2cfe3e44a5d8c980971aeaa95f387fad17d1d7c0b5e` |

聚合校验按相对路径排序，依次写入 UTF-8 文件名、零字节和内容 SHA-256 原始字节，再求整体 SHA-256。XML 统一为 LF。准备时先检查路径与文件内容，再保存到本地临时目录。原始输入不参与发布。

## 本项目

实验以 AI 辅助编程完成。新增 Python 验证程序、有状态动作选择器、C++ 对照实现、优化代码、拟合得到的参数与说明在可许可范围内采用 [MIT](LICENSE)。观测和动作布局、站立几何与增益约定参照上述 S10 SDK。数据由本地仿真生成。无实机数据，没有采集人员或设备的身份信息。仓库与上游团队无隶属关系。

解释器、Python 包和 C++ 工具链由复现者单独安装。未分发第三方运行时、编译产物、原网络权重或厂商设备接口。候选参数的六份 JSON、生成器和用于离线回放的参数头文件均随库提供。
