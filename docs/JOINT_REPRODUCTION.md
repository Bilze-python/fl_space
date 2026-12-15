# 研究生复现实验单 · 六星交付与训练

**任务**　在独立机器上复核相同编队和数据的结果。先验证环境与 18 组先导实验，再运行 240 组扩展实验。无需显卡、外部模型 API、平台账号或 Render 凭据。运行中不修改网站或上传结果。

## 一、固定 Git 版本和依赖

本批严格复现实验以 **Windows x64、CPython 3.14.3、单线程 CPU** 为参考环境。Python 版本要求只针对本次严格复现，其他环境可独立做探索性实验。

从课题组接收此次发布的完整 Git 提交号，替换下方第一行。请在仓库外的空闲目录中打开 PowerShell，使用新副本以保留已有实验。已有干净副本可在仓库根目录设置相同的 `$Revision`，运行 `git fetch origin feature/starlink-sim-prep` 后从 `git switch --detach` 行继续。

```powershell
$Revision = "在此填入课题组发布的40位提交号"
git clone --single-branch --branch feature/starlink-sim-prep https://github.com/Bilze-python/fl_space.git spacefl-joint
Set-Location spacefl-joint
git switch --detach $Revision
if ((git rev-parse HEAD) -ne $Revision) { throw "提交版本不一致" }
py -3.14 -V
py -3.14 -m venv venv
.\venv\Scripts\python.exe -m pip install -r experiments/joint-requirements.txt
.\venv\Scripts\python.exe -m pip check
```

在仓库根目录用 `python -m` 运行项目源代码。锁定清单针对本批实验，见 [46 个依赖的版本](../experiments/joint-requirements.txt)和[参考指纹](../experiments/joint-reference.json)。如果无法安装某个精确版本，记录包名与错误，保留现状，不替换成最新版本继续报作同条件复现。

## 二、检查后运行

```powershell
.\venv\Scripts\python.exe scripts/reproduce_joint.py --commit $Revision --download
if ($LASTEXITCODE -ne 0) { throw "环境不一致，请先核对差异" }
.\venv\Scripts\python.exe -m pytest -q tests/test_formation_joint.py tests/test_formation_transport.py tests/test_joint_reproduction.py tests/test_web_formation.py
if ($LASTEXITCODE -ne 0) { throw "接口测试未通过" }
.\venv\Scripts\python.exe scripts/reproduce_joint.py --commit $Revision --study
if ($LASTEXITCODE -ne 0) { throw "复现未完成，请保留日志" }
.\venv\Scripts\python.exe -m fl_space.cli run joint --input output/joint-replication/pilot.json --verify
```

- `--download` 只用于准备 MNIST。离线时可自行放置与指纹匹配的四个未压缩 IDX 文件到 `data/MNIST/raw`，并去掉该选项。不要复制旧的 `processed/*.pt`。
- 环境检查比对提交号、已跟踪文件修改、Python 和系统架构、包版本、Torch 构建标识、源码和输入哈希，以及四个数据文件的 SHA-256。文本按统一换行符计算。环境清单不读取账号、密钥或机器名称。
- `--run` 只复核先导实验。`--study` 包含先导实验，完整报告的 SHA-256 与参考不一致时自动停止。不同 CPU 数值路径可能带来细微差异。保留失败记录，并报告首个差异，勿覆盖参考指纹。`--capture` 专用于维护者生成候选基准，不用于学生复现。
- 重跑时建议通过 `--output output/joint-repeat-02` 指定另一个空目录，避免与上次文件混用。将最后一条核验命令的报告路径同步改为相应目录。

## 三、固定实验条件

[联合实验的建模边界及六星输入](JOINT_EXPERIMENT.md)。先用 8 MB 限期业务选定方案，之后冻结全部轨道和链路。试验中不按测试集精度调参。三组分别为原始五边链、只改链路、同时调整 S6 相位和第三面 RAAN 并选链路。正常与固定断开 S5–S6 两个场景使用同一组方案。该故障边按公共链路优先邻接汇聚星的规则选定，区别于 8 MB 实验对每组单独取最差故障。

| 项目 | 设置 |
|---|---|
| 训练 | 5 个客户端 S1 至 S5 向 S6 上传，同步加权 FedAvg，每批至少一份完整更新才聚合 |
| 数据 | 每种子打乱 MNIST 训练集并无重叠分给各星，每星 256 个样本，测试集独立抽 1,024 个样本。分组共享相同划分、初始权重和各星批次顺序 |
| 模型 | 4×4 均值池化、展平、49→10 线性层，500 个 FP32 参数，单次上传 2,000 B |
| 超参数 | SGD，学习率 0.5，批量 32，每轮本地 1 个 epoch，4 轮 |
| 模拟时钟 | 每批间隔 1,400 秒，星上计算时长设为 5 秒，在 5、1405、2805、4205 秒释放更新，开始时理想下发模型，批末同步聚合 |
| 先导复现 | 种子 17、42、97，上传预算 30 ms。3 种子 × 3 部署 × 2 场景，共 18 组 |
| 扩展试验 | 新种子 100 至 109，预算 20、30、40、60 ms，保持已选部署不变。10 种子 × 4 期限 × 3 部署 × 2 场景，共 240 组 |

每条消息要在释放后规定期限内完整到达。模型训练在 CPU 上真实运行，星上耗时、下发方式和路由预约均为仿真假设。每次聚合核验消息 ID、字节数、时间、源宿、模型版本及重复使用。先导报告内还含顺序敏感性、合成 SGP4 对照与 WetLinks 接入实测对照。

## 四、验收和交付

先检查先导报告。8 MB 业务在原始、仅链路、联合方案下正常交付应为 8、16、20 条，逐边故障最差为 0、8、12 条。在 `cases.joint_service.pointing_control.rows` 中检查 3 μrad 压力测试，冻结方案的整圈容错时间占比应约为 85.11%，低于 90% 门槛。该误差是实验假设，未用于模型训练。2,000 B 模型更新是另一项实验，不能套用大文件的交付计数。

| 上传期限 | 正常交付更新数，按原始 / 仅链路 / 联合 | 断开 S5–S6 后交付更新数，顺序相同 |
|---|---:|---:|
| 20 ms | 4 / 16 / 16 | 0 / 8 / 8 |
| 30 ms | 8 / 20 / 20 | 0 / 12 / 12 |
| 40 ms | 12 / 20 / 20 | 0 / 16 / 16 |
| 60 ms | 20 / 20 / 20 | 0 / 20 / 20 |

主比较以同种子、同期限、同场景配对，计算联合方案相对仅链路方案的最终准确率差（百分点）。辅助指标为完整送达更新数、纳入聚合数和已送达更新的平均时延。若整组未送达，时延为空，模型停留在初始版本。不同种子只改变数据和训练，不能将它们当成独立的网络轨迹。

本地结果中 80 个配对的准确率差均为零。30 ms 正常场景下，两组各收齐 20 次更新，平均上传时延分别为 17.27 ms 和 14.20 ms。批末同步聚合没有提前，观察到的时延变化不能外推为训练提速。后续如需验证更大模型或异步策略，另立实验并保留这份对照。

请回传 `output/joint-replication` 中的 `environment.json`、`pilot.json`、`paired.csv`、`summary.json` 和 `study.json`，并说明最后一条核验命令是否通过。若中途停止，只回传已生成的文件和错误信息。无需回传原始数据、虚拟环境或个人配置。
