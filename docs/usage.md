# 使用与复现

以下命令均在项目根目录执行。冻结模型和原始/处理数据必须在本机存在；`artifacts/` 与派生数据默认不随 Git 发布。

## 真实 CO₂ 预测

在项目根目录运行。首轮验证环境为 macOS arm64、Python 3.13；其他 Python 版本能否安装取决于 NumPy/PyTorch 对应发行包。

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements/forecasting.txt
# 仅准备数据
.venv/bin/python scripts/forecast.py prepare
# 训练、验证集早停，然后评估测试集
.venv/bin/python scripts/forecast.py train
# 诊断冻结的首轮运行（不训练）
.venv/bin/python scripts/forecast.py diagnose
# 输入修复后的固定预算滚动比较（持续值、Ridge、TCN、LSTM）
.venv/bin/python scripts/forecast.py benchmark
# 进一步开发试验（不再评价旧测试段）
.venv/bin/python scripts/forecast.py ablate
.venv/bin/python scripts/forecast.py combine
.venv/bin/python scripts/forecast.py refine
# 扩展候选（当前含NLinear/DLinear/缺测感知线性）
.venv/bin/python scripts/forecast.py compare
# 结构候选（固定开发比较，不读取新增确认段）
.venv/bin/python scripts/forecast.py compare --config configs/forecasting/structured.json
# 使用已有本地快照的最新完整历史箱，无需未来标签；output须是新文件
.venv/bin/python scripts/forecast.py predict --processed data/processed/zb202_iot/2026-10-20T09-22-56.494Z/causal-v1-a91fe5205b53 --output artifacts/forecasting/my-forecast.json
# 重现已完成的确认（该时段现已暴露；不是又获得一次独立测试）
.venv/bin/python scripts/forecast.py confirm --snapshot data/raw/zb202_iot/2026-10-20T09-22-56.494Z
# 后续新快照：只评价上次快照截点之后的新标签，冻结协议与权重保持不变
.venv/bin/python scripts/forecast.py confirm --snapshot data/raw/zb202_iot/2026-10-25T10-09-23.957Z --after-utc 2026-10-20T09:22:56.495Z
# 稳健性：冻结模型输入压力测试、两套外部真实CO₂数据、双向迁移
.venv/bin/python scripts/forecast.py robustness
# 独立重算保存的误差、核对产物哈希，并生成validated-summary.json
.venv/bin/python scripts/validation/inspect-robustness.py artifacts/forecasting/20261025T101857Z-robustness-2951db81
# 完整检查
.venv/bin/python -m unittest discover -s tests -v
```

TCN 输入过去 4 小时，直接预测未来 1 小时的五个 CO₂ 点位。特征仅使用预测起点前已记录的观测；未来标签只取对应时间区间的真实 CO₂，不做前向填充。标准化仅使用训练时间段，验证集用于早停，测试集用于最终评估。默认使用safe-v2编码：二值事件不做方差放大，训练完全缺测特征显式禁用；首轮重放仍使用legacy-v1。比较协议与已暴露测试边界见 [评估协议](../docs/forecasting-validation.md)。

通用依赖文件给出兼容版本范围。若需复现首轮本机依赖版本，在兼容环境中改用：

```sh
.venv/bin/python -m pip install -r requirements/forecasting-lock.txt
```

lock 文件是首轮 Python 3.13 / macOS arm64 环境的版本快照，不保证跨平台或跨硬件逐位复现结果。

数据写入 `data/processed/`，模型与预测写入 `artifacts/forecasting/<run>/`，日常运行不生成Markdown报告，指标与来源记录写入对应运行目录的`manifest.json`。单次时间划分、单种子结果不等于最终验证；当前模型没有学习真实阀门动作的影响。

`predict`使用configs/forecasting/confirmation.json内已冻结权重及哈希，默认取快照导出时最后一个完整五分钟箱；`--origin-utc`可指定带时区的历史箱。模型读48×19输入，输出12×5ppm，掩码/年龄不是额外目标。缺少本地原始数据/权重时须先恢复或重跑相应基准；这些产物默认不随Git发布。当前最新示例在artifacts/forecasting/frozen-tcn-latest-20261020.json。

## 物理情景模拟

需要 Python 3.10+，模拟器只使用标准库，可独立于预测环境运行：

```sh
python3 scripts/simulate.py
python3 scripts/simulate.py --scenario configs/scenarios/demo.json
python3 -m unittest discover -s tests -p test_simulation.py -v
```

默认模拟 3 小时，按用户确认的BA基准比较固定20%/30%/40%和范围内CO₂反馈，风机固定60%。风阀20–40是用户授权的模拟假设，不是真实设备写入。结果写入 `data/synthetic/<run>/`，包含时间序列、摘要和完整配置/来源记录。

房间体积、送风量、风阀曲线等仍为明确假设。截图中的 8,168 L/s 只作为 AHU 总送风参考，不直接作为房间新风量。模拟结果不是实测控制效果，累计新风体积也不等于能耗或节能。

## InfluxDB 导出与核验

需要 Node.js 20+。在项目根目录运行：

```sh
npm ci --prefix influxdb
# 仅首次创建；已有 .env 不要覆盖
cp influxdb/.env.example influxdb/.env
# 在 .env 填入真实连接配置和 Token
npm --prefix influxdb run data:export
npm --prefix influxdb run data:verify -- data/raw/zb202_iot/<snapshot>
python3 scripts/validation/inspect-export.py data/raw/zb202_iot/<snapshot>
```

`<snapshot>` 替换为实际快照名，核验参数以项目根目录为基准。导出只读取 `zb202_iot`，自动写入项目的 `data/raw/zb202_iot/`。支持通过 `ZB202_ENV_FILE` 指定其他配置文件；真实凭据不提交 Git。

详细约定见 [数据说明](../data/README.md)、[架构说明](../docs/architecture.md) 和 [参数假设](../docs/assumptions.md)。

## 输出与汇报约定

训练、比较、消融、组合、预算检查和确认命令只保存本地实验产物，不自动写Markdown报告。对应Python入口返回`(运行目录, manifest.json路径)`；命令行会打印结果路径。`reports/`仅按用户要求维护`YYYY-MM-DD report.md`阶段汇报，同一阶段优先更新已有文件。

稳健性方法、外部数据适配和结论边界见[稳健性验证](forecasting-robustness.md)。外部原始压缩包及来源清单在`data/raw/public/`，已随代码保存；本地压力测试仍需恢复冻结权重、确认运行和processed数据。新运行会写入新目录，独立校验时使用对应实际目录。

## 最新候选及独立核验

本轮候选是单个 TCN，尚未经过未来新时段的前瞻确认；默认 `predict` 仍使用原冻结模型。恢复本地相应权重与 processed 后，可以运行：

```sh
.venv/bin/python scripts/validation/inspect-latest.py artifacts/forecasting/20261102T134205Z-latest-holdout-fd6d707f
.venv/bin/python scripts/experiments/predict_candidate.py artifacts/forecasting/20261102T134205Z-latest-holdout-fd6d707f data/processed/zb202_iot/2026-11-02T13-25-47.919Z/causal-v1-7381ba7c18e8 artifacts/forecasting/my-candidate-forecast.json
```

输出文件必须是新文件。预测输入只读取历史 values/ages/timestamps，检查 checkpoint、处理数据和特征规则的哈希或一致性；不读取未来标签，也不代表改变风阀后的响应。具体结果和验证限制见[评估协议](forecasting-validation.md)。

## 五点温湿度两小时预测

在项目根目录运行以下命令。训练目录须为新目录；重放已有运行时直接使用后两条命令。

```sh
.venv/bin/python -m pip install -r requirements/climate-forecasting-lock.txt
.venv/bin/python scripts/experiments/climate_forecast.py train artifacts/forecasting/climate-rerun
.venv/bin/python scripts/validation/verify_climate.py artifacts/forecasting/climate-rerun
.venv/bin/python scripts/experiments/climate_forecast.py predict artifacts/forecasting/climate-rerun
```

默认输入为截至 2026-11-02 的 causal-v1 快照。train 和 predict 都可通过 --data 指定相同点位命名与五分钟网格的新处理目录。predict 在快照的最后一个完整时间格起报，输出各点未来 5 到 120 分钟的温度（°C）和相对湿度（%）。某点所需输入不可用时，该点返回 null。运行目录中的 joblib 权重仅从可信本地来源加载。

每个测点独立使用本点当前及过去 5、15、30、60、120、240 分钟的温湿度与读数年龄，以及日周期、香港本地周末标志。输入允许使用 15 分钟内的历史读数。AM308 上报间隔约十分钟，模型将 24 个输出分为奇偶步长两组，各组用对应 12 个标签均有实测的样本学习相对当前值的变化。验证和测试按每一个真实标签计分。两个学习模型分别为标准化岭回归和 Extra Trees；每个变量全体测点共享模型类型，各点有独立参数。

最后 28 天等分为验证和测试两段，之前的数据用于拟合，各样本的最后一个预测时刻必须落在本段。全体有效标签汇总计算 MAE，故较高频点权重更大；metrics.json 同时给出各点指标。验证段 120 分钟 MAE 最低者入选，冻结后使用相同权重评估测试段。npz 文件按时段、测点、候选保存 UTC 起报时间、实测与预测，数组每列对应一个五分钟步长。该快照的部分时段已用于早期 CO₂ 实验。历史运行模式下的外推误差不能估计主动改变设备设定后的响应。

## 三参数两小时预测与灰箱模型验收

在项目根目录运行。联合入口默认使用 2026-11-02 快照及本次验收选中的三个模型。每个点位返回 24 个 CO₂（ppm）、温度（°C）及相对湿度（%）预测值，共用一个起报时刻和 5 至 120 分钟的时间轴。--processed 可指定新快照，--co2-run、--thermal-run 可指定重训产物。输出路径须为新文件。

```sh
.venv/bin/python scripts/forecast_room.py --output artifacts/forecasting/room-latest.json
```

CO₂ 比较持续值、NLinear、TCN、质量守恒、质量守恒加残差。每个候选接收同一 48 步历史和实测标签；持续值只读取末值。质量守恒采用 dC/dt = g + k(Cout − C)，Cout 固定 420 ppm，利用历史估计有效 k（0.1～6/h）和 g（0～600 ppm/h），在每次起报后的两小时内固定。混合模型冻结已训练的守恒参数，用神经网络从历史预测每一步有界的额外源汇（±120 ppm/h），通过同一换气项积分。神经网络以种子 42 训练，使用训练末尾单独七天的第 24 步 MAE 早停。模型间按随后 14 天的第 24 步 MAE 选型。

温度和水分模型分别对状态 T 和含湿量 w（g/kg 干空气）拟合 dS/dt = k(E−S)。每个点有独立的有效平衡状态 E 和衰减率 k，训练段拟合两小时变化量。残差版冻结二者，根据历史估计有界的热量或水分附加趋势并解析积分。假设气压 101.325 kPa，通过饱和水汽压在 T、w 与相对湿度之间转换。湿度预测使用同一候选自身预测的未来温度。设备热量、新风量、产湿量及冷凝过程未单独辨识，所得参数只描述历史运行状态。这些简化平衡的物理依据见 [EnergyPlus 工程参考](https://energyplus.net/assets/nrel_custom/pdfs/pdfs_v22.2.0/EngineeringReference.pdf)。

复跑时在项目根目录使用新目录。联合预测依赖 forecasting-lock.txt 与 climate-forecasting-lock.txt 两份依赖。核验程序使用第一轮气候实验的保存标签核对测点和时刻，并对三个参数重放冻结权重。

```sh
co2_run=artifacts/forecasting/co2-24-rerun
thermal_run=artifacts/forecasting/thermohygro-24-rerun
processed=data/processed/zb202_iot/2026-11-02T13-25-47.919Z/causal-v1-7381ba7c18e8
.venv/bin/python scripts/experiments/co2_24.py "$co2_run"
.venv/bin/python scripts/experiments/thermohygro.py train "$thermal_run"
.venv/bin/python scripts/forecast.py predict --config "$co2_run/frozen.json" --processed "$processed" --output "$co2_run/example.json"
.venv/bin/python scripts/validation/verify_room24.py "$co2_run" "$thermal_run" artifacts/forecasting/climate-20261127
```
