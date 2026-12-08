# 帆船稳向板艇航线精排与风力打散及涌浪窗重排引擎 设计文档

## 1. 项目定位与核心目标
- 应用领域：AI/ML - 搜索与推荐（精排重排与多样性-时效约束）
- 工程定位：面向稳向板帆船训练与竞赛航线推荐，提供数值稳健精排、多风级配额打散、涌浪安全半开窗重排及策略换版失效传播，所有策略变更与排榜记录落盘 SQLite WAL。
- 目标场景：帆船基地竞赛官与安全调度员依据实时阵风、涌浪窗口与舵手等级对候选航线打分排序并生成合规航线排班单。

## 2. 系统模块划分与调用入口
| 子系统模块 | 核心职责 | 对外入口 | 核心实现 | 测试套件 |
|---|---|---|---|---|
| `sailor_ctx_prep` | 舵手上下文校验、艇型匹配与变长批掩码生成 | `CLI rank` / `POST /api/sailor/prep` | `src/sailing_dinghy_rank/sailor_ctx_prep/service.py` | `tests/test_sailor_ctx_prep.py` |
| `gust_welford_norm` | 阵风与涌浪指标 Welford 单趟均值方差标准化 | `POST /api/gust/norm` | `src/sailing_dinghy_rank/gust_welford_norm/service.py` | `tests/test_gust_welford_norm.py` |
| `wind_calibration` | 湾口风标节/米每秒归一、安装偏置/增益在线校准、分块乱序一致、无偏小样本与尖峰隔离、阵风预警/放行裁决与依据台账 | `POST /api/wind/calibrate`、`POST /api/wind/rank`、`CLI calibrate-wind`/`wind-demo` | `src/sailing_dinghy_rank/wind_calibration/service.py` | `tests/test_wind_calibration.py` |
| `course_safety_ranker` | 平移 Softmax 稳定打分、温度校准与 OOD 能量拒识 | `POST /api/course/rank` | `src/sailing_dinghy_rank/course_safety_ranker/service.py` | `tests/test_course_safety_ranker.py` |
| `beaufort_div_mixer` | 蒲福风级滑动打散与最大余额法整数配额守恒 | `POST /api/beaufort/mix` | `src/sailing_dinghy_rank/beaufort_div_mixer/service.py` | `tests/test_beaufort_div_mixer.py` |
| `swell_win_rerank` | 半开涌浪险窗剔除与策略指纹一致性核验 | `POST /api/swell/rerank` | `src/sailing_dinghy_rank/swell_win_rerank/service.py` | `tests/test_swell_win_rerank.py` |
| `regatta_policy_vault` | 策略版本乐观锁发布、回滚与 `config_hash` 广播失效 | `CLI publish-policy` / `POST /api/policy/publish` | `src/sailing_dinghy_rank/regatta_policy_vault/service.py` | `tests/test_regatta_policy_vault.py` |
| `dinghy_rank_journal` | 排榜审计记录落盘、原子导出与不可写路径退化兜底 | `CLI inspect-journal` / `GET /api/journal/inspect` | `src/sailing_dinghy_rank/dinghy_rank_journal/service.py` | `tests/test_dinghy_rank_journal.py` |
| `sail_rank_eval` | NDCG、ECE、风级熵评估及空相关集安全码返回 | `POST /api/eval/run` | `src/sailing_dinghy_rank/sail_rank_eval/service.py` | `tests/test_sail_rank_eval.py` |

## 3. 关键边界条件与防错设计
| 边界场景 | 潜在风险 | 本项目设计策略 | 代码实现 | 验证测试 |
|---|---|---|---|---|
| 涌浪禁航窗端点时刻重叠 | 闭区间两端均拦截或相邻窗重复计入 | 严格采用左闭右开 `[start_ts, end_ts)` 判定 | `src/sailing_dinghy_rank/swell_win_rerank/service.py` | `tests/test_swell_win_rerank.py::TestSwellWinRerank::test_half_open_boundary_endpoints` |
| 各风级配额按比例取整后总数不守恒 | 直接四舍五入造成总席位多出或缺少 | 采用 Hamilton 最大余额法补齐余数并校验守恒 | `src/sailing_dinghy_rank/beaufort_div_mixer/service.py` | `tests/test_beaufort_div_mixer.py::TestBeaufortDivMixer::test_largest_remainder_quota_conservation` |
| 极端 Logit 输入引发指数溢出 | 直接 `exp(x)` 产生 `inf`/`nan` | 减去局部最大值再做指数与对数归一化，并附温度缩放与自由能 OOD 拒识 | `src/sailing_dinghy_rank/course_safety_ranker/service.py` | `tests/test_course_safety_ranker.py::TestCourseSafetyRanker::test_extreme_logits_shifted_softmax` |
| 大基数偏移遥测与零方差平线特征 | 朴素 `E[x^2]-E[x]^2` 出现负方差开方异常或除零 | 单趟 Welford 递推累加，`eps` 置于根号内保护 | `src/sailing_dinghy_rank/gust_welford_norm/service.py` | `tests/test_gust_welford_norm.py::TestGustWelfordNorm::test_large_offset_catastrophic_cancellation` |
| 策略并发修改与陈旧配置复用 | 旧版写覆盖新版，或下游继续沿用旧缓存排榜 | SQLite 事务内校验单调版本号；`config_hash` 变更后失效精排、重排与台账缓存键 | `src/sailing_dinghy_rank/regatta_policy_vault/service.py` | `tests/test_regatta_policy_vault.py::TestRegattaPolicyVault::test_stale_version_rejected_and_hash_propagates` |
| 变长序列拼批与单条推理结果偏移 | 补零位置参与归一化导致 `batch=1` 与 `batch=8` 结果不一 | 推理期严格按单样本有效掩码独立归约与打分 | `src/sailing_dinghy_rank/gust_welford_norm/service.py` | `tests/test_end_to_end.py::TestEndToEndRegatta::test_batch_invariance_single_vs_padded_batch` |
| 湾口风标节/米每秒混用与安装偏置导致换单位或平移后评分、推荐顺序漂移 | 原始量纲直接进入绝对阈值（艇型上限、`ceiling*1.45` OOD）与风船头余量 | 逐帧单位因子归一到节，仿射模型 `x=g·w+b` 去偏置/增益；标定支持配对参考 OLS、标量基线与安装记录；校准后再接入既有精排器，三种编码顺序与概率一致 | `src/sailing_dinghy_rank/wind_calibration/service.py` | `tests/test_wind_calibration.py::TestUnitBiasTranslationInvariance` |
| 读数分块、乱序到达使在线校准值偏离整批 | 有状态递推的顺序敏感累加或分块各自估计 | Welford/联合矩并行合并（可结合律）+ 会话 `finalize` 复用整批参考函数；尖峰按时间戳重排邻接；不变性报告枚举显式分块与确定性洗牌，漂移 < 1e-9 | `src/sailing_dinghy_rank/wind_calibration/service.py` | `tests/test_wind_calibration.py::TestChunkAndOrderConsistency` |
| 小样本青少年 Optimist 艇队被单帧尖峰误封，而阵风预警又要求及时 | 收紧阈值/有偏方差放大噪声，孤立尖峰触发 OOD 拦截 | Bessel `ddof=1` 无偏口径；稳健 MAD-z + 时间孤立性识别并隔离单帧尖峰；稀疏青少年队仅在多帧确认或越过硬极端包络时保预警，否则保放行并留置观察；每条裁决输出规则轨迹与依据并落 SQLite | `src/sailing_dinghy_rank/wind_calibration/service.py` | `tests/test_wind_calibration.py::TestGustAdjudicationScenarios` |
| 风裁决依据不可追溯 | 预警/放行只返回动作，无法复盘 | 确定性 `DEC-<hash>`、`basis` 条目、`rule_trace` 实际阈值数值，整份结果 JSON 写入 `wind_calibration_decisions` 表，`GET /api/wind/decisions` 与 CLI 可查 | `src/sailing_dinghy_rank/regatta_store.py`、`wind_calibration/service.py` | `tests/test_wind_calibration.py::TestWindHttpCliAndPersistence` |

## 4. 核心一致性与工程不变式
- **版本单调与传播一致性**：`regatta_policy_vault` 每次发布产生严格递增 `version` 与确定性 SHA-256 `config_hash`；下游 `course_safety_ranker`、`swell_win_rerank` 与 `dinghy_rank_journal` 校验传入指纹，不匹配则拒绝旧缓存并触发重算。
- **配额守恒与批不变性**：经过 `beaufort_div_mixer` 分配后的风级席位之和恒等于预算上限；同一航线在单条请求与混长补齐批请求中输出分数偏差小于 `1e-6`。
- **风校准语义不变性**：同一股风无论以节还是米每秒到达、无论叠加哪一套安装偏置（且校准参数与该安装记录匹配），`wind_calibration` 输出的校准风序列、语义指纹、裁决码以及经 `CourseSafetyRanker` 得到的航线顺序/概率必须一致（全精度概率差 `< 1e-12`，样例舍入残差另行放宽）。
- **流式归约一致性**：同一批读数无论怎样分块、以何种顺序到达，合并矩统计与 `OnlineWindCalibrator.finalize()` 的校准值必须等于整批参考实现（漂移 `< 1e-9`，实测 `~1e-14`）；裁决只依赖多重集与按时间戳重建的邻接关系。
- **安全裁决可审计**：`GUST_WARN` 与 `RELEASE_CLEAR` 均由确定性规则引擎产出，附阈值、统计量、尖峰帧与中文依据；每次裁决落 `wind_calibration_decisions` 台账，存储不可写时随 `RegattaStore` 降级内存而不阻断服务。

## 5. 当前范围与运行边界
- 纯 Python 3.11 标准库离线运行，无第三方依赖与外网请求。
- 已知非目标范围：不包含 AIS 实时串口解码或海洋数值气象 GRIB 二进制文件解析。
