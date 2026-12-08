# 帆船稳向板艇航线精排引擎 技术规格契约 (`SPEC`)

## 1. 数据结构与布局契约
- `SailorContext`：`sailor_id: str`, `hull_class: str`, `skill_tier: int` (1..5), `max_wind_kt: float`, `request_ts: int`, `telemetry_seq: tuple[tuple[float, float, float], ...]`, `valid_mask: tuple[int, ...]`
- `CourseCandidate`：`course_id: str`, `zone_id: str`, `beaufort_band: str`, `raw_logit: float`, `gust_kt: float`, `swell_m: float`, `cross_current_kt: float`, `window_start_ts: int`, `window_end_ts: int`, `in_domain_flag: bool`
- 批处理布局：`batch` 为变长序列列表，禁止跨样本共享或泄漏统计量；每条序列必须满足 `len(telemetry_seq) == len(valid_mask)`，仅 `valid_mask[t] == 1` 的帧参与归一化。

## 2. 核心数学公式与数值容限
1. **Welford 单趟方差**：
   $$\mu_k = \mu_{k-1} + \frac{x_k - \mu_{k-1}}{k}, \quad M_{2,k} = M_{2,k-1} + (x_k - \mu_{k-1})(x_k - \mu_k), \quad \sigma^2 = \frac{M_{2,n}}{n}$$
   标准化输出 $z = \frac{x - \mu}{\sqrt{\sigma^2 + \varepsilon}}$，其中 $\varepsilon = 10^{-8}$ 置于根号内；全常数序列输出 $0.0$。相对 FP64 参考值绝对误差 `< 1e-6`。
2. **平移稳定 Softmax 与温度校准**：
   设 $m = \max_j z_j / T$，则：
   $$\text{LSE}(z/T) = m + \ln \sum_j \exp(z_j / T - m), \quad p_i = \exp(z_i / T - \text{LSE})$$
   自由能得分 $E = -T \cdot \text{LSE}(z/T)$。当遥测特征马氏/欧氏偏离度超过阈值或 $E > \tau_{\text{OOD}}$ 时触发显式拒识。
3. **最大余额法（Hamilton）**：
   目标总额 $N$、各类权重 $w_c$（$\sum w_c = 1$），先取 $q_c = \lfloor N \cdot w_c \rfloor$，余数 $R = N - \sum q_c$ 按小数部分 $N \cdot w_c - q_c$ 降序（同名按类名字典序确定性破平）逐一加 1，保证 $\sum q_c' = N$。
4. **半开涌浪安全窗**：
   受限窗口 $[s_w, e_w)$ 与航线时段 $[t_0, t_1)$ 判定冲突条件为 $\max(s_w, t_0) < \min(e_w, t_1)$；当 $t_0 == e_w$ 或 $t_1 == s_w$ 时不视为重叠。

## 3. 随机种子与退化原因码
- 种子传递：通过 `regatta_seed.json` 或请求显式传入整数 `seed`，所有打散与抽样使用局部 `random.Random(seed)` 实例，不污染全局状态。
- 退化与拦截原因码：
  - `OOD_SQUALL_REJECT`：极端阵风或特征分布外拒识
  - `SWELL_WINDOW_CONFLICT`：命中半开涌浪禁航窗口
  - `STALE_POLICY_VERSION`：乐观锁版本冲突
  - `POLICY_HASH_MISMATCH`：策略配置指纹变更导致缓存失效
  - `EMPTY_RELEVANT_SET`：评测查询无相关标准航线
  - `STORAGE_FALLBACK_MEMORY`：持久化路径不可写时降级内存台账
- 湾口风标校准与裁决原因/决策码（`wind_calibration` 子包）：
  - `WIND_UNIT_MIXED_NORMALIZED` / `WIND_UNIT_CANONICAL_KT`：逐帧单位归一到节
  - `WIND_INSTALL_BIAS_DECLARED`：采用安装记录偏置；`WIND_CALIB_REFERENCE_OLS`：配对参考观测在线 OLS 标定 `x = gain·w + bias`；`WIND_CALIB_REFERENCE_BASELINE`：标量参考基线零点校准；`WIND_CALIB_IDENTITY_NO_REFERENCE`：无锚点恒等校准
  - `WIND_SMALL_SAMPLE_UNBIASED`：`n <= small_sample_max_n`（默认 8）时按 Bessel `ddof=1` 无偏口径输出 `variance_unbiased = M2/(n-1)`（`n<2` 记 0）
  - `WIND_SPIKE_FRAME_ISOLATED`：稳健 MAD  modified-z（阈值默认 4.0）且时间相邻帧无佐证的单帧尖峰被隔离；`WIND_SENSOR_GLITCH_QUARANTINED`：超过物理合理上限（默认 150 kt）的毛刺
  - 裁决动作仅 `GUST_WARN`（保预警）与 `RELEASE_CLEAR`（保放行）；决策码：`GUST_WARN_EXTREME_ENVELOPE`（有效阵风 ≥ `ceiling·1.45`）、`GUST_WARN_MULTI_FRAME_CONFIRMED`（≥ `confirm_frames` 个非尖峰帧 ≥ `ceiling·warn_ratio`，默认 1.0）、`GUST_WARN_SINGLE_ELEVATED_LARGE_SAMPLE`（n 超过小样本门限的单帧越线）、`RELEASE_SPARSE_YOUTH_UNBIASED_GUARD`（青少年艇型 `Optimist` 等 + 稀疏样本 + 孤立尖峰/未确认越线）、`RELEASE_SPIKE_QUARANTINED`、`RELEASE_SMALL_SAMPLE_UNBIASED_GUARD`、`RELEASE_WITHIN_ENVELOPE`
  - `WIND_CHUNK_MERGE_CONSISTENT`：分块/乱序归约与整批一致；不一致返回 `WIND_CHUNK_DRIFT_DETECTED`
  - `UNKNOWN_WIND_UNIT` / `NON_FINITE_WIND_VALUE` / `EMPTY_WIND_READINGS` / `INVALID_CALIBRATION_GAIN` / `UNKNOWN_CALIBRATION_SESSION`：校准请求契约错误（HTTP 400）

## 4. 湾口风标在线校准数学与不变式契约
1. **单位归一（精确国际定义）**：`1 kt = 1852/3600 m/s = 463/900 m/s`，故 `KNOTS_PER_MPS = 900/463 ≈ 1.9438444924406048`；每帧按自身 `unit` 标签乘因子得到规范节值 `x_i`，单位别名表覆盖 `kt/knot/knots/kn/kts`、`m/s/ms/mps`、`km/h` 等。
2. **仿射校准模型**：规范域原始读数满足 `x_i = g·w_i + b`（`b` 为安装偏置，`g` 为增益误差，默认 1），校准输出 `ŵ_i = (x_i - b̂)/ĝ`。标定优先级：配对参考 `(x_i, reference_kt)`（≥ `min_reference_pairs` 且参考方差非退化，用可合并联合矩做 OLS）→ 标量参考基线 `b̂ = mean(x) - reference_wind_kt` → 声明安装偏置（`installation_bias_kt`/`bias_kt`/`offset_kt` 及可选 `bias_unit`）→ 恒等。
3. **分块/乱序一致性**：矩统计采用 Welford 单趟与并行合并（`M2 = M2_A + M2_B + Δ²·n_A n_B/n`；联合交叉矩同构合并），合并结果与整批参考实现偏差 `< 1e-9`（实测 FP 底噪 `~1e-14`）。`OnlineWindCalibrator` 逐块摄入后 `finalize()` 与一次性 `calibrate_wind_readings` 共用同一参考函数；尖峰判定按 `(ts, arrival_index)` 重排时间邻接，故到达顺序不影响决策。`chunk_order_invariance_report` 对显式分块、确定性随机分块与洗牌排列逐一比对偏置/增益/统计量与排序后校准序列。
4. **单位/平移不变性**：同一股风在「节+偏置 b₁」「米每秒+同一物理偏置」「节+另一安装平移 b₂ 且声明匹配」三种编码下，校准序列按帧恢复同一真值（全精度容差 `1e-9`），语义指纹（排序后校准值多重集 + 决策码）一致；经 `WindCalibrationService.rank_with_calibration` 接入既有 `CourseSafetyRanker` 后，`ordered_course_ids` 与 `calibrated_prob` 一致（全精度概率差 `< 1e-12`）。
5. **小样本无偏与尖峰保护**：舰队级统计默认 `ddof=1`（`n=1` 时无偏方差记 0，决策回退 `prior_std_kt`）。尖峰用稳健 MAD 尺度 `σ = max(1.4826·MAD, spike_mad_floor_kt)` 计算 robust-z，且必须时间孤立（相邻帧均低于预警线且低于尖峰值×`spike_isolation_ratio`）才隔离；被隔离帧不参与有效阵风阈值判定，但原值、z、原因全部保留在 `CalibratedWindFrame` 与裁决证据中。
6. **裁决依据留存**：每次裁决产出确定性 `decision_id = DEC-<sha256(传感器/水手/决策码/校准值/阈值)[:12]>`、`basis`（中文裁决依据条目）与 `rule_trace`（每条规则的实际阈值与数值），并通过 `RegattaStore.append_wind_calibration_decision` 写入 SQLite `wind_calibration_decisions` 表（不可写路径随 store 降级内存台账），可经 `GET /api/wind/decisions` 与 CLI 审计。
7. **入口契约**：HTTP `POST /api/wind/calibrate`（别名 `/api/wind/calibration`、`/api/wind-calibration`、`/api/wind-unit/calibrate`、`/api/bay-wind/calibrate`、`/api/calibration/wind`、`/api/wind/adjudicate`）支持一次性载荷、`session_id`+`chunk` 分块上传与 `/api/wind/calibrate/finalize`；`POST /api/wind/rank` 为校准→既有精排桥接；`/api/gust/norm` 新增可选 `wind_units`/`gust_unit`/`installation_bias_kt`，在 Welford 前完成风通道单位与偏置校准（缺省行为与旧契约完全一致）；CLI 新增 `calibrate-wind --input`（别名 `wind-calibrate`/`wind-calibration`/`calibrate`）与 `wind-demo`，`demo` 输出内嵌风校准摘要。
