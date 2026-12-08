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
