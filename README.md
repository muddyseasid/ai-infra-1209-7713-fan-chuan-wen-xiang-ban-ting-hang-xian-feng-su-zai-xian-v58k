> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 帆船稳向板艇航线精排与风力打散及涌浪窗重排引擎 (`sailing_dinghy_rank`)

面向水上竞赛调度员与稳向板帆船教练的纯标准库精排、多样性打散与潮汐涌浪窗重排后端服务，基于 Python 3.11 标准库运行，零第三方依赖。

## 目录结构

- `src/sailing_dinghy_rank/`：主包，包含 `regatta_store.py`（SQLite WAL 版本台账与原子快照）、`pipeline.py`（多阶段编排）、`cli.py`（命令行入口）、`server.py`（标准库 HTTP JSON 服务）及 9 个独立领域子包：
  - `sailor_ctx_prep`：舵手资质、艇型及序列掩码预处理
  - `gust_welford_norm`：阵风风速与涌浪水文单趟 Welford 归一化
  - `wind_calibration`：湾口风标节/米每秒单位归一、安装偏置与增益在线校准、可合并矩统计、分块/乱序不变校准、无偏小样本口径、单帧尖峰隔离与阵风预警/放行自主裁决及依据台账（兼容别名包 `wind_unit_calibration`、`bay_mouth_wind`）
  - `course_safety_ranker`：极端 Logit 稳定精排、温度校准与 OOD 拒识
  - `beaufort_div_mixer`：蒲福风级滑动窗口打散与最大余额配额分配
  - `swell_win_rerank`：半开涌浪安全窗校验与换版失效重排
  - `regatta_policy_vault`：航线策略乐观锁发布与配置指纹传播
  - `dinghy_rank_journal`：排榜决策审计台账与原子快照导出
  - `sail_rank_eval`：NDCG/ECE/多样性离线评测与空相关集安全处理
- `configs/`：航线策略默认配置与确定性种子参数
- `sample_data/`：常规港区航线集、风力换版切换集、退化遥测批样例、湾口风标混合单位/偏置与青少年尖峰裁决样例
- `docs/`：`DESIGN.md`（工程设计）与 `SPEC.md`（数学与接口契约）
- `tests/`：分模块 `unittest` 单测与端到端回归测试

## 快速运行

```bash
# 运行标准测试套件
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 运行常规与退化演示
PYTHONPATH=src python3 -m sailing_dinghy_rank.cli demo
PYTHONPATH=src python3 -m sailing_dinghy_rank.cli degraded

# 湾口风标在线校准演示（混合单位/安装偏置/分块乱序/青少年尖峰放行/阵风预警）
PYTHONPATH=src python3 -m sailing_dinghy_rank.cli wind-demo
PYTHONPATH=src python3 -m sailing_dinghy_rank.cli calibrate-wind --input sample_data/bay_mouth_wind_calibration.json

# 启动本地 HTTP API (端口 20213 映射容器 8000)
PYTHONPATH=src python3 -m sailing_dinghy_rank.server --host 127.0.0.1 --port 8000
```

风校准 HTTP 入口（与其余路由同一服务）：

```bash
# 单次校准 + 裁决（支持 readings/chunks、installation_bias_kt、reference_kt 配对标定）
curl -s -X POST http://127.0.0.1:8000/api/wind/calibrate \
  -H 'Content-Type: application/json' \
  --data @sample_data/bay_mouth_wind_calibration.json
# 分块上传（跨请求共享会话）：先 open_session，再逐块 POST chunk，最后 finalize
# 校准不变性排序桥接：POST /api/wind/rank（sailor + candidates + wind）
# 裁决依据台账：GET /api/wind/decisions
```
