# Region distance analysis

计算两个蛋白残基区间的质量加权质心距离；从 `mds/region_distance.py` 迁移。
`protein_pbc.py` 提供独立的周期边界重建函数，无需旧 mds 目录。

在本目录的 PowerShell 中运行：

```powershell
.\.venv\Scripts\python.exe .\region_distance.py --help
.\.venv\Scripts\python.exe .\region_distance.py
# 抽取一个轨迹的前 3 帧，输出到独立目录
.\.venv\Scripts\python.exe .\region_distance.py --match RL-300K_try1 --stop 3 --output .\smoke_results
```

默认递归读取本目录 `data/` 下的 XTC，使用同目录同名 TPR。
默认区间为 2375–2387 和 2417–2435，蛋白第一个残基的原始编号为 2143。
可通过 `--region1 START END`、`--region2 START END`、`--first-residue` 修改。
多段蛋白使用 `--segid` 指定链；映射要求拓扑残基编号连续且原始序列无内部缺失。
`--start`（包含）、`--stop`（不包含）、`--step` 控制抽帧，`--bins` 控制分布分箱。
默认按键连接重建完整蛋白后计算直接质心距离；`--no-unwrap` 仅适用于已经完整的分子坐标。

默认输出至 `distance_results/<区间1>＆<区间2>/`，包括批次 `summary.csv`，
以及各轨迹的逐帧距离、距离分布、残基映射 CSV、统计 JSON 和 PNG 图。
距离单位为 Å（逐帧 CSV 另含 nm），方差同时报告总体和样本方差。
原脚本的防覆盖行为保留：相同区间输出目录已存在时，需指定新的 `--output`。
单条轨迹失败时记录 `error.log` 并继续处理，批次存在失败时退出码为 1。

依赖由现有 `pyproject.toml` 和 `uv.lock` 管理，可使用 `uv sync` 配置环境。
