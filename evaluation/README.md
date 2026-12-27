# 分档评估

固定真实清单 `real_manifest.csv` 含 25 张照片和截图。只追加独立标注的新记录，
原图、裁剪、调色和缩放等派生图一律不得用于训练。部分 L2 先验曾参考其中的截图，
需要用独立封存样本检验泛化。合成清单 `standard_manifest.csv` 含 60 盘，
用于检查标准场景是否回退。两份清单均不参与训练。

## 2026-12-12 基线

单元格为**格子准确率 · 整盘全对张数**。L0 仅保留空位校准，L1 加通用先验和规则纠错，
L2 启用全部后处理。方向规范化在三档中保持一致。所有组的检测和网格接受率均为 100%。

| 模型 | 档位 | 标准集 60 张 | 真实集 25 张 | 真实非初始局 16 张 | 真实截图 14 张 |
|---|---|---:|---:|---:|---:|
| v4 | L0 | 99.96% · 58 | 80.27% · 1 | 88.06% · 1 | 86.67% · 0 |
| v4 | L1 | 99.96% · 58 | 88.80% · 7 | 88.75% · 1 | 88.57% · 1 |
| v4 | L2 | 99.96% · 58 | 89.42% · 7 | 89.72% · 1 | 89.68% · 1 |
| 四模型融合 | L0 | 100% · 60 | 81.56% · 1 | 89.51% · 1 | 88.81% · 1 |
| 四模型融合 | L1 | 100% · 60 | 93.69% · 13 | 90.14% · 4 | 92.14% · 4 |
| 四模型融合 | L2 | 100% · 60 | 96.71% · 19 | 94.86% · 10 | 97.54% · 10 |

### 真实集按风格拆分

单元格为**正确格数 · 整盘全对张数**。表头给出每组的格数和张数。

| 模型 | 档位 | wood 630 格 / 7 张 | plastic 270 格 / 3 张 | screen 1260 格 / 14 张 | unknown 90 格 / 1 张 |
|---|---|---:|---:|---:|---:|
| v4 | L0 | 442 · 0 | 229 · 1 | 1092 · 0 | 43 · 0 |
| v4 | L1 | 551 · 3 | 241 · 2 | 1116 · 1 | 90 · 1 |
| v4 | L2 | 551 · 3 | 241 · 2 | 1130 · 1 | 90 · 1 |
| 四模型融合 | L0 | 443 · 0 | 228 · 0 | 1119 · 1 | 45 · 0 |
| 四模型融合 | L1 | 615 · 6 | 242 · 2 | 1161 · 4 | 90 · 1 |
| 四模型融合 | L2 | 615 · 6 | 242 · 2 | 1229 · 10 | 90 · 1 |

四模型融合从 L0 到 L1 多识别对 273 格，其中 264 格来自 9 张初始局。
从 L1 到 L2 增加的 68 格和 6 张完整棋盘全部来自截图。下一阶段应独立采集
更多不同对局的截图，优先跟踪截图 L0 和整盘全对率。

## 复现方法

在项目根目录执行。权重和合成图片保存在本地，若缺少合成图片，先执行
`python scripts/generate_standard_eval.py`，检查生成的清单与仓库版本一致。
以下 PowerShell 命令将 12 份新报告写入 `output/`，保留本目录的历史基线。

```powershell
$models = @(
    '--ensemble-model', 'data/models/checkpoint_standard_v5.pth',
    '--ensemble-model', 'data/models/checkpoint_standard_v6.pth',
    '--ensemble-model', 'data/models/checkpoint_standard_v8.pth',
    '--ensemble-weight', '0.44', '--ensemble-weight', '0.03',
    '--ensemble-weight', '0.36', '--ensemble-weight', '0.17'
)
foreach ($set in 'real', 'standard') {
    foreach ($level in 0, 1, 2) {
        $common = @('--model', 'data/models/checkpoint_standard_v4.pth',
                    '--device', 'cuda', '--prior-level', $level,
                    '--manifest', "evaluation/${set}_manifest.csv")
        python scripts/evaluate_stages.py @common --json-output "output/baseline_${set}_L$level.json"
        if ($LASTEXITCODE) { throw '单模型评估失败' }
        python scripts/evaluate_stages.py @common @models --json-output "output/baseline_ensemble_${set}_L$level.json"
        if ($LASTEXITCODE) { throw '融合评估失败' }
    }
}
```

`baseline_*.json` 记录模型路径、融合权重、档位、设备、逐图 FEN 和汇总指标。
`overall` 包括清单全部图片，`non_initial` 仅统计明确标注且非 initial 的局面（含空盘），
`by_style` 按风格统计。读图失败和拒识均按该盘 0 格正确计入分母。
旧版 `*_report.json` 可能只覆盖 18 张真实图，不能与新报告直接比较。

逐格定位时使用相同的模型和档位，例如对 v4 的 L0 进行诊断。

```bash
python scripts/diagnose_eval_errors.py --model data/models/checkpoint_standard_v4.pth \
  --manifest evaluation/real_manifest.csv --device cuda --prior-level 0 \
  --json-output output/real_L0_diagnosis.json
```

## 晋级条件

候选模型须同时满足下列条件。当前尚未建立独立封存探针集，暂不能确认新模型晋级。

- 固定真实集 L0 格子准确率不低于上一代同配置 L0。
- 固定真实集整盘全对率不低于上一代 L2，且先验数量不增加。
- 在 10 张从未参与训练或调试的封存探针图上至少 7 张整盘全对。
