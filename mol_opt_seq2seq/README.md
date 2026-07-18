# 轻量级 Seq2Seq 分子 QED 优化

这个项目训练一个条件式 GRU Encoder-Decoder：输入低 QED 分子的 SELFIES 与目标 QED 桶，输出一个结构相似、QED 更高的 SELFIES。

## 设计取舍

- 默认模型为带交叉注意力的 GRU Encoder-Decoder，约 3--6M 参数，适合无独显或轻薄本 CPU/GPU；先用 20--30 个 epoch 验证流程。
- 不把“随机高 QED 分子”当作标签。预处理用 RDKit Morgan 指纹筛选 Tanimoto 相似的、QED 更高的分子对，并以相似度和 QED 增益排序。
- QED、有效率、Tanimoto 相似度和成功率均在独立测试分子上重新由 RDKit 计算。
- 输出带目标桶条件，例如 `<QED_08>`，使同一结构可按不同目标性质生成。

## 安装

建议使用 Python 3.10 或 3.11。CPU 安装：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .
```

若已有 CUDA 对应的 PyTorch，先按 PyTorch 官网方式安装它，再执行 `pip install -e .`。

本机已存在 `D:\Anaconda3\envs\py310\python.exe` 时，不必创建新环境；可直接在 PowerShell 使用下面的一键脚本。

## 数据

将含 SMILES 的 ZINC-250K CSV 放到 `data/raw/`，例如 `data/raw/250k_rndm_zinc_drugs_clean_3.csv`。脚本会自动识别 `smiles`、`SMILES` 或 CSV 第一个文本列。

可尝试下载常用的公开镜像：

```powershell
python scripts/download_zinc.py
```

下载地址失效时，从 ZINC 或 JT-VAE 数据仓库取得 CSV 后放入上述目录即可；不要将未说明许可的数据混入实验。

## 端到端运行

```powershell
python scripts/prepare_data.py --input data/raw/250k_rndm_zinc_drugs_clean_3.csv --max-molecules 30000 --max-pairs 10000
python scripts/train.py --config configs/laptop_gru.yaml
python scripts/evaluate.py --checkpoint runs/gru_qed/best.pt --split test --beam-size 5
python scripts/optimize.py --checkpoint runs/gru_qed/best.pt --smiles "CC(=O)Oc1ccccc1C(=O)O" --target-qed 0.80
```

Windows 一键运行（将本地下载的 ZINC CSV 路径替换为实际路径）：

```powershell
.\run_real_experiment.ps1 -ZincCsv "C:\path\to\250k_rndm_zinc_drugs_clean_3.csv" -MaxPairs 30000 -Epochs 30
```

训练结束后，`runs/gru_qed/` 会包含 `best.pt`、`history.csv`、`training_curves.png`、`test_predictions.csv`、`test_summary.json` 和 `test_summary.png`。

## 判断训练是否有效

不要只报告 loss。一个合格的实验至少报告：

| 指标 | 含义 |
| --- | --- |
| Validity | 解码 SELFIES 转为有效 RDKit 分子的比例 |
| Mean QED delta | 输出与输入的平均 QED 差 |
| QED improvement rate | 输出 QED 严格高于输入的比例 |
| Mean Tanimoto | 输出与输入 Morgan 指纹的平均相似度 |
| Joint success rate | 有效、QED 增加至少 0.02 且相似度至少 0.40 的比例 |

测试集按源分子切分，避免同一原始分子的配对同时泄漏到训练和测试。配对来自相似结构检索，不能证明模型发现了新颖的因果变换；它只是一个严谨、可复现的 Seq2Seq 基线。

## 轻薄本建议

- 先将 `--max-pairs` 设为 10,000，确认全流程与指标无误，再提高到 30,000--60,000。
- 无 GPU 时将配置中的 `batch_size` 设为 32、`hidden_size` 设为 256；GPU 4GB 以上可用默认值。
- 训练曲线连续 5 个 epoch 没有验证集 token accuracy 改善即早停；不要只因训练 loss 下降就继续训练。
