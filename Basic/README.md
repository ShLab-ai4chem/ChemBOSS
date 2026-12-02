# Basic 模块使用说明（待人为确认）

本目录脚本支持通过命令行指定项目名（`--project`），从而在不同项目间切换时**不需要修改 Python 源码**。

> 约定：项目数据目录位于 `../Data/00-basic/<project>/`

---

## 1. 项目初始化：从原始 json 生成搜索空间

脚本：`generate_search_space_from_json.py`

```bash
python Basic/generate_search_space_from_json.py --project FD_v1
```

常见可选参数（以代码实际支持为准）：

--project：项目名（如 FD_v1 / FD_v2 / FD_CPA / Suzuki / EDBO / example_proj）
--input-json：输入 json 路径（可覆盖默认）
--output-dir：输出目录（可覆盖默认）

## 2. 名称转 SMILES

脚本：`name_to_smiles_converter.py`

```bash
python Basic/name_to_smiles_converter.py --project FD_v1
```

常见可选参数（以代码实际支持为准）：

--project
--input-file
--output-file

## 3. 预处理目标与搜索空间

脚本：`preprocess_search_space_target.py`

```bash
python Basic/preprocess_search_space_target.py --project FD_v1
```

常见可选参数（以代码实际支持为准）：

--project
--search-space-file
--target-file
--output-dir

## 4. 推荐执行顺序（每个项目）

以 `FD_v1` 为例：

```bash
python Basic/generate_search_space_from_json.py --project FD_v1
python Basic/name_to_smiles_converter.py --project FD_v1
python Basic/preprocess_search_space_target.py --project FD_v1
```

## 5. 多项目并行推进建议

每个项目独立放在 Data/00-basic/<project>/ 下。
任何脚本调用都显式传 --project <project>。
不在脚本内部硬编码项目名。
下游模块（如 BO/、Regression/）保持同名项目目录，便于复现与追溯。

## 6. 复现建议（给新同事）

固定环境（使用项目根目录的 `chemboss.yml`：`conda env create -f chemboss.yml`）
固定项目名 + 固定随机种子（若脚本支持 --seed）
将每次运行命令记录到实验日志（例如 logs/<project>/run_YYYYMMDD.md）
