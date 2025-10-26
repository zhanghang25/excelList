# excelList

该项目提供了一个命令行工具，可以根据 Excel 中的公司名单，调用 OpenAI 模型自动补全行业、产品、官网、联系人等信息，并将结果写回新的 Excel 文件。

## 环境准备

1. 安装依赖：
   ```bash
   pip install -r requirements.txt
   ```
2. 设置 OpenAI API Key：
   ```bash
   export OPENAI_API_KEY=你的APIKey
   ```

## 使用方法

假设公司名单保存在 `客户数据.xlsx` 中，且包含 `公司名称` 列，可运行：

```bash
python company_info_lookup.py 客户数据.xlsx
```

常用参数：

- `--company-column`：公司名称所在的列名（默认 `公司名称`）。
- `--output`：输出文件路径（默认会在原文件名后附加 `_enriched`）。
- `--model`：使用的 OpenAI 模型名称（默认 `gpt-4o-mini`）。
- `--sleep`：每次请求之间的等待秒数，避免触发限速。
- `--max-retries`：请求失败时的最大重试次数。

运行结束后，脚本会生成包含补全信息的新 Excel 文件，例如 `客户数据_enriched.xlsx`。
