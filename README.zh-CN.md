# XGrammar · MetaX C500

[English](README.md) · [简体中文](README.zh-CN.md) · [评测与复跑](bundle/EVALUATION.zh-CN.md) · [MXPilot](https://github.com/MXPilot-coder/mxpilot)

**在主机应用语法掩码，设备端运行 Qwen**

仅限主机掩码路径，检查枚举、嵌套对象与整数约束。

> 历史实测记录，未计入统一 E2/E3 目标。

## 检查本地文件

安装 Git 和 Python 3.10 或更新版本。下载后可断网操作，无需模型和显卡。

```bash
git clone https://github.com/MXPilot-coder/xgrammar-maca.git
cd xgrammar-maca
python3 -IB verify.py
```

看到 `OK` 表示发布文件与记录的 SHA-256 相符。此命令不执行模型推理。

## 从代码到结果

|要查什么|文件|
|---|---|
|适配代码与复跑材料|[migration.patch](bundle/migration.patch) · [model-manifest.json](bundle/model-manifest.json) · [run_trial.py](bundle/run_trial.py)|
|输入与通过条件|[test-suite.json](bundle/test-suite.json) · [EVALUATION.zh-CN.md](bundle/EVALUATION.zh-CN.md)|
|评测入口|[evaluate_structured.py](bundle/evaluate_structured.py)|
|实测记录|[evaluation.json](bundle/evaluation.json)|
|试验背景|[README.zh-CN.md](bundle/README.zh-CN.md) · [release.json](release.json)|

## 在沐曦设备复跑

先从项目目录复制一份原始交付包，避免复跑覆盖已保存的结果。下方命令使用 Bash，目标目录必须尚未创建。

```bash
work=$(mktemp -d)
cp -R bundle "$work/run" && cd "$work/run"
```

在这个副本中按[评测说明](bundle/EVALUATION.zh-CN.md)准备工具链、依赖及固定输入，并执行其中的命令。说明中的交付根目录指这个副本。外部权重和厂商 SDK 需按说明单独准备。

固定上游 · [mlc-ai/xgrammar @ 840967751751](https://github.com/mlc-ai/xgrammar/tree/840967751751d17b60a0db3f7d7f12758cbf15be) · [Apache-2.0](bundle/LICENSE)
