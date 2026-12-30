# XGrammar 0.1.27 在沐曦 C500 上的实测

固定 Qwen 模型在单张沐曦 C500 上进行符合 JSON Schema 约束的贪心解码。 模型在 C500 上推理，XGrammar 在主机侧应用 token 掩码。本配置验证主机掩码路径的正确性。

[评测入口](evaluate_structured.py) · [实测结果](evaluation.json) · [复现说明](EVALUATION.zh-CN.md)
