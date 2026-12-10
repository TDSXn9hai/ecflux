# 教师对齐实验本地恢复包

两个归档均由同一脚本写入后独立重读、逐成员校验并计算全包 SHA256。未外部上传，原始产物未删除。

| 包 | 大小（字节） | 成员数 | SHA256 |
|---|---:|---:|---|
| teacher_align_evidence.tar | 22763438080 | 22554 | 50b8ef257e678d3f9db294a82f4cbc8028e3a3ecc2538304d160fd02c7829f7f |
| teacher_align_models.tar | 148045332480 | 75 | 249a41f716556737406b05610db97d284a5a36e592bd91a1ff5ef2f05054e007 |

证据包含代码、配置、训练日志、诊断与评价图像、冻结数据索引、CKA/预拟合/汇总 JSON 与报告；不含基础 4B/9B 权重与 Pexels 原始分片。

模型包含 stage1(8)、stage2_P(2)、stage2_MF(4)、confirmation(9) 共 23 个 final 学生检查点及其投影器与 prune_spec；不含 optimizer 续训状态，也不含 2000 步中间 step 目录（如需精确续训需另存 resume）。

成员路径相对于工作区 `ecflux`，请解包到新空目录，避免覆盖现有代码与数据。逐文件来源、大小与 SHA 在 `teacher_align_evidence_receipt.json` 与 `teacher_align_models_receipt.json`。

**临时环境截止 2026-12-14T07:15:34Z。本地包不等于环境外备份，须在此前转存归档、收据及所需基础权重与数据。**

最终结论见 `FINAL_REPORT.md`；数值汇总见 `development_summary.json` 与 `confirmation/results.json`。
