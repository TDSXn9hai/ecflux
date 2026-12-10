# Pexels重建运行与验收

主会话后台任务：llccu3；实际PID1569329；终端输出：/root/.comate-engine/store/terminals/llccu3.output。
状态文件：本目录status.json；源数据manifest：dataset_manifest.json。

数据原料：/root/paddlejob/workspace/env_run/ecflux/ecflux_repo/data/raw/i1_pexels_512_6e85331f
评分：同级i1_pexels_512_6e85331f_scores。
最终导出：/root/paddlejob/workspace/env_run/ecflux/ecflux_repo/data/pexels_aes
训练：index_train.jsonl，149000；独立校准：index_calibration.jsonl，1000（完成后才有效）。

固定源revision：6e85331f2120898b6c0a37ba0b7745855622a3f6。
CLIPrevision：32bd64288804d66eefd0ccbe215aa642df71cc41。
MLP SHA256：21dd590f3ccdc646f0d53120778b296013b096a035a2718c9cb0d511bff0f1e0。
CLIP SHA256：a2bf730a0c7debf160f7a6b50b3aaf3703e7e88ac73de7a314903141db026dcb。

全部网络使用用户指定proxy；来源/选择理由见selection_protocol.md。当前任务是重建原挑选规则的新数据版本，非旧149k逐条恢复。

## 续接与查重

先Read status.json/终端输出，检查其中PID是否仍存活；活跃则不要启动第二实例，不另起轮询monitor。旧oy3i5e/PID1564194已被宿主取消，不复用其“running”代理报告。

只有status.stage=complete和metadata/image/index校验通过才能宣布149k就绪。score/download阶段不能当训练数据完成；如failed先读异常并修复，再安全复用完整shard和有匹配provenance/hash的scores。

主程序：/root/paddlejob/workspace/env_run/ecflux/ecflux_distill_worktree/scripts/rebuild_pexels.py。
主工作目录同worktree。命令参数固定见本目录implementation_plan.md与主终端记录。

## 完成条件

- 128固定源分片SHA通过；
- 全1000000候选记录计数验证，损坏/无caption/nonfinite排除数有日志；
- 全局top150k、内容去重、heldout排除有来源边界说明；
- 149k训练与1k校准不相交，用户原val_*未覆盖；
- 原PNG/image_name/source revision/shard/offset/pixel SHA、美学分和caption可追踪；
- dataset metadata包含来源、评分器、软件、索引hash及分片统计；
- 不启动蒸馏，不删除306GB原始数据。
