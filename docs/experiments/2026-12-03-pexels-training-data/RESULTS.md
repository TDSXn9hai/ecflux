# Pexels重建结果（下载、评分、导出及独立全图验收完成）

已找到挑选证据：原prepare_pexels_aes.py使用CLIP ViT-L/14+LAION improved aesthetic predictor，全候选打分后取top150000，最短caption；stage4用seed42留出1000。原完整149k/150k名单和scores缺失，只保留Git旧1k验证source，因此本次是有证据的规则重建，不保证旧样本逐条一致。

不是LAION>=6.5筛选：原Pexels验证score5.6584–6.4592，实际规则按排名取N。当前固定HF源实测512×512RGB，5caption和image_name；旧注释256不能替代本次字节核验。

## 已完成的真实动作

- 下载首完整2.386GB TFRecord分片，SHA与官方57e3a8b6...一致。
- 固定版本CLIP1.71GB与美学MLP3.7MB下载完成，hash/strict模型加载通过。
- 9项Pexels重建回归测试通过，含原诊断全部38tests PASS（14.1s）；目录归属、共享资源锁、Content-Range、输入hash/评分provenance、已完成输出新划分/heldout指纹经独立复核。
- 主流水线llccu3正常退出（exit0），PID1569329已退出。128分片与全100万候选评分完成，导出150000图文、149000训练及1000校准样本。

## 最终产物与验收

固定revision6e85331f的128分片，约306GB原料、100万候选全部完成。metadata统计invalid0、重复排除146、heldout排除344；输入/评分来源和索引hash保留。所有联网走指定代理，评分GPU0进程显存上限10%，该评分进程已退出。

终端：/root/.comate-engine/store/terminals/llccu3.output。
状态：status.json；源版本：dataset_manifest.json；运行续接：RUN.md。
最终目标：/root/paddlejob/workspace/env_run/ecflux/ecflux_repo/data/pexels_aes/index_train.jsonl。

独立验收verify_export.py已PASS（9q9xbz，exit0，2026-12-04 14:49:54）：15万图PNG/pixel SHA全部匹配、512RGB全部可读取、索引hash匹配、149k/1k集合无交集且并集为完整150k、150k像素hash全部唯一。验收耗时22分33秒。

所选美学分范围5.5987–7.0220；候选100万，重复排除146，heldout排除344，评分invalid0。

旧Pexels1000条source-offset跨版本caption匹配为0，不能宣称原训练样本完全恢复；仍按旧caption和当前评价像素hash保守排除可核验交集。未覆盖用户data/val_*或COCO评价图片；未启动蒸馏；未删除原始数据。
