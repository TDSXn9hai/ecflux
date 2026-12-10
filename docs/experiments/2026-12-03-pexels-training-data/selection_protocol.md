# Pexels训练集重建挑选协议

本次依据原prepare_pexels_aes.py和stage4切分代码恢复“规则”，不声称缺失的原149k样本名单逐条恢复。用户已授权下载与自主选集。

## 来源与挑选

- 数据：i1-datasets/i1-pexels-512-resolution-1m-tfrecord，HF revision6e85331f2120898b6c0a37ba0b7745855622a3f6，128分片，每分片以官方LFS SHA256验证。
- 实际抽样：PNG512×512RGB，每图5VLM描述和image_name；官方卡MIT标签仅记录其声明，不据此推断所有原照片人物/商标授权。
- 挑选：CLIP ViT-L/14图像嵌入L2 normalize，经原LAION improved aesthetic predictor v2，评分round4，与原代码口径一致。
- 全候选评分后排除损坏、无caption、非finite、已知heldout交集和内容重复，按(-score,shard,offset)稳定选top150000。若不够明确报错，不用低质量未评分图片补齐。
- 不是强制>=6.5；旧验证score5.6584–6.4592已经证明原选集与此阈值不等价。
- caption去多余空白取最短，其他描述保留。

## 来源标识与划分

- 每图保存source revision、shard、offset、image_name、原PNG SHA256、pixel SHA256、美学分和caption。
- 记录评分CLIPrevision32bd64288804d66eefd0ccbe215aa642df71cc41、MLP SHA256、代码hash与软件版本。
- 新选集按shard/offset有序index，用random.Random(42)留出1000独立校准，余149000训练；两个index都置于新数据目录，不写用户data/val_*或COCO图片。
- 原Git Pexels验证source/caption、当前COCO评价caption/pixel hash与新选集排除；源版本不同source offset不可靠时标记，不能假装完成全面去重。
- 完整原始数据保留供复核，不自动删除306GB；下载/评分断点以hash和完成manifest验证，不以文件数量代替。

## 验收与范围

下载完成≠评分完成≠训练集完成。最终必须核查128SHA、候选数量、损坏/重复/交集排除数、训练149k与校准1k独立、图像读取和索引hash。

本次不启动蒸馏、不修路由、不覆盖原模型。大下载异步运行时报告真实PID/阶段，不声称已完成。
