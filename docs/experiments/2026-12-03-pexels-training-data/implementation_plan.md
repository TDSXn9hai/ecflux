# Pexels Dataset Reconstruction Implementation Plan

**Goal:** 固定来源、按原有美学规则恢复可用149k训练图文和1k独立校准，不覆盖旧验证数据。

**Spec:** selection_protocol.md

**Architecture:** 单个有flock的后台程序串联固定源分片下载、哈希验证、逐分片评分、全候选确定选择和导出。保留中间score/源manifest以断点恢复，不重新训练模型。

## 已有证据与运行

- Explore_17569079已经结束：原完整名单/分数缺失，top150k/最短caption/seed42规则可复用，旧1k验证位于Git07dea42。
- 主代理首分片pilot：Bash任务p3ihrg，固定revision及SHA，24个Range workers，raw新目录。
- CLIP下载：iighob，固定revision32bd6428，12个workers；MLP lqfwgd下载完成。
- pilot全部退出后才启同rawdir的完整runner，禁止同目录两个下载进程。

## 实现清单

### Task 1: 五项先失败测试

- [x] 写tests/test_pexels_rebuild.py。
- [x] 运行5FAIL（缺rebuild入口）。
- [ ] select_rows稳定ties、heldout/dup/无效筛选，split_rows独立，Range边界验证。

### Task 2: 单实例runner

- [ ] feature-implementer_17570453只新建scripts/rebuild_pexels.py。
- [ ] fixed revision API分页，assert128shard及SHA。
- [ ] download_range Content-Range精确校验，完整SHA后rename。
- [ ] tfrecord严格长度、输入PNG+caption核验，score保存源/hash/模型hash。
- [ ] scores只在来源/评分模型metadata匹配时续用。
- [ ] 全候选选top150k，留出1000，output exclusive+可恢复自身临时文件。
- [ ] status.json记录真实PID/阶段/进度；finally错误状态，禁止凭文件count完成。

### Task 3: 验收与执行

- [ ] 主代理测试与diff review，必要时独立只读General核查。
- [ ] 对首个完整shard做小评分探针确认CLIP/MLP可加载。
- [ ] 由executor按明确命令单实例运行全pipeline，后台返回ID，主代理验收首分片评分和继续下载。
- [ ] 真正完成后校验149k/1k、数据交集/图像可读/manifest；未完成仅汇报running。

## Scope

只下载/评分/导出，不启动蒸馏或外部发布，不修改共享依赖/当前val数据，不删除原始数据。
