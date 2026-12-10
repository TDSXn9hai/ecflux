# 2026-12-07获批教师实验运行续接

用户已要求MD留档并启动GPU1/3/4/5。设计DESIGN_AND_PLAN.md，代码ecflux_distill_worktree，任务根ecflux_repo/outputs/teacher_align_20261207。原task1_20261204只读，不重复旧实验/数据。

## 唯一自动任务

- buxmvv/PID56220：teacher_alignment_driver.py。独占.stage1.lock、校准和数据/模型源SHA预检已通过，stage=resource_probe，20step激活隐藏loss显存probe正在实际训练；通过后stage1八run。
- seed173在GPU1/3；seed174在GPU4/5；各lane V4→V4H4→V9→V9H9，800×global64。
- 开发评价用旧400Pexels和128composition选择集（不是本轮确认），生成seed2001，target_only_v2；不能冒官方GenEval。
- stage1_status.json记录PID/stage；stage1_seed_173/174.json和stage1_summary.json持久结果。禁止重复启动。启动预检hash可能几十秒没有status，不据此重复。
- stage1结束状态stage1_complete_pending_mechanism_review；主代理读取结果后继续P/M/F，不由该driver擅自执行未拟合阶段2。

## 已完成

- mxiv87 4B及cx7ldg 9B各12完整梯度校准，PruneOnly重始，λ_hid=.0344715006/.0902826263；summary与记录manifest一致。
- 新数据147760train/512fit/128featureval/600confirm冻结，实际重播和图像/caption交集/heldoutPNG SHA、新comp128不与旧256重叠校验PASS。
- 99testsPASS及diffcheck，独立review原findings复核关闭。
- 当前probe两rank各32micro/global64，rank0 student/projector广播均已验证。4B probe约32GiB/卡，9B约54GiB/卡；实际step耗时/最终peak待20步结束，不能当最终800结果。

## 截止

训练软stop2026-12-12T19:05:34Z，硬stop19:15:34Z；最终环境截止2026-12-14T07:15:34Z。20000长训不执行。三seed2000需阶段质量及期限门控。原mainval/artifacts不改，不commit/merge/push或外部上传。
