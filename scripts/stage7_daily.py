"""Write the stage 7 evening summary at 19:00 Beijing time."""

import argparse
import datetime as dt
import json
import os
import re
import time

from stage7_images import write
from stage7_train import OUT, ROOT, TZ


def summary(info, now):
    finished = sorted(x.parent.name for x in OUT.glob("train/*/complete.json"))
    lines = [
        f"# 北京时间 {now:%Y-%m-%d %H:%M} 进展",
        "",
        f"整机利用率累计均值 {info['gpu_mean']:.2f}%，最近五分钟 {info['gpu_recent']:.2f}%。"
        f"共 {info['samples']} 次八卡采样，含环境守护进程。磁盘余量 {info['disk_free_GiB']} GiB。",
        "",
        f"训练完成 {len(finished)} 组次。留出评测完成 {len(list(OUT.glob('holdout/*/aux.jsonl')))} 组次。"
        f"GenEval 每题两张完成 {len(list(OUT.glob('geneval_2/*/scores.json')))} 组次，"
        f"每题四张完成 {len(list(OUT.glob('geneval_4/*/scores.json')))} 组次。"
        f"结构专项完成 {len(list(OUT.glob('structure/*/manifest.jsonl')))} 组出图。"
        "结果计数以对应文件落盘为准，包含历史模型复测。",
        "",
        "## 训练",
        "",
        "| 组别 | 最新记录 | 训练预算 | 状态 |",
        "|---|---:|---:|---|",
    ]
    for path in sorted(OUT.glob("train/*/protocol.json")):
        name = path.parent.name
        budget = name.rsplit("_", 1)[1]
        complete = name in finished
        log = OUT / "logs" / f"{name}.log"
        steps = re.findall(r"\bstep=(\d+) loss_", log.read_text(errors="replace")) if log.exists() else []
        label = "完成" if complete else "未完成"
        lines.append(f"| `{name}` | {steps[-1] if steps else '待写入'} | {budget} | {label} |")
    lines.extend(["", "日志从第 0 步开始计数。完成须有最终权重和摘要回执。", "",
                  "## 评测", "", "[结构专项方法与结果](../STRUCTURE.md) · [固定云预算](../route_equal/RESULTS.md)"
                  " · [独立结构题的路由结果](../route_structure/RESULTS.md)", ""])
    for path in sorted(OUT.glob("factorial_*.md")):
        lines.append(f"- [{path.stem}](../{path.name})")
    for path in sorted(OUT.glob("gradients/*_step*.md")):
        lines.append(f"- [{path.stem}](../gradients/{path.name})")
    return "\n".join(lines) + "\n"


def main():
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--today", action="store_true", help="preview the latest progress on stdout")
    args = parser.parse_args()
    for day in (28, 29, 30):
        target = dt.datetime(2026, 12, day, 19, tzinfo=TZ)
        delay = target.timestamp() - time.time()
        if not args.today:
            if delay < -60:
                continue
            while delay > 0:
                if (OUT / "finished.json").is_file():
                    return
                time.sleep(min(60, delay))
                delay = target.timestamp() - time.time()
        now = dt.datetime.now(TZ)
        info = json.loads((OUT / "progress.json").read_text())
        report = summary(info, now)
        if args.today:
            print(report)
            return
        path = OUT / "reports" / f"{now:%Y-%m-%d}-summary.md"
        write(path, report)
        print(now.isoformat(), path, flush=True)


if __name__ == "__main__":
    main()
