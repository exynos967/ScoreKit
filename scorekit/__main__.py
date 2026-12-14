import argparse
import json
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="ScoreKit · 本地转谱、对听、局部校订")
    commands = parser.add_subparsers(dest="cmd", required=True)
    for name, help_text in [
        ("tempo", "打印节拍候选，需人工确认半速与倍速"),
        ("draft", "从配置提取音符和 F0"),
        ("build", "从可编辑 score.json 导出 SVP 和 MIDI"),
        ("audit", "检查已有 SVP，不修改工程"),
        ("window", "生成局部校订单和时间对照"),
        ("compare", "比较同一声部、同一原唱的两个 window 结果"),
        ("patch", "将校订单应用到新目录"),
        ("align", "可选：MMS_FA 对齐单条人声轨"),
        ("separate", "可选：Demucs 分轨"),
    ]:
        p = commands.add_parser(name, help=help_text)
        p.add_argument("input", type=Path)
        if name == "compare":
            p.add_argument("after", type=Path)
        if name not in ("tempo", "compare"):
            p.add_argument("-o", "--out", type=Path, required=name != "audit")
        if name in ("window", "align"):
            p.add_argument("--track", type=int, default=0)
        if name == "window":
            p.add_argument("--start", type=float, required=True)
            p.add_argument("--end", type=float, required=True)
            p.add_argument("--audio", type=Path)
            p.add_argument("--model", type=Path)
        if name == "align":
            p.add_argument("--weights", type=Path, required=True)
        if name == "separate":
            p.add_argument("--device", default="cpu")
    args = parser.parse_args()
    src = args.input.resolve(strict=True)
    dest = getattr(args, "out", None)
    if dest and dest.exists():
        raise FileExistsError(f"保留已有结果，请使用新路径: {dest}")
    if args.cmd in ("align", "separate"):
        from .extras import align, separate

        if args.cmd == "align":
            align(src, args.track, args.weights, dest)
        else:
            separate(src, dest, args.device)
        return
    from .audio import tempo
    from .project import build, draft, save
    from .review import apply_patch, audit, compare, window

    if args.cmd == "tempo":
        print(tempo(src))
    elif args.cmd == "compare":
        print(json.dumps(compare(src, args.after), ensure_ascii=False, indent=2))
    elif args.cmd == "audit":
        report = audit(src)
        if dest:
            save(dest, report)
        print(
            json.dumps({**report, "review": len(report["review"])}, ensure_ascii=False)
        )
    elif args.cmd == "window":
        if args.model and not args.audio:
            parser.error("--model 需搭配 --audio")
        window(src, args.track, args.start, args.end, dest, args.audio, args.model)
    else:
        {"draft": draft, "build": build, "patch": apply_patch}[args.cmd](src, dest)
    if dest:
        print(dest.resolve())


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, RuntimeError) as e:
        print(f"失败: {str(e)[:1200]}", file=sys.stderr)
        sys.exit(1)
