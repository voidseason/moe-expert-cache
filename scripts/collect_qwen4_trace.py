import argparse
import json
from pathlib import Path
import subprocess
import re
from datetime import datetime, timezone
import shlex
import sys

from import_strata_trace import convert

PROMPTS = {
    "smoke": "A cache stores frequently accessed data. One example is",
    "prose": "A farmer finds a clock that runs backward. Write the opening of a story about it.\n\nThe morning began",
    "code": "Write a Python implementation of binary search with a short example.\n\n```python\ndef binary_search(items, target):\n",
}
SHARD_1 = "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
SHARD_2 = "Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf"

def args_instance():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strata", type=Path, required=True, help="Strata 的 Git 源码目录")
    parser.add_argument("--assets", type=Path, required=True, help="按手册准备的模型目录")
    parser.add_argument("--engine", type=Path, help="覆盖默认的 Strata 可执行文件路径")
    parser.add_argument("--output", type=Path, required=True, help="本次运行的全新输出目录")
    parser.add_argument("--workload", choices=PROMPTS, default="smoke")
    parser.add_argument("--prompt-file", type=Path, help="使用自己的 UTF-8 纯文本提示词")
    parser.add_argument("--max-new", type=int, default=8)
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--slots", type=int, default=2048)
    parser.add_argument("--baseline", action="store_true", help="同一配置下运行性能基线，关闭轨迹写入")

    args = parser.parse_args()

    if args.max_new < 1 or args.context < 2 or args.slots < 1:
        parser.error("max-new、context 和 slots 的值过小")

    return args


def collect(args):
    strata = args.strata.resolve(strict=True)
    assets = args.assets.resolve(strict=True)
    engine = (args.engine or strata / "build-q4lite/strata").resolve(strict=True)
    shard1 = (assets / "UD-Q4_K_M" / SHARD_1).resolve(strict=True)
    shard2 = (assets / "UD-Q4_K_M" / SHARD_2).resolve(strict=True)
    trunk = (assets / "trunk40.gguf").resolve(strict=True)
    pack = (assets / "pack-trunk40").resolve(strict=True)
    profile = (assets / "expert-profile-40x256.bin").resolve(strict=True)
    sys.path.insert(0, str(strata / "terminal/tools"))
    from strata_tokenizer import Tokenizer
    prompt = args.prompt_file.read_text(encoding="utf-8-sig") if args.prompt_file else PROMPTS[args.workload]
    # 直接读取权重自带的分词器，避免用错模型的词表或 token 编号。
    tokenizer = Tokenizer.from_gguf(shard1)
    prompt_ids = tokenizer.encode(prompt)
    if not prompt_ids or len(prompt_ids) + args.max_new > args.context:
        raise ValueError("提示词为空，或提示词与生成长度合计超过上下文配置")

    engine_log = args.output.resolve() / "engine.log"
    directory = engine_log.parent
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "prompt.txt").write_text(prompt, encoding="utf-8")
    token_path = directory / "prompt_tokens.txt"
    token_path.write_text(",".join(map(str, prompt_ids)) + "\n", encoding="ascii")
    trace_path = directory / "routing.bin"

    # 原生 pack 要求正数预填充块和至少为 2 的验证窗口。仅记录专家池实际收到的位置。
    # build-q4lite/strata 直接解析选项，不接受 generate 子命令。
    cmd = [str(engine), "--pack", str(pack), "--native", str(trunk),
           "--native-dense-gguf", str(trunk), "--ple-gguf", str(shard2), "--ple-io", "mmap",
           "--expert-profile", str(profile), "--expert-cache", str(args.slots),
           "--tokens-file", str(token_path), "--max-new", str(args.max_new), "--max-context", str(args.context),
           "--kv", "int8", "--prefill", "1", "--spec", "2", "--greedy", "--stats"]
    if not args.baseline:
        cmd += ["--dump-routing", str(trace_path)]

    manifest_path = directory / "run.json"
    manifest = {
        "utc_started": datetime.now(timezone.utc).isoformat(),
        "workload": "custom" if args.prompt_file else args.workload,
        "model": "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M",
        "strata_commit": subprocess.check_output(["git", "-C", str(strata), "rev-parse", "HEAD"], text=True).strip(),
        "prompt_tokens": len(prompt_ids),
        "requested_max_new": args.max_new,
        "expert_cache_slots_requested": args.slots,
        "trace_enabled": not args.baseline,
        "argv": cmd,
    }

    def save_manifest():
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    save_manifest()
    (directory / "command.sh").write_text(shlex.join(cmd) + "\n", encoding="utf-8")
    print(f"正在启动 Strata，完整日志写入 {engine_log}", flush=True)
    with engine_log.open("wb") as log:
        completed = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=False)
    manifest["engine_exit_code"] = completed.returncode
    save_manifest()
    if completed.returncode:
        raise ValueError(f"Strata 退出码为 {completed.returncode}，查看 {engine_log}")

    log_text = engine_log.read_text(encoding="utf-8", errors="replace")
    match = re.search(r"^output[ \t]*:[ \t]*([0-9 \t]+)\r?$", log_text, flags=re.MULTILINE)
    if match is None or not (generated_ids := list(map(int, match[1].split()))):
        raise ValueError(f"日志中没有可用的生成 token，请检查 {engine_log}")
    manifest["actual_generated_tokens"] = len(generated_ids)
    save_manifest()
    (directory / "output_tokens.txt").write_text(",".join(map(str, generated_ids)) + "\n", encoding="ascii")
    (directory / "output.txt").write_text(tokenizer.decode(generated_ids) + "\n", encoding="utf-8")

    if not args.baseline:
        # 此版本的批量提示词路径不写入路由。用引擎统计确认范围，不靠文件长度猜测。
        prefill = re.search(r"^prefill\s+(\d+) tokens? in ", log_text, re.MULTILINE)
        skipped = len(prompt_ids) - 1
        if skipped and (not prefill or int(prefill[1]) != skipped):
            raise ValueError("无法确认跳过的提示词位置数，请核对 engine.log")
        manifest["routing_start_position"] = skipped
        manifest["routing_note"] = "仅专家池路径，首位置为最后一个提示词；权重可能为零占位，仅使用专家 ID"
        save_manifest()
        summary = convert(
            trace_path,
            directory / "converted",
            layers=40,
            experts=256,
            top_k=8,
            prompt_tokens=len(prompt_ids),
            generated_tokens=len(generated_ids),
            start_position=skipped,
        )
        print(f"已保存 {summary['records']} 条记录和 {summary['expert_accesses']} 次专家访问")
    print(f"生成了 {len(generated_ids)} 个 token，结果目录：{directory}")




def main():
    args = args_instance()

    try:
        collect(args)
    except (ValueError, OSError, subprocess.CalledProcessError, ImportError) as error:
        print(f"collect_qwen4_trace: {error}", file=sys.stderr)
        return 1

    return 0

if __name__ == "__main__":
    sys.exit(main())
