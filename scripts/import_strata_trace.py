"""
解析二进制记录
routing.bin 是一串连续的记录。每条记录格式如下：
┌───────────────────────────────────────┐
│ layer，层号                     int32 │
│ k，这条记录选择的专家数量        int32 │
│                                       │
│ 第 1 个专家编号                 int32 │
│ 第 2 个专家编号                 int32 │
│ ... 共 k 个编号                       │
│                                       │
│ 第 1 个专家的路由权重           float32 │
│ 第 2 个专家的路由权重           float32 │
│ ... 共 k 个权重                       │
└───────────────────────────────────────┘
"""

import argparse
from pathlib import Path
import struct
import csv
import hashlib
import json
import math
import tempfile


def _convert_into_dir(
    input_path,
    output_dir,
    *,
    layers,
    experts,
    top_k,
    prompt_tokens,
    generated_tokens,
    start_position=0,
):
    if not 0 <= start_position < prompt_tokens:
        raise ValueError("起始位置必须在提示词范围内")
    """读取路由轨迹，生成 CSV 和摘要，并返回摘要字典。"""
    input_path = Path(input_path)
    output_dir = Path(output_dir)

    if layers <= 0 or experts <= 0 or top_k <= 0:
        raise ValueError("layers、experts 和 top_k 都必须为正整数")

    if top_k > experts:
        raise ValueError("top_k 不能大于 experts")

    if prompt_tokens <= 0 or generated_tokens <= 0:
        raise ValueError("prompt_tokens 和 generated_tokens 都必须为正整数")

    output_dir.mkdir(parents=True, exist_ok=True)
    expert_csv_path = output_dir / "experts.csv"
    details_csv_path = output_dir / "route_details.csv"
    prefill_csv_path = output_dir / "prefill.csv"
    decode_csv_path = output_dir / "decode.csv"
    summary_path = output_dir / "trace_summary.json"

    with open(input_path, "rb") as f, \
         open(expert_csv_path, "w",encoding="utf-8",newline="") as expert_csv_f, \
         open(details_csv_path, "w",encoding="utf-8",newline="")  as details_csv_f, \
         open(prefill_csv_path, "w",encoding="utf-8",newline="") as prefill_csv_f, \
         open(decode_csv_path, "w",encoding="utf-8",newline="") as decode_csv_f:

        writer = csv.writer(expert_csv_f)
        details_writer = csv.writer(details_csv_f)
        prefill_writer = csv.writer(prefill_csv_f)
        decode_writer = csv.writer(decode_csv_f)
        # 只在开始时写一次表头。
        writer.writerow(["layer_id", "expert_id"])
        details_writer.writerow(["record_index", "input_position", "phase", "rank", "layer_id", "expert_id", "weight"])
        prefill_writer.writerow(["layer_id","expert_id"])
        decode_writer.writerow(["layer_id","expert_id"])
        
        record_count = 0
        prefill_accesses = 0
        decode_accesses = 0

        while True:
            # 1. 尝试读取下一条记录的头部。
            header = f.read(8)

            if len(header) == 0:
                # 一条记录刚好结束后到达文件末尾，属于正常结束。
                break

            if len(header) < 8:
                raise ValueError("记录头不完整")

            # 2. 解析层号和专家数量。
            layer, k = struct.unpack("<ii", header)
            # 计算当前record_count属于token中的哪一个位置
            token_cur_position = start_position + record_count // layers
            # 计算当前record_count属于token中的哪一个层
            token_cur_expected_layer = record_count % layers
            

            if layer != token_cur_expected_layer:
                raise ValueError(
                    f"第 {record_count} 条记录的层号是 {layer}，"
                    f"预期为 {token_cur_expected_layer}"
                )

            # 3. 这里先检查 layer 和 k 是否在允许范围内。
            if not (0 <= layer < layers):
                raise ValueError(f"层号 layer 必须在 0 到 {layers - 1} 之间")
            if k != top_k:
                raise ValueError(f"专家数量 k 必须等于 {top_k}")
            # 4. 读取这条记录的专家编号。
            ids_bytes = f.read(4 * k)
            if len(ids_bytes) != 4 * k:
                raise ValueError("专家编号数据不完整")

            # 5. 读取这条记录的路由权重。
            weights_bytes = f.read(4 * k)
            if len(weights_bytes) != 4 * k:
                raise ValueError("路由权重数据不完整")
            
            # 6.解包
            expert_ids = struct.unpack(f"<{k}i", ids_bytes)
            weights = struct.unpack(f"<{k}f", weights_bytes)

            # 先检查整条记录，再写入任何专家访问。
            for expert_id in expert_ids:
                if not 0 <= expert_id < experts:
                    raise ValueError(f"专家编号 expert_id 必须在 0 到 {experts - 1} 之间")
            for weight in weights:
                if not math.isfinite(weight):
                    raise ValueError("路由权重必须是有限数值")

            # 根据输入位置标记阶段。每个位置依次对应所有层的路由记录。
            phase = "prefill" if token_cur_position < prompt_tokens else "decode"

            # 7. 写入CSV文件
            for rank,(expert_id,weight) in enumerate(zip(expert_ids,weights)):
                writer.writerow([layer, expert_id])
                details_writer.writerow([record_count, token_cur_position, phase, rank, layer, expert_id, weight])
                if phase == "prefill":
                    prefill_writer.writerow([layer, expert_id])
                    prefill_accesses += 1
                else:
                    decode_writer.writerow([layer, expert_id])
                    decode_accesses += 1
            
            # 8.查看是否是空文件的标志
            record_count += 1
        if record_count == 0:
            raise ValueError("轨迹为空，没有读到任何记录")

        # 本采集方式中，最后一个提示词位置产生第一个生成 token。
        expected_records = (prompt_tokens + generated_tokens - 1 - start_position) * layers
        if record_count != expected_records:
            raise ValueError(
                f"实际读取 {record_count} 条记录，预期为 {expected_records} 条"
            )

        # 摘要记录输入文件的哈希和两阶段访问数，方便之后核对。
        f.seek(0)
        digest = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
        summary = {
            "input": input_path.name,
            "sha256": digest.hexdigest(),
            "records": record_count,
            "expert_accesses": prefill_accesses + decode_accesses,
            "prompt_tokens": prompt_tokens,
            "generated_tokens": generated_tokens,
            "start_position": start_position,
            "missing_prompt_positions": start_position,
            "phase_accesses": {
                "prefill": prefill_accesses,
                "decode": decode_accesses,
            },
        }
        with open(summary_path, "w", encoding="utf-8") as summary_f:
            json.dump(summary, summary_f, ensure_ascii=False, indent=2)
            summary_f.write("\n")   
    
    return summary


def convert(
    input_path,
    output_dir,
    *,
    layers,
    experts,
    top_k,
    prompt_tokens,
    generated_tokens,
    start_position=0,
):
    """先写入临时目录，全部转换成功后再生成正式结果目录。"""
    output_dir = Path(output_dir).absolute()
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(f"输出目录已经存在：{output_dir}")

    # 临时目录与目标位于同一父目录，解析失败时自动清理。
    with tempfile.TemporaryDirectory(
        prefix=f".{output_dir.name}-tmp-", dir=output_dir.parent
    ) as temporary_path:
        temporary_result = Path(temporary_path) / "result"
        summary = _convert_into_dir(
            input_path,
            temporary_result,
            layers=layers,
            experts=experts,
            top_k=top_k,
            prompt_tokens=prompt_tokens,
            generated_tokens=generated_tokens,
            start_position=start_position,
        )
        if output_dir.exists() or output_dir.is_symlink():
            raise FileExistsError(f"输出目录已经存在：{output_dir}")
        temporary_result.rename(output_dir)

    return summary


def main():
    parser = argparse.ArgumentParser(description="解析 Strata 记录")
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--layers", type=int, required=True)
    parser.add_argument("--experts", type=int, required=True)
    parser.add_argument("--top-k", type=int, required=True)
    parser.add_argument("--prompt-tokens", type=int, required=True)
    parser.add_argument("--generated-tokens", type=int, required=True)

    args = parser.parse_args()

    layers = args.layers
    experts = args.experts
    top_k = args.top_k
    prompt_tokens = args.prompt_tokens
    generated_tokens = args.generated_tokens

    try:
        summary = convert(
            args.input,
            args.output,
            layers=args.layers,
            experts=args.experts,
            top_k=args.top_k,
            prompt_tokens=args.prompt_tokens,
            generated_tokens=args.generated_tokens,
        )
    except (ValueError, OSError) as error:
        parser.exit(1, f"转换失败：{error}\n")

    print(
        f"转换完成：{summary['records']} 条记录，"
        f"{summary['expert_accesses']} 次专家访问"
    )




    
        


if __name__ == "__main__":
    main()
