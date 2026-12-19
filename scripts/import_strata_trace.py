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

def main():
    parser = argparse.ArgumentParser(description="解析 Strata 记录")
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--layers", type=int, required=True)
    parser.add_argument("--experts", type=int, required=True)
    parser.add_argument("--top-k", type=int, required=True)
    parser.add_argument("--prefill-tokens", type=int, required=True)
    parser.add_argument("--generated-tokens", type=int, required=True)

    args = parser.parse_args()

    layers = args.layers
    experts = args.experts
    top_k = args.top_k
    prefill_tokens = args.prefill_tokens
    generated_tokens = args.generated_tokens

    if layers <= 0 or experts <= 0 or top_k <= 0:
        parser.error("--layers / --experts / --top-k 都必须为正整数")
    if top_k > experts:
        parser.error("--top-k 不能大于 --experts")
    if prefill_tokens <= 0 or generated_tokens <= 0:
        parser.error("--prefill-tokens / --generated-tokens 都必须为正整数")



    args.output.mkdir(parents=True, exist_ok=True)
    expert_csv_path = args.output / "expert.csv"
    details_csv_path = args.output / "route_details.csv"
    prefill_csv_path = args.output / "prefill.csv"
    generated_csv_path = args.output / "generated.csv"
    summary_path = args.output / "trace_summary.json"

    with open(args.input, "rb") as f, \
         open(expert_csv_path, "w",encoding="utf-8",newline="") as expert_csv_f, \
         open(details_csv_path, "w",encoding="utf-8",newline="")  as details_csv_f, \
         open(prefill_csv_path, "w",encoding="utf-8",newline="") as prefill_csv_f, \
         open(generated_csv_path, "w",encoding="utf-8",newline="") as generated_csv_f:

        writer = csv.writer(expert_csv_f)
        details_writer = csv.writer(details_csv_f)
        prefill_writer = csv.writer(prefill_csv_f)
        generated_writer = csv.writer(generated_csv_f)
        # 只在开始时写一次表头。
        writer.writerow(["layer_id", "expert_id"])
        details_writer.writerow(["record_index", "rank","layer_id","expert_id", "weight"])
        prefill_writer.writerow(["layer_id","expert_id"])
        generated_writer.writerow(["layer_id","expert_id"])
        
        record_count = 0
        prefill_accesses = 0
        generated_accesses = 0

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
            token_cur_position = record_count // layers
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

            # 7. 写入CSV文件
            for rank,(expert_id,weight) in enumerate(zip(expert_ids,weights)):
                writer.writerow([layer, expert_id])
                details_writer.writerow([record_count, rank, layer, expert_id, weight])
                if token_cur_position < prefill_tokens:
                    prefill_writer.writerow([layer, expert_id])
                    prefill_accesses += 1
                else:
                    generated_writer.writerow([layer, expert_id])
                    generated_accesses += 1
            
            # 8.查看是否是空文件的标志
            record_count += 1
        if record_count == 0:
            raise ValueError("轨迹为空，没有读到任何记录")

        # 本采集方式中，最后一个提示词位置产生第一个生成 token。
        expected_records = (prefill_tokens + generated_tokens - 1) * layers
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
            "input": args.input.name,
            "sha256": digest.hexdigest(),
            "records": record_count,
            "expert_accesses": prefill_accesses + generated_accesses,
            "prefill_tokens": prefill_tokens,
            "generated_tokens": generated_tokens,
            "phase_accesses": {
                "prefill": prefill_accesses,
                "generated": generated_accesses,
            },
        }
        with open(summary_path, "w", encoding="utf-8") as summary_f:
            json.dump(summary, summary_f, ensure_ascii=False, indent=2)
            summary_f.write("\n")
        


if __name__ == "__main__":
    main()
