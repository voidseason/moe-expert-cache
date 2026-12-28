import random
import argparse
from pathlib import Path

"""
构造小模型权重
随机生成权重，把对应的所有权重写入二进制文件中
"""

def main():
    parser = argparse.ArgumentParser(description="生成模拟MoE专家权重文件")
    parser.add_argument("output", type=Path, required=True, help="输出文件路径")
    parser.add_argument("--layers", type=int, default=4, help="模型层数")
    parser.add_argument("--experts", type=int, default=64, help="每层专家数量")
    parser.add_argument("--bytes", type=int, default=65536, help="每个专家权重字节数")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")

    args = parser.parse_args()

    # 检查参数合法性
    if args.layers <= 0:
        parser.error("模型层数必须大于 0")

    if args.experts <= 0:
        parser.error("每层专家数量必须大于 0")

    if args.bytes <= 0 or args.bytes % 4 != 0:
        parser.error("专家权重大小必须为 4 的正整数倍")

    # 计算整个权重文件的大小
    total_bytes = args.layers * args.experts * args.bytes

    rng = random.Random(args.seed)

    try:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        # 使用 xb 模式创建二进制文件，防止覆盖已有文件
        with args.output.open("xb") as file:
            # 剩余需要写入的字节数
            remaining = total_bytes

            # 每次最多生成 1 MiB 数据，避免占用过多内存
            chunk_size = 1 << 20

            while remaining > 0:
                # 最后一次写入的数据可能不足 1 MiB
                count = min(remaining, chunk_size)
                # 生成随机二进制数据
                data = rng.randbytes(count)
                # 写入文件
                file.write(data)
                # 更新剩余字节数
                remaining -= count

    except FileExistsError:
        parser.error(f"文件已存在，拒绝覆盖：{args.output}")

    except OSError as error:
        parser.error(f"文件创建或写入失败：{error}")

    # 输出生成结果
    print(f"文件路径：{args.output}")
    print(f"模型层数：{args.layers}")
    print(f"每层专家数量：{args.experts}")
    print(f"专家总数：{args.layers * args.experts}")
    print(f"单个专家大小：{args.bytes} Bytes")
    print(f"文件总大小：{total_bytes} Bytes")
    print(f"文件总大小：{total_bytes / (1024 ** 2):.2f} MiB")


if __name__ == "__main__":
    main()
    