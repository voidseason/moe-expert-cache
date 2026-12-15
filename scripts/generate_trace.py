"""
造trace数据脚本
然后用对应的数据跑：
    用 1、2、8、16、32、64 槽各跑三种策略，共 54 行结果，命中与未命中之和正确。
    （当前结果在results/phase1/csv）
"""

import argparse
import random
import csv
from pathlib import Path


def choose_experts(rng, expert_order, top_k, pattern, second_half):
    if pattern == "uniform":
        return rng.sample(expert_order, top_k)

    # shift 在轨迹过半时更换热点，用来观察缓存能否适应访问模式变化。
    count = max(1, len(expert_order) // 8)
    if pattern == "shift" and second_half:
        hot, cold = expert_order[-count:], expert_order[:-count]
    else:
        hot, cold = expert_order[:count], expert_order[count:]

    selected = []
    for _ in range(top_k):
        use_hot = hot and (not cold or rng.random() < 0.9)
        pool = hot if use_hot else cold
        index = rng.randrange(len(pool))
        selected.append(pool.pop(index))
    return selected


def main():
    parser = argparse.ArgumentParser(description="生成可复现的 MoE 专家访问轨迹")
    parser.add_argument("output",type=Path)
    parser.add_argument("--tokens",type=int,default=256)
    parser.add_argument("--layers",type=int,default=4)
    parser.add_argument("--experts",type=int,default=64)
    parser.add_argument("--top-k",type=int,default=4)
    parser.add_argument("--pattern",choices=("uniform", "hotspot", "shift"),default="hotspot")
    parser.add_argument("--seed",type=int,default=42)
    args = parser.parse_args()

    if args.top_k > args.experts:
        parser.error("--top-k 不能大于 --experts")
    if max(args.layers, args.experts) > 2**32:
        parser.error("层号和专家编号必须能用 32 位无符号整数表示")

    # 需要在每个层中随机选择 top_k 个专家，需要随机生成专家编号
    rng = random.Random(args.seed)
    # 将专家编号随机打乱
    expert_by_layers = [rng.sample(range(args.experts), args.experts) for _ in range(args.layers)]
    
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("layer_id", "expert_id"))
        for token in range(args.tokens):
            for layer, order in enumerate(expert_by_layers):
                selected = choose_experts(rng, order, args.top_k, args.pattern, token >= args.tokens // 2)
                writer.writerows((layer, expert) for expert in selected)


if __name__ == "__main__":
    main()