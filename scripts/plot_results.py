import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median


def main():
    parser = argparse.ArgumentParser(description="汇总 GPU 实验 CSV，可选绘制耗时图")
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    # defaultdict：默认值为 list，用于存储每个配置的运行结果
    # 访问一个不存在的键时，`defaultdict` 会自动调用`list()` 造一个空列表`[]` ，以该键插入字典，然后返回它
    groups = defaultdict(list)
    config_fields = ("policy", "mode", "slots", "block_bytes", "rounds", "staging_slots", "accesses")
    with args.input.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if "checksum_blocks" in (reader.fieldnames or []):
            config_fields += ("checksum_blocks",)
        for row in reader:
            key = tuple(row[field] for field in config_fields)
            groups[key].append(row)
    if not groups:
        parser.error("输入文件缺少 GPU 实验数据")

    labels, times = [], []
    print(" / ".join(config_fields) + " | n | median_ms | h2d_MiB | hit_rate")
    for key, rows in groups.items():
        # 对同一配置的多次运行取中位数，降低一次偶然慢跑的影响。
        elapsed = median(float(row["elapsed_ms"]) for row in rows)
        h2d = median(int(row["h2d_bytes"]) for row in rows) / 2**20
        hit_rate = median(float(row["hit_rate"]) for row in rows)
        label = " / ".join(key)
        print(f"{label} | {len(rows)} | {elapsed:.3f} | {h2d:.2f} | {hit_rate:.2%}")
        labels.append(label)
        times.append(elapsed)

    if args.output:
        from matplotlib import pyplot as plt

        fig, ax = plt.subplots(figsize=(10, max(3, 0.6 * len(labels))))
        ax.barh(labels, times)
        ax.invert_yaxis()
        ax.set_xlabel("Median end-to-end time (ms)")
        ax.set_title("MoE expert cache benchmark")
        fig.tight_layout()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.output, dpi=160)
        plt.close(fig)


if __name__ == "__main__":
    main()
