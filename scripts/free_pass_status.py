"""只读汇总双臂抛接球训练的 metrics.jsonl，仅统计已结束的回合。"""
import argparse
from collections import deque
from dataclasses import dataclass
import json
from pathlib import Path


@dataclass
class Totals:
    episodes: int = 0
    throws: int = 0
    caught: int = 0
    cycles: int = 0
    longest: int = 0
    reward_sum: float = 0.0

    def add(self, counts):
        self.episodes += counts['episodes']
        self.throws += counts['throws']
        self.caught += counts['caught']
        self.cycles += counts['cycles']
        self.longest = max(self.longest, counts['longest'])
        self.reward_sum += counts['reward_sum']

    def describe(self):
        if not self.episodes:
            return '暂无已结束回合'

        def rate(count):
            return f'{count:,}（{100 * count / self.episodes:.4g}%）'

        return (f'{self.episodes:,} 回合，至少抛出一次 {rate(self.throws)}，'
                f'至少接稳一次 {rate(self.caught)}，至少完整往返一次 {rate(self.cycles)}，'
                f'最长连续接稳 {self.longest} 次，平均回合奖励 {self.reward_sum / self.episodes:.3f}')


def summarize(stream, window):
    groups = {'train': '训练', 'probe': '无噪声试跑'}
    total = {key: Totals() for key in groups}
    recent = deque(maxlen=window)
    for number, line in enumerate(stream, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            # 训练仍在追加日志时，最后一行可能只写入了一部分字节。
            if not line.endswith(b'\n'):
                break
            raise ValueError(f'日志第 {number} 行不是有效的 JSON') from exc
        for key in groups:
            total[key].add(row[key])
        recent.append(row)

    if not recent:
        print('暂无完整训练记录。')
        return
    last = recent[-1]
    print(f"最新第 {last['iteration']:,} 轮，训练 {last['train_steps']:,} 步，"
          f"耗时 {last['elapsed_s']:.1f} 秒")
    for key, label in groups.items():
        subtotal = Totals()
        for row in recent:
            subtotal.add(row[key])
        print(f'\n{label}累计  {total[key].describe()}')
        print(f'{label}最近 {len(recent)} 轮  {subtotal.describe()}')
    print('\n各项比例均按已结束回合计算。无噪声试跑使用训练中持续更新的网络，'
          '不能作为固定模型的独立评估结果。')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, help='包含 metrics.jsonl 的训练目录')
    parser.add_argument('--window', type=int, default=20, help='近期统计轮数，默认 20')
    args = parser.parse_args()
    if args.window < 1:
        parser.error('--window 必须为正整数')
    try:
        with (args.directory / 'metrics.jsonl').open('rb') as stream:
            summarize(stream, args.window)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(f'无法读取训练记录，{exc}')


if __name__ == '__main__':
    main()
