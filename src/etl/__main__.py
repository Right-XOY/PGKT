# ETL CLI: junyi / assist12 / ednet / seq / all.

from __future__ import annotations

import argparse
import sys

from . import common as C
from . import assist12, ednet, junyi, sequences

LOG = C.get_logger("etl")

_EPILOG = """\
原始数据默认放在 data/raw/ 下：
  junyi/logs/junyi_ProblemLog_original.csv
  junyi/exercises/junyi_Exercise_table.csv
  assist12/logs/assistments_2012_2013.csv
  ednet/kt3/u*.csv
  ednet/contents/questions.csv
可用环境变量覆盖：PGKT_RAW_DIR、PGKT_DATA_DIR、PGKT_PROCESSED_DIR。
产物默认写入 data/processed/（与 PGKT 实验入口读取路径一致）。
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m src.etl",
        description="PGKT ETL",
        epilog=_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("junyi", help="Junyi: 事件表 + 图谱")

    sub.add_parser("assist12", help="ASSISTments 2012-13: 事件表 + skill 图谱")

    p_ednet = sub.add_parser("ednet", help="EdNet kt3: 事件表 + tag 图")
    p_ednet.add_argument("--max-files", type=int, default=None, help="只读前 N 个用户文件（调试用）")
    p_ednet.add_argument("--batch-files", type=int, default=2000, help="每批读取的文件数")

    p_seq = sub.add_parser("seq", help="事件表 -> .npy 训练数组")
    p_seq.add_argument("--dataset", default=C.DATASET_JUNYI,
                       choices=[C.DATASET_JUNYI, C.DATASET_EDNET, C.DATASET_ASSIST12])
    p_seq.add_argument("--split", default="hash", choices=["hash", "none"])

    p_all = sub.add_parser("all", help="junyi + assist12 + ednet + 序列")
    p_all.add_argument("--max-files", type=int, default=None)
    p_all.add_argument("--batch-files", type=int, default=2000)

    args = parser.parse_args(argv)

    if args.cmd == "junyi":
        junyi.run()
    elif args.cmd == "assist12":
        assist12.run()
    elif args.cmd == "ednet":
        ednet.run(max_files=args.max_files, batch_files=args.batch_files)
    elif args.cmd == "seq":
        sequences.build(args.dataset, split=args.split)
    elif args.cmd == "all":
        junyi.run()
        assist12.run()
        ednet.run(max_files=args.max_files, batch_files=args.batch_files)
        sequences.build(C.DATASET_JUNYI)
        sequences.build(C.DATASET_EDNET)
        sequences.build(C.DATASET_ASSIST12)
    return 0


if __name__ == "__main__":
    sys.exit(main())
