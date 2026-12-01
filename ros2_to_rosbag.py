#!/usr/bin/env python3
"""Convert a ROS2 rosbag2 directory to an uncompressed ROS1 .bag.

Uses rosbags to deserialize CDR (ROS2) and re-serialize as ROS1. Output is
uncompressed so classic rosbag / bag_tool can read it directly.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Callable, Optional, Sequence

from rosbags.convert.converter import downgrade_connection
from rosbags.interfaces import Connection
from rosbags.rosbag1 import Writer as Writer1
from rosbags.rosbag2 import Reader as Reader2, ReaderError as ReaderError2
from rosbags.typesys import Stores, get_typestore

ProgressCb = Optional[Callable[[int, int, str], None]]
AbortCb = Optional[Callable[[], bool]]


class ConvertError(RuntimeError):
    """ROS2 → ROS1 bag conversion failed or was cancelled."""


def is_ros2_bag(path: Path | str) -> bool:
    """Return True if *path* looks like a rosbag2 directory."""
    p = Path(path)
    return p.is_dir() and (p / "metadata.yaml").is_file()


def convert(
    src: Path | str,
    dst: Path | str,
    *,
    exclude_topics: Sequence[str] = (),
    include_topics: Sequence[str] = (),
    overwrite: bool = False,
    progress: ProgressCb = None,
    should_abort: AbortCb = None,
) -> dict:
    """Write an uncompressed ROS1 bag. Returns {n, dst, topics, ros_distro}."""
    src = Path(src).expanduser().resolve()
    dst = Path(dst).expanduser().resolve()
    if not is_ros2_bag(src):
        raise ConvertError("不是 ROS2 bag 目录(缺少 metadata.yaml): %s" % src)
    if dst == src:
        raise ConvertError("输出路径不能与输入相同")
    if dst.exists():
        if not overwrite:
            raise ConvertError("输出已存在,拒绝覆盖: %s" % dst)
        try:
            dst.unlink()
        except OSError as err:
            raise ConvertError("无法删除已有输出 %s: %s" % (dst, err)) from err

    def report(n: int, total: int, status: str) -> None:
        if progress is not None:
            progress(n, total, status)

    if should_abort and should_abort():
        raise ConvertError("已取消")

    store = get_typestore(Stores.ROS2_FOXY)
    ros1_store = get_typestore(Stores.ROS2_FOXY)
    noetic_store = get_typestore(Stores.ROS1_NOETIC)
    ros1_store.FIELDDEFS.pop("std_msgs/msg/Header")
    ros1_store.register({"std_msgs/msg/Header": noetic_store.FIELDDEFS["std_msgs/msg/Header"]})

    reader = Reader2(src)
    writer = None
    finished = False
    topics = []
    try:
        reader.open()
        connections = [
            x
            for x in reader.connections
            if x.topic not in exclude_topics
            and (not include_topics or x.topic in include_topics)
        ]
        if not connections:
            raise ConvertError("没有可转换的 topic")

        total = sum(c.msgcount for c in connections)
        report(0, total, "正在建连接…")

        writer = Writer1(dst)
        writer.open()
        connmap: dict[int, Connection] = {}
        for rconn in connections:
            candidate = downgrade_connection(rconn)
            for conn in writer.connections:
                if (
                    conn.topic == candidate.topic
                    and conn.msgtype == candidate.msgtype
                    and conn.ext.latching == candidate.ext.latching
                ):
                    break
            else:
                conn = writer.add_connection(
                    candidate.topic,
                    candidate.msgtype,
                    typestore=ros1_store,
                    callerid=candidate.ext.callerid,
                    latching=candidate.ext.latching,
                )
            connmap[rconn.id] = conn
            ros1_type = candidate.msgtype.replace("/msg/", "/")
            topics.append((rconn.topic, rconn.msgtype, ros1_type))

        n = 0
        report(0, total, "开始写入(无压缩)…")
        for rconn, timestamp, data in reader.messages(connections=connections):
            if should_abort and should_abort():
                raise ConvertError("已取消")
            ros1data = store.cdr_to_ros1(data, rconn.msgtype)
            writer.write(connmap[rconn.id], timestamp, ros1data)
            n += 1
            if n == 1 or n % 50 == 0 or (total and n >= total):
                report(n, total, "已写 %d%s 条" % (n, (" / %d" % total) if total else ""))

        finished = True
        report(n, total or n, "已写 %d 条" % n)
        return {
            "n": n,
            "dst": str(dst),
            "topics": topics,
            "ros_distro": reader.ros_distro,
        }
    except ReaderError2 as err:
        raise ConvertError("读取 ROS2 bag 失败: %s" % err) from err
    finally:
        if writer is not None:
            try:
                writer.close()
            except Exception:
                pass
        try:
            reader.close()
        except Exception:
            pass
        if not finished:
            try:
                if dst.exists():
                    os.remove(dst)
            except OSError:
                pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path, help="Input rosbag2 directory")
    parser.add_argument("dst", type=Path, nargs="?", help="Output .bag (default: parent dir)")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing .bag")
    args = parser.parse_args()
    src = args.src.expanduser().resolve()
    dst = (args.dst or src.parent / (src.name + ".bag")).expanduser().resolve()
    print("Converting %s -> %s (uncompressed)" % (src, dst))

    def _progress(n, total, status):
        print("  %s" % status, flush=True)

    result = convert(src, dst, overwrite=args.overwrite, progress=_progress)
    print("Done: %d messages -> %s" % (result["n"], result["dst"]))
    for topic, src_t, dst_t in result["topics"]:
        extra = " -> %s" % dst_t if dst_t != src_t else ""
        print("  %-24s %s%s" % (topic, src_t, extra))


if __name__ == "__main__":
    main()
