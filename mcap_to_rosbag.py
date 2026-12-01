#!/usr/bin/env python3
"""Convert a ROS1-profile MCAP file to an uncompressed ROS1 .bag.

MetaCam `data_raw.mcap` uses profile=ros1 and message_encoding=ros1, so payloads
are already ROS1-serialized. This copies them into a rosbag without re-encoding
and without compression (Python LZ4 Frame is not ROS roslz4).

Camera topics use foxglove_msgs/CompressedImage; by default they are remapped to
sensor_msgs/CompressedImage so rviz / bag_tool can display them.

Livox topics use livox_msgs/CustomMsg (same layout as livox_ros_driver/CustomMsg);
by default they are remapped so Fast-LIO / bag_tool recognize the type.
"""

from __future__ import annotations

import argparse
import os
import struct
from io import BytesIO
from pathlib import Path
from typing import Callable, Optional

from rosbags.rosbag1 import Writer
from rosbags.rosbag2.storage_mcap import MCAPFile, msgsrc, read_sized, read_string
from rosbags.typesys import Stores, get_types_from_msg, get_typestore
from rosbags.typesys.msg import normalize_msgtype

ProgressCb = Optional[Callable[[int, int, str], None]]
AbortCb = Optional[Callable[[], bool]]

LIVOX_CUSTOM_SRC = (
    "livox_msgs/CustomMsg",
    "livox_ros_driver2/CustomMsg",
)
LIVOX_CUSTOM_DST = "livox_ros_driver/CustomMsg"


class ConvertError(RuntimeError):
    """MCAP → bag conversion failed or was cancelled."""


class Ros1McapFile(MCAPFile):
    """MCAP reader that accepts ROS1 profile files."""

    def open(self) -> None:
        try:
            self.bio = self.path.open("rb")
        except OSError as err:
            raise ConvertError("无法打开 %s: %s" % (self.path, err)) from err

        magic = self.bio.read(8)
        if magic != b"\x89MCAP0\r\n":
            raise ConvertError("不是 MCAP 文件: %s" % self.path)

        op = self.bio.read(1)[0]
        if op != 0x01:
            raise ConvertError("MCAP 首条记录不是 Header")

        recio = BytesIO(read_sized(self.bio))
        profile = read_string(recio)
        if profile not in ("ros1", "ros2", ""):
            raise ConvertError("不支持的 MCAP profile: %r" % profile)
        self.profile = profile
        self.data_start = self.bio.tell()

        self.bio.seek(-37, 2)
        footer_start = self.bio.tell()
        data = self.bio.read()
        if data[-8:] != b"\x89MCAP0\r\n":
            raise ConvertError("MCAP 尾魔数无效")
        if data[0:9] != b"\x02\x14\x00\x00\x00\x00\x00\x00\x00":
            raise ConvertError("MCAP footer 无效")

        (summary_start,) = struct.unpack_from("<Q", data, 9)
        if summary_start:
            self.data_end = summary_start
            self.read_index()
        else:
            self.data_end = footer_start


def foxglove_compressed_to_sensor_msgs(data: bytes) -> bytes:
    """foxglove_msgs/CompressedImage (ROS1) -> sensor_msgs/CompressedImage."""
    off = 0
    stamp = data[off : off + 8]
    off += 8
    flen = struct.unpack_from("<I", data, off)[0]
    off += 4
    frame_id = data[off : off + flen]
    off += flen
    dlen = struct.unpack_from("<I", data, off)[0]
    off += 4
    img = data[off : off + dlen]
    off += dlen
    fmtlen = struct.unpack_from("<I", data, off)[0]
    off += 4
    fmt = data[off : off + fmtlen]
    return b"".join(
        (
            struct.pack("<I", 0),  # header.seq
            stamp,
            struct.pack("<I", flen),
            frame_id,
            struct.pack("<I", fmtlen),
            fmt,
            struct.pack("<I", dlen),
            img,
        )
    )


def register_schema(store, name: str, text: str) -> None:
    types = get_types_from_msg(text, normalize_msgtype(name))
    new = {k: v for k, v in types.items() if k not in store.FIELDDEFS}
    if new:
        store.register(new)


def _schema_text(schema) -> str:
    data = schema.data
    if isinstance(data, bytes):
        return data.decode("utf-8")
    return data


def _chunk_msg_count(chunk) -> int:
    counts = getattr(chunk, "channel_count", None) or {}
    try:
        return int(sum(counts.values()))
    except Exception:
        return 0


def convert(
    src: Path | str,
    dst: Path | str,
    *,
    remap_images: bool = True,
    remap_livox: bool = True,
    overwrite: bool = False,
    progress: ProgressCb = None,
    should_abort: AbortCb = None,
    max_messages: int = 0,
) -> dict:
    """Write an uncompressed ROS1 bag. Returns {n, dst, topics, profile}."""
    src = Path(src).expanduser().resolve()
    dst = Path(dst).expanduser().resolve()
    if not src.is_file():
        raise ConvertError("找不到 MCAP 文件: %s" % src)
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

    store = get_typestore(Stores.ROS1_NOETIC)
    reader = Ros1McapFile(src)
    writer = None
    finished = False
    try:
        reader.open()
        if not reader.channels:
            reader.meta_scan()
        if not reader.channels:
            raise ConvertError("MCAP 里没有 channel")

        report(0, 0, "正在建连接…")
        writer = Writer(dst)
        # 不调用 set_compression: 写出 compression=none, ROS1 可直接读
        writer.open()

        conn_by_channel = {}
        topics = []
        for cid, ch in sorted(reader.channels.items()):
            schema = next(s for s in reader.schemas.values() if s.name == ch.schema)
            remap_img = remap_images and schema.name == "foxglove_msgs/CompressedImage"
            remap_lx = remap_livox and schema.name in LIVOX_CUSTOM_SRC
            extra = ""
            if remap_img:
                msgtype = "sensor_msgs/msg/CompressedImage"
                extra = "sensor_msgs/CompressedImage"
            elif remap_lx:
                text = _schema_text(schema).replace(
                    "livox_msgs/", "livox_ros_driver/"
                ).replace("livox_ros_driver2/", "livox_ros_driver/")
                register_schema(store, LIVOX_CUSTOM_DST, text)
                msgtype = normalize_msgtype(LIVOX_CUSTOM_DST)
                extra = "livox_ros_driver/CustomMsg"
            else:
                msgtype = normalize_msgtype(schema.name)
                if msgtype not in store.FIELDDEFS:
                    register_schema(store, schema.name, schema.data)

            msgdef, md5sum = store.generate_msgdef(msgtype)
            conn = writer.add_connection(
                ch.topic,
                msgtype,
                msgdef=msgdef,
                md5sum=md5sum,
            )
            conn_by_channel[cid] = (conn, remap_img)
            topics.append((ch.topic, schema.name, extra or schema.name))

        channel_map = {cid: conn for cid, (conn, _) in conn_by_channel.items()}
        remap_by_conn = {conn: remap for conn, remap in conn_by_channel.values()}

        chunks = [c for c in reader.chunks if c.message_start_time != 0]
        total = sum(_chunk_msg_count(c) for c in chunks)
        if max_messages > 0:
            total = min(total, max_messages) if total else max_messages

        n = 0
        report(0, total, "开始写入(无压缩)…")
        for chunk in chunks:
            if should_abort and should_abort():
                raise ConvertError("已取消")
            for timestamp, offset, connection, data in msgsrc(
                chunk,
                channel_map,
                chunk.message_start_time,
                chunk.message_end_time + 1,
                reader.bio,
            ):
                if not offset:
                    continue
                if should_abort and should_abort():
                    raise ConvertError("已取消")
                if remap_by_conn[connection]:
                    data = foxglove_compressed_to_sensor_msgs(data)
                writer.write(connection, timestamp, data)
                n += 1
                if n == 1 or n % 200 == 0 or (total and n >= total):
                    report(n, total, "已写 %d%s 条" % (
                        n, (" / %d" % total) if total else ""))
                if max_messages > 0 and n >= max_messages:
                    finished = True
                    report(n, total or n, "已写 %d 条" % n)
                    return {
                        "n": n,
                        "dst": str(dst),
                        "topics": topics,
                        "profile": getattr(reader, "profile", ""),
                    }
        finished = True
        report(n, total or n, "已写 %d 条" % n)
        return {
            "n": n,
            "dst": str(dst),
            "topics": topics,
            "profile": getattr(reader, "profile", ""),
        }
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
    parser.add_argument("src", type=Path, help="Input .mcap")
    parser.add_argument("dst", type=Path, nargs="?", help="Output .bag (default: same stem)")
    parser.add_argument(
        "--keep-foxglove-image",
        action="store_true",
        help="Keep foxglove_msgs/CompressedImage instead of remapping to sensor_msgs",
    )
    parser.add_argument(
        "--keep-livox-msgs",
        action="store_true",
        help="Keep livox_msgs/CustomMsg instead of remapping to livox_ros_driver",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing .bag")
    args = parser.parse_args()
    src = args.src.expanduser().resolve()
    dst = (args.dst or src.with_suffix(".bag")).expanduser().resolve()
    print("Converting %s -> %s (uncompressed)" % (src, dst))

    def _progress(n, total, status):
        print("  %s" % status, flush=True)

    result = convert(
        src,
        dst,
        remap_images=not args.keep_foxglove_image,
        remap_livox=not args.keep_livox_msgs,
        overwrite=args.overwrite,
        progress=_progress,
    )
    print("Done: %d messages -> %s" % (result["n"], result["dst"]))
    for topic, src_t, dst_t in result["topics"]:
        extra = " -> %s" % dst_t if dst_t != src_t else ""
        print("  %-24s %s%s" % (topic, src_t, extra))


if __name__ == "__main__":
    main()
