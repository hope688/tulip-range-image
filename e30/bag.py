"""Reader for the single-topic, uncompressed NSH ROS1 recording."""
import io
import struct
import numpy as np


def read_exact(stream, size):
    value = stream.read(size)
    if len(value) != size:
        raise ValueError("Truncated ROS record")
    return value


def uint(stream):
    return struct.unpack("<I", read_exact(stream, 4))[0]


def data(stream):
    return read_exact(stream, uint(stream))


def record(stream):
    header = io.BytesIO(data(stream))
    fields = {}
    while header.tell() < header.getbuffer().nbytes:
        key, value = data(header).split(b"=", 1)
        fields[key] = value
    return fields, data(stream)


def scans(path):
    expected = [(b"x",0,7,1), (b"y",4,7,1), (b"z",8,7,1),
                (b"intensity",16,7,1), (b"ring",20,4,1)]
    with open(path, "rb") as stream:
        if stream.readline() != b"#ROSBAG V2.0\n":
            raise ValueError("Expected a ROS1 v2.0 bag")
        header, _ = record(stream)
        while stream.tell() < int.from_bytes(header[b"index_pos"], "little"):
            meta, payload = record(stream)
            if meta[b"op"] != b"\x05":
                continue
            if meta[b"compression"] != b"none":
                raise ValueError("Compressed chunks are unsupported")
            chunk = io.BytesIO(payload)
            while chunk.tell() < len(payload):
                h, message = record(chunk)
                if h[b"op"] != b"\x02":
                    continue
                if int.from_bytes(h[b"conn"], "little") != 0:
                    raise ValueError("Expected a single connection")
                r = io.BytesIO(message)
                uint(r)  # sequence ID
                stamp = uint(r) * 10**9 + uint(r)
                data(r)  # frame ID
                height, width = uint(r), uint(r)
                fields = [(data(r),uint(r),read_exact(r,1)[0],uint(r)) for _ in range(uint(r))]
                layout = (read_exact(r,1), uint(r), uint(r), height)
                if fields != expected or layout != (b"\0",32,32*width,1):
                    raise ValueError("Unexpected PointCloud2 layout")
                raw = data(r)
                if len(raw) != 32*width:
                    raise ValueError("Invalid point buffer")
                xyz = np.frombuffer(raw, "<f4").reshape(-1,8)[:,:3]
                ring = np.frombuffer(raw, "<u2").reshape(-1,16)[:,10]
                yield stamp, xyz, ring

