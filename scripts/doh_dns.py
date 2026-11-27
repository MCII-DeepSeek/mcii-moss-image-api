#!/usr/bin/env python3
"""本地 DNS 转发器：UDP 53 -> DoH(HTTPS)。

适用场景：Vast 某些宿主机丢弃出站 UDP 53（DNS 全挂），但 443 正常。
本脚本在 127.0.0.1:53 监听，把每个查询转发给 Cloudflare DoH 并回包，
这样系统原有的 DNS 机制（含 CDN 动态域名）全部照常工作。

用法：
    python3 doh_dns.py            # 前台运行
    setsid nohup python3 doh_dns.py >/var/log/dohdns.log 2>&1 &
"""
import socket
import struct
import sys
import threading
import urllib.request

DOH = "https://1.1.1.1/dns-query"
LISTEN = ("127.0.0.1", 53)
UPSTREAM_TIMEOUT = 10


def parse_qname(pkt: bytes) -> str | None:
    """从 DNS 查询包里取出第一个问题的域名。"""
    try:
        if len(pkt) < 13:
            return None
        pos = 12
        labels = []
        while True:
            ln = pkt[pos]
            if ln == 0:
                break
            if ln & 0xC0:          # 压缩指针，查询包里不该出现
                return None
            labels.append(pkt[pos + 1: pos + 1 + ln].decode("ascii", "replace"))
            pos += 1 + ln
            if pos >= len(pkt):
                return None
        return ".".join(labels) or None
    except Exception:
        return None


def qtype(pkt: bytes) -> int:
    try:
        pos = 12
        while pkt[pos] != 0:
            pos += 1 + pkt[pos]
        return struct.unpack(">H", pkt[pos + 1: pos + 3])[0]
    except Exception:
        return 1


def build_response(query: bytes, ips: list[str], cname: str | None) -> bytes:
    """构造 A 记录应答（只支持 A/AAAA 场景下的 A 回填）。"""
    tid = query[:2]
    # 复制 question 段
    pos = 12
    while query[pos] != 0:
        pos += 1 + query[pos]
    question = query[12: pos + 5]

    # 标准应答头：QR=1 RD=1 RA=1
    flags = b"\x81\x80"
    if not ips:
        # NXDOMAIN
        header = tid + b"\x81\x83" + b"\x00\x01" + b"\x00\x00" + b"\x00\x00" + b"\x00\x00"
        return header + question

    header = (tid + flags + b"\x00\x01"
              + struct.pack(">H", len(ips))
              + b"\x00\x00" + b"\x00\x00")
    body = b""
    for ip in ips:
        body += b"\xc0\x0c"                       # 指向 question 的域名
        body += struct.pack(">H", 1)              # TYPE A
        body += struct.pack(">H", 1)              # CLASS IN
        body += struct.pack(">I", 60)             # TTL
        body += struct.pack(">H", 4)
        body += socket.inet_aton(ip)
    return header + question + body


def resolve_doh(name: str, rtype: int) -> list[str]:
    t = {1: "A", 28: "AAAA", 5: "CNAME"}.get(rtype, "A")
    url = f"{DOH}?name={name}&type={t}"
    req = urllib.request.Request(url, headers={"accept": "application/dns-json"})
    with urllib.request.urlopen(req, timeout=UPSTREAM_TIMEOUT) as r:
        import json as _json
        data = _json.load(r)
    out = []
    for ans in data.get("Answer") or []:
        if ans.get("type") == 1:
            out.append(ans["data"])
    return out


def handle(sock: socket.socket, pkt: bytes, addr) -> None:
    try:
        name = parse_qname(pkt)
        if not name:
            return
        rtype = qtype(pkt)
        ips = resolve_doh(name, rtype)
        sock.sendto(build_response(pkt, ips, None), addr)
    except Exception as exc:
        sys.stderr.write(f"[err] {type(exc).__name__}: {exc}\n")
        sys.stderr.flush()


def main() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        s.bind(LISTEN)
    except PermissionError:
        print("需要 root 才能绑 53 端口", file=sys.stderr)
        return 1
    print(f"DoH DNS 转发器已启动: {LISTEN[0]}:{LISTEN[1]} -> {DOH}", flush=True)
    while True:
        try:
            pkt, addr = s.recvfrom(2048)
        except Exception:
            break
        threading.Thread(target=handle, args=(s, pkt, addr), daemon=True).start()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
