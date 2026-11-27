#!/usr/bin/env python3
"""UDP 53 被封时的兜底：用 DoH 解析域名并写进 /etc/hosts。

Vast 部分宿主机会丢弃到 53 端口的出站 UDP，但 443 正常，
所以 DoH（DNS over HTTPS）可以工作。

用法：
    python3 doh_hosts.py modelscope.cn huggingface.co hf-mirror.com pypi.org
"""
import json
import sys
import urllib.request

DOH = "https://1.1.1.1/dns-query"
HOSTS = "/etc/hosts"
MARK = "# doh-injected"


def resolve(name: str) -> list[str]:
    url = f"{DOH}?name={name}&type=A"
    req = urllib.request.Request(url, headers={"accept": "application/dns-json"})
    with urllib.request.urlopen(req, timeout=15) as r:
        data = json.load(r)
    out = []
    for ans in data.get("Answer") or []:
        if ans.get("type") == 1:          # A 记录
            out.append(ans["data"])
    return out


def main() -> int:
    names = sys.argv[1:]
    if not names:
        print("用法: doh_hosts.py <域名...>", file=sys.stderr)
        return 2

    # 读掉上一次注入的行
    try:
        with open(HOSTS, encoding="utf-8", errors="replace") as fh:
            lines = [ln for ln in fh if MARK not in ln]
    except FileNotFoundError:
        lines = []

    added = 0
    for name in names:
        try:
            ips = resolve(name)
        except Exception as exc:
            print(f"[跳过] {name}: {type(exc).__name__} {exc}", file=sys.stderr)
            continue
        if not ips:
            print(f"[跳过] {name}: 无 A 记录", file=sys.stderr)
            continue
        for ip in ips:
            lines.append(f"{ip}\t{name}\t{MARK}\n")
        added += len(ips)
        print(f"[OK] {name} -> {', '.join(ips)}")

    with open(HOSTS, "w", encoding="utf-8") as fh:
        fh.writelines(lines)

    print(f"写入 {added} 条记录到 {HOSTS}")
    return 0 if added else 1


if __name__ == "__main__":
    raise SystemExit(main())
