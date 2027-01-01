"""Prepare a Windows OpenSSH handoff containing only a selected public identity."""
from __future__ import annotations

import argparse
import hashlib
from ipaddress import IPv4Address
import json
from pathlib import Path
import re
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
OBSERVER = "MapleAP-MCP-SSH.exe"
INSTALLER = "MapleAP-SSH.ps1"


def command(action):
    return ('@echo off\nsetlocal\n'
            'set "PSModulePath=%SystemRoot%\\System32\\WindowsPowerShell\\v1.0\\Modules"\n'
            '"%SystemRoot%\\System32\\WindowsPowerShell\\v1.0\\powershell.exe" '
            f'-NoLogo -NoProfile -File "%~dp0{INSTALLER}" -Action {action}\n'
            'set "rc=%errorlevel%"\necho.\npause\nexit /b %rc%\n').replace("\n", "\r\n").encode("ascii")


def package(host, reader, public_key, output, *, observer, installer):
    target, source = IPv4Address(host), IPv4Address(reader)
    if target == source or any(not re.match(r"^(10\.|172\.(1[6-9]|2[0-9]|3[01])\.|192\.168\.)", str(a))
                               for a in (target, source)):
        raise ValueError("Expected two distinct LAN addresses")
    key = public_key.read_text("ascii").strip()
    if public_key.suffix != ".pub" or not re.fullmatch(
            r"ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAI[A-Za-z0-9+/]{43}(?: [^\r\n]*)?", key):
        raise ValueError("Expected one public Ed25519 key, never a private key")
    binary = observer.read_bytes()
    pair = dict(schema=1, host=str(target), reader=str(source), public_key=" ".join(key.split()[:2]),
                observer_sha256=hashlib.sha256(binary).hexdigest())
    instructions = f"""MapleAP 只读诊断 · Windows 原生 OpenSSH

本包仅用于目标电脑 {target}，配对读取电脑 {source}。无需把 Windows 密码、PIN 或任何私钥发给别人。
升级前先退出旧版 MapleAP。将本包完整解压到目标机新版 MSAP.exe 旁边，或其直属子目录。
使用运行 MapleAP 的同一 Windows 管理员账号，右键 Install.cmd，选择“以管理员身份运行”。
核对显示的地址和账号，输入 Y 并回车。首次安装 Windows 可选组件可能需要几分钟和 Windows 更新服务。
首次安装后只需把 MapleAP-SSH-Ready.json 交给读取电脑。里面包含登录名、地址、公钥和程序校验值。
已配对时，核对显示的升级信息后输入 Y。升级保留服务、主机身份和原有配对，无需卸载或重新发送回执。
若提示已存在其他 SSH 服务、执行策略限制或启动失败，请保留终端报错。不要关闭防火墙或清空现有配置。

此包为专用主机配置 Windows 自带的 sshd 自动启动，端口 22。只允许指定地址和公钥查询状态、指标、事件、证据和单独授权的游戏画面。
禁止密码登录、交互式外壳及端口转发。不能启动游戏、操作按键、读取原始日志或浏览截图目录。
游戏画面默认不共享。升级两端诊断程序和主程序后，在游戏端选择“更多 → MCP 画面授权 → 仅小地图”，再用 F7 获取画面。
无需启动巡航。授权持续 10 分钟，暂停画面或选择“不共享”可提前撤销。完整游戏画面可能包含聊天，请按需授权。
程序及配对材料保存在系统 ProgramData 下的 MapleAP-SSH 目录，主机私钥不得分享。
IP 变更后请重新配对。可用管理员身份运行 Remove.cmd 撤销这次设置，保留 Windows 可选组件。
"""
    files = {OBSERVER: binary, INSTALLER: installer.read_bytes(), "Install.cmd": command("Install"),
             "Remove.cmd": command("Remove"), "MapleAP-SSH-Pair.json": json.dumps(pair, indent=2).encode("ascii"),
             "安装说明.txt": instructions.replace("\n", "\r\n").encode("utf-8-sig")}
    if not files[INSTALLER].startswith(b"\xef\xbb\xbf"):
        raise ValueError("Windows PowerShell 5.1 requires a BOM for the localized installer")
    with ZipFile(output, "x", compression=ZIP_DEFLATED, compresslevel=3) as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    with ZipFile(output) as archive:
        if set(archive.namelist()) != set(files) or any(archive.read(k) != v for k, v in files.items()):
            raise ValueError("Pairing package mismatch")
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    output.with_suffix(".zip.sha256").write_text(digest+"  "+output.name+"\n", encoding="ascii")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host")
    parser.add_argument("reader")
    parser.add_argument("public_key", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(package(args.host, args.reader, args.public_key, args.output,
                  observer=ROOT / "release" / OBSERVER, installer=ROOT / "tools" / INSTALLER))
