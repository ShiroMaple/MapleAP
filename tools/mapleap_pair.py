"""Issue an expiring two-machine invitation or fetch one MapleAP MCP report."""
from __future__ import annotations

import argparse
import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import secrets
import time
from zipfile import ZIP_DEFLATED, ZipFile

from tools.mapleap_diagnose import collect_server, export
from tools.mapleap_share import MAX_VALIDITY, SESSION_LIMIT, TICKET, address, check, context, streams

READER = "MapleAP-Reader.json"


def issue(host, reader, *, port=None, seconds=3600):
    """Create an isolated, ephemeral CA. Its signing key is never serialized."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec

    if type(seconds) is not int or not 30 <= seconds <= MAX_VALIDITY:
        raise ValueError("Invalid lifetime")
    now = datetime.now(timezone.utc)
    until = now + timedelta(seconds=seconds)
    params = dict(host=host, reader=reader, schema=1, expires=int(until.timestamp()),
                  port=49152 + secrets.randbelow(16384) if port is None else port)
    check(dict(params, role="host"), "host")

    def identity(label):
        return x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, "MapleAP " + label)])

    def base(label, key):
        return (x509.CertificateBuilder().issuer_name(identity("Session")).subject_name(identity(label))
                .public_key(key.public_key()).serial_number(x509.random_serial_number())
                .not_valid_before(now - timedelta(minutes=5)).not_valid_after(until)
                .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False))

    ca = ec.generate_private_key(ec.SECP256R1())
    root = (base("Session", ca)
            .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
            .add_extension(x509.KeyUsage(digital_signature=True, key_cert_sign=True, crl_sign=True,
                                         content_commitment=False, key_encipherment=False,
                                         data_encipherment=False, key_agreement=False,
                                         encipher_only=False, decipher_only=False), critical=True)
            .sign(ca, hashes.SHA256()))
    pem = serialization.Encoding.PEM

    def ticket(role, purpose):
        key = ec.generate_private_key(ec.SECP256R1())
        leaf = (base(role, key)
                .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
                .add_extension(x509.SubjectAlternativeName([x509.IPAddress(address(params[role]))]), critical=False)
                .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(ca.public_key()), critical=False)
                .add_extension(x509.ExtendedKeyUsage([purpose]), critical=True)
                .sign(ca, hashes.SHA256()))
        secret = key.private_bytes(pem, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
        return dict(params, role=role, ca=root.public_bytes(pem).decode("ascii"),
                    certificate=leaf.public_bytes(pem).decode("ascii"), key=secret.decode("ascii"))

    return (ticket("host", x509.ExtendedKeyUsageOID.SERVER_AUTH),
            ticket("reader", x509.ExtendedKeyUsageOID.CLIENT_AUTH))


@asynccontextmanager
async def connect(ticket):
    tls = context(ticket, "reader")
    reader, writer = await asyncio.wait_for(asyncio.open_connection(
        ticket["host"], ticket["port"], ssl=tls, server_hostname=ticket["host"],
        local_addr=(ticket["reader"], 0), limit=2 * 1024 * 1024,
        ssl_handshake_timeout=5, ssl_shutdown_timeout=2), 8)
    async with streams(reader, writer) as pipes:
        yield pipes


async def fetch(ticket):
    check(ticket, "reader")
    async with asyncio.timeout(min(SESSION_LIMIT, ticket["expires"] - time.time())):
        report = await collect_server(connect(ticket))
        report["source_ip"] = ticket["host"]
        return report


def package(folder, exe, host, reader, *, seconds):
    if not exe.is_file():
        raise FileNotFoundError("Build MapleAP-Share.exe first")
    service, client = issue(host, reader, seconds=seconds)
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    private = folder / READER
    with private.open("x", encoding="ascii") as output:
        json.dump(client, output)
    private.chmod(0o600)
    bundle = folder / "MapleAP-Share.zip"
    with ZipFile(bundle, "x", compression=ZIP_DEFLATED, compresslevel=2) as z:
        z.write(exe, "MapleAP-Share.exe")
        z.writestr(TICKET, json.dumps(service))
    return bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    create = sub.add_parser("issue")
    create.add_argument("host")
    create.add_argument("reader")
    create.add_argument("folder", type=Path)
    create.add_argument("--exe", type=Path, default=Path("release/MapleAP-Share.exe"))
    create.add_argument("--minutes", type=int, default=60)
    read = sub.add_parser("fetch")
    read.add_argument("folder", type=Path)
    args = parser.parse_args()
    if args.operation == "issue":
        bundle = package(args.folder, args.exe, args.host, args.reader, seconds=args.minutes * 60)
        print("Copy only this private invitation to the target computer", bundle)
        return
    ticket = json.loads((args.folder / READER).read_text(encoding="ascii"))
    report = asyncio.run(fetch(ticket))
    print(export(report, args.folder))


if __name__ == "__main__":
    main()
