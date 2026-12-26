"""Build and verify one local macOS DEBUG bundle with a stable signing identity."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import plistlib
import re
import secrets
import ssl
import subprocess
import sys
import tempfile

if __package__:
    from ._desktop_package import verify_desktop_data
else:  # python tools/build_macos_debug.py
    from _desktop_package import verify_desktop_data


ROOT = Path(__file__).resolve().parents[1]
APP_NAME = "MSAP Debug"
BUNDLE_ID = "io.github.shiromaple.msap.debug"
OUTPUT = ROOT / "build/macos/Debug"
APP = OUTPUT / f"{APP_NAME}.app"
SIGNING_DIR = Path.home() / "Library/Keychains/MSAP Debug Signing"
CODESIGN = "/usr/bin/codesign"
SECURITY = "/usr/bin/security"


def run(*args: str | Path, secret: str = "") -> str:
    result = subprocess.run(args, text=True, capture_output=True)
    if result.returncode:
        detail = (result.stderr or result.stdout).strip()
        if secret:
            detail = detail.replace(secret, "[redacted]")
        raise RuntimeError(f"{Path(args[0]).name} failed: {detail}")
    return result.stdout


def init_local_signer() -> None:
    """Create a private signing keychain without installing or trusting a system CA."""
    if SIGNING_DIR.exists():
        raise RuntimeError(f"Signing directory already exists: {SIGNING_DIR}. Reuse that identity for DEBUG builds.")
    SIGNING_DIR.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=SIGNING_DIR.parent, prefix=".msap-debug-") as work:
        temporary = Path(work)
        signer = temporary / "signing"
        signer.mkdir(mode=0o700)
        certificate = signer / "certificate.pem"
        keychain = signer / "debug.keychain-db"
        private_key = temporary / "private.pem"
        identity = temporary / "debug.p12"
        password = secrets.token_urlsafe(32)
        run(
            "openssl", "req", "-new", "-newkey", "rsa:3072", "-nodes", "-x509", "-days", "1825",
            "-subj", "/CN=MSAP Local Debug", "-addext", "basicConstraints=critical,CA:FALSE",
            "-addext", "keyUsage=critical,digitalSignature", "-addext", "extendedKeyUsage=codeSigning",
            "-out", certificate, "-keyout", private_key,
        )
        run(
            "openssl", "pkcs12", "-export", "-in", certificate, "-inkey", private_key,
            "-keypbe", "PBE-SHA1-3DES", "-certpbe", "PBE-SHA1-3DES", "-macalg", "sha1",
            "-out", identity, "-passout", f"pass:{password}", secret=password,
        )
        run(SECURITY, "create-keychain", "-p", password, keychain, secret=password)
        try:
            run(SECURITY, "unlock-keychain", "-p", password, keychain, secret=password)
            run(SECURITY, "import", identity, "-k", keychain, "-P", password, "-x", "-T", CODESIGN, secret=password)
            run(
                SECURITY, "set-key-partition-list", "-S", "apple-tool:,apple:,codesign:",
                "-s", "-k", password, keychain, secret=password,
            )
        finally:
            run(SECURITY, "lock-keychain", keychain)
        password_file = signer / "keychain-password"
        password_file.touch(mode=0o600)
        password_file.write_text(password, encoding="utf-8")
        signer.rename(SIGNING_DIR)
    print(f"Created local DEBUG signing identity in {SIGNING_DIR}")


def local_fingerprint() -> str:
    certificate = SIGNING_DIR / "certificate.pem"
    if not certificate.is_file():
        raise RuntimeError("No local DEBUG signing identity. Initialize it once with --init-local-signing.")
    der = ssl.PEM_cert_to_DER_cert(certificate.read_text(encoding="utf-8"))
    # macOS designated requirements identify certificates by their SHA-1 fingerprint.
    return hashlib.sha1(der, usedforsecurity=False).hexdigest()


def requirement(fingerprint: str) -> str:
    return f'identifier "{BUNDLE_ID}" and certificate leaf = H"{fingerprint}"'


def sign_bundle(bundle: Path, fingerprint: str) -> None:
    keychain = SIGNING_DIR / "debug.keychain-db"
    password = (SIGNING_DIR / "keychain-password").read_text(encoding="utf-8")
    run(SECURITY, "unlock-keychain", "-p", password, keychain, secret=password)
    try:
        # PyInstaller signs the nested executable code first. Keep it sealed and
        # sign the application itself against the pinned development certificate.
        run(
            CODESIGN, "--force", "--timestamp=none", "--keychain", keychain,
            "--sign", fingerprint, f"-r=designated => {requirement(fingerprint)}", bundle,
        )
    finally:
        run(SECURITY, "lock-keychain", keychain)


def _verify_identity(bundle: Path, fingerprint: str) -> None:
    with (bundle / "Contents/Info.plist").open("rb") as file:
        info = plistlib.load(file)
    if info.get("CFBundleIdentifier") != BUNDLE_ID or info.get("CFBundleExecutable") != APP_NAME:
        raise RuntimeError(f"Unexpected bundle identity at {bundle}")
    run(CODESIGN, "--verify", "--deep", "--strict", f"-R={requirement(fingerprint)}", bundle)
    result = subprocess.run([CODESIGN, "-d", "-r-", bundle], check=True, text=True, capture_output=True)
    expected = f"designated => {requirement(fingerprint)}"
    if expected not in (result.stdout + result.stderr).splitlines():
        raise RuntimeError(f"Unexpected designated requirement at {bundle}")


def verify_bundle(bundle: Path, fingerprint: str) -> None:
    _verify_identity(bundle, fingerprint)
    resources = bundle / "Contents/Resources"
    verify_desktop_data(
        (path.relative_to(resources).as_posix() for path in resources.rglob("*") if path.is_file()),
        ROOT,
    )


def ensure_app_is_closed() -> None:
    executable = str(APP / "Contents/MacOS" / APP_NAME)
    if any(line.strip() == executable for line in run("/bin/ps", "-ax", "-o", "comm=").splitlines()):
        raise RuntimeError(f"Quit {APP} before replacing its bundle.")


def build(number: str, fingerprint: str) -> None:
    if APP.exists():
        # The signed app being replaced may predate external game resources.
        _verify_identity(APP, fingerprint)
    ensure_app_is_closed()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".msap-debug-build-", dir=OUTPUT) as temp:
        staging = Path(temp)
        subprocess.run(
            [sys.executable, "-m", "PyInstaller", "--noconfirm", "--distpath", str(staging),
             "--workpath", str(ROOT / "build/macos/pyinstaller"), str(ROOT / "tools/macos_debug.spec")],
            cwd=ROOT, env={**os.environ, "MSAP_DEBUG_BUILD_NUMBER": number}, check=True,
        )
        candidate = staging / APP.name
        sign_bundle(candidate, fingerprint)
        verify_bundle(candidate, fingerprint)
        ensure_app_is_closed()
        previous = staging / "previous"
        if APP.exists():
            APP.rename(previous)
        try:
            candidate.rename(APP)
        except OSError:
            if previous.exists():
                previous.rename(APP)
            raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--init-local-signing", action="store_true", help="Create the isolated signing identity once")
    mode.add_argument("--verify-only", action="store_true", help="Verify the canonical DEBUG bundle")
    parser.add_argument("--build-number", default="1", help="Set the numeric DEBUG bundle build number")
    args = parser.parse_args()
    if sys.platform != "darwin":
        parser.error("The macOS DEBUG build must run on macOS.")
    if not re.fullmatch(r"[1-9][0-9]*", args.build_number):
        parser.error("--build-number must be a positive integer")
    try:
        if args.init_local_signing:
            init_local_signer()
            return 0
        fingerprint = local_fingerprint()
        if not args.verify_only:
            build(args.build_number, fingerprint)
        verify_bundle(APP, fingerprint)
        print(f"Verified DEBUG bundle: {APP}")
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"DEBUG build failed: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
