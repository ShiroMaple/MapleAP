"""Keep DEBUG user data outside both the signed bundle and Release settings."""

import os

os.environ["MSAP_MAC_APP_SUPPORT_DIR"] = "~/Library/Application Support/MSAP Debug"
