"""First use of a fresh Docker volume. Reuse the normal catalog and baseline workflows."""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

from execution.initialization import initialize_project
from execution.progress import LOGGER_NAME
from execution.submitted_sync import sync_submitted_alphas
from persistence.catalog import get_platform_catalog_sync
from persistence.database import read_database
from persistence.submitted_sync import require_submitted_baseline


@dataclass(frozen=True)
class SetupAccount:
    account_scope: str
    contents: str = field(repr=False)


def setup_account(paths, payload):
    if paths.environment.exists():
        raise ValueError("console_setup_disabled")
    if (not isinstance(payload, dict) or set(payload) != {"email", "password"}
            or any(not isinstance(v, str) or not v or not v.isprintable() or v.strip() != v
                   for v in payload.values())
            or not re.fullmatch(r"[^@\s:]+@[^@\s:]+", payload["email"])):
        raise ValueError("console_setup_invalid")
    email = payload["email"]
    # Partial catalog downloads must be resumed under the same identity.
    scope = "brain-" + sha256(email.casefold().encode()).hexdigest()[:24]
    return SetupAccount(scope, f"WQB_ACCOUNT_SCOPE={scope}\nWQB_BASE_URL=https://api.worldquantbrain.com\n"
                         f"WQB_EMAIL={email}\nWQB_PASSWORD={payload['password']}\n")


def setup_console(paths, account, *, clock, waiter):
    if paths.database.exists():
        with read_database(paths.database) as connection:
            sync = get_platform_catalog_sync(connection)
            if sync and sync.account_scope != account.account_scope:
                raise ValueError("console_setup_scope_changed")

    logger = logging.getLogger(LOGGER_NAME)
    # Never expose the unverified credentials to other console operations.
    with TemporaryDirectory() as folder:
        credentials = Path(folder) / ".env"
        credentials.write_text(account.contents, encoding="utf-8")
        logger.info("正在初始化本地数据库并同步字段和算子。")
        initialize_project(paths.database, paths.settings, credentials, clock=clock, waiter=waiter)
        logger.info("正在同步已提交公式和每日收益曲线。")
        result = sync_submitted_alphas(paths.database, credentials, clock=clock, waiter=waiter)
        if not result.completed:
            raise ValueError("console_setup_pending")
    with read_database(paths.database) as connection:
        require_submitted_baseline(connection, account_scope=account.account_scope)

    # Publish a complete, owner-only file without ever replacing an existing one.
    with TemporaryDirectory(dir=paths.environment.parent) as publication:
        with NamedTemporaryFile(dir=publication, delete=False) as handle:
            handle.write(account.contents.encode("utf-8"))
        paths.environment.hardlink_to(handle.name)
    return {"completed": True}
