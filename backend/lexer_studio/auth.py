import hashlib
import secrets
from collections.abc import Callable
from dataclasses import dataclass

from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.orm import Session

from lexer_studio.db import ApiKey, Organization, get_session, new_id

KEY_PREFIX = "dik_"
SCOPE_DELETE = "documents:delete"  # permanently delete documents (not granted by default)
SCOPES = {SCOPE_DELETE}

_bearer = HTTPBearer(auto_error=False)


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


@dataclass(frozen=True)
class Caller:
    org_id: str
    key_id: str
    scopes: frozenset[str]


def create_org(session: Session, name: str, scopes: tuple[str, ...] = ()) -> tuple[Organization, str]:
    """Create an organization with one API key. The plaintext key is returned once and never stored."""
    org = Organization(id=new_id("org"), name=name)
    key = KEY_PREFIX + secrets.token_urlsafe(32)
    session.add(org)
    session.flush()
    session.add(ApiKey(id=new_id("key"), org_id=org.id, prefix=key[:12], hash=hash_key(key), scopes=list(scopes)))
    session.commit()
    return org, key


def grant_scope(session: Session, key_prefix: str, scope: str) -> ApiKey:
    """Add a scope to the active key whose plaintext starts with key_prefix (its first 12 characters)."""
    if scope not in SCOPES:
        raise ValueError(f"Unknown scope {scope!r}; known: {', '.join(sorted(SCOPES))}.")
    key = session.scalar(select(ApiKey).where(ApiKey.prefix == key_prefix[:12], ApiKey.revoked_at.is_(None)))
    if key is None:
        raise ValueError(f"No active API key starts with {key_prefix[:12]!r}.")
    if scope not in key.scopes:
        key.scopes = [*key.scopes, scope]
    session.commit()
    return key


def require_caller(
    creds: HTTPAuthorizationCredentials | None = Depends(_bearer),
    session: Session = Depends(get_session),
) -> Caller:
    """FastAPI dependency: the API key making the request."""
    if creds is None:
        raise HTTPException(401, "Missing API key.")
    key = session.scalar(
        select(ApiKey).where(ApiKey.hash == hash_key(creds.credentials), ApiKey.revoked_at.is_(None))
    )
    if key is None:
        raise HTTPException(401, "Invalid API key.")
    return Caller(org_id=key.org_id, key_id=key.id, scopes=frozenset(key.scopes))


def require_org(caller: Caller = Depends(require_caller)) -> str:
    """FastAPI dependency: the org ID owning the request's API key."""
    return caller.org_id


def require_scope(scope: str) -> Callable[[Caller], Caller]:
    """FastAPI dependency factory: the caller, if its key has `scope`; otherwise 403."""

    def check(caller: Caller = Depends(require_caller)) -> Caller:
        if scope not in caller.scopes:
            raise HTTPException(403, f"This API key lacks the {scope} permission.")
        return caller

    return check
