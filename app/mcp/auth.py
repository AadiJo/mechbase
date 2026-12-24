from __future__ import annotations

import logging

import httpx
from mcp.server.auth.provider import AccessToken
from pydantic import AnyHttpUrl, BaseModel, ValidationError

from app.rag.config import Settings

logger = logging.getLogger(__name__)


class _ClerkActiveToken(BaseModel):
    id: str
    client_id: str
    subject: str
    scopes: list[str]
    # Resources the token was issued for (RFC 8707). Clerk omits it when the client asked for none
    # or the instance's "Include Audience" setting is off.
    aud: list[str] | None = None
    revoked: bool
    expired: bool
    expiration: float | None


class ClerkTokenVerifier:
    """Validate opaque or JWT OAuth access tokens through Clerk's Backend API.

    Clerk confirms any token its instance issued, whichever service it was for. So a token that
    names other resources but not `resource_url` is refused here. A token that names none is passed
    on with no `resource`, and `AuthSettings.validate_token_resource` decides about it.
    """

    def __init__(
        self,
        *,
        secret_key: str | None,
        issuer_url: str,
        resource_url: str,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._secret_key = secret_key
        self._issuer_url = issuer_url.rstrip("/")
        self._resource_url = resource_url
        self._http_client = http_client

    async def verify_token(self, token: str) -> AccessToken | None:
        if not self._secret_key:
            return None

        try:
            response = await self._post_token(token)
        except httpx.HTTPError as exc:
            logger.warning("Clerk OAuth token verification failed: %s", type(exc).__name__)
            return None

        if response.status_code != 200:
            return None

        try:
            payload = response.json()
        except ValueError:
            logger.warning("Clerk returned a non-JSON OAuth token verification response")
            return None
        if not isinstance(payload, dict):
            logger.warning("Clerk returned an unexpected OAuth token verification response")
            return None
        if payload.get("active") is False:
            return None

        try:
            verified = _ClerkActiveToken.model_validate(payload)
        except ValidationError:
            logger.warning("Clerk returned an unexpected OAuth token verification response")
            return None

        if verified.revoked or verified.expired:
            return None

        if verified.aud and not any(_same_url(item, self._resource_url) for item in verified.aud):
            logger.warning("Refused a token issued for another resource: %s", verified.aud)
            return None

        return AccessToken(
            token=token,
            client_id=verified.client_id,
            scopes=verified.scopes,
            expires_at=int(verified.expiration) if verified.expiration is not None else None,
            resource=self._resource_url if verified.aud else None,
            subject=verified.subject,
            claims={"iss": self._issuer_url, "token_id": verified.id},
        )

    async def _post_token(self, token: str) -> httpx.Response:
        request = {
            "method": "POST",
            "url": "https://api.clerk.com/v1/oauth_applications/access_tokens/verify",
            "headers": {"Authorization": f"Bearer {self._secret_key}"},
            "json": {"access_token": token},
            "timeout": 10,
        }
        if self._http_client is not None:
            return await self._http_client.request(**request)
        async with httpx.AsyncClient() as client:
            return await client.request(**request)


def clerk_token_verifier(
    settings: Settings, *, http_client: httpx.AsyncClient | None = None
) -> ClerkTokenVerifier:
    return ClerkTokenVerifier(
        secret_key=settings.clerk_secret_key,
        issuer_url=str(settings.clerk_oauth_issuer_url),
        resource_url=settings.mcp_endpoint_url,
        http_client=http_client,
    )


def _same_url(left: str, right: str) -> bool:
    """Compare as the MCP SDK does: as URLs, ignoring a trailing slash."""
    try:
        return str(AnyHttpUrl(left)).rstrip("/") == str(AnyHttpUrl(right)).rstrip("/")
    except ValidationError:
        return False
