"""Admin protection: a shared secret sent in the X-Admin-Key header."""
import hmac

from fastapi import Header, HTTPException, Request


def require_admin(request: Request, x_admin_key: str = Header(default="")):
    key = request.app.state.settings.admin_api_key
    if not key:
        raise HTTPException(status_code=403, detail="admin_disabled: set ADMIN_API_KEY to enable the dashboard")
    if not hmac.compare_digest(x_admin_key.encode(), key.encode()):
        raise HTTPException(status_code=401, detail="invalid_admin_key")
