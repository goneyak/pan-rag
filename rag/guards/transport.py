"""P11 application-level egress boundaries; no implicit permission or redirects."""
from __future__ import annotations

import ipaddress
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit, quote
from urllib import request

from rag.guards.egress import check_egress
from rag.schema.snapshot import Governance


class EgressDenied(PermissionError):
    """No payload was authorized for this boundary."""


def load_governance(path):
    if path is None:
        return None
    return Governance.model_validate_json(Path(path).read_bytes())


def require_external(governance, *, destination, query="", context=()):
    # Do not trust duck-typed objects or truthy strings at a transport boundary.
    if not isinstance(governance, Governance):
        raise EgressDenied(f"{destination}: explicit validated governance required")
    if (type(governance.external_llm_allowed) is not bool
            or not governance.statement.strip() or not governance.decided_by.strip()):
        raise EgressDenied(f"{destination}: malformed governance")
    result = check_egress(query, list(context), governance=governance, destination=destination)
    if result.blocked:
        raise EgressDenied(f"{destination}: " + ",".join(f.rule for f in result.findings))
    return result


def _parts(url):
    try:
        if not isinstance(url, str) or any(ord(c) <= 32 or ord(c) == 127 for c in url):
            raise ValueError()
        p = urlsplit(url)
        if not p.hostname or p.username is not None or p.password is not None or p.fragment:
            raise ValueError()
        _ = p.port
        return p
    except (ValueError, TypeError):
        raise EgressDenied("invalid transport URL") from None


def local_url(url):
    p = _parts(url)
    if p.scheme not in ("http", "https"):
        raise EgressDenied("local inference requires HTTP(S)")
    # Resolve localhost ourselves: do not trust DNS/hosts for a local-only boundary.
    host = "127.0.0.1" if p.hostname == "localhost" else p.hostname
    try:
        if not ipaddress.ip_address(host).is_loopback:
            raise ValueError()
    except ValueError:
        raise EgressDenied("remote inference endpoint is not permitted; loopback required") from None
    netloc = f"[{host}]" if ":" in host else host
    if p.port is not None:
        netloc += f":{p.port}"
    return urlunsplit((p.scheme, netloc, p.path, p.query, ""))


def serving_url(host, model):
    p = _parts(host)
    if p.scheme != "https" or p.path not in ("", "/") or p.query:
        raise EgressDenied("external serving requires an HTTPS origin")
    if not isinstance(model, str) or not model or model in (".", "..") or "/" in model or "\\" in model:
        raise EgressDenied("invalid model endpoint name")
    return f"https://{p.netloc}/serving-endpoints/{quote(model, safe='')}/invocations"


class _NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise EgressDenied("HTTP redirect refused at inference boundary")


def _open(req, *, timeout):
    # Environment HTTP(S)_PROXY and redirects must not forward inputs/credentials.
    opener = request.build_opener(request.ProxyHandler({}), _NoRedirect())
    return opener.open(req, timeout=timeout)


def open_local(req, *, timeout):
    if isinstance(req, request.Request):
        req.full_url = local_url(req.full_url)
    else:
        req = local_url(req)
    return _open(req, timeout=timeout)


def open_external(req, *, timeout):
    p = _parts(req.full_url)
    if p.scheme != "https":
        raise EgressDenied("external transport requires HTTPS")
    return _open(req, timeout=timeout)


def cached_model_path(model):
    """Use only an already installed local model or locally cached HF snapshot."""
    path = Path(model).expanduser()
    if path.is_dir():
        return str(path.resolve())
    from huggingface_hub import snapshot_download
    return snapshot_download(repo_id=model, local_files_only=True)
