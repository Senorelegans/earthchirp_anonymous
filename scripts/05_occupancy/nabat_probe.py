#!/usr/bin/env python3
"""nabat_probe.py — probe the NABat GraphQL API to see what's accessible (and whether RAW recordings are
downloadable vs detection-only). NABat is the multi-year bat occupancy gold-standard but is largely GUANO
detections; this checks the schema + your project access.

Auth: graphiql access tokens are SHORT-LIVED (~15 min). Paste a fresh token into a local file (default
~/Desktop/bioacoustics_data/nabat_token.txt, NOT committed) — just the raw JWT, no 'Bearer '.
Source: https://api.sciencebase.gov/nabat-graphql/graphiql
USAGE: python3 nabat_probe.py
"""
import os, json, base64, urllib.request, urllib.error

ENDPOINT = "https://api.sciencebase.gov/nabat-graphql/graphql"
TOKEN_FILE = os.path.expanduser(os.environ.get("NABAT_TOKEN_FILE", "~/Desktop/bioacoustics_data/nabat_token.txt"))


def jwt_exp(tok):
    try:
        p = tok.split(".")[1]; p += "=" * (-len(p) % 4)
        return json.loads(base64.urlsafe_b64decode(p)).get("exp")
    except Exception:
        return None


def gql(query, token):
    req = urllib.request.Request(ENDPOINT, data=json.dumps({"query": query}).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


def main():
    if not os.path.exists(TOKEN_FILE):
        print(f"  no token file at {TOKEN_FILE} — paste a fresh NABat JWT there (no 'Bearer ')."); return
    token = open(TOKEN_FILE).read().strip().replace("Bearer ", "").replace("%20", "")
    exp = jwt_exp(token)
    import time  # noqa  (only to print; Date.now-style not needed)
    print(f"  token exp(unix)={exp}  (NABat graphiql tokens last ~15 min; re-grab if this 401s)")
    # 1) discover available top-level queries
    introspect = "{ __schema { queryType { fields { name } } } }"
    try:
        out = gql(introspect, token)
    except urllib.error.HTTPError as e:
        print(f"  HTTP {e.code}: {e.read()[:300].decode(errors='ignore')}")
        print("  -> if 401/expired, paste a fresh token and re-run."); return
    fields = out.get("data", {}).get("__schema", {}).get("queryType", {}).get("fields", [])
    names = sorted(f["name"] for f in fields)
    print(f"  {len(names)} top-level queries. Recording/audio/project-related ones:")
    for n in names:
        if any(k in n.lower() for k in ("record", "audio", "file", "project", "survey", "acoustic", "media", "viewer")):
            print("   ", n)
    print("  (full list:)", ", ".join(names))


if __name__ == "__main__":
    main()
