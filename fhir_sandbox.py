import argparse
import hmac
import json
import os
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Protocol
from urllib.request import Request, urlopen

RESOURCES = {
    "Patient": {"active": True},
    "Observation": {
        "status": "final", "code": {"text": "Fictional step count"},
        "subject": {"reference": "Patient/demo"},
        "valueQuantity": {"value": 2500, "unit": "steps"},
    },
    "Condition": {
        "subject": {"reference": "Patient/demo"}, "code": {"text": "Sandbox example"},
    },
    "Encounter": {
        "status": "finished", "class": {"code": "AMB", "system": "http://terminology.hl7.org/CodeSystem/v3-ActCode"},
        "subject": {"reference": "Patient/demo"},
    },
    "DiagnosticReport": {
        "status": "final", "code": {"text": "Sandbox report"},
        "subject": {"reference": "Patient/demo"}, "result": [{"reference": "Observation/demo"}],
    },
}


@dataclass(frozen=True)
class Consent:
    subject: str
    scopes: frozenset[str]


def require_consent(consent, subject, scope):
    if consent is None or consent.subject != subject or scope not in consent.scopes:
        raise PermissionError("Consent for this subject and scope is required")


@dataclass(frozen=True)
class WearableObservation:
    code: str
    value: float
    unit: str
    observed_at: str


class WearableProvider(Protocol):
    def observations(self, subject: str) -> tuple[WearableObservation, ...]:
        ...


def read_wearable(provider, subject, consent):
    require_consent(consent, subject, "wearable.read")
    return provider.observations(subject)


class SandboxHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        token = self.server.sandbox_token
        credential = self.headers.get("Authorization", "")
        if not hmac.compare_digest(credential.encode(), f"Bearer {token}".encode()):
            self.send_error(401)
            return
        paths = {f"/fhir/{kind}/demo": kind for kind in RESOURCES}
        if self.path not in paths:
            self.send_error(404)
            return
        kind = paths[self.path]
        payload = json.dumps({"resourceType": kind, "id": "demo", **RESOURCES[kind]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/fhir+json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


def sandbox_server(token, port=8087):
    if not token or len(token) < 24 or not token.isascii() or not token.isalnum():
        raise ValueError("Use an alphanumeric sandbox token with at least 24 characters")
    server = ThreadingHTTPServer(("127.0.0.1", port), SandboxHandler)
    server.sandbox_token = token
    return server


def read_resource(kind, consent, token, port=8087):
    if kind not in RESOURCES:
        raise ValueError("Unsupported sandbox resource type")
    require_consent(consent, "demo", f"{kind}.read")
    if not token or not token.isascii() or not token.isalnum():
        raise PermissionError("Sandbox bearer token required")
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("Invalid sandbox port")
    request = Request(f"http://127.0.0.1:{port}/fhir/{kind}/demo",
                      headers={"Accept": "application/fhir+json", "Authorization": f"Bearer {token}"})
    with urlopen(request, timeout=5) as response:
        payload = json.load(response)
    if payload.get("resourceType") != kind or payload.get("id") != "demo":
        raise ValueError("Unexpected sandbox response")
    return payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8087)
    args = parser.parse_args()
    with sandbox_server(os.environ.get("FHIR_SANDBOX_TOKEN"), args.port) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
