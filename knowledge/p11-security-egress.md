# P11 — Security and egress boundaries

Base: `1c2cf60e8cc50b7ab03640362ea10f6b4e07d811`. Application-level controls; not a full security certification.

| Path | Enforced boundary |
|---|---|
| Databricks live parser | Explicit validated Governance before source read/client construction; content hash checked on exact bytes uploaded; remote overwrite disabled. |
| Local Markdown/HTML and imported DBX JSON | Local processing, no live vendor call. |
| Ollama embedding, query, reranking and embedding probes | HTTP(S) numeric loopback only, localhost canonicalized, no environment proxy or redirects. |
| HF / Flag model adapters | Cached snapshot or local directory only; sentence-transformers remote-code opt-in rejected. |
| Databricks generation | Existing pipeline gate plus direct adapter gate; HTTPS origin, encoded endpoint name, no proxy or redirects. |
| Judge | Explicit governance before credentials and request; includes query, expected answer, criteria and generated answer. Same HTTPS transport controls. |

Parse and judge require a separate operator-supplied `--egress-governance PATH` (parse only when live Databricks selected); JSON must satisfy existing Governance schema. Generation uses the snapshot's governance and passes it into the adapter. This is a trusted operator declaration for the actual inputs and destination, not inferred from data, not a cryptographic authorization token. Do not reuse a declaration across unrelated datasets. No broad implicit approval added.

Direct generation and judge redact HTTP error bodies and exception details; parser failure messages and Ollama HTTP error bodies also avoid echoing remote content. Allowed results and local traces can still contain sensitive input/output and require protected storage. Model answers may echo secrets; no DLP or semantic redaction implemented. The guard's pre-call records describe authorization, not proven delivery.

Mocked tests cover deny before auth/SDK, allowed payloads, source-byte mismatch and exact uploaded bytes, remote endpoint refusal, numeric loopback, proxy/redirect refusal, unsafe HTTPS origins, and local-only snapshot lookup. Existing P06 prompt payload test now explicitly supplies governance.

Limitations: loopback does not prove the local service has no cloud forwarding/telemetry; enforce process/container network policy separately. Third-party model libraries and locally installed model files must be trusted and OS network-isolated; cached-only lookup is not a sandbox. Databricks SDK transport/auth behavior, workspace/volume ACLs, cloud retention and destination-specific approvals require deployment review; the SDK is mocked, not certified. Existing Governance is a coarse permission (not per-file or per-recipient), and generation snapshot membership and historical judge input provenance are not cryptographically bound; P13 covers reproducibility, not authorization certification. No real external API, model download, new model/parser, historical rewrite, or customer data used. CI pending; final exact-head verification in PR comment.
