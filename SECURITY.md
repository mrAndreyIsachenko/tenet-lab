# Security Policy & Coordinated Vulnerability Disclosure (`Tenet Lab`)

## 1. Reporting a Vulnerability in `tenet-lab`

If you discover a security vulnerability in `tenet-lab`, `SecGym`, or Tenet Lab infrastructure, please **do not open a public GitHub issue**.

- **Preferred channel:** GitHub [Private Vulnerability Reporting](https://github.com/mrAndreyIsachenko/tenet-lab/security/advisories/new) on this repository.
- **Direct contact:** [`andrey.isachenko@tenet-lab.org`](mailto:andrey.isachenko@tenet-lab.org)
- **Response SLA:** Initial triage acknowledgement within **48 hours**; verified remediation patch and advisory timeline within **7 days**.

Supported versions receiving security updates: `tenet-lab >= 0.3.11` (`main` branch and latest PyPI release).

---

## 2. Outbound Research Ethics & 90-Day Coordinated Disclosure Protocol

Tenet Lab conducts defensive white-box security research across open-source Python, MCP, and RAG ecosystems using `tenet audit`. Every research run follows four mandatory safeguards:

1. **Local Air-Gapped Verification Only (Zero Live Target Testing):**
   All static AST sink triage, `pytest` reproducer synthesis (`RED`), and minimal patch verification (`GREEN`, `0` test regressions) execute strictly inside isolated local sandboxes against cloned open-source source trees — never against third-party production servers, hosted APIs, or live deployments.
2. **Patch-First Defensive Reporting (Private Vulnerability Reporting):**
   Findings are reported privately to upstream maintainers via GitHub Security Advisories (PVR) or the maintainer's designated `SECURITY.md` contact, accompanied by a self-contained offline `pytest` unit test and a minimal ready-to-merge remediation diff (plus human researcher review before every submission).
3. **90-Day Embargo & Programmatic Zero-0-Day Dataset Gate:**
   Exploit details, affected repository names, and vulnerable code paths are withheld until upstream maintainers publish a patched release/advisory (standard **90-day** coordinated disclosure window, extendable on maintainer request). Our dataset sync pipeline ([`src/sml/appsec/flywheel.py`](src/sml/appsec/flywheel.py)) enforces an automated unauthenticated `HTTP 200` disclosure check and SPDX license filter so unpublished advisories cannot leak into public benchmarks ([`tenet-lab/SecGym-Eval`](https://huggingface.co/datasets/tenet-lab/SecGym-Eval)).
4. **CVE Assignment & Maintainer Attribution:**
   We support upstream maintainers in requesting official GitHub CNA `CVE` identifiers once fixes ship and credit maintainer remediation releases in all downstream technical reports.
