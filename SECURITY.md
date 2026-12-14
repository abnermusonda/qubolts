# Security policy

Please report vulnerabilities privately through GitHub's
"Report a vulnerability" (Security → Advisories) rather than a public issue.

Scope notes:

* Qubolts resolvers consume aggregated coefficients (segment sizes, overlap
  counts, costs). Do not pass personal data into problem objects or run logs.
* The one exception is `qubolts.ads.identity`, which takes node ids (devices,
  cookies, hashed emails) for small, already-blocked clusters. It is private
  by design: QUBO variables and decisions are integer indices, so remote
  backends and run logs never receive the ids. Still pass only hashed or
  pseudonymous ids, prefer local backends, and treat the problem objects and
  any `to_dict()` output as personal data.
* Remote backends send the QUBO (numbers and variable labels) to the provider.
  Use opaque variable labels if segment names are sensitive.
* Keep solver credentials (e.g. `DWAVE_API_TOKEN`) in a secret store such as
  Azure Key Vault, not in notebooks or repositories.
