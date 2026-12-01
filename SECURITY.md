# Security

This repository is the companion code of a book. Its market data is synthetic, its language model is
mocked, and nothing in it is meant to trade or to guard a production system. The hooks in `harness/`
are a teaching example and are not a security boundary; [`harness/README.md`](harness/README.md)
explains why.

## Reporting a vulnerability

Please report a vulnerability privately, through this repository's **Security** tab, **Report a
vulnerability**. Do not open a public issue or pull request for it. Useful reports name the file, the
input that triggers the problem and what happens; a report about a way past a shield, a hook or an
audit check is welcome even when the code is only a teaching example, because readers copy it.

Reports are read and answered as time allows; there is no bounty. Fixes go into `main` through a
pull request like every other change.
