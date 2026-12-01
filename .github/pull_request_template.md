<!-- Base this pull request on `develop`; `main` receives tested releases from it. See CONTRIBUTING.md. -->

## What and why

<!-- One change. If it concerns the book, name the chapter and the section, statement, table or listing. -->

## How it was checked

<!-- The commands you ran and what they printed, for example `make test-all`. -->

## Checklist

- [ ] The pull request is based on `develop` and makes one change.
- [ ] Tests are added or updated, and `make test-all` passes (Python 3.9 or later).
- [ ] A chapter example cites the section or statement it implements, marks anything beyond the text as an extension, and no parameter was tuned to match a printed number.
- [ ] Nothing bypasses the shield, and nothing executes on a failed or missing check.
- [ ] Synthetic data and opaque ids only: no personal data, client data, credentials or keys.
- [ ] If outputs changed, the chapter README's expected output and the chapter notebook are updated (`jupyter nbconvert --to notebook --execute --inplace chapters/<folder>/<folder>.ipynb`).
