# Local, file-based human labelling first

Issue #288 asks for a labelling interface that securely surfaces data to
non-technical Labellers. We are deliberately building a local labelling app
first instead. It is a marimo app, run by each Labeller on their own
Assignment file, stored at a local path or an S3 URI. A server-hosted,
multi-user web app will come later. In v1 we add no authentication or access
control of our own: data security relies entirely on existing platform
permissions (for example, Analytical Platform S3/IAM). Labellers must
therefore be able to run the app, or have an analyst run it for them. We chose
this to get human labels flowing cheaply. The allocation, merge and agreement
logic is kept free of UI code, so the deployed app can reuse it without a
rewrite.

## Considered Options

- **Deployed multi-user web app now**: meets the issue's security and
  non-technical-user goals, but needs hosting, auth and persistent state before
  any labels can be collected. Deferred, not rejected.
- **Off-the-shelf tool (Label Studio, Argilla, Doccano) plus converters**: the
  least code to write, but it needs approval to self-host, and support for
  labelling a configurable fraction of Records by every Labeller is limited or
  paid.
