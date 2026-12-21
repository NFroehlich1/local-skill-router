# Contributing

Please include a minimal catalog and query that demonstrate the change. Use public or synthetic inputs. Keep private prompts, tokens and user data out of issues and commits.

## Development

Use Python 3.9 or newer. Node.js 18+ runs the optional JavaScript integration test.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[markdown,tokens]' jsonschema build twine
python -m unittest discover -s tests -v
python -m build
python -m twine check --strict dist/*
```

The HTTP tests briefly bind an ephemeral loopback port. Tests requiring unavailable optional dependencies are skipped. Run the [benchmark](benchmarks/README.md) for ranking changes and report any trade-off between retrieval coverage and context size.

Keep the core dependency-free. Test the smallest failing case, a nearby control and the public result format. For transport changes update [OpenAPI](openapi.json) and the [API guide](docs/api.md) together.
