Run from any directory with the airport Python environment:

`python outputs/atm_pipeline_artifacts/code/build_artifacts.py`

The verified input tree and existing figure pack must remain available. To preserve a completed pack, move the output directory aside and place this code at the same project-relative path before rebuilding. The driver rejects an existing ARTIFACTS_READY.json. No fitting, projection estimation, raw-data edits or TeX compilation occurs. Reused original figure-generator source is a reference and writes historical locations if run directly; use build_artifacts.py as the only entrypoint.
