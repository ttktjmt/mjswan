"""What ``Builder.build()`` does: turn the configured projects into a document on disk.

``pipeline`` drives it; ``frontend`` builds the SPA the document is laid under;
``mjz`` packs a scene; ``asset`` copies its clips and splats; ``mdp`` traces
its terms to ``.onnx`` graphs; ``manifest`` assembles the entries and writes
``manifest.json``. Only ``mjz`` is imported with the object model; the rest loads
when a build runs, and the tracer (``mjswan.compile``) only when a term is traced.

See ``context/build.md``.
"""
