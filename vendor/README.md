# SALT Aider fork

This is the source copy of the TypeAgent Aider fork distributed with SALT. It adds the `type-annotation` edit format and `TypeRepoMap` to Aider 0.86.3. The distribution version `0.86.3+salt.1` identifies this bundled source; it does not depend on Git tags from the containing SALT repository.

Install from the repository root with `python -m pip install -e ./vendor`. Use the same virtual environment for SALT and Aider. Check the selected copy:

```bash
python -c 'import aider; print(aider.__file__)'
python -c 'from aider.coders.type_annotation_coder import TypeAnnotationCoder'
```

The archived runs used a separately installed TypeAgent working tree. Some of its files differ from this vendored copy. New runs use the published copy; archived CSV regeneration does not require rerunning inference or substituting new predictions for archived measurements. The ablation runner records source hashes for the selected Aider copy in each run manifest.

Website media, blog posts and site-build files are omitted from this artifact. Runtime source, parser queries, resources and manual documentation are retained.
