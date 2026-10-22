# Publishing the artifact

Publish a snapshot of the selected files as a new repository. The development repository's earlier commits still contain excluded research files; committing their removal does not remove them from Git history.

From the development repository, stage the intended release and export it:

```bash
git add -A
git archive --format=zip --output=/tmp/salt-artifact.zip "$(git write-tree)"
```

This archive contains the staged files, with no `.git` directory, local `backup/` or ignored execution outputs. Review the staged file list with `git ls-files` before export. Result tables contain no execution dates. Original interaction logs and provenance metadata retain recorded times and source paths to preserve their evidence and checksum correspondence.

Extract into a new, empty directory and verify it:

```bash
mkdir /path/to/new/salt-artifact
unzip /tmp/salt-artifact.zip -d /path/to/new/salt-artifact
cd /path/to/new/salt-artifact
python scripts/verify_artifacts.py
git init -b main
git add .
git commit -m "Release SALT research artifact"
```

After creating an empty GitHub repository, add its remote and push this new repository. Keep the development repository and its local backup separately. Only RQ1–RQ3 have result directories; RQ4 uses the RQ1 case-study evidence.
