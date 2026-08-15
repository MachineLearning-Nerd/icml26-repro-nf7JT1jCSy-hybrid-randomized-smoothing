# Branch audit

The original repository had one branch. It becomes the reader-facing
publication branch; there are no separate experiment branches to classify.

| Former branch | Clean branch | Tip before cleanup | Role and evidence boundary |
| --- | --- | --- | --- |
| `master` | `main` | `a955cd5` | Original campaign, repair artifacts, and official verdict; now the reader-facing paper documentation and evidence branch. |

## Cleanup policy

- `main` is the only default and published branch.
- Branch names are navigation labels; claim statuses come from the durable
  evidence files.
- The old branch name and pre-cleanup tip remain here for provenance.
- The tracked `.trackio/` dashboard export is removed from the public surface;
  its historical Space URL remains in `SOURCE_MANIFEST.md`.
- The copied `upstream/` source is a directory snapshot, not a Git submodule or
  a branch.
- All reachable published commits use
  `MachineLearning-Nerd <MachineLearning-Nerd@users.noreply.github.com>` as
  both author and committer.
