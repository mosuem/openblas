# Releasing openblas_lapacke

New OpenBLAS releases, the prebuilt libraries, and new versions of the package
on pub.dev are all handled by GitHub Actions. Nothing needs to be done by hand
as long as the checks pass.

## Prebuilt libraries

`artifacts-build.yml` builds OpenBLAS from the pinned, checksum-verified
upstream tarball for all 11 targets. Each target gets two libraries:
`libopenblas` (BLAS, CBLAS, and LAPACK via `C_LAPACK`) and a standalone
`liblapacke`, which links against `libopenblas` by its canonical name with an
`$ORIGIN` / `@loader_path` rpath. That makes 22 libraries plus a
`SHA256SUMS.txt`.

On pull requests which touch the native build, it only builds and smoke-tests
them. On `main`, it publishes them as an immutable
`binaries-<openblas version>-<date>-<commit>` release and opens a pull request
which pins their tag and hashes in `lib/src/hook_helpers/hashes.dart`.

`ci.yml` fails for a release version whose pinned libraries were not built
from the OpenBLAS version that `artifacts-build.yml` pins.

## Updates and releases

1. Every Monday, `upstream-update.yml` checks for a new OpenBLAS release. If
   there is one, it opens a pull request which updates the pinned tarball
   (version and SHA-256) and the changelog.
2. Once that is merged, `artifacts-build.yml` publishes the new libraries and
   opens the pin pull request.
3. Once the pin pull request is merged, `release.yml` opens a pull request
   which turns the `-wip` version into a release version.
4. Once that is merged, `release.yml` tags `v<version>`, and `publish.yaml`
   publishes the tag to pub.dev with pub.dev's automated publishing.

All of these bot pull requests merge themselves once the required checks pass.
Jobs which GitHub cancels because no runner picked them up are re-run by
`rerun-cancelled.yml`.

To release other changes, run `release.yml` by hand.

## Setup

- The `PR_TOKEN` repository secret holds a token with contents,
  pull-requests, and workflows write access. Pull requests created with the
  default `GITHUB_TOKEN` do not trigger CI and cannot be auto-merged, and the
  update pull request edits a workflow file.
- Automated publishing is enabled on the pub.dev admin page of
  `openblas_lapacke`, for this repository and the tag pattern `v{{version}}`.
