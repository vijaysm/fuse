# Security policy

## Supported versions

FUSE is pre-1.0. Security fixes go into the next release from `main`; earlier releases are not
patched.

| Version | Supported |
|---|---|
| 0.1.x | Yes |
| < 0.1 | No |

## Reporting a vulnerability

Please do not open a public issue for a security problem. Report it privately through GitHub's
private vulnerability reporting: on the repository's **Security** tab, choose **Report a
vulnerability**. Include the FUSE version or commit, the build configuration
(`fuse-resolved-dependencies.txt` from the build directory), and the smallest input that shows the
problem.

You should get an acknowledgement within a week. Once a fix is ready it is released and the advisory
is published, crediting you unless you ask otherwise.

## Scope

FUSE is a library that runs inside a simulation you launch. The cases most worth reporting are:

- a crafted coupling description (YAML or the binary descriptor), restart file or transfer-map file
  that makes FUSE read or write out of bounds, rather than refusing it with an `E-...` code;
- a plugin or C/Fortran participant interface that trusts a size or pointer the caller did not
  provide (`struct_size` handling in `include/fuse/abi/`);
- anything that makes FUSE execute code it was not asked to load.

Plugins are loaded with `dlopen` from paths you configure; a plugin runs with your process's full
privileges, so loading an untrusted plugin is outside what FUSE can protect against.
