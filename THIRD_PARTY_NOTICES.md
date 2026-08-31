# Third-party notices

## machine-scientist

The guided BMS workflow requires a separately obtained checkout of:

- repository: `https://bitbucket.org/rguimera/machine-scientist.git`
- commit: `c790f7cf35b5327deaf6e1a7fc9d4f02f6fb7fd9`

The repository is intentionally not vendored here because no license file was
identified in the pinned checkout. Users must determine whether their intended use
is permitted before obtaining or running it. This notice is not legal advice and
does not grant rights to the third-party code.

Required prior files and execution-time SHA-256 values:

```text
nv3.np3  d4aa2d74c72b37c0840c6fb55d349728d9a86b4b6bde41442d96136bd41e2778
nv6.np6  5415ee9f7b4addf8297e646ac330da6bf03d784c44fe5966958ed2afeeb2574a
```

Python package dependencies remain governed by their own licenses. Their pinned
versions are listed in `requirements.txt` and in the frozen run manifests.
