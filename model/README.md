# Weights

`jkl_v1.pt` is distributed through GitHub Releases and is intentionally not
committed to git.

Download it from the latest release and put it in this folder:

<https://github.com/ElyMeteor/JKLinenet/releases/latest>

After downloading, verify it against `SHA256SUMS.txt` in the repository root:

```bash
sha256sum -c SHA256SUMS.txt
```

(or on Windows: `certutil -hashfile model\jkl_v1.pt SHA256` and compare with the
`model/jkl_v1.pt` line in `SHA256SUMS.txt`.)