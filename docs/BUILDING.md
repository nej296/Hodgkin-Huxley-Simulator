# Building & Releasing the Simulator

The app is pure Python (Tkinter + matplotlib + numpy) and runs on Windows,
macOS and Linux. Packaged downloads are produced by PyInstaller.

## Automated builds (recommended)

`.github/workflows/build.yml` builds all three platforms in CI and attaches the
downloads to a GitHub Release. PyInstaller cannot cross-compile, so each OS is
built on its own runner.

To cut a release:

```bash
git tag v1.0.0        # or the next version
git push origin v1.0.0
```

The workflow builds and uploads:

| Platform | Asset                       | Notes                                  |
|----------|-----------------------------|----------------------------------------|
| Windows  | `HH-Simulator-Setup.exe`    | Inno Setup installer, per-user install |
| macOS    | `HH-Simulator-macOS.zip`    | Zipped `.app`, x86_64 (runs on Apple Silicon via Rosetta 2) |
| Linux    | `HH-Simulator-Linux.tar.gz` | Self-contained folder; run `./HH-Simulator/HH-Simulator` |

You can also trigger it manually from the **Actions** tab ("Run workflow") and
pass the tag to attach the builds to.

The website download buttons point at
`https://github.com/nej296/Hodgkin-Huxley-Simulator/releases/latest/download/<asset>`,
so a new release automatically updates every button.

## Local builds

```bash
pip install -r requirements.txt pyinstaller

# Windows
pyinstaller --noconfirm --clean --windowed --name HH-Simulator \
  --icon app_icon.ico --version-file version_info.txt \
  --add-data "app_icon.ico;." --add-data "app_icon.png;." app.py
# then build the installer with Inno Setup 6:
ISCC installer.iss

# macOS
pyinstaller --noconfirm --clean --windowed --name HH-Simulator \
  --add-data "app_icon.ico:." --add-data "app_icon.png:." app.py

# Linux
pyinstaller --noconfirm --clean --windowed --name HH-Simulator \
  --add-data "app_icon.ico:." --add-data "app_icon.png:." app.py
```

## The "Windows protected your PC" (SmartScreen) warning

That dialog appears because the installer is **not signed by a certificate that
Windows recognizes**. It is not a bug in the app and there is no free flag that
removes it — SmartScreen keys off publisher reputation. The honest options, in
order of effectiveness:

1. **Sign with an OV (Organization Validation) code-signing certificate**
   (~$150–400/yr from Sectigo, DigiCert, SSL.com, etc.). The warning still shows
   for brand-new signed apps but disappears once the signed binary accumulates
   download reputation, and the publisher name is shown instead of "Unknown".
2. **Sign with an EV (Extended Validation) certificate.** EV certificates get
   **instant** SmartScreen reputation (no warning from the first download), but
   cost more and require a hardware token / business identity.
3. **Do nothing** and tell users to click **More info → Run anyway**. Reputation
   also builds slowly on its own as more people download and run the app.

This repo is already wired for option 1/2 — you only need to supply a
certificate:

1. Export your code-signing cert as a password-protected `.pfx`.
2. Base64-encode it: `certutil -encode cert.pfx cert.b64` (Windows) or
   `base64 -i cert.pfx` (macOS/Linux).
3. Add two **repository secrets** in GitHub → Settings → Secrets → Actions:
   - `WINDOWS_CERT_BASE64` — the base64 text
   - `WINDOWS_CERT_PASSWORD` — the `.pfx` password
4. Re-run the build. The workflow signs `HH-Simulator.exe` and the installer
   automatically (see the "Sign … (optional)" steps). With no secret set, builds
   stay unsigned and the workflow still succeeds.

Even unsigned, the installer now carries proper publisher/version metadata
(`version_info.txt` + `installer.iss`), so Windows shows "Nicholas Johnson" and
the product name in the file properties and the SmartScreen dialog rather than
blank fields.

### macOS note
Unsigned `.app` bundles hit the equivalent Gatekeeper warning **when downloaded
through a browser** (the browser sets a `com.apple.quarantine` flag). The website
therefore offers a one-step Terminal install as the primary macOS path:

```
curl -fsSL https://hhsimulator.com/install-mac.sh | bash
```

`curl` does not set the quarantine flag, so the app installs to `/Applications`
and launches with **no** Gatekeeper warning. The script also strips any
quarantine and ad-hoc signs the bundle. The CI build ad-hoc signs it too, so the
`.zip` fallback also runs on Apple Silicon (right-click → **Open** the first
time for the browser-download path).

Removing the warning for the browser-download path entirely — i.e. a pure
double-click with no steps — requires an Apple Developer ID certificate ($99/yr)
plus notarization.
