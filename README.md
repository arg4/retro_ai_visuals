** NOTE: this is mostly vibe coded - use at ur own peril ** 

# Memory Prisms AI Cooker (Modular Early AI Workflows)

This project now ships multiple model modules, each wired into `app.py` via Flask blueprints:

- `dream.py` -> DeepDream (InceptionV3 activation maximization)
- `style.py` -> Neural style transfer (VGG19, Gatys-style optimization)
- `fill.py` -> Overpainting/inpainting (OpenCV Telea/Navier-Stokes)
- `seed.py` -> Seeded latent-style procedural image generation
- `translate.py` -> Reference-guided color-domain translation

The DeepDream workflow still follows TensorFlow's classic tutorial approach:

- Pretrained `InceptionV3` feature extraction model
- Layer activation maximization via gradient ascent
- Multi-scale optimization with octaves

The web interface is also modular and tabbed (`Dream`, `Style`, `Fill`, `Seed`, `Translate`) and supports:

- Uploading required model inputs from your computer
- Use an intensity preset slider (`1` to `10`) for quick styling
- Tuning model-specific parameters
- Cancel a long-running job while it is processing

When Dream preset mode is enabled, manual DeepDream fields are locked and values are auto-selected from the slider level.

## 1) Create and activate a Python environment

On Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

## 2) Install dependencies

```bash
pip install -r requirements.txt
```

## 3) Run the app

```bash
python app.py
```

Then open:

```text
http://127.0.0.1:5000
```

## 4) Build a Windows executable

From the project root:

```bat
build_exe.bat
```

After a successful build, launch:

```text
dist\memory_prisms_ai_cooker\memory_prisms_ai_cooker.exe
```

Notes for packaged run:

- Build output is `onedir` (an `.exe` plus required runtime files in one folder).
- Keep the generated folder together when moving it to another machine.
- First model runs may still download TensorFlow weights if they are not already cached.

## 5) Publish releases on GitHub

This repository includes a release workflow at `.github/workflows/release.yml`.

How it works:

- Trigger: pushing a tag that starts with `v` (example: `v1.0.0`)
- Runner: `windows-latest`
- Build: PyInstaller `onedir` bundle from `app.py`
- Release asset: `memory_prisms_ai_cooker-<tag>-windows.zip`
- Release asset: `SHA256SUMS.txt`

### Release steps

1. Commit and push your changes to your default branch.
2. Create and push a version tag:

```bash
git tag v1.0.0
git push origin v1.0.0
```

3. Wait for the GitHub Actions workflow to finish.
4. Download assets from the generated GitHub Release page.

### Optional manual trigger

You can also run the workflow from the Actions tab using `workflow_dispatch`.
Manual runs upload the zip and checksum as workflow artifacts (without creating a GitHub Release).

## Notes

- The first run will download InceptionV3 pretrained weights from TensorFlow.
- The first Style run will download VGG19 pretrained weights from TensorFlow.
- Valid layer names are from InceptionV3 (for example: `mixed2`, `mixed3`, `mixed4`, `mixed5`).
- `layers` and `layer_coeffs` must have the same number of comma-separated values.
- For Fill mode, upload a binary-ish mask image where white pixels indicate regions to overpaint.
