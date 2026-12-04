# Bayer setup from a source checkout

Opening a Bayer RAW through `launch.sh` on the GB10 reproduced the setup dialog after the 0.1.4 upgrade. The existing TensorRT profile belonged to reconstruction runtime 1.3.0 and lacked the worker protocol field that 0.1.4 checks. The editor looked for an installer alongside the Cargo executable. The checkout keeps that installer in `tools/`.

Source builds now use the checkout’s installer and uv from PATH for first use, worker upgrades and the explicit `setup-reconstruction` command. Setup uses the same Torch library isolation as inference when the launcher enables LibTorch.

Launching the editor from another directory upgraded the existing runtime to 1.5.0. Both presets passed on TensorRT, and the editor displayed the Bayer fixture with a CUDA preview. The cached model and plan files retained their sizes, modification times and inodes. A subsequent export reused the reconstruction without running setup again.
