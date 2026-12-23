# USRP B200 Mic Chirp

A Windows spectrum analyzer for the USRP B200. Explore a band, estimate repeating peak spacings and compare RF amplitude envelopes during quiet and acoustic chirp trials. The interface is in Simplified Chinese.

面向 USRP B200 的 Windows 频谱分析工具，支持实时频谱、瀑布图、全频段峰间距估计和可选的声学扫频对照实验。[中文操作指南](docs/usage-zh.md)

![Spectrum and waterfall from a simulated signal](docs/demo.png)

## Quick start

Use a Windows Conda prompt in the project directory. The environment file includes the UHD Python bindings.

```powershell
git clone https://github.com/Hanzoe/usrp-b200-mic-chirp.git
cd usrp-b200-mic-chirp
conda env create -f environment.yml
conda activate b200-mic
python mic.py
```

For an offline trial, select **模拟信号** and click **开始接收**. No radio is needed. The simulated survey runs silently. The separate **播放** button plays a chirp on the default Windows audio device.

For hardware use, install the B200 USB driver and ensure matching UHD firmware and FPGA images are available. Check discovery with `uhd_find_devices`. The application selects a B200 automatically. If several devices are connected, set `$env:USRP_SERIAL` to the desired serial in PowerShell before starting. Use `Start.cmd` from the activated environment as an alternative launcher. See the [Ettus B2xx manual](https://files.ettus.com/manual/page_usrp_b200.html) for hardware setup.

## Controls

| Action | Control |
| --- | --- |
| Tune | Left drag on the plot or scroll over a frequency digit |
| Inspect | Click a point, double-click to center, right drag to pan |
| Zoom | Mouse wheel or Ctrl + left drag to select a band |
| Compare peaks | Select a measured spacing under **峰间距** to highlight matched pairs |
| Run a survey | Open **宽带扫频 / Chirp 复测** and choose a range |

## Measurement notes

- The USRP is receive-only. Optional chirps use the PC speaker. Start at low volume and measure only equipment you are authorized to test.
- The display uses dBFS. Above 10 MS/s the application uses separate FFT captures with gaps. At lower rates it streams continuously and displays selected frames. Both modes can miss transients.
- The estimator counts all detected peak pairs in the visible band. It ranks measured frequency differences using peak prominence, repetition and an estimate of random matches. A periodic pattern alone cannot identify the source.
- The survey compares normalized envelope correlations for quiet and stimulus recordings. Audio alignment is software-based. Repeat with the device powered off and change probe position to check for speaker or cable interference.

## Offline tests

```powershell
python -m unittest discover -s tests -v
```

## License

Distributed under [GNU GPL version 3](LICENSE) (GPL-3.0-only).
