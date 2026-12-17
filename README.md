# SanketSetu

**Upload a raw radio recording (`.wav` or IQ) and get back the signal's parameters, modulation, error correction and the hidden message.**

Built for Smart India Hackathon 2026.

**[Try the live demo](https://sanketsetu-api-pczi.onrender.com/)** (free hosting: the first load can take about a minute, and decoding is slower than on a laptop)

![SanketSetu analyzer showing a recovered message](frontend/assets/shots/analyzer.webp)

## The problem

Raw captures from HF, VHF and UHF radio are often analysed by hand to find the modulation, error-correcting code and interleaving. SanketSetu automates these steps and shows its evidence and confidence at each one.

## How it works

```mermaid
flowchart LR
    A[".wav / IQ file"] --> B["Measure signal"]
    B --> C["Identify modulation"]
    C --> D["Demodulate"]
    D --> E["De-interleave"]
    E --> F["Error correction"]
    F --> G["Find frames"]
    G --> H["Message + PDF report"]
```

## Features

| Stage            | What is supported                                                                          |
| ---------------- | ------------------------------------------------------------------------------------------ |
| Input            | `.wav`, raw IQ (`cf32`, `ci16`, `ci8`, `cu8`)                                              |
| Measurements     | Centre frequency, bandwidth, SNR, symbol rate, spectrum, waterfall                         |
| Modulation       | BPSK, QPSK, 8PSK, 16QAM, 2FSK, 4FSK                                                        |
| De-interleaving  | Block, diagonal, convolutional, pseudo-random                                              |
| Error correction | Convolutional (Viterbi), Reed-Solomon, concatenated, LDPC                                  |
| Framing          | Sync word detection, header and payload split                                              |
| Output           | Recovered message, demodulated bits, PDF report ([sample](deliverables/sample_report.pdf)) |

| Constellation                                                   | Waterfall                                               |
| --------------------------------------------------------------- | ------------------------------------------------------- |
| ![Constellation plot](frontend/assets/shots/constellation.webp) | ![Waterfall plot](frontend/assets/shots/waterfall.webp) |

## Tech stack

- **Backend:** Python, FastAPI, NumPy, SciPy
- **Machine learning:** scikit-learn (Random Forest), ONNX Runtime (CNN)
- **Frontend:** plain HTML, CSS and JavaScript (no build step for local use)
- **Hosting:** Render (backend), Vercel (frontend)

## Run it locally (linux)

Tested with Python 3.12.

```bash
sudo apt update && sudo apt install -y git python3-venv
git clone https://github.com/blogs-after-code/6000SIH26147.git
cd 6000SIH26147
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
uvicorn backend.main:app --reload
```

Open http://127.0.0.1:8000.

On Windows, create the environment with `python -m venv venv` and activate it with `venv\Scripts\activate`.

## Try it in 2 minutes

1. Click **Analyze a capture**.
2. Choose the preset **Reed-Solomon + convolutional** and click **Generate and analyze**.
3. Or upload `samples/coded_qpsk_rs204_conv_k7.cf32` with sampling rate `100000`, and compare the result with the matching `.truth.json` file.

## Run the tests

```bash
python -m pytest backend/tests -q
```

## Accuracy and limitations

**All results come from simulated or public-dataset signals. It has not yet been validated on live radio captures.**

| Model                                   | Accuracy                   | Measured on                  |
| --------------------------------------- | -------------------------- | ---------------------------- |
| Random Forest (BPSK, QPSK, 8PSK, 16QAM) | 98%                        | This project's own simulator |
| CNN                                     | 96% at 10 dB SNR and above | RadioML (public, simulated)  |

The CNN is shown for information only, because it agrees with the truth much less often on this project's own signals.

- The sampling rate of a raw IQ file must be entered by the user.
- Interleaver type and size must be given; only the start position is found automatically.
- LDPC works with the built-in codes, or with a parity-check matrix that you upload.
- BPSK is sometimes mistaken for FSK.
- Not supported: scramblers, puncturing, OFDM, frequency hopping, analog modulation.

## Project structure

```
backend/     API and signal processing (core/ and core/fec/), tests, trained models
frontend/    web interface
samples/     example captures with their correct answers
scripts/     sample generation, training and evaluation
kaggle/      CNN training notebook
results/     evaluation graphs and data
docs/        explanations of each algorithm
```

## More documentation

- [Algorithm explanations](docs/README.md)
- [Deployment guide](DEPLOY.md)
- [Full project status and limits](PROJECT_HANDOFF.md)
