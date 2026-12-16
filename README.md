# GPTWake

**Wake-word detection for ChatGPT.** Say **“Hey GPT”** to start ChatGPT Voice.
GPTWake runs the detector on your computer and opens Voice in the browser when it
hears the phrase. The project compares detectors for the same wake phrase and
packages two of them so you can try them with your own microphone.

## Try GPTWake

You need **Python 3.12 or later**, a microphone, and **Windows or Linux**.
Install Chrome or Edge for ChatGPT Voice. Chromium is also supported on Linux.

```bash
pip install gptwake
gptwake web
```

1. In the local dashboard, click **Sign in to ChatGPT** and sign in in the browser
   window that GPTWake opens.
2. Click **Enable wake detection** and wait for the engine to show **Listening**.
3. Say **“Hey GPT”** to open ChatGPT Voice.

Use **Detection model** to switch models and **Wake word threshold** to adjust
sensitivity. **Chat anchor** lets you choose which conversation to open. Run
`gptwake start` to begin listening from the terminal, `gptwake status` to check the
status, and `gptwake stop` to stop the background process.

On Debian or Ubuntu, install `libportaudio2` if the app reports that PortAudio is
missing. See [the PyPI package](https://pypi.org/project/gptwake/) for installation
and first-run details.

## The detectors

The app scores overlapping 2.5-second windows of microphone audio on the CPU.
Every 200 ms, it compares the latest score with the selected model's threshold.

| Model | How it works |
| --- | --- |
| **Whisper-small with attention pooling** (default) | A frozen audio encoder extracts time features. The trained pooling head weighs those features to detect the phrase. The app downloads the Whisper backbone from Hugging Face on first use. |
| **Distilled BC-ResNet-3** | A compact model learns from both the training labels and the Whisper teacher's scores. It runs faster on the CPU, and the package includes its full checkpoint. |

Training uses recordings from team members, English and Vietnamese synthesized
speech, and hard negatives such as “Hey Siri.” The experiments compare detection
errors and CPU inference time. On the same 700-window holdout, Whisper-small
scored **94.98% F1** and distilled BC-ResNet-3 scored **94.43% F1** using
thresholds selected on validation. The release pages include the checkpoints,
thresholds and error rates for [Whisper-small](https://github.com/hqcfmlno1/GPTWake/releases/tag/model/whisper-small/1.0.1)
and [distilled BC-ResNet-3](https://github.com/hqcfmlno1/GPTWake/releases/tag/model/bcresnet3-distilled/1.0.0).

## Data, training and development

- [Dataset and provenance](data/README.md) covers the public Kaggle dataset and
  the additional team recordings used for the released models.
- [Training and evaluation](training/README.md) explains checkpoint and threshold
  selection.
- [Notebook for recording and augmentation](notebooks/dataset_recording_augmentation.ipynb)
  documents the audio preparation workflow.
- [Model promotion and PyPI publishing](docs/releases.md) describes how to
  release a checkpoint or package update.
