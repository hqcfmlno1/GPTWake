# GPTWake

Say **“Hey GPT”** to start ChatGPT Voice. GPTWake detects the wake phrase on
your computer and opens Voice in the browser when it hears the phrase.

## Install and try it

You need **Python 3.12 or later**, a microphone, and **Windows or Linux**.
Install Chrome or Edge for ChatGPT Voice. Chromium is also supported on Linux.

```bash
pip install gptwake
gptwake web
```

1. In the dashboard, click **Sign in to ChatGPT** and sign in in the browser
   window that opens.
2. Click **Enable wake detection** and wait for **Listening**.
3. Say **“Hey GPT”** into your microphone.

Wake-word inference runs locally on the CPU. The Voice conversation runs in
ChatGPT and requires an internet connection. On Debian or Ubuntu, install
`libportaudio2` if GPTWake reports that PortAudio is missing.

## Choose a model

- **Whisper-small with attention pooling** is the default. It downloads the
  Whisper backbone from Hugging Face on first use.
- **Distilled BC-ResNet-3** is the faster CPU option. Its checkpoint comes with
  the package.

Switch models under **Detection model**. Lower the **Wake word threshold** if
GPTWake often misses your phrase. Raise it if GPTWake activates by mistake.
Use **Chat anchor** to pin a conversation.

## Use the terminal

```bash
gptwake start
gptwake status
gptwake stop
```

[Source code and project overview](https://github.com/hqcfmlno1/GPTWake) ·
[Model checkpoints](https://github.com/hqcfmlno1/GPTWake/releases) ·
[Report an issue](https://github.com/hqcfmlno1/GPTWake/issues)
