const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const source = fs.readFileSync(path.join(__dirname, "../src/gptwake/voice_idle.js"), "utf8");

function setup() {
    let time = 0;
    let clicks = 0;
    let micEnergy = 0;
    let speakerEnergy = 0;
    let micDuration = 0;
    let speakerDuration = 0;
    let statsTime = 0;
    const channel = {
        addEventListener(_name, callback) { this.receive = callback; },
    };
    const window = {
        RTCPeerConnection: class {
            connectionState = "connected";
            addEventListener() {}
            createDataChannel() { return channel; }
            async getStats() {
                return [
                    { id: "mic", kind: "audio", type: "media-source", totalAudioEnergy: micEnergy,
                        totalSamplesDuration: micDuration },
                    { id: "output", kind: "audio", type: "inbound-rtp", totalAudioEnergy: speakerEnergy,
                        totalSamplesDuration: speakerDuration },
                ].map(row => ({ ...row, timestamp: statsTime }));
            }
        },
    };
    window.top = window;
    const button = {
        click() { clicks += 1; },
        getAttribute() { return null; },
        getClientRects() { return [1]; },
    };
    vm.runInNewContext(source, {
        window, location: { origin: "https://chatgpt.com" }, Uint8Array, TextDecoder, atob,
        performance: { now: () => time },
        getComputedStyle: () => ({ visibility: "visible" }),
        document: { querySelectorAll: () => [button] },
    });
    new window.RTCPeerConnection().createDataChannel();
    function receive(delta) {
        const data = JSON.stringify({ type: "chat_message_delta", payload: { delta } });
        channel.receive({ data: JSON.stringify({
            type: "data_message", data: Buffer.from(data).toString("base64"),
        }) });
    }
    return {
        start(role = "assistant") {
            receive({ o: "add", p: "", v: { message: { author: { role }, channel: "final" } } });
        },
        finish() {
            receive({ o: "replace", p: "/message/status", v: "finished_successfully" });
        },
        clicks: () => clicks,
        async tick(count, signal = {}) {
            for (let i = 0; i < count; i++) {
                time += 250;
                if (!signal.stale) statsTime = time;
                if (!signal.pauseMicSamples) micDuration += 0.25;
                if (!signal.pauseSpeakerSamples) speakerDuration += 0.25;
                if (signal.mic) micEnergy += 0.001;
                if (signal.speaker) speakerEnergy += 0.001;
                window.__gptwakeVoiceIdle(signal.open !== false, signal.enabled !== false, "button");
                await new Promise(setImmediate);
            }
        },
        gap(duration) { time += duration; },
    };
}

test("waits for completion, audio playback, and five continuous seconds of silence", async () => {
    const voice = setup();
    voice.start();
    await voice.tick(30);
    assert.equal(voice.clicks(), 0);
    voice.finish();
    await voice.tick(24, { speaker: true });
    assert.equal(voice.clicks(), 0);
    await voice.tick(20);
    assert.equal(voice.clicks(), 0);
    await voice.tick(1);
    assert.equal(voice.clicks(), 1);
});

test("a follow-up inside the timeout waits for a new completed answer", async () => {
    const voice = setup();
    voice.start();
    voice.finish();
    await voice.tick(18);
    await voice.tick(1, { mic: true });
    voice.start("user");
    voice.finish();
    await voice.tick(30);
    assert.equal(voice.clicks(), 0);
    voice.start();
    voice.finish();
    await voice.tick(22);
    assert.equal(voice.clicks(), 1);
});

test("repeated isolated microphone spikes leave the five-second timer running", async () => {
    const voice = setup();
    voice.start();
    voice.finish();
    await voice.tick(2);
    for (let i = 0; i < 6; i++) {
        await voice.tick(1, { mic: true });
        await voice.tick(2);
    }
    await voice.tick(1);
    assert.equal(voice.clicks(), 0);
    await voice.tick(1);
    assert.equal(voice.clicks(), 1);
});

test("a microphone spike at the deadline waits for the next quiet reading", async () => {
    const voice = setup();
    voice.start();
    voice.finish();
    await voice.tick(21);
    await voice.tick(1, { mic: true });
    assert.equal(voice.clicks(), 0);
    await voice.tick(1);
    assert.equal(voice.clicks(), 1);
});

test("sustained microphone activity at the deadline restarts the five seconds", async () => {
    const voice = setup();
    voice.start();
    voice.finish();
    await voice.tick(21);
    await voice.tick(3, { mic: true });
    await voice.tick(20);
    assert.equal(voice.clicks(), 0);
    voice.start();
    voice.finish();
    await voice.tick(22);
    assert.equal(voice.clicks(), 1);
});

test("fresh WebRTC stats with no new audio samples allow a silent session to end", async () => {
    const voice = setup();
    voice.start();
    voice.finish();
    await voice.tick(22, { pauseMicSamples: true, pauseSpeakerSamples: true });
    assert.equal(voice.clicks(), 1);
});

test("stale WebRTC stats do not count as silence", async () => {
    const voice = setup();
    voice.start();
    voice.finish();
    await voice.tick(18);
    await voice.tick(25, { stale: true, pauseMicSamples: true, pauseSpeakerSamples: true });
    assert.equal(voice.clicks(), 0);
});

test("a monitoring gap or a disabled setting clears the timer", async () => {
    const voice = setup();
    voice.start();
    voice.finish();
    await voice.tick(18);
    voice.gap(2000);
    await voice.tick(18);
    assert.equal(voice.clicks(), 0);
    await voice.tick(25, { enabled: false });
    assert.equal(voice.clicks(), 0);
    await voice.tick(21);
    assert.equal(voice.clicks(), 0);
    await voice.tick(1);
    assert.equal(voice.clicks(), 1);
});

test("a closed session cannot carry its completed reply into a new session", async () => {
    const voice = setup();
    voice.start();
    voice.finish();
    await voice.tick(18);
    await voice.tick(1, { open: false });
    await voice.tick(30);
    assert.equal(voice.clicks(), 0);
});
