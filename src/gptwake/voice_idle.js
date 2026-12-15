(() => {
    if (window !== window.top || location.origin !== "https://chatgpt.com" ||
            !window.RTCPeerConnection) return;

    const scriptVersion = "voice-idle-v3";
    if (window.__gptwakeVoiceIdleVersion === scriptVersion) return;
    if (window.__gptwakeVoiceIdle) {
        try { window.__gptwakeVoiceIdle(false, false, ""); } catch {}
    }

    const idleMs = 5000;
    const maxSampleGapMs = 1200;
    const activityPower = 0.005 ** 2;
    const micConfirmationMs = 500;
    let current = null;
    let enabled = false;
    let pending = false;
    let generation = 0;
    let lastPoll = null;
    let idleSince = null;
    let micActiveSince = null;
    let previous = new Map();

    function resetTimer() {
        idleSince = null;
        micActiveSince = null;
        previous = new Map();
    }

    function watch(pc, channel) {
        const turn = {pc, role: null, messageIndex: null, finished: false, revision: 0};
        channel.addEventListener("message", event => {
            if (typeof event.data !== "string") return;
            let message;
            try {
                const packet = JSON.parse(event.data);
                if (packet.type !== "data_message" || typeof packet.data !== "string") return;
                const data = packet.data.trimStart().startsWith("{") ? packet.data :
                    new TextDecoder().decode(Uint8Array.from(atob(packet.data), c => c.charCodeAt(0)));
                message = JSON.parse(data);
            } catch {
                return;
            }
            if (message.type !== "chat_message_delta") return;
            const patch = message.payload?.delta;
            if (!patch) return;
            // The web client sends a message header before incremental patches.
            if (patch.o === "add" && patch.p === "") {
                const item = patch.v?.message;
                turn.role = item?.author?.role === "assistant" && item.channel === "final" ?
                    "answer" : null;
                turn.messageIndex = patch.c ?? null;
                turn.finished = false;
                turn.revision += 1;
                current = turn;
                resetTimer();
            }
            if (current === turn && turn.role === "answer" && patch.o === "replace" &&
                    (patch.c === undefined || patch.c === turn.messageIndex) &&
                    patch.p === "/message/status" && patch.v === "finished_successfully") {
                turn.finished = true;
            }
        });
    }

    const PeerConnection = window.RTCPeerConnection;
    const createChannel = PeerConnection.prototype.createDataChannel;
    PeerConnection.prototype.createDataChannel = function (...args) {
        const channel = createChannel.apply(this, args);
        watch(this, channel);
        return channel;
    };
    window.RTCPeerConnection = new Proxy(PeerConnection, {
        construct(target, args, receiver) {
            const pc = Reflect.construct(target, args, receiver);
            pc.addEventListener("datachannel", event => watch(pc, event.channel));
            return pc;
        }
    });

    async function sample(turn, revision, sampleGeneration, endSelector) {
        const stats = await turn.pc.getStats();
        if (!enabled || generation !== sampleGeneration || current !== turn ||
                turn.revision !== revision || !turn.finished ||
                turn.pc.connectionState !== "connected") return;

        const now = performance.now();
        if (now - lastPoll > maxSampleGapMs) {
            resetTimer();
            return;
        }
        const next = new Map();
        const measured = new Set();
        let micActive = false;
        let speakerActive = false;
        for (const row of stats.values()) {
            if (row.kind !== "audio" || !["media-source", "inbound-rtp"].includes(row.type) ||
                    !Number.isFinite(row.totalAudioEnergy) ||
                    !Number.isFinite(row.totalSamplesDuration)) continue;
            next.set(row.id, row);
            const old = previous.get(row.id);
            if (!old) continue;
            const duration = row.totalSamplesDuration - old.totalSamplesDuration;
            const energy = row.totalAudioEnergy - old.totalAudioEnergy;
            const statsAge = row.timestamp - old.timestamp;
            if (!Number.isFinite(statsAge) || statsAge <= 0 || statsAge > maxSampleGapMs ||
                    duration < 0 || energy < 0 || (duration === 0 && energy !== 0)) continue;
            // Fresh stats can contain unchanged counters during silence suppression.
            measured.add(row.type);
            if (duration > 0 && energy / duration > activityPower) {
                if (row.type === "media-source") micActive = true;
                else speakerActive = true;
            }
        }
        previous = next;
        if (measured.size !== 2) {
            idleSince = null;
            micActiveSince = null;
            return;
        }
        // Ignore isolated mic spikes such as clicks, but wait for a quiet reading before ending Voice.
        micActiveSince = micActive ? (micActiveSince ?? now) : null;
        const sustainedMic = micActiveSince !== null && now - micActiveSince >= micConfirmationMs;
        if (idleSince !== null && sustainedMic && !speakerActive) {
            // A sustained new user turn invalidates the completed assistant reply.
            turn.finished = false;
        }
        if (speakerActive || sustainedMic) {
            idleSince = null;
            return;
        }
        idleSince ??= now;
        if (micActive || now - idleSince < idleMs) return;

        const button = [...document.querySelectorAll(endSelector)].find(node =>
            node.getClientRects().length && !node.disabled &&
            node.getAttribute("aria-disabled") !== "true" &&
            getComputedStyle(node).visibility === "visible");
        if (button) {
            turn.finished = false;
            resetTimer();
            button.click();
        }
    }

    window.__gptwakeVoiceIdle = (active, shouldEnd, endSelector) => {
        if (!active || !shouldEnd) {
            if (enabled) generation += 1;
            enabled = false;
            lastPoll = null;
            resetTimer();
            if (!active) current = null;
            return;
        }
        enabled = true;
        const now = performance.now();
        if (lastPoll !== null && now - lastPoll > maxSampleGapMs) {
            generation += 1;
            resetTimer();
        }
        lastPoll = now;
        if (!current?.finished || current.pc.connectionState !== "connected" || pending) return;
        pending = true;
        sample(current, current.revision, generation, endSelector)
            .catch(resetTimer).finally(() => { pending = false; });
    };
    window.__gptwakeVoiceIdleVersion = scriptVersion;
})();
