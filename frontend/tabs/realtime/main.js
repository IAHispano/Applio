// Gradio's browser audio transport. Conversion and recording live in the Rust worker.
(() => {
  const SAMPLE_RATE = 48000;
  const stopped = { start_button: true, stop_button: false };
  const running = { start_button: false, stop_button: true };
  let current = null;

  function status(message, warn = false) {
    const label = document.querySelector("#realtime-status-info .output-class");
    if (label) {
      label.textContent = message;
      label.style.whiteSpace = "normal";
      label.style.textAlign = "center";
    }
    if (warn) window.alert(message);
  }

  function endpoint(path) {
    const url = new URL("api/" + path, document.baseURI);
    if (path === "ws-audio") {
      url.protocol = url.protocol === "https:" ? "wss:" : "ws:";
    }
    return url;
  }

  // Keep the worklets independent of DOM state and send transferred buffers
  // instead of copying every input and output block on the main thread.
  const worklet = `
    class Input extends AudioWorkletProcessor {
      constructor() {
        super();
        this.port.onmessage = ({ data: { block_frame } }) => {
          if (block_frame !== this.buffer?.length) {
            this.buffer = new Float32Array(block_frame);
            this.used = 0;
          }
        };
      }
      process(inputs) {
        const channel = inputs[0]?.[0];
        if (!channel || !this.buffer) return true;
        let start = 0;
        while (start < channel.length) {
          const n = Math.min(channel.length - start, this.buffer.length - this.used);
          this.buffer.set(channel.subarray(start, start + n), this.used);
          this.used += n;
          start += n;
          if (this.used === this.buffer.length) {
            const chunk = this.buffer;
            this.buffer = new Float32Array(this.used);
            this.used = 0;
            this.port.postMessage(chunk, [chunk.buffer]);
          }
        }
        return true;
      }
    }

    class Playback extends AudioWorkletProcessor {
      constructor() {
        super();
        this.queue = [];
        this.offset = 0;
        this.port.onmessage = ({ data }) => {
          // A stalled tab should recover at the live edge instead of replaying a backlog.
          if (this.queue.length >= 3) {
            this.queue.shift();
            this.offset = 0;
          }
          this.queue.push(new Float32Array(data));
        };
      }
      process(_, outputs) {
        const channels = outputs[0];
        if (!channels?.length) return true;
        const frame = channels[0];
        let pos = 0;
        while (this.queue.length && pos < frame.length) {
          const block = this.queue[0];
          const n = Math.min(frame.length - pos, block.length - this.offset);
          frame.set(block.subarray(this.offset, this.offset + n), pos);
          pos += n;
          this.offset += n;
          if (this.offset === block.length) {
            this.offset = 0;
            this.queue.shift();
          }
        }
        frame.fill(0, pos);
        for (let i = 1; i < channels.length; i++) channels[i].set(frame);
        return true;
      }
    }
    registerProcessor("applio-input", Input);
    registerProcessor("applio-playback", Playback);
  `;

  window.getAudioDevices = async function () {
    const result = { inputs: {}, outputs: {} };
    let stream;
    try {
      if (!navigator.mediaDevices)
        throw new Error("Audio devices require HTTPS or localhost.");
      // Request permission to read device labels, then release the microphone.
      stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const devices = await navigator.mediaDevices.enumerateDevices();
      for (const { kind, label, deviceId } of devices) {
        const name = label + " (" + deviceId.slice(0, 10) + ")";
        if (kind === "audioinput") result.inputs[name] = deviceId;
        if (kind === "audiooutput") result.outputs[name] = deviceId;
      }
      if (!Object.keys(result.outputs).length)
        result.outputs["Default output"] = "default";
    } catch (error) {
      status(error.message, true);
    } finally {
      stream?.getTracks().forEach((track) => track.stop());
    }
    return result;
  };

  async function route(session, sink, volume) {
    const gain = session.ctx.createGain();
    gain.gain.value = volume / 100;
    session.playback.connect(gain);
    const dest = session.ctx.createMediaStreamDestination();
    gain.connect(dest);
    const el = document.createElement("audio");
    el.style.display = "none";
    el.srcObject = dest.stream;
    document.body.appendChild(el);
    session.routes.push({ el, gain });
    if (el.setSinkId) await el.setSinkId(sink);
    await el.play();
  }

  async function close(session) {
    if (!session) return;
    if (current === session) current = null;
    session.socket?.close();
    session.stream?.getTracks().forEach((track) => track.stop());
    session.input?.disconnect();
    session.playback?.disconnect();
    for (const { el, gain } of session.routes.splice(0)) {
      gain.disconnect();
      el.pause();
      el.srcObject?.getTracks().forEach((track) => track.stop());
      el.srcObject = null;
      el.remove();
    }
    if (session.ctx && session.ctx.state !== "closed")
      await session.ctx.close();
  }

  // Never let a slider drag build a queue in front of microphone audio.
  // Keep the latest value of each setting while the worker is busy.
  function flushControls(session) {
    if (
      !session.ready ||
      session.configPending ||
      session.socket.readyState !== WebSocket.OPEN ||
      !session.changes.size
    ) return;
    session.socket.send(JSON.stringify({ changes: Object.fromEntries(session.changes) }));
    session.changes.clear();
    session.configPending = true;
  }

  function connect(session, params) {
    return new Promise((resolve, reject) => {
      const ws = new WebSocket(endpoint("ws-audio"));
      session.socket = ws;
      ws.binaryType = "arraybuffer";
      const sent = [];
      const timeout = setTimeout(
        () => fail("Timed out while opening the model."),
        180000,
      );
      const fail = (message) => {
        clearTimeout(timeout);
        if (!session.ready) {
          reject(new Error(message));
        } else if (current === session) {
          // Trigger Gradio's normal stop event to restore the control state.
          session.error = message;
          document.querySelector("#realtime-stop-button")?.click();
          void close(session);
          status(message, true);
        }
      };
      ws.onopen = () => ws.send(JSON.stringify(params));
      ws.onclose = () => fail("The realtime connection closed.");
      ws.onerror = () => fail("Could not connect to the realtime worker.");
      session.input.port.onmessage = ({ data }) => {
        if (!session.ready || ws.readyState !== WebSocket.OPEN) return;
        // Bound both the transport and the server queue when conversion takes
        // longer than a capture block. Drop stale input instead of adding delay.
        if (sent.length >= 2 || ws.bufferedAmount > data.byteLength) return;
        sent.push(performance.now());
        ws.send(data);
      };
      ws.onmessage = ({ data }) => {
        if (current !== session) return;
        if (typeof data !== "string") {
          const started = sent.shift();
          if (started !== undefined)
            session.responseMs = performance.now() - started;
          session.playback.port.postMessage(data, [data]);
          return;
        }
        const msg = JSON.parse(data);
        switch (msg.type) {
          case "error":
            fail(msg.message);
            break;
          case "ready":
          case "config_applied":
            if (session.blockFrame !== msg.block_frame) {
              session.blockFrame = msg.block_frame;
              session.chunkMs = Math.round((1000 * msg.block_frame) / SAMPLE_RATE);
              session.input.port.postMessage({ block_frame: msg.block_frame });
            }
            if (msg.type === "ready") {
              clearTimeout(timeout);
              session.ready = true;
              status("Realtime started");
              resolve();
            }
            session.configPending = false;
            flushControls(session);
            break;
          case "config_error":
            session.configPending = false;
            flushControls(session);
            status(msg.message, true);
            break;
          case "latency":
            // Keep the display refresh independent of the audio block rate.
            if (performance.now() - session.lastUpdate < 100) break;
            session.lastUpdate = performance.now();
            status(
              session.chunkMs +
                " ms chunks | Processing: " +
                msg.value.toFixed(2) +
                " ms | Volume: " +
                msg.volume.toFixed(2) +
                " dB | Response: " +
                session.responseMs.toFixed(2) +
                " ms",
            );
            break;
        }
      };
    });
  }

  window.StreamAudioRealtime = async function (
    terms_checkbox,
    input_audio_device,
    input_audio_gain,
    output_audio_device,
    output_audio_gain,
    monitor_output_device,
    monitor_audio_gain,
    use_monitor_device,
    vad_enabled,
    chunk_size,
    cross_fade_overlap_size,
    extra_convert_size,
    silent_threshold,
    pitch,
    index_rate,
    volume_envelope,
    protect,
    f0_method,
    model_file,
    index_file,
    sid,
    autotune,
    autotune_strength,
    proposed_pitch,
    proposed_pitch_threshold,
    embedder_model,
    embedder_model_custom,
    exclusive_mode,
    formant_shifting,
    formant_qfrency,
    formant_timbre,
  ) {
    if (!terms_checkbox) {
      status("You must agree to the Terms of Use to proceed.", true);
      return stopped;
    }
    if (!model_file) {
      status("Select a voice model before starting realtime.", true);
      return stopped;
    }
    if (current) return running;
    const session = {
      routes: [],
      changes: new Map(),
      responseMs: 0,
      lastUpdate: 0,
      ready: false,
      recording: false,
    };
    current = session;
    try {
      const { inputs, outputs } = await window.getAudioDevices();
      const input = inputs[input_audio_device];
      const output = outputs[output_audio_device];
      const monitor = outputs[monitor_output_device];
      if (!input || !output || (use_monitor_device && !monitor)) {
        throw new Error(
          "Refresh audio devices and select valid inputs and outputs.",
        );
      }
      if (current !== session) return stopped;
      status("Loading realtime model…");
      session.stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          deviceId: { exact: input },
          channelCount: { ideal: 1 },
          sampleRate: { ideal: SAMPLE_RATE },
          latency: { ideal: 0 },
          echoCancellation: !exclusive_mode,
          noiseSuppression: !exclusive_mode,
          autoGainControl: !exclusive_mode,
        },
      });
      if (current !== session) {
        await close(session);
        return stopped;
      }
      session.ctx = new AudioContext({
        sampleRate: SAMPLE_RATE,
        latencyHint: exclusive_mode || chunk_size === 0 ? "interactive" : "playback",
      });
      const url = URL.createObjectURL(
        new Blob([worklet], { type: "application/javascript" }),
      );
      try {
        await session.ctx.audioWorklet.addModule(url);
      } finally {
        URL.revokeObjectURL(url);
      }
      session.input = new AudioWorkletNode(session.ctx, "applio-input", {
        numberOfOutputs: 0,
      });
      session.playback = new AudioWorkletNode(session.ctx, "applio-playback", {
        numberOfInputs: 0,
      });
      session.ctx
        .createMediaStreamSource(session.stream)
        .connect(session.input);
      if (session.ctx.state === "suspended") await session.ctx.resume();
      await route(session, output, output_audio_gain);
      if (use_monitor_device) await route(session, monitor, monitor_audio_gain);
      if (current !== session) {
        await close(session);
        return stopped;
      }
      await connect(session, {
        block_frame: Math.round((chunk_size * SAMPLE_RATE) / 1000),
        audio_sample_rate: SAMPLE_RATE,
        cross_fade_overlap_size,
        extra_convert_size,
        model_path: model_file,
        index_path: index_file || "",
        f0_method,
        embedder_model,
        embedder_model_custom: embedder_model_custom || "",
        silent_threshold,
        vad_enabled,
        sid: sid ?? 0,
        input_audio_gain,
        f0_up_key: pitch,
        index_rate,
        protect,
        volume_envelope,
        autotune,
        autotune_strength,
        proposed_pitch,
        proposed_pitch_threshold,
        formant_shifting,
        formant_qfrency,
        formant_timbre,
      });
      return running;
    } catch (error) {
      if (current === session) status(error.message, true);
      await close(session);
      return stopped;
    }
  };

  window.ChangeConfig = function (value, key) {
    if (!current) return;
    if (key === "output_audio_gain" || key === "monitor_audio_gain") {
      const route = current.routes[key === "output_audio_gain" ? 0 : 1];
      if (route) route.gain.gain.value = value / 100;
    } else {
      current.changes.set(key, value);
      flushControls(current);
    }
  };

  window.StopAudioStream = async function () {
    const session = current;
    await close(session);
    status(session?.error || "Realtime stopped");
    return stopped;
  };

  window.SoundfileRecordAudio = async function (_, path, format) {
    const button = () => (current?.recording ? "Stop" : "Start");
    try {
      if (!current?.ready) throw new Error("Start realtime before recording.");
      const session = current;
      const response = await fetch(endpoint("record"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          record_button: button(),
          record_audio_path: path,
          export_format: format,
        }),
      });
      if (!response.ok) throw new Error("Could not update the recording.");
      const result = await response.json();
      if (result.type !== "info") throw new Error(result.value);
      session.recording = result.button === "Stop";
      return { button: button(), path: result.path };
    } catch (error) {
      status(error.message, true);
      return { button: button(), path: null };
    }
  };
  window.addEventListener("pagehide", () => void close(current));
})();
