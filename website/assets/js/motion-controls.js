// The gallery iframe follows this responsive layout, including font and toolbar resizing.
if (window.frameElement) {
  const viewerPage = document.querySelector(".viewer-page");
  const sizing = new ResizeObserver(() => {
    window.frameElement.style.height = Math.ceil(viewerPage.getBoundingClientRect().height) + "px";
  });
  sizing.observe(viewerPage);
}

async function prepareSourceVideo(video) {
  // Keep each short excerpt seekable on local HTTP servers without byte ranges.
  try {
    const response = await fetch(video.src);
    if (response.ok) video.src = URL.createObjectURL(await response.blob());
  } catch {
    // Keep the native video URL if the local copy cannot be prepared.
  }
  if (video.readyState < 1 && !video.error) {
    await new Promise(resolve => {
      video.addEventListener("loadedmetadata", resolve, { once: true });
      video.addEventListener("error", resolve, { once: true });
      video.preload = "metadata";
      video.load();
    });
  }
}

async function openMotionViewer() {
  const viewport = document.getElementById("motion-viewport");
  const { motionManifest: manifestUrl, trailIntervalSeconds } = document.querySelector(".viewer-page").dataset;
  const video = document.getElementById("source-video");
  const play = document.getElementById("motion-play");
  const slider = document.getElementById("motion-frame");
  const readout = document.getElementById("frame-readout");
  const mode = document.getElementById("display-mode");
  const reset = document.getElementById("reset-view");
  const layers = [
    ["scene", document.getElementById("show-scene")],
    ["trail", document.getElementById("show-path")],
    ["camera", document.getElementById("show-camera")]
  ];

  const sourceReady = prepareSourceVideo(video);
  let view;
  try {
    view = await window.MotionViewer.create(viewport, { manifestUrl, trailIntervalSeconds });
  } catch (error) {
    if (!viewport.textContent.trim()) viewport.textContent = "Open this page in a browser with WebGL enabled to see the 3D reconstruction.";
    readout.textContent = "3D unavailable";
  }
  await sourceReady;
  // The HTML keeps native controls available without JavaScript. With JS, unlock
  // them only after the last source replacement and viewer initialization.
  Object.assign(video, { controls: true, inert: false });
  if (!view) return;
  let frame = -1;
  const last = view.frameCount - 1;
  const times = view.times;
  // The last sample may be closer than one nominal frame to the end of the excerpt.
  function frameAt(time) {
    let start = 0, end = times.length;
    while (end - start > 1) {
      const mid = Math.floor((start + end) / 2);
      if (times[mid] <= time + 0.00001) start = mid;
      else end = mid;
    }
    return start;
  }
  slider.max = String(last);
  let animation = 0;
  let videoFrame = 0;
  let silentStart = null;
  let playAttempt = 0;

  function display(index) {
    const next = Math.max(0, Math.min(last, index));
    if (frame === next) return;
    frame = next;
    view.setFrame(next);
    slider.value = String(next);
    const label = "Source frame " + view.sourceFrames[next];
    slider.setAttribute("aria-valuetext", label);
    readout.textContent = label;
  }
  function seekSource() {
    if (video.readyState < 1) return;
    // Seek just inside the selected exposure. Some decoders floor an exact fractional timestamp to the previous frame.
    const span = (times[frame + 1] ?? video.duration) - times[frame];
    video.currentTime = times[frame] + Math.min(0.0001, Math.max(0, span / 2));
  }
  function followSource() {
    if (silentStart === null) display(frameAt(video.currentTime));
  }
  function cancelCallbacks() {
    cancelAnimationFrame(animation);
    if (videoFrame) video.cancelVideoFrameCallback(videoFrame);
    animation = videoFrame = 0;
  }
  function stopClock() {
    cancelCallbacks();
    silentStart = null;
    play.textContent = "Play";
  }
  function pause() {
    ++playAttempt; // Cancel any earlier play request, including its fallback.
    video.pause();
    stopClock();
  }
  function tick(time) {
    if (silentStart !== null) {
      // The 3D motion can still play when the browser cannot decode the reference clip.
      display(frameAt((time - silentStart) / 1000));
      if (frame === last) { stopClock(); return; }
    } else {
      if (video.paused) { stopClock(); return; }
      followSource();
    }
    animation = requestAnimationFrame(tick);
  }
  function startClock() {
    cancelCallbacks();
    play.textContent = "Pause";
    if (silentStart === null && video.requestVideoFrameCallback) {
      // Follow the frame actually presented, including when the decoder drops a frame.
      const presented = (_, metadata) => {
        if (video.paused) return;
        display(frameAt(metadata.mediaTime));
        videoFrame = video.requestVideoFrameCallback(presented);
      };
      videoFrame = video.requestVideoFrameCallback(presented);
    } else {
      animation = requestAnimationFrame(tick);
    }
  }
  video.addEventListener("play", () => {
    if (video.currentTime + 0.00001 >= times[last]) video.currentTime = 0;
    silentStart = null;
    startClock();
  });
  video.addEventListener("pause", () => {
    if (silentStart !== null) return;
    stopClock();
    // Pausing may cancel the callback for the last decoded picture. Park both views on the same sample.
    if (!video.seeking && !video.ended && video.readyState >= 1) {
      display(frameAt(video.currentTime));
      seekSource();
    }
  });
  video.addEventListener("seeked", followSource);
  video.addEventListener("ended", () => { display(last); stopClock(); });
  play.addEventListener("click", async () => {
    if (animation || !video.paused) { pause(); return; }
    if (frame === last) { display(0); seekSource(); }
    const attempt = ++playAttempt;
    try {
      await video.play();
    } catch (error) {
      if (attempt !== playAttempt || error.name === "AbortError") return;
      const mediaFailure = video.error && video.error.code !== MediaError.MEDIA_ERR_ABORTED;
      if (error.name === "NotSupportedError" || mediaFailure) {
        silentStart = performance.now() - times[frame] * 1000;
        startClock();
      }
    }
  });
  slider.addEventListener("input", () => {
    pause();
    display(Number(slider.value));
    seekSource();
  });
  mode.addEventListener("change", () => view.setMode(mode.value));
  for (const [name, input] of layers) {
    view.setVisible(name, input.checked);
    input.addEventListener("change", () => view.setVisible(name, input.checked));
    input.disabled = false;
  }
  reset.addEventListener("click", () => view.resetView());
  document.addEventListener("visibilitychange", () => { if (document.hidden) pause(); });
  if (window.frameElement) {
    const visibility = new IntersectionObserver(([entry]) => { if (!entry.isIntersecting) pause(); });
    visibility.observe(document.querySelector(".viewer-page"));
  }
  window.addEventListener("pagehide", event => { pause(); if (!event.persisted) view.dispose(); });

  view.setMode(mode.value);
  if (video.paused) {
    display(last);
    if (video.readyState >= 1) seekSource();
    else video.addEventListener("loadedmetadata", () => { if (video.paused) seekSource(); }, { once: true });
  } else {
    followSource();
    startClock();
  }
  for (const control of [play, slider, mode, reset]) control.disabled = false;
}

if (window.frameElement) {
  // Each gallery card loads its geometry and video only when it reaches the viewport.
  const firstAppearance = new IntersectionObserver(([entry]) => {
    if (entry.isIntersecting) {
      firstAppearance.disconnect();
      openMotionViewer();
    }
  });
  firstAppearance.observe(document.querySelector(".viewer-page"));
} else {
  openMotionViewer();
}
